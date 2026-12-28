"""The four-stage recommender: retrieve 500, rank to 50, rerank to 12, with a fallback at each step."""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as StageTimeout
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort

from mfr.retrieval.merge import add_own, own_products
from mfr.serving.store import OnlineStore

log = logging.getLogger("mfr")


@dataclass
class Result:
    items: list[int]
    scores: list[float]
    source: str  # "reranker", "ranker" or "popular"
    timings_ms: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    error: str | None = None


def session(path: Path, threads: int) -> ort.InferenceSession:
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


class MicroBatcher:
    """Groups concurrent reranker calls into one forward pass. A lone request waits at most `wait_ms`."""

    def __init__(self, fn, max_batch: int = 16, wait_ms: float = 1.0):
        self.fn, self.max_batch, self.wait = fn, max_batch, wait_ms / 1e3
        self.cv = threading.Condition()
        self.queue: list = []
        self.sizes: list[int] = []
        threading.Thread(target=self._loop, daemon=True).start()

    def __call__(self, inputs: dict, timeout: float) -> np.ndarray:
        slot = {"x": inputs, "done": threading.Event(), "abandoned": False}
        with self.cv:
            self.queue.append(slot)
            self.cv.notify()
        if not slot["done"].wait(timeout):
            slot["abandoned"] = True
            raise StageTimeout("reranker budget exceeded")
        if "error" in slot:
            raise slot["error"]
        return slot["y"]

    def _loop(self) -> None:
        while True:
            with self.cv:
                while not self.queue:
                    self.cv.wait()
                if len(self.queue) < self.max_batch and self.wait > 0:
                    self.cv.wait(self.wait)
                batch, self.queue = self.queue[:self.max_batch], self.queue[self.max_batch:]
            batch = [s for s in batch if not s["abandoned"]]
            if not batch:
                continue
            self.sizes = (self.sizes + [len(batch)])[-1000:]
            try:
                y = self.fn({k: np.concatenate([s["x"][k] for s in batch]) for k in batch[0]["x"]})
                for i, s in enumerate(batch):
                    s["y"] = y[i:i + 1]
            except Exception as e:  # noqa: BLE001  every waiter must be released
                for s in batch:
                    s["error"] = e
            for s in batch:
                s["done"].set()


class BoundedCache:
    """Cache calls that can't hold up a request.

    A client's own timeouts don't cover everything: when the Redis host disappears, looking up its name can block for
    seconds. Calls run on their own threads with a hard limit. One slow call is only a miss; after a few failures in
    a row the cache is skipped for a while.
    """

    def __init__(self, client, timeout: float = 0.05, pause: float = 10, max_failures: int = 3):
        self.client, self.timeout, self.pause, self.max_failures = client, timeout, pause, max_failures
        self.pool = ThreadPoolExecutor(4, thread_name_prefix="cache")
        self.skip_until, self.failures = 0.0, 0

    def connect(self, wait: float = 2) -> None:
        """The first call opens the connection and is slower than the limit allows, so it happens at start-up."""
        try:
            self.pool.submit(self.client.ping).result(wait)
        except Exception as e:  # noqa: BLE001  the service starts without its cache
            self._failed(e)

    def _failed(self, error: BaseException) -> None:
        self.failures += 1
        if self.failures >= self.max_failures:
            log.warning("cache skipped for %.0f s after %d failures: %r", self.pause, self.failures, error)
            self.skip_until = time.monotonic() + self.pause

    def get(self, key: str) -> bytes | None:
        if time.monotonic() < self.skip_until:
            return None
        call = self.pool.submit(self.client.get, key)
        try:
            hit = call.result(self.timeout)
            self.failures = 0
            return hit
        except Exception as e:  # noqa: BLE001  a cache outage must not take recommendations down
            call.cancel()
            self._failed(e)
            return None

    def set(self, key: str, value: bytes, ttl: int) -> None:
        """Does not wait for the result."""
        if time.monotonic() >= self.skip_until:
            self.pool.submit(self.client.set, key, value, ex=ttl).add_done_callback(
                lambda c: self._failed(c.exception()) if not c.cancelled() and c.exception() else None)


class Engine:
    def __init__(self, root: Path, cache=None, rerank_budget_ms: float = 60, threads: int = 2, quantized: bool = True,
                 rerank: bool | None = None):
        self.store = OnlineStore(root)
        self.meta = self.store.meta
        self.cache = None if cache is None else BoundedCache(cache)
        if self.cache is not None:
            self.cache.connect()
        self.budget = rerank_budget_ms / 1e3
        # The bundle says whether the reranker earned its place; the caller can override it, for example to load test it
        self.use_reranker = self.meta.get("rerank", True) if rerank is None else rerank
        self.gbm = lgb.Booster(model_file=str(Path(root) / "gbm.txt"))
        self.threads = threads
        self.user_net = session(Path(root) / "user_tower.onnx", threads)
        self.seq_net = session(Path(root) / "sequence.onnx", threads)
        self.student = session(Path(root) / ("student.int8.onnx" if quantized else "student.onnx"), threads)
        self.batcher = MicroBatcher(lambda x: self.student.run(None, x)[0])
        self.content = np.concatenate([self.store.sim["image"], self.store.sim["text"]], 1)

    @staticmethod
    def _gap(days: np.ndarray) -> np.ndarray:
        return np.minimum(np.log2(np.maximum(days, 0).astype(np.float32) + 1).astype(np.int64), 11)

    def user_vector(self, c: int) -> tuple[np.ndarray, bool]:
        key = f"user:{self.meta['version']}:{c}"
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit:
                return np.frombuffer(hit, np.float32), True
        items, days = self.store.hist.last(np.array([c]), self.meta["hist_len"])
        v = self.user_net.run(None, {
            "hist_vec": self.store.raw[np.maximum(items - 1, 0)], "hist_mask": items > 0,
            "gap": self._gap(self.store.asof - days.astype(np.int64)),
            "age": self.store.age_group[[c]], "month": np.array([self.meta["month"]], np.int64)})[0][0]
        if self.cache is not None:
            self.cache.set(key, v.astype(np.float32).tobytes(), 86400)
        return v, False

    def retrieve(self, c: int, v: np.ndarray, k: int = 500) -> tuple[np.ndarray, np.ndarray]:
        s = self.store.unit @ v
        top = np.argpartition(-s, k)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        own = own_products(self.store.hist, np.array([c]), self.store.siblings)[0]
        return add_own(top, s[top], own, v, self.store.unit)

    def rank(self, c: int, items: np.ndarray, tower: np.ndarray, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        cust = np.array([c])
        seq, days = self.store.hist.last(cust, self.meta["seq_len"])
        ahead = np.zeros_like(days, dtype=np.int64)
        ahead[:, :-1] = np.maximum(days[:, 1:] - days[:, :-1], 0)
        ahead[:, -1] = self.store.asof + 3 - days[:, -1]
        pad = seq == 0
        pad[:, -1] = False
        h = self.seq_net.run(None, {"vec": self.store.seq_item[np.maximum(seq - 1, 0)], "pad": pad,
                                    "gap": self._gap(ahead)})[0][0]
        seq_score = self.store.seq_item[items] @ h / self.meta["seq_dim"] ** 0.5
        x = self.store.build(cust, items[None], tower[None], seq_score[None])
        p = self.gbm.predict(x, num_threads=self.threads)
        top = np.argsort(-p, kind="stable")[:k]
        return items[top], p[top]

    def rerank(self, c: int, items: np.ndarray, scores: np.ndarray) -> np.ndarray:
        z = (scores - scores.mean()) / (scores.std() + 1e-6)
        hist, days = self.store.hist.last(np.array([c]), 20)
        y = self.batcher({"hist": self.content[np.maximum(hist - 1, 0)].astype(np.float32), "hist_pad": hist == 0,
                          "gap": self._gap(self.store.asof - days.astype(np.int64)),
                          "cand": self.content[items][None].astype(np.float32),
                          "ranker_z": z[None].astype(np.float32)}, self.budget)[0]
        w = self.meta["blend_weight"]
        return (1 - w) * z + w * (y - y.mean()) / (y.std() + 1e-6)

    def popular(self, k: int, error: str | None = None, t: dict | None = None) -> Result:
        it = self.store.popular[:k]
        return Result([int(i) for i in it], [0.0] * len(it), "popular", t or {}, False, error)

    def recommend(self, customer: int, k: int = 12) -> Result:
        t: dict[str, float] = {}

        def timed(name, fn, *a):
            t0 = time.perf_counter()
            try:
                return fn(*a)
            finally:
                t[name] = (time.perf_counter() - t0) * 1e3

        c = self.store.index.get(customer)
        if c is None:
            return self.popular(k, "unknown customer", t)
        try:
            v, hit = timed("user_vector", self.user_vector, c)
            items, tower = timed("retrieve", self.retrieve, c, v)
            items, scores = timed("rank", self.rank, c, items, tower)
        except Exception as e:  # noqa: BLE001  popular items are always available
            return self.popular(k, f"{type(e).__name__}: {e}", t)
        if not self.use_reranker:
            return Result(items[:k].tolist(), scores[:k].tolist(), "ranker", t, hit)
        try:
            final = timed("rerank", self.rerank, c, items, scores)
            o = np.argsort(-final, kind="stable")[:k]
            return Result(items[o].tolist(), final[o].tolist(), "reranker", t, hit)
        except Exception as e:  # noqa: BLE001
            return Result(items[:k].tolist(), scores[:k].tolist(), "ranker", t, hit, f"{type(e).__name__}: {e}")
