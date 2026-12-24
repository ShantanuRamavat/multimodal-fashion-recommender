"""Download the H&M tables and photos into data/raw. Resumable: run it again after an interruption.

The dataset is licensed for non-commercial and academic use only. Accept H&M's competition rules on Kaggle before
using it, and never commit or redistribute the files.

Usage: python scripts/download_data.py [--tables] [--images]
"""
import argparse
import io
import itertools
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HF = "https://huggingface.co/datasets"
TABLES = f"{HF}/dinhlnd1610/HM-Personalized-Fashion-Recommendations/resolve/main"
IMAGES = f"{HF}/KrShourya/hm-fashion-recommender/resolve/main/hm_images.zip"
CHUNK = 48 << 20


def remote_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url: str, path: Path, start: int, length: int) -> None:
    """Append to `path` until it holds `length` bytes, whatever interruptions happen."""
    for attempt in range(200):
        have = path.stat().st_size if path.exists() else 0
        if have == length:
            return
        if have > length:
            raise RuntimeError(f"{path} is longer than expected")
        with open(path, "ab") as f:
            subprocess.run(["curl", "-sSfL", "--connect-timeout", "30", "--speed-limit", "20000", "--speed-time", "40",
                            "-r", f"{start + have}-{start + length - 1}", url], stdout=f, check=False)
        if path.stat().st_size == have:
            time.sleep(min(5 * (attempt + 1), 60))
    raise RuntimeError(f"gave up on {path}")


def tables() -> None:
    jobs = [("articles/train-00000-of-00001.parquet", "articles/0.parquet"),
            ("customers/train-00000-of-00001.parquet", "customers/0.parquet")]
    jobs += [(f"transactions/train-0000{i}-of-00007.parquet", f"transactions/{i}.parquet") for i in range(7)]
    for src, dst in jobs:
        out = RAW / dst
        out.parent.mkdir(parents=True, exist_ok=True)
        fetch_range(f"{TABLES}/{src}", out, 0, remote_size(f"{TABLES}/{src}"))


def fetch_chunk(url: str, start: int, end: int) -> bytes:
    """Bytes start..end inclusive, held in memory."""
    for attempt in range(50):
        r = subprocess.run(["curl", "-sSfL", "--connect-timeout", "30", "--speed-limit", "20000", "--speed-time", "40",
                            "-r", f"{start}-{end}", url], capture_output=True, check=False)
        if len(r.stdout) == end - start + 1:
            return r.stdout
        time.sleep(min(2 * (attempt + 1), 30))
    raise RuntimeError(f"gave up on bytes {start}-{end}")


def shrink(jpeg: bytes) -> bytes:
    from PIL import Image

    img = Image.open(io.BytesIO(jpeg))
    img.draft("RGB", (512, 512))
    img = img.convert("RGB")
    img.thumbnail((512, 512), Image.BICUBIC)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=87)
    return out.getvalue()


def directory(size: int) -> list[zipfile.ZipInfo]:
    """Entries of the remote archive in file order, from its central directory only."""
    tail = 1 << 25
    buf = fetch_chunk(IMAGES, size - tail, size - 1)

    class Tail(io.RawIOBase):  # looks like the whole archive, but only its last bytes can be read
        pos = 0

        def seekable(self):
            return True

        def readable(self):
            return True

        def tell(self):
            return self.pos

        def seek(self, off, whence=0):
            self.pos = off + (0, self.pos, size)[whence]
            return self.pos

        def read(self, n=-1):
            a = self.pos - (size - tail)
            if a < 0:
                raise OSError("read outside the downloaded tail")
            out = buf[a:] if n < 0 else buf[a:a + n]
            self.pos += len(out)
            return out

    with zipfile.ZipFile(Tail()) as z:
        return sorted((e for e in z.infolist() if e.filename.lower().endswith(".jpg")), key=lambda e: e.header_offset)


def images(workers: int) -> None:
    """Stream the 19 GB archive and keep only 512px copies, packed in one file.

    The archive holds 71,664 of 105,542 products, which covers 99.7% of purchases in the test week.

    Chunks are fetched in parallel and appended in order. The index is saved after every chunk, so an interrupted run
    continues where it stopped.
    """
    import numpy as np

    pack, index = RAW.parent / "images_512.bin", RAW.parent / "images_512_index.npy"
    size = remote_size(IMAGES)
    entries = directory(size)
    rows = np.load(index).tolist() if index.exists() else []
    end = sum(r[2] for r in rows)
    groups, cur = [], []
    for e in entries[len(rows):]:
        cur.append(e)
        if e.header_offset - cur[0].header_offset > CHUNK:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    print(f"{len(entries)} photos in the archive, {len(rows)} done, {len(groups)} chunks to go", flush=True)

    def work(group):
        last = group[-1]
        stop = min(last.header_offset + last.compress_size + 1024 + len(last.filename), size) - 1
        base = group[0].header_offset
        buf = fetch_chunk(IMAGES, base, stop)
        out = []
        for e in group:
            h = e.header_offset - base
            if buf[h:h + 4] != b"PK\x03\x04":
                raise RuntimeError(f"no local header for {e.filename}")
            start = h + 30 + int.from_bytes(buf[h + 26:h + 28], "little") + int.from_bytes(buf[h + 28:h + 30], "little")
            data = buf[start:start + e.compress_size]
            data = data if e.compress_type == zipfile.ZIP_STORED else zlib.decompress(data, -15)
            if zlib.crc32(data) != e.CRC:
                raise RuntimeError(f"checksum mismatch for {e.filename}")
            try:
                out.append((int(Path(e.filename).stem), shrink(data)))
            except OSError as err:
                print(f"unreadable photo {e.filename}: {err}", flush=True)
                out.append((-1, b""))
        return out

    t0, pending = time.time(), deque()
    todo = iter(groups)
    with ThreadPoolExecutor(workers) as pool, open(pack, "r+b" if pack.exists() else "w+b") as f:
        f.truncate(end)
        f.seek(end)
        for g in itertools.islice(todo, workers + 2):
            pending.append(pool.submit(work, g))
        done = 0
        while pending:
            res = pending.popleft().result()
            for g in itertools.islice(todo, 1):
                pending.append(pool.submit(work, g))
            f.write(b"".join(b for _, b in res))
            f.flush()
            for a, b in res:
                rows.append([a, end, len(b)])
                end += len(b)
            np.save(index, np.array(rows, np.int64))
            done += 1
            if done % 10 == 0 or not pending:
                print(f"{len(rows)}/{len(entries)} photos, {end / 1e9:.2f} GB kept, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tables", action="store_true")
    p.add_argument("--images", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if not (a.tables or a.images):
        sys.exit("choose --tables and/or --images")
    if a.tables:
        tables()
    if a.images:
        images(a.workers)
