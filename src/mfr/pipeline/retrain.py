"""Replay the calendar week by week: retrain, evaluate on the week that follows, gate, promote or keep the champion.

For replay week W the challenger trains on purchases before W and both models are scored on purchases in W.
Runs are logged to MLflow. The same steps are exposed as a Prefect flow with a weekly schedule.

Usage:
    python -m mfr.pipeline.retrain --weeks 6
    python -m mfr.pipeline.retrain --serve      # weekly schedule through Prefect
"""
import argparse
import json
import time

import numpy as np

from mfr.config import DATA, MODELS, TEST_START, date_of, save_result
from mfr.data import load
from mfr.eval import frozen
from mfr.pipeline.gate import decide
from mfr.pipeline.registry import Registry
from mfr.retrieval.model import TowerConfig
from mfr.retrieval.train import Trainer, top_k

SCALE_K = 100  # recall@100 is the gate metric for retrieval


def segments(truth: load.Truth, hist: load.History, prior: np.ndarray) -> dict[str, np.ndarray]:
    n = hist.hi[truth.customers] - hist.lo[truth.customers]
    rows, _ = frozen.subset_truth(truth, prior < 5)
    return {"overall": np.arange(len(truth.customers)), "new_customers": np.flatnonzero(n < 5), "new_products": rows}


def evaluate(tr: Trainer, start: int) -> dict[str, np.ndarray]:
    truth = load.truth(start, start + 7)
    raw, unit = tr.item_matrix(start)
    ids, _ = top_k(tr.user_matrix(truth.customers, start, raw), unit, SCALE_K)
    prior = load.item_counts(start, tr.n)
    seg = segments(truth, load.history(start), prior)
    hit, n_true = frozen.hits(ids, truth), np.diff(truth.offsets)
    all_rows = frozen.recall_at_k(hit, n_true, SCALE_K)
    rows, new_truth = frozen.subset_truth(truth, prior < 5)
    new = frozen.recall_at_k(frozen.hits(ids[rows], new_truth), np.diff(new_truth.offsets), SCALE_K)
    return {"overall": all_rows, "new_customers": all_rows[seg["new_customers"]], "new_products": new}


def write_state(path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(path)


def replay(n_weeks: int, base_weeks: int = 12, base_epochs: float = 1.5) -> dict:
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(DATA / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("weekly-retrain")
    reg = Registry(DATA / "registry")
    starts = [TEST_START - 7 * i for i in range(n_weeks, 0, -1)]  # the final test week is never used by the gate
    # A replay takes hours, so each finished week is kept and an interrupted run carries on from there
    state_file = DATA / "registry" / "replay_state.json"
    plan = {"weeks": n_weeks, "base_weeks": base_weeks, "base_epochs": base_epochs}
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if state.get("plan") != plan:
        tr = Trainer(TowerConfig(), starts[0])
        tr.fit(base_weeks, base_epochs)
        first = f"{date_of(starts[0])}-{time.strftime('%H%M%S')}"
        tr.save("weekly_champion")
        reg.register(first, {"two_tower.pt": MODELS / "two_tower_weekly_champion.pt"}, {})
        reg.promote(first, "initial model")
        state = {"plan": plan, "champion_start": starts[0], "log": []}
        write_state(state_file, state)
        del tr
    log = state["log"]
    champion = Trainer(TowerConfig(), state["champion_start"])
    champion.restore("weekly_champion")

    for start in starts[1 + len(log):]:
        t0 = time.time()
        with mlflow.start_run(run_name=str(date_of(start))):
            # Continue from the champion on the newest weeks
            tr = Trainer(TowerConfig(), start)
            tr.restore("weekly_champion")
            tr.fit(4, 1.0, lr=3e-4)
            new, old = evaluate(tr, start), evaluate(champion, start)
            d = decide(new, old)
            version = f"{date_of(start)}-{time.strftime('%H%M%S')}"
            tr.save("weekly_challenger")
            metrics = {f"{k}_{who}": float(v.mean()) for who, r in (("challenger", new), ("champion", old))
                       for k, v in r.items()}
            reg.register(version, {"two_tower.pt": MODELS / "two_tower_weekly_challenger.pt"}, metrics)
            if d.promote:
                reg.promote(version, "passed the gate")
                tr.save("weekly_champion")
                champion = tr
                state["champion_start"] = start
            mlflow.log_params({"week": str(date_of(start)), "trained_before": str(date_of(start))})
            mlflow.log_metrics({**metrics, "promoted": float(d.promote), "seconds": time.time() - t0})
            log.append({"week": str(date_of(start)), "version": version, "promoted": d.promote, "reasons": d.reasons,
                        "metrics": metrics, "seconds": time.time() - t0})
            write_state(state_file, state)
            print(json.dumps(log[-1]), flush=True)
    drill = None  # with no promotion there is no earlier version to return to
    if any(x["promoted"] for x in log):
        before = reg.champion()
        back = reg.rollback("rollback drill")
        reg.promote(before, "drill finished")
        drill = {"from": before, "to": back, "restored": reg.champion() == before}
    out = {"metric": f"recall@{SCALE_K}", "weeks": log, "promotions": sum(x["promoted"] for x in log),
           "rollback_drill": drill}
    save_result("weekly_retrain", out)
    state_file.unlink()
    return out


def serve() -> None:
    from prefect import flow, task

    @task(retries=1, retry_delay_seconds=60)
    def run(weeks: int) -> dict:
        return replay(weeks)

    @flow(name="weekly-retrain", log_prints=True)
    def weekly(weeks: int = 2) -> dict:
        return run(weeks)

    weekly.serve(name="weekly", cron="0 3 * * 3")  # Wednesdays 03:00, the day after H&M's week closes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weeks", type=int, default=6)
    p.add_argument("--serve", action="store_true")
    a = p.parse_args()
    serve() if a.serve else replay(a.weeks)
