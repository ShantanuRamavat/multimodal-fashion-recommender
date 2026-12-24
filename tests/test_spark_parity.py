"""The Spark job and its Polars twin must produce the same features. Skipped when the Spark image is not pulled."""
import shutil
import subprocess
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from mfr.config import PROC, TEST_START
from mfr.features import local

IMAGE = "apache/spark:3.5.3-python3"
KEYS = {"item": ["a"], "customer": ["c"], "aff_type": ["c", "k"], "aff_dept": ["c", "k"]}


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    if not shutil.which("docker") or subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode:
        pytest.skip(f"{IMAGE} is not available")
    root = tmp_path_factory.mktemp("parity")
    (root / "spark").mkdir()
    shutil.copytree(PROC, root / "spark" / "proc")
    job = Path(__file__).resolve().parents[1] / "spark"
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "root", "--cpus", "2", "--memory", "2g",
         "-v", f"{(root / 'spark').as_posix()}:/data", "-v", f"{job.as_posix()}:/job:ro", IMAGE,
         "/opt/spark/bin/spark-submit", "--master", "local[2]", "--driver-memory", "1g",
         "--conf", "spark.sql.shuffle.partitions=4", "--conf", "spark.ui.enabled=false",
         "/job/build_features.py", "--data", "/data", "--asof", str(TEST_START)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr[-3000:]
    local.build(TEST_START, root / "polars")
    return root / "spark" / "features" / f"asof={TEST_START}", root / "polars" / f"asof={TEST_START}"


@pytest.mark.parametrize("table", KEYS)
def test_same_features(outputs, table):
    spark, polars = (pl.read_parquet(root / table / "*.parquet").sort(KEYS[table]) for root in outputs)
    assert spark.height > 0
    # Integer widths differ between the engines; the values may not
    assert_frame_equal(spark, polars, check_dtypes=False, check_column_order=False, rel_tol=1e-6, abs_tol=1e-6)
