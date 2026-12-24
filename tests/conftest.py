import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Tests always run on made-up data, even on a machine that has the real dataset.
TMP = Path(tempfile.mkdtemp(prefix="mfr-test-"))
os.environ["MFR_DATA"] = str(TMP)
os.environ["MFR_MODELS"] = str(TMP / "models")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # same path as CI, and leaves the GPU to real jobs
subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic.py"), str(TMP)], check=True)
