"""Collect the files of the public demo in data/space, ready to upload to a Hugging Face Space.

Export a small bundle for it first, so only a few customers' histories are published:
    python -m mfr.serving.export --customers 500 --version demo --no-current
    python scripts/make_space.py
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(version: str) -> None:
    bundle, out = ROOT / "data" / "bundle" / version, ROOT / "data" / "space"
    if not bundle.exists():
        raise SystemExit(f"{bundle} is missing, export it first")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("README.md", "Dockerfile"):
        shutil.copy2(ROOT / "infra" / "space" / name, out / name)
    shutil.copy2(ROOT / "infra" / "requirements-serve.txt", out)
    shutil.copytree(ROOT / "src" / "mfr", out / "src" / "mfr", ignore=shutil.ignore_patterns("__pycache__"))
    # source_index links the sample back to rows of the original data, so it stays private
    import numpy as np

    (out / "bundle" / version).mkdir(parents=True)
    for f in bundle.iterdir():
        if f.name == "customers.npz":
            z = dict(np.load(f))
            z.pop("source_index", None)
            np.savez(out / "bundle" / version / f.name, **z)
        else:
            shutil.copy2(f, out / "bundle" / version / f.name)
    (out / "bundle" / "CURRENT").write_text(version)
    print(f"{out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.0f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="demo")
    main(p.parse_args().version)
