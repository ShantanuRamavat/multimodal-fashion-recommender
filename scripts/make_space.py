"""Collect the files of the public demo in data/space, ready to upload to a Hugging Face Space.

Its customers are made up, so no real person's purchases are published:
    python -m mfr.serving.invented --customers 500 --version demo
    python scripts/make_space.py
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(version: str) -> None:
    bundle, out = ROOT / "data" / "bundle" / version, ROOT / "data" / "space"
    if not bundle.exists():
        raise SystemExit(f"{bundle} is missing, create it first")
    if not json.loads((bundle / "meta.json").read_text()).get("invented_customers"):
        raise SystemExit(f"{bundle} holds real customers and must not be published")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("README.md", "Dockerfile"):
        shutil.copy2(ROOT / "infra" / "space" / name, out / name)
    shutil.copy2(ROOT / "infra" / "requirements-serve.txt", out)
    shutil.copytree(ROOT / "src" / "mfr", out / "src" / "mfr", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(bundle, out / "bundle" / version)
    (out / "bundle" / "CURRENT").write_text(version)
    print(f"{out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.0f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="demo")
    main(p.parse_args().version)
