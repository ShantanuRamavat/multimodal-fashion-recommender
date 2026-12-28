"""Collect the files of the public demo in data/space, ready to upload to a Hugging Face Space.

The default is a static page with a running service's saved answers for every made-up shopper, which is free to host.
With --docker it is the running service itself, which needs a paid plan there.

The customers are made up, so no real person's purchases are published:
    python -m mfr.serving.invented --customers 500 --version demo
    MFR_BUNDLE=data/bundle/demo uvicorn mfr.serving.app:app      # in another window
    python scripts/make_space.py
"""
import argparse
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "infra" / "space"


def static(url: str, out: Path) -> None:
    def get(path: str) -> dict:
        with urllib.request.urlopen(url + path, timeout=20) as r:
            return json.load(r)

    ready = get("/readyz")
    if not ready["invented_customers"]:
        raise SystemExit(f"{url} serves real customers, whose answers must not be published")
    ids = range(ready["customers"])
    saved = {"readyz": ready, "shopper": {i: get(f"/shopper/{i}") for i in ids}, "recommend": {i: get(f"/recommend/{i}") for i in ids}}
    (out / "answers.json").write_text(json.dumps(saved, separators=(",", ":")), encoding="utf8")
    page = (ROOT / "src" / "mfr" / "serving" / "demo.html").read_text(encoding="utf8")
    (out / "index.html").write_text(page.replace("<script>", '<script>window.SAVED = "answers.json";</script>\n<script>', 1),
                                    encoding="utf8", newline="\n")


def docker(bundle: Path, out: Path) -> None:
    shutil.copy2(SPACE / "Dockerfile", out)
    shutil.copy2(ROOT / "infra" / "requirements-serve.txt", out)
    shutil.copytree(ROOT / "src" / "mfr", out / "src" / "mfr", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(bundle, out / "bundle" / bundle.name)
    (out / "bundle" / "CURRENT").write_text(bundle.name)


def main(version: str, as_docker: bool, url: str) -> None:
    bundle, out = ROOT / "data" / "bundle" / version, ROOT / "data" / "space"
    if as_docker and not json.loads((bundle / "meta.json").read_text()).get("invented_customers"):
        raise SystemExit(f"{bundle} holds real customers and must not be published")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if as_docker:
        docker(bundle, out)
    else:
        static(url, out)
    readme = (SPACE / "README.md").read_text(encoding="utf8")
    if as_docker:
        readme = readme.replace("sdk: static", "sdk: docker\napp_port: 8000")
    (out / "README.md").write_text(readme, encoding="utf8", newline="\n")
    print(f"{out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="demo")
    p.add_argument("--docker", action="store_true")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    a = p.parse_args()
    main(a.version, a.docker, a.url)
