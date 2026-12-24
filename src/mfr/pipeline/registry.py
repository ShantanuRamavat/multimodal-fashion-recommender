"""A small file-based model registry: versions, a champion pointer, and rollback.

Every change of champion is appended to history.jsonl, and the pointer is swapped atomically, so a reader always sees
a complete version.
"""
import json
import shutil
import time
from pathlib import Path


class Registry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def history(self) -> list[dict]:
        f = self.root / "history.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def champion(self) -> str | None:
        f = self.root / "CHAMPION"
        return f.read_text().strip() if f.exists() else None

    def path(self, version: str) -> Path:
        return self.root / version

    def register(self, version: str, files: dict[str, Path], metrics: dict) -> None:
        d = self.path(version)
        if d.exists():
            raise FileExistsError(f"version {version} already registered")
        d.mkdir()
        for name, src in files.items():
            shutil.copy2(src, d / name)
        (d / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    def _point(self, version: str, action: str, reason: str) -> None:
        if not self.path(version).is_dir():
            raise FileNotFoundError(version)
        previous = self.champion()
        tmp = self.root / "CHAMPION.tmp"
        tmp.write_text(version)
        tmp.replace(self.root / "CHAMPION")
        with open(self.root / "history.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": action, "version": version,
                                "previous": previous, "reason": reason}) + "\n")

    def promote(self, version: str, reason: str = "") -> None:
        self._point(version, "promote", reason)

    def rollback(self, reason: str) -> str:
        """Return to the champion that was serving before the current one."""
        current = self.champion()
        for h in reversed(self.history):
            if h["version"] == current and h["previous"] and h["previous"] != current:
                self._point(h["previous"], "rollback", reason)
                return h["previous"]
        raise RuntimeError("no earlier version to roll back to")
