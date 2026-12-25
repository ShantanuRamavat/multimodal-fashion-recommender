"""One packed file of resized product photos.

105,000 small files are slow to create and read on a hard disk, so photos live back to back in images_512.bin with an
index of offsets.
"""
import io
from pathlib import Path

import numpy as np
from PIL import Image

from mfr.config import DATA

PACK = DATA / "images_512.bin"
INDEX = DATA / "images_512_index.npy"  # rows of (article_id, offset, length)


class ImagePack:
    def __init__(self, pack: Path = PACK, index: Path = INDEX):
        idx = np.load(index)
        self.where = {int(a): (int(o), int(n)) for a, o, n in idx}
        self.path = pack

    def warm(self) -> None:
        """Read the file once from start to end, so later random reads come from the system's file cache."""
        with open(self.path, "rb", buffering=0) as f:
            while f.read(1 << 24):
                pass

    def offset(self, article_id: int) -> int:
        return self.where[int(article_id)][0]

    def __contains__(self, article_id: int) -> bool:
        return int(article_id) in self.where

    def raw(self, article_id: int) -> bytes:
        o, n = self.where[int(article_id)]
        # Plain reads, not a memory map: mapped pages count as this process's memory, cached file pages do not
        with open(self.path, "rb", buffering=0) as f:
            f.seek(o)
            return f.read(n)

    def open(self, article_id: int) -> Image.Image:
        return Image.open(io.BytesIO(self.raw(article_id))).convert("RGB")
