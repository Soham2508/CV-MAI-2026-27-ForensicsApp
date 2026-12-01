"""The image currently being examined and its edit history."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MAX_HISTORY = 20

HIGH_BIT_DEPTH_MODES = {"I;16", "I;16L", "I;16B", "I;16N", "I", "F"}


def to_display_depth(image: Image.Image) -> Image.Image:
    """Rescale 16-bit, 32-bit integer and float images to 8-bit grayscale."""
    if image.mode not in HIGH_BIT_DEPTH_MODES:
        return image
    values = np.asarray(image, dtype=np.float64)
    finite = values[np.isfinite(values)]
    low = float(finite.min()) if finite.size else 0.0
    high = float(finite.max()) if finite.size else 0.0
    if image.mode.startswith("I;16") or (low >= 0.0 and 255.0 < high <= 65535.0):
        scaled = values / 257.0
    elif low >= 0.0 and high <= 255.0:
        scaled = values
    elif high > low:
        scaled = (values - low) / (high - low) * 255.0
    else:
        scaled = np.zeros_like(values)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=255.0, neginf=0.0)
    return Image.fromarray(np.clip(np.rint(scaled), 0, 255).astype(np.uint8))


class ImageDocument:
    """Own the original/current images without depending on Tkinter."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.original: Image.Image | None = None
        self.current: Image.Image | None = None
        self._undo: list[Image.Image] = []
        self._redo: list[Image.Image] = []

    @property
    def is_loaded(self) -> bool:
        return self.current is not None

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def is_modified(self) -> bool:
        return bool(self._undo)

    def load(self, path: str | Path) -> None:
        """Load an image and detach it from the underlying file handle."""
        source = Path(path)
        with Image.open(source) as image:
            loaded = to_display_depth(ImageOps.exif_transpose(image) or image).copy()
        self.path = source
        self.original = loaded.copy()
        self.current = loaded
        self._undo.clear()
        self._redo.clear()

    def _push_undo(self, image: Image.Image) -> None:
        self._undo.append(image)
        if len(self._undo) > MAX_HISTORY:
            del self._undo[0]

    def apply(self, image: Image.Image) -> None:
        if self.current is None:
            self.path = None
            self.original = image.copy()
            self.current = image.copy()
            self._undo.clear()
            self._redo.clear()
            return
        self._push_undo(self.current.copy())
        self.current = image.copy()
        self._redo.clear()

    def undo(self) -> bool:
        if self.current is None or not self._undo:
            return False
        self._redo.append(self.current.copy())
        self.current = self._undo.pop()
        return True

    def redo(self) -> bool:
        if self.current is None or not self._redo:
            return False
        self._push_undo(self.current.copy())
        self.current = self._redo.pop()
        return True

    def reset(self) -> bool:
        if self.original is None or self.current is None:
            return False
        self._push_undo(self.current.copy())
        self.current = self.original.copy()
        self._redo.clear()
        return True

    def save(self, path: str | Path) -> None:
        if self.current is None:
            raise RuntimeError("There is no image to save.")
        self.current.save(path)
