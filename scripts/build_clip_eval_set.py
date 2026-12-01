"""Rebuild ``datasets/clip_eval/`` from the CIFAR-10 test split."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import shutil

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "datasets" / "cifar10" / "cifar-10-batches-py"
TARGET = ROOT / "datasets" / "clip_eval"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(SOURCE / "batches.meta", "rb") as fh:
        names = [n.decode() for n in pickle.load(fh, encoding="bytes")[b"label_names"]]
    with open(SOURCE / "test_batch", "rb") as fh:
        batch = pickle.load(fh, encoding="bytes")
    images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(batch[b"labels"])

    rng = np.random.default_rng(args.seed)
    for index, name in enumerate(names):
        folder = TARGET / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        chosen = np.sort(
            rng.choice(np.flatnonzero(labels == index), args.per_class, replace=False)
        )
        for i in chosen:
            Image.fromarray(images[i]).save(folder / f"cifar10_test_{i:05d}.png")
    print(f"Wrote {args.per_class * len(names)} images to {TARGET}")


if __name__ == "__main__":
    main()
