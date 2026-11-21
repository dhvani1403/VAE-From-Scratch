"""Download MNIST from Hugging Face and cache it as a NumPy archive.

The raw parquet files come from https://huggingface.co/datasets/ylecun/mnist.
Each row holds a PNG-encoded 28 x 28 image and its label. I decode the PNGs
once and save everything to data/mnist.npz so the training scripts never need
the network.

Produces:
  data/raw/train-00000-of-00001.parquet
  data/raw/test-00000-of-00001.parquet
  data/mnist.npz   (x_train, y_train, x_test, y_test as uint8)

Usage:  python scripts/fetch_data.py
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "mnist.npz"
BASE_URL = "https://huggingface.co/datasets/ylecun/mnist/resolve/main/mnist/"
FILES = {"train": "train-00000-of-00001.parquet", "test": "test-00000-of-00001.parquet"}


def download(name: str) -> Path:
    """Download one parquet file unless it is already cached."""
    path = RAW / name
    if path.exists():
        print(f"  cached  {path.relative_to(ROOT)}")
        return path
    RAW.mkdir(parents=True, exist_ok=True)
    resp = requests.get(BASE_URL + name, timeout=120)
    resp.raise_for_status()
    path.write_bytes(resp.content)
    print(f"  fetched {path.relative_to(ROOT)} ({len(resp.content) / 1e6:.1f} MB)")
    return path


def decode(path: Path):
    """Turn a parquet file of PNG bytes into (images uint8 [N,28,28], labels uint8 [N])."""
    df = pd.read_parquet(path)
    images = np.stack([np.array(Image.open(io.BytesIO(img["bytes"]))) for img in df["image"]])
    labels = df["label"].to_numpy().astype(np.uint8)
    assert images.shape[1:] == (28, 28) and images.dtype == np.uint8
    return images, labels


def main() -> int:
    arrays = {}
    for split, name in FILES.items():
        x, y = decode(download(name))
        arrays[f"x_{split}"], arrays[f"y_{split}"] = x, y
        print(f"  {split}: {x.shape[0]} images, label counts {np.bincount(y).tolist()}")
    np.savez_compressed(OUT, **arrays)
    print(f"  wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
