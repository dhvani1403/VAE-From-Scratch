"""MNIST loading, the train/validation split and binarisation.

Split: the 60,000 Hugging Face training images are divided into the first
50,000 for training and the last 10,000 for validation, the same split as the
classic ``mnist.pkl.gz``. The official 10,000 test images are kept for final
numbers only.

Binarisation: the Bernoulli decoder needs x in {0, 1}. I use stochastic
binarisation, x_bin ~ Bernoulli(intensity), the convention in the VAE
literature. Validation and test sets are binarised once with fixed seeds, so
every model is scored on exactly the same bits.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "mnist.npz"
N_TRAIN = 50_000
VAL_SEED, TEST_SEED = 1001, 1002


def load_mnist(dtype: type = np.float32) -> Dict[str, np.ndarray]:
    """Return greyscale intensities in [0, 1], flattened to 784, plus labels."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found. Run: python scripts/fetch_data.py")
    raw = np.load(DATA_FILE)
    x_all = raw["x_train"].reshape(-1, 784).astype(dtype) / 255.0
    y_all = raw["y_train"].astype(np.int64)
    return {
        "x_train": x_all[:N_TRAIN], "y_train": y_all[:N_TRAIN],
        "x_val": x_all[N_TRAIN:], "y_val": y_all[N_TRAIN:],
        "x_test": raw["x_test"].reshape(-1, 784).astype(dtype) / 255.0,
        "y_test": raw["y_test"].astype(np.int64),
    }


def binarise(x: np.ndarray, rng: np.random.Generator, out_dtype: Optional[type] = None,
             chunk: int = 5000) -> np.ndarray:
    """Stochastic binarisation: each pixel is 1 with probability equal to its intensity.

    The uniform numbers are drawn in row chunks to keep memory low. Drawing
    rows in order consumes the generator exactly as one big draw would, so the
    result does not depend on ``chunk``. ``out_dtype`` defaults to x's dtype;
    uint8 saves memory for the training set.
    """
    out = np.empty(x.shape, dtype=out_dtype or x.dtype)
    for start in range(0, x.shape[0], chunk):
        block = x[start:start + chunk]
        out[start:start + chunk] = rng.random(block.shape) < block
    return out


def load_binarised_mnist(dtype: type = np.float32) -> Dict[str, np.ndarray]:
    """MNIST with fixed binarised validation and test sets (training stays greyscale,
    so the training loop can binarise it either once or afresh every epoch).
    The greyscale validation and test images are dropped to save memory."""
    d = load_mnist(dtype)
    d["xb_val"] = binarise(d.pop("x_val"), np.random.default_rng(VAL_SEED))
    d["xb_test"] = binarise(d.pop("x_test"), np.random.default_rng(TEST_SEED))
    d["x_train"] = d["x_train"].copy()      # release the 60k-row base array
    return d
