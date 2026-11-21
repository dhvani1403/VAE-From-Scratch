"""Validate the NumPy core (dense layers, ReLU, softmax cross-entropy, Adam) on
an ordinary MLP classifier before building the VAE on top of it.

Produces:
  results/classifier.json   per-epoch history and final test accuracy

Usage:  python scripts/train_classifier.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from npvae.data import load_mnist  # noqa: E402
from npvae.train import ClassifierConfig, train_classifier  # noqa: E402


def main() -> int:
    cfg = ClassifierConfig()
    print(f"MLP classifier 784-{'-'.join(map(str, cfg.hidden))}-10, Adam lr {cfg.lr}, "
          f"{cfg.epochs} epochs")
    _, result = train_classifier(cfg, load_mnist())
    print(f"  test accuracy {result['test_accuracy']:.4f}  ({result['seconds']:.0f} s)")
    out = ROOT / "results" / "classifier.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"  wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
