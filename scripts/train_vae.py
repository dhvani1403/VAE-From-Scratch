"""Train one VAE (or the two main models) and save its record and weights.

With no arguments this trains the two models used for the figures:
  main_d20   latent dimension 20 (reconstructions, samples, interpolation)
  main_d2    latent dimension 2  (latent-space map)

Any other configuration can be trained from the command line, e.g.
  python scripts/train_vae.py --name v1_baseline --epochs 10 --static-binarisation

Produces:
  results/runs/<name>.json      config, per-epoch history, validation and test metrics
  results/weights/<name>.npz    trained parameters (not committed; regenerate with this script)

Usage:  python scripts/train_vae.py [--main main_d20 | --main main_d2 | --name NAME options]
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from npvae.data import load_binarised_mnist  # noqa: E402
from npvae.train import VAEConfig, train_vae  # noqa: E402

MAIN_EPOCHS = 30
MAIN_RUNS = [
    VAEConfig(name="main_d20", d_latent=20, epochs=MAIN_EPOCHS, record_steps=True),
    VAEConfig(name="main_d2", d_latent=2, epochs=MAIN_EPOCHS),
]


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--main", choices=[c.name for c in MAIN_RUNS],
                   help="train only this one of the two main models")
    p.add_argument("--name")
    p.add_argument("--latent", type=int, default=20)
    p.add_argument("--hidden", type=int, nargs="+", default=[400])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--warmup", type=float, default=0.0, help="KL warm-up length in epochs")
    p.add_argument("--static-binarisation", action="store_true")
    p.add_argument("--autoregressive", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record-steps", action="store_true")
    p.add_argument("--notes", default="")
    return p.parse_args()


def main() -> int:
    args = parse()
    data = load_binarised_mnist()
    if args.name is None:
        for cfg in MAIN_RUNS:
            if args.main is None or cfg.name == args.main:
                train_vae(cfg, data)
        return 0
    cfg = VAEConfig(name=args.name, d_latent=args.latent, hidden=tuple(args.hidden),
                    epochs=args.epochs, beta=args.beta, lr=args.lr, batch_size=args.batch_size,
                    warmup_epochs=args.warmup, dynamic_binarisation=not args.static_binarisation,
                    autoregressive=args.autoregressive, seed=args.seed,
                    record_steps=args.record_steps, notes=args.notes)
    train_vae(cfg, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
