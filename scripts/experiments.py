"""Experiments for EVALS.md: latent size, beta, a diverging run, posterior collapse
and KL warm-up. Every run uses the main-model settings (784-400-d, Adam, batch
128, 30 epochs, dynamic binarisation) unless the table below says otherwise, and
every run is scored by the true negative ELBO (beta = 1) on the test set.

Runs that share settings with the main models reuse them:
  latent 20, beta 1  ->  main_d20      latent 2, beta 1  ->  main_d2

Produces:
  results/runs/<name>.json for each run
  results/experiments.csv and results/experiments.md (summary tables)

Usage:  python scripts/experiments.py [--jobs N] [--force] [--only NAME ...]
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from npvae.train import RUNS_DIR, VAEConfig  # noqa: E402

E = 30
EXPERIMENTS = [   # the slowest runs (strong decoder) are listed first so they start first
    # posterior collapse from a strong (autoregressive) decoder, with and without warm-up
    VAEConfig(name="strong_decoder", autoregressive=True, epochs=E),
    VAEConfig(name="strong_decoder_warmup", autoregressive=True, warmup_epochs=10, epochs=E),
    # latent size (beta = 1); d = 2 and d = 20 are the main models
    VAEConfig(name="latent_10", d_latent=10, epochs=E),
    # beta (latent 20); beta = 1 is main_d20
    VAEConfig(name="beta_0.5", beta=0.5, epochs=E),
    VAEConfig(name="beta_2", beta=2.0, epochs=E),
    VAEConfig(name="beta_4", beta=4.0, epochs=E),
    # posterior collapse from a large beta, with and without warm-up
    VAEConfig(name="collapse_beta_8", beta=8.0, epochs=E),
    VAEConfig(name="collapse_beta_8_warmup", beta=8.0, warmup_epochs=10, epochs=E),
    # a larger latent space, where some units typically switch off: does warm-up help?
    VAEConfig(name="latent_50", d_latent=50, epochs=E),
    VAEConfig(name="latent_50_warmup", d_latent=50, warmup_epochs=10, epochs=E),
    VAEConfig(name="strong_decoder_d50", d_latent=50, autoregressive=True, epochs=E),
    VAEConfig(name="strong_decoder_d50_warmup", d_latent=50, autoregressive=True,
              warmup_epochs=10, epochs=E),
    # learning rate too high
    VAEConfig(name="lr_1e-2", lr=1e-2, epochs=10, record_steps=True),
    VAEConfig(name="lr_1e-1", lr=1e-1, epochs=10, record_steps=True),
]
SUMMARY_RUNS = ["main_d2", "latent_10", "main_d20", "beta_0.5", "beta_2", "beta_4",
                "collapse_beta_8", "collapse_beta_8_warmup", "strong_decoder",
                "strong_decoder_warmup", "latent_50", "latent_50_warmup", "strong_decoder_d50",
                "strong_decoder_d50_warmup", "lr_1e-2", "lr_1e-1"]


def run_one(cfg: VAEConfig) -> str:
    from npvae.data import load_binarised_mnist
    from npvae.train import train_vae
    log_path = ROOT / "results" / "logs" / f"{cfg.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as fh:
        def log(msg: str) -> None:
            fh.write(msg + "\n")
            fh.flush()
        train_vae(cfg, load_binarised_mnist(), log=log)
    return cfg.name


def summarise() -> pd.DataFrame:
    rows = []
    for name in SUMMARY_RUNS:
        path = RUNS_DIR / f"{name}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        c = r["config"]
        row = {"run": name, "latent": c["d_latent"], "beta": c["beta"], "lr": c["lr"],
               "warmup_epochs": c["warmup_epochs"], "strong_decoder": c["autoregressive"],
               "epochs_run": len(r["history"]["train_loss"]),
               "diverged_at_step": r["diverged_at_step"], "minutes": r["train_seconds"] / 60}
        if r.get("test"):
            t = r["test"]
            row.update(test_nelbo=t["nelbo"], test_nelbo_se=t["nelbo_se"], test_recon=t["recon"],
                       test_kl=t["kl"], active_units=t["active_units"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "experiments.csv", index=False)
    lines = ["| Run | d | β | lr | Warm-up | Strong decoder | Test −ELBO (nats) | Recon | KL | Active units |",
             "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        if pd.notna(r.get("test_nelbo")):
            res = (f"{r.test_nelbo:.2f} ± {r.test_nelbo_se:.2f} | {r.test_recon:.2f} | "
                   f"{r.test_kl:.2f} | {int(r.active_units)}/{r.latent}")
        else:
            res = f"diverged at step {int(r.diverged_at_step)} | | | "
        lines.append(f"| {r.run} | {r.latent} | {r.beta:g} | {r.lr:g} | {r.warmup_epochs:g} | "
                     f"{'yes' if r.strong_decoder else 'no'} | {res} |")
    (ROOT / "results" / "experiments.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return df


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--only", nargs="*")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    if not args.summary_only:
        todo = [c for c in EXPERIMENTS
                if (args.only is None or c.name in args.only)
                and (args.force or not (RUNS_DIR / f"{c.name}.json").exists())]
        print(f"running {len(todo)} experiments with {args.jobs} processes")
        with Pool(args.jobs) as pool:
            for name in pool.imap_unordered(run_one, todo):
                print(f"  finished {name}")
    summarise()
    return 0


if __name__ == "__main__":
    sys.exit(main())
