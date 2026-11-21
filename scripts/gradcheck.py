"""Check every hand-derived gradient against central differences in float64.

Checks, in order:
  1. each layer type on its own (Dense, MaskedDense, ReLU, Sigmoid), input and parameters;
  2. each loss term (BCE with logits, softmax cross-entropy, Gaussian KL) and the
     reparameterisation z = mu + sigma * eps;
  3. the MLP classifier loss, all parameters;
  4. the full VAE loss with eps held fixed: a small VAE (every entry), the same with the
     strong autoregressive decoder and beta = 2, and the full-size MNIST VAE on real
     binarised digits (a random 50 entries per tensor). The full-size loss is about
     550 nats per image, so the round-off part of the error, roughly eps_machine * |L| / h,
     is 50 times larger than for the small VAE. I therefore report the full-size check at
     h = 1e-4 as well as at the default h = 1e-5;
  5. a sweep of the step size h for the small VAE, to show the truncation / round-off trade-off.

Produces:
  results/gradcheck.csv, results/gradcheck.md, results/gradcheck_summary.json
  results/gradcheck_h_sweep.csv

Usage:  python scripts/gradcheck.py
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from npvae import gradcheck as gc  # noqa: E402
from npvae.data import binarise, load_mnist  # noqa: E402
from npvae.vae import VAE  # noqa: E402

H = 1e-5          # default step for the small problems
H_FULL = 1e-4     # step for the full-size network (larger |L|, see docstring)
FULL_HIDDEN, FULL_LATENT = [400], 20


def full_size_rows(rng: np.random.Generator, h: float):
    data = load_mnist(np.float64)
    x = binarise(data["x_train"][:16], rng)
    rows = []
    for ar in (False, True):
        model = VAE(784, FULL_HIDDEN, FULL_LATENT, np.random.default_rng(8), np.float64,
                    autoregressive=ar)
        name = "Full-size MNIST VAE"
        if ar:
            model.ar.params["W"][...] = 0.01 * rng.standard_normal((784, 784)) * model.ar.mask
            name += " (strong decoder)"
        eps = rng.standard_normal((16, FULL_LATENT))
        rows += gc.check_vae(name, model, x, eps, h=h, max_entries=50, rng=rng)
    for r in rows:
        r["h"] = h
    return rows


def min_relu_input(model, x, eps) -> float:
    """Smallest |input| to any ReLU in the VAE: a step h larger than this can cross a kink."""
    from npvae.layers import ReLU
    model.forward(x, eps)
    smallest = np.inf
    for seq, inp in ((model.encoder, x), (model.decoder, None)):
        if inp is None:
            out = model.encoder.forward(x)
            d = model.d_latent
            inp = out[:, :d] + np.exp(0.5 * out[:, d:]) * eps
        for layer in seq.layers:
            if isinstance(layer, ReLU):
                smallest = min(smallest, float(np.abs(inp).min()))
            inp = layer.forward(inp)
    return smallest


def main() -> int:
    t0 = time.time()
    rows = gc.check_all_layers() + gc.check_loss_terms(h=H) + gc.check_mlp_classifier(h=H)
    model, x, eps = gc.small_vae_problem(5)
    rows += gc.check_vae("Small VAE, beta = 1", model, x, eps, h=H)
    model, x, eps = gc.small_vae_problem(6, autoregressive=True)
    rows += gc.check_vae("Small VAE, beta = 2 (strong decoder)", model, x, eps, beta=2.0, h=H)
    for r in rows:
        r["h"] = H
    rows += full_size_rows(np.random.default_rng(7), H_FULL)
    rows += full_size_rows(np.random.default_rng(7), H)   # same entries, smaller step
    df = pd.DataFrame(rows)

    sweep = []
    for h in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
        model, x, eps = gc.small_vae_problem(5)
        r = gc.check_vae("Small VAE", model, x, eps, h=h)
        sweep.append({"h": h, "max_rel_error": max(v["rel_error"] for v in r),
                      "median_rel_error": float(np.median([v["rel_error"] for v in r]))})

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "gradcheck.csv", index=False)
    pd.DataFrame(sweep).to_csv(out / "gradcheck_h_sweep.csv", index=False)

    # Markdown table: one row per check, worst tensor shown.
    lines = ["| Check | h | Tensors | Entries checked | Max relative error | Max absolute error |",
             "|---|---:|---:|---:|---:|---:|"]
    for (check, h), g in df.groupby(["check", "h"], sort=False):
        lines.append(f"| {check} | {h:.0e} | {len(g)} | {g.n_entries.sum():,} | "
                     f"{g.rel_error.max():.1e} | {g.max_abs_error.max():.1e} |")
    (out / "gradcheck.md").write_text("\n".join(lines) + "\n")
    main = df[~(df.check.str.startswith("Full-size") & (df.h == H))]
    side = df[df.check.str.startswith("Full-size") & (df.h == H)]
    summary = {"h_small": H, "h_full_size": H_FULL, "n_checks": int(main.check.nunique()),
               "n_tensors": len(main), "n_entries": int(main.n_entries.sum()),
               "max_rel_error": float(main.rel_error.max()),
               "worst": main.loc[main.rel_error.idxmax(), ["check", "tensor"]].tolist(),
               "max_rel_error_small_problems": float(main[~main.check.str.startswith("Full")].rel_error.max()),
               "all_below_1e-7": bool((main.rel_error < 1e-7).all()),
               "full_size_at_h_1e-5_max_rel_error": float(side.rel_error.max()),
               "full_size_at_h_1e-5_max_abs_error": float(side.max_abs_error.max()),
               "small_vae_min_abs_relu_input": min_relu_input(*gc.small_vae_problem(5)),
               "seconds": time.time() - t0}
    (out / "gradcheck_summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))
    print(f"\nmax relative error {summary['max_rel_error']:.2e} over {summary['n_entries']} entries "
          f"({summary['seconds']:.0f} s)")
    print(pd.DataFrame(sweep).to_string(index=False))
    return 0 if summary["all_below_1e-7"] else 1


if __name__ == "__main__":
    sys.exit(main())
