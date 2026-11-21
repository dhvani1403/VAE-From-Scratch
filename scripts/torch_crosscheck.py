"""Cross-check the NumPy VAE against PyTorch.

Part A (exact match). Both models start from the SAME weights (copied from
NumPy into PyTorch), see the SAME mini-batches in the same order and the SAME
eps draws, and use the same Adam settings (torch.optim.Adam). If the
hand-derived gradients and my Adam are right, the two loss curves agree to
floating-point precision. I run this in float64 and in float32, and also
compare the gradients at step 0 directly.

Part B (independent run). A normal PyTorch training run with its own default
initialisation, its own random seed, its own shuffling and eps draws, trained
with the main-model settings. Its test negative ELBO should be close to the
NumPy model's, within run-to-run noise.

Produces:
  results/torch_crosscheck.json
  results/torch_lockstep_float64.csv, results/torch_lockstep_float32.csv
  results/runs/torch_independent.json

Usage:  python scripts/torch_crosscheck.py [--skip-independent]
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from npvae.data import binarise, load_binarised_mnist  # noqa: E402
from npvae.optim import Adam  # noqa: E402
from npvae.torch_reference import TorchVAE  # noqa: E402
from npvae.train import RUNS_DIR  # noqa: E402
from npvae.vae import VAE  # noqa: E402

torch.set_num_threads(1)
HIDDEN, LATENT, BATCH, LR = [400], 20, 128, 1e-3
N_STEPS = 1000
INDEPENDENT_EPOCHS = 30   # same as the main NumPy model


def relu_sign_flips(model: VAE, tmodel: TorchVAE, xb: np.ndarray, eps: np.ndarray) -> dict:
    """Count hidden pre-activations whose sign differs between NumPy and PyTorch.

    Where a pre-activation is within rounding error of 0, the two frameworks can
    put it on different sides of the ReLU kink. That unit then passes gradient in
    one framework and not in the other, which is a real (if tiny) difference in
    the function being differentiated, not a bug in either gradient.
    """
    d = model.d_latent
    a_np = model.encoder.layers[0].forward(xb)
    out_np = model.encoder.forward(xb)
    z_np = out_np[:, :d] + np.exp(0.5 * out_np[:, d:]) * eps
    c_np = model.decoder.layers[0].forward(z_np)
    with torch.no_grad():
        xt, et = torch.from_numpy(xb), torch.from_numpy(eps)
        a_t = tmodel.encoder[0](xt).numpy()
        out_t = tmodel.encoder(xt)
        z_t = out_t[:, :d] + torch.exp(0.5 * out_t[:, d:]) * et
        c_t = tmodel.decoder[0](z_t).numpy()
    res = {}
    for name, u, v in (("encoder", a_np, a_t), ("decoder", c_np, c_t)):
        flips = (u > 0) != (v > 0)
        res[f"{name}_hidden_sign_flips"] = int(flips.sum())
        res[f"{name}_max_abs_preactivation_at_flips"] = (
            float(np.abs(u[flips]).max()) if flips.any() else None)
    return res


def lockstep(data, dtype_np, dtype_t, n_steps: int, seed: int = 0):
    """Train NumPy and PyTorch side by side on identical inputs. Returns per-step losses."""
    rng = np.random.default_rng(seed)
    model = VAE(784, HIDDEN, LATENT, np.random.default_rng(seed + 10), dtype_np)
    tmodel = TorchVAE.from_numpy(model, dtype_t)
    opt_np = Adam(model.parameters(), lr=LR)
    opt_t = torch.optim.Adam(tmodel.parameters(), lr=LR, betas=(0.9, 0.999), eps=1e-8)
    x_bin = binarise(data["x_train"], rng).astype(dtype_np)
    perm = rng.permutation(len(x_bin))
    rows, grad_diff0, start = [], None, 0
    for step in range(n_steps):
        if start + BATCH > len(x_bin):            # new epoch: reshuffle, drop the remainder
            perm, start = rng.permutation(len(x_bin)), 0
        xb = x_bin[perm[start:start + BATCH]]
        start += BATCH
        eps = rng.standard_normal((BATCH, LATENT)).astype(dtype_np)

        out = model.loss_and_grads(xb, eps)
        opt_t.zero_grad()
        loss_t = tmodel(torch.from_numpy(xb), torch.from_numpy(eps))[0]
        loss_t.backward()
        if step == 0:
            g_np, g_t = model.gradients(), tmodel.numpy_grads()
            grad_diff0 = {
                "max_abs": float(max(np.max(np.abs(a - b)) for a, b in zip(g_np, g_t))),
                "max_rel": float(max(np.linalg.norm(a - b) / np.linalg.norm(b)
                                     for a, b in zip(g_np, g_t))),
                "relu_sign_flips": relu_sign_flips(model, tmodel, xb, eps)}
        opt_np.step(model.gradients())
        opt_t.step()
        rows.append({"step": step + 1, "loss_numpy": out["loss"], "loss_torch": float(loss_t.detach())})
    p_np, p_t = model.parameters(), tmodel.numpy_params()
    df = pd.DataFrame(rows)
    df["abs_diff"] = (df.loss_numpy - df.loss_torch).abs()
    rel = df.abs_diff / df.loss_torch.abs()
    summary = {
        "n_steps": n_steps,
        "max_abs_loss_diff": float(df.abs_diff.max()),
        "max_rel_loss_diff": float(rel.max()),
        "max_abs_loss_diff_first_100": float(df.abs_diff.iloc[:100].max()),
        "max_rel_loss_diff_first_100": float(rel.iloc[:100].max()),
        "median_rel_loss_diff_last_100": float(rel.iloc[-100:].median()),
        "final_loss_numpy": float(df.loss_numpy.iloc[-1]),
        "final_loss_torch": float(df.loss_torch.iloc[-1]),
        "max_abs_param_diff": float(max(np.max(np.abs(a - b)) for a, b in zip(p_np, p_t))),
        "max_abs_param": float(max(np.max(np.abs(b)) for b in p_t)),
        "step0_gradient_diff": grad_diff0,
    }
    return df, summary


def independent_run(data, seed: int = 123):
    """Ordinary PyTorch training: default init, torch RNG for everything."""
    torch.manual_seed(seed)
    tmodel = TorchVAE(784, HIDDEN, LATENT)
    opt = torch.optim.Adam(tmodel.parameters(), lr=LR)
    x_grey = torch.from_numpy(data["x_train"])
    hist = {"train_loss": [], "val_nelbo": [], "epoch_seconds": []}
    xv = torch.from_numpy(data["xb_val"])

    def neg_elbo(x: torch.Tensor, n_samples: int):
        with torch.no_grad():
            tot_rec, kl = 0.0, None
            for _ in range(n_samples):
                _, rec, kl, _ = tmodel(x, torch.randn(x.shape[0], LATENT))
                tot_rec = tot_rec + rec
            rec = tot_rec / n_samples
            nelbo = rec + kl
            return {"nelbo": float(nelbo.mean()), "recon": float(rec.mean()),
                    "kl": float(kl.mean()),
                    "nelbo_se": float(nelbo.std() / np.sqrt(x.shape[0]))}

    t_start = time.time()
    for epoch in range(INDEPENDENT_EPOCHS):
        t0 = time.time()
        x_bin = torch.bernoulli(x_grey)          # dynamic binarisation, as in the NumPy runs
        perm = torch.randperm(x_bin.shape[0])
        losses = []
        for start in range(0, x_bin.shape[0], BATCH):
            xb = x_bin[perm[start:start + BATCH]]
            loss = tmodel(xb, torch.randn(xb.shape[0], LATENT))[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        hist["train_loss"].append(float(np.mean(losses)))
        hist["val_nelbo"].append(neg_elbo(xv, 1)["nelbo"])
        hist["epoch_seconds"].append(time.time() - t0)
        print(f"  torch epoch {epoch + 1:2d}  train {hist['train_loss'][-1]:.2f}  "
              f"val -ELBO {hist['val_nelbo'][-1]:.2f}")
    record = {"config": {"name": "torch_independent", "hidden": HIDDEN, "d_latent": LATENT,
                         "lr": LR, "batch_size": BATCH, "epochs": INDEPENDENT_EPOCHS,
                         "seed": seed, "init": "PyTorch default"},
              "history": hist, "train_seconds": time.time() - t_start,
              "val": neg_elbo(xv, 10), "test": neg_elbo(torch.from_numpy(data["xb_test"]), 10)}
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / "torch_independent.json").write_text(json.dumps(record, indent=1))
    return record


def main() -> int:
    skip_independent = "--skip-independent" in sys.argv
    data = load_binarised_mnist(np.float64)
    out = {}
    for name, dnp, dt in (("float64", np.float64, torch.float64),
                          ("float32", np.float32, torch.float32)):
        t0 = time.time()
        df, s = lockstep(data, dnp, dt, N_STEPS)
        df.to_csv(ROOT / "results" / f"torch_lockstep_{name}.csv", index=False)
        s["seconds"] = time.time() - t0
        out[name] = s
        print(f"{name}: max |loss diff| {s['max_abs_loss_diff']:.2e}, max |param diff| "
              f"{s['max_abs_param_diff']:.2e}, step-0 grad max abs diff "
              f"{s['step0_gradient_diff']['max_abs']:.2e}  ({s['seconds']:.0f} s)")
    data32 = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in data.items()}
    if skip_independent and (RUNS_DIR / "torch_independent.json").exists():
        rec = json.loads((RUNS_DIR / "torch_independent.json").read_text())
    else:
        rec = independent_run(data32)
    out["independent"] = {"test": rec["test"], "val": rec["val"], "train_seconds": rec["train_seconds"]}
    numpy_main = RUNS_DIR / "main_d20.json"
    if numpy_main.exists():
        out["independent"]["numpy_main_test"] = json.loads(numpy_main.read_text())["test"]
    (ROOT / "results" / "torch_crosscheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["independent"], indent=1)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
