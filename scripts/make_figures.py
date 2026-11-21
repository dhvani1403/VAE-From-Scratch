"""Make every figure in the README and EVALS from the saved runs and weights.

Needs: results/runs/*.json and results/weights/main_d20.npz, main_d2.npz
(from train_vae.py), plus the outputs of gradcheck.py, torch_crosscheck.py
and experiments.py.

Produces figures/*.png, results/error_examples.json and results/pixel_baseline.json.

Usage:  python scripts/make_figures.py
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import plot_style as style  # noqa: E402
from npvae.data import load_binarised_mnist  # noqa: E402
from npvae.layers import sigmoid  # noqa: E402
from npvae.train import EVAL_SEED_TEST, RUNS_DIR, load_vae  # noqa: E402

RESULTS = ROOT / "results"
CMAP = "gray_r"


def run(name):
    return json.loads((RUNS_DIR / f"{name}.json").read_text())


def tile(images, nrow, ncol, pad=1):
    """Arrange (n, 784) images into one big array with white padding."""
    h = w = 28
    out = np.zeros((nrow * (h + pad) + pad, ncol * (w + pad) + pad))
    for k, img in enumerate(images[: nrow * ncol]):
        i, j = divmod(k, ncol)
        out[pad + i * (h + pad): pad + i * (h + pad) + h,
            pad + j * (w + pad): pad + j * (w + pad) + w] = img.reshape(h, w)
    return out


def image_axis(ax, img, title=None):
    ax.imshow(img, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, loc="left")


# ---------------------------------------------------------------- figures
def latent_space(data):
    model, _ = load_vae("main_d2")
    mu, _ = model.encode(data["xb_test"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.3), gridspec_kw={"width_ratios": [1, 1]})
    for digit in range(10):
        m = data["y_test"] == digit
        a1.scatter(mu[m, 0], mu[m, 1], s=3, alpha=0.6, color=style.DIGIT_COLOURS[digit],
                   label=str(digit), rasterized=True)
    a1.set_xlim(-3.5, 3.5)
    a1.set_ylim(-3.5, 3.5)
    a1.set_aspect("equal")
    a1.set_xlabel("$z_1$")
    a1.set_ylabel("$z_2$")
    a1.set_title("Encoder means of 10,000 test digits", loc="left")
    leg = a1.legend(markerscale=4, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.12),
                    handletextpad=0.1, columnspacing=0.8)
    for h in leg.legend_handles if hasattr(leg, "legend_handles") else leg.legendHandles:
        h.set_alpha(1)
    n = 20
    grid = np.linspace(-3, 3, n)
    z = np.array([[x, y] for y in grid[::-1] for x in grid], dtype=np.float32)
    probs = model.decode_probs(z)
    a2.imshow(tile(probs, n, n, pad=0), cmap=CMAP, vmin=0, vmax=1, extent=(-3.15, 3.15, -3.15, 3.15))
    a2.set_xlim(-3.5, 3.5)
    a2.set_ylim(-3.5, 3.5)
    a2.grid(False)
    a2.set_xlabel("$z_1$")
    a2.set_ylabel("$z_2$")
    a2.set_title("Decoder output over the same plane", loc="left")
    fig.tight_layout()
    style.save(fig, "latent_space.png")


def reconstructions(data):
    m20, _ = load_vae("main_d20")
    m2, _ = load_vae("main_d2")
    idx = np.array([np.flatnonzero(data["y_test"] == d)[k] for k in (0, 1) for d in range(10)])
    x = data["xb_test"][idx]
    rows = [x, m20.decode_probs(m20.encode(x)[0]), m2.decode_probs(m2.encode(x)[0])]
    labels = ["Test input (binarised)", "Reconstruction, d = 20", "Reconstruction, d = 2"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 3.9))
    for ax, r, lab in zip(axes, rows, labels):
        image_axis(ax, tile(r, 1, 20), lab)
    fig.tight_layout()
    style.save(fig, "reconstructions.png")


def samples():
    model, _ = load_vae("main_d20")
    z = np.random.default_rng(0).standard_normal((100, 20)).astype(np.float32)
    fig, ax = plt.subplots(figsize=(6, 6))
    image_axis(ax, tile(model.decode_probs(z), 10, 10), "100 samples from the prior, d = 20")
    style.save(fig, "samples.png")


def interpolation(data):
    model, _ = load_vae("main_d20")
    pairs = [(3, 8), (0, 6), (1, 7), (4, 9), (2, 5)]
    rng = np.random.default_rng(3)
    n = 12
    rows = []
    for a, b in pairs:
        ia = rng.choice(np.flatnonzero(data["y_test"] == a))
        ib = rng.choice(np.flatnonzero(data["y_test"] == b))
        mu, _ = model.encode(data["xb_test"][[ia, ib]])
        t = np.linspace(0, 1, n)[:, None].astype(np.float32)
        z = (1 - t) * mu[0] + t * mu[1]
        rows.append(np.vstack([data["xb_test"][ia], model.decode_probs(z), data["xb_test"][ib]]))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    image_axis(ax, tile(np.vstack(rows), len(pairs), n + 2),
               "Straight lines between two encoded test digits (ends: the inputs)")
    style.save(fig, "interpolation.png")


def training_curves():
    r = run("main_d20")
    h = r["history"]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, h["train_loss"], color=style.BLUE, label="training loss (running mean)")
    a1.plot(ep, h["val_nelbo"], color=style.ORANGE, label="validation −ELBO")
    if (RUNS_DIR / "v2_longer.json").exists():
        h2 = run("v2_longer")["history"]
        a1.plot(ep, h2["train_loss"], color=style.BLUE, ls=":", lw=1.5,
                label="training loss, static binarisation (v2)")
        a1.plot(ep, h2["val_nelbo"], color=style.ORANGE, ls=":", lw=1.5,
                label="validation, static binarisation (v2)")
    a1.set_xlabel("epoch")
    a1.set_ylabel("nats per image")
    a1.set_ylim(98, 120)
    a1.set_title("Negative ELBO, d = 20", loc="left")
    a1.legend(fontsize=8.5)
    a2.plot(ep, h["val_recon"], color=style.AQUA, label="reconstruction (BCE)")
    a2.plot(ep, h["val_kl"], color=style.VIOLET, label="KL to the prior")
    a2.set_xlabel("epoch")
    a2.set_ylabel("nats per image (validation)")
    a2.set_title("The two terms of the loss", loc="left")
    a2.legend()
    fig.tight_layout()
    style.save(fig, "training_curves.png")


def gradcheck_figure():
    df = pd.read_csv(RESULTS / "gradcheck.csv")
    sweep = pd.read_csv(RESULTS / "gradcheck_h_sweep.csv")
    s = json.loads((RESULTS / "gradcheck_summary.json").read_text())
    main = df[(~df.check.str.startswith("Full-size")) | (df.h == s["h_full_size"])]
    worst = main.groupby("check", sort=False).rel_error.max()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(worst))[::-1]
    a1.barh(y, worst.values, color=style.BLUE, height=0.6, zorder=2)
    a1.grid(axis="y", visible=False)
    a1.set_axisbelow(True)
    a1.axvline(1e-7, color=style.RED, lw=1.5, ls="--")
    a1.text(1e-7, len(worst) - 0.4, " target 1e-7", color=style.RED, va="center", fontsize=9)
    a1.set_yticks(y)
    a1.set_yticklabels(worst.index, fontsize=8.5)
    a1.set_xscale("log")
    a1.set_xlim(1e-12, 1e-6)
    a1.set_xlabel("max relative error (float64)")
    a1.set_title("Analytic vs numerical gradients", loc="left")
    a2.loglog(sweep.h, sweep.max_rel_error, "o-", color=style.ORANGE, label="worst tensor")
    a2.loglog(sweep.h, sweep.median_rel_error, "s-", color=style.BLUE, label="median tensor")
    a2.set_xlabel("finite-difference step h")
    a2.set_ylabel("relative error")
    a2.set_title("Step size trade-off (small VAE)", loc="left")
    a2.legend()
    fig.tight_layout()
    style.save(fig, "gradcheck.png")


def torch_figure():
    d64 = pd.read_csv(RESULTS / "torch_lockstep_float64.csv")
    d32 = pd.read_csv(RESULTS / "torch_lockstep_float32.csv")
    ind = run("torch_independent")
    main = run("main_d20")
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4))
    a1.plot(d32.step, d32.loss_numpy, color=style.BLUE, lw=2.5, label="NumPy (mine)")
    a1.plot(d32.step, d32.loss_torch, color=style.ORANGE, lw=1, ls="--", label="PyTorch")
    a1.set_ylim(90, 250)
    a1.set_xlabel("step")
    a1.set_ylabel("mini-batch loss (nats)")
    a1.set_title("Same weights, batches and ε (float32)", loc="left")
    a1.legend()
    a2.semilogy(d64.step, d64.abs_diff.clip(lower=1e-17), color=style.BLUE, lw=1, label="float64")
    a2.semilogy(d32.step, d32.abs_diff.clip(lower=1e-17), color=style.ORANGE, lw=1, label="float32")
    a2.set_xlabel("step")
    a2.set_ylabel("|loss NumPy − loss PyTorch|")
    a2.set_title("Difference per step", loc="left")
    a2.legend()
    e1 = np.arange(1, len(main["history"]["val_nelbo"]) + 1)
    e2 = np.arange(1, len(ind["history"]["val_nelbo"]) + 1)
    a3.plot(e1, main["history"]["val_nelbo"], color=style.BLUE, label="NumPy, seed 0")
    a3.plot(e2, ind["history"]["val_nelbo"], color=style.ORANGE, label="PyTorch, own init and seed")
    a3.set_ylim(None, 115)
    a3.set_xlabel("epoch")
    a3.set_ylabel("validation −ELBO (nats)")
    a3.set_title("Independent runs", loc="left")
    a3.legend()
    fig.tight_layout()
    style.save(fig, "torch_crosscheck.png")


def rate_distortion():
    df = pd.read_csv(RESULTS / "experiments.csv").dropna(subset=["test_nelbo"])
    df = df[~df.strong_decoder.astype(bool) & (df.lr == 1e-3) & (df.warmup_epochs == 0)]
    fig, ax = plt.subplots(figsize=(7, 5))
    kl_max = df.test_kl.max() * 1.15
    for level in range(90, 200, 10):
        k = np.linspace(0, kl_max, 50)
        ax.plot(k, level - k, color=style.GRID, lw=1, zorder=0)
    groups = [("latent size (β = 1)", df[df.beta == 1], style.BLUE, "o"),
              ("β (d = 20)", df[df.latent == 20], style.ORANGE, "s")]
    for label, g, colour, marker in groups:
        g = g.sort_values("test_kl")
        ax.plot(g.test_kl, g.test_recon, marker=marker, color=colour, label=label, ms=7)
        for _, r in g.iterrows():
            if r.latent == 20 and r.beta == 1:
                if label.startswith("latent"):
                    continue                       # labelled once, by the β series
                txt = "d=20, β=1 (main)"
            else:
                txt = f"d={r.latent}" if label.startswith("latent") else f"β={r.beta:g}"
            offset = (6, -13) if label.startswith("latent") else (6, 4)
            ax.annotate(txt, (r.test_kl, r.test_recon), textcoords="offset points",
                        xytext=offset, fontsize=9, color=colour)
    ax.set_xlabel("KL term, nats (rate)")
    ax.set_ylabel("reconstruction term, nats (distortion)")
    ax.set_title("Reconstruction vs KL on the test set", loc="left")
    ax.text(0.98, 0.97, "grey lines: equal −ELBO,\n10 nats apart", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color=style.INK_2)
    ax.set_xlim(0, kl_max)
    ax.legend(loc="lower left")
    fig.tight_layout()
    style.save(fig, "rate_distortion.png")


def collapse():
    runs = {
        "main_d20": ("d = 20, β = 1 (main)", style.BLUE, "-"),
        "collapse_beta_8": ("d = 20, β = 8", style.RED, "-"),
        "collapse_beta_8_warmup": ("d = 20, β = 8 + warm-up", style.RED, "--"),
        "strong_decoder": ("d = 20, strong decoder", style.VIOLET, "-"),
        "strong_decoder_warmup": ("d = 20, strong decoder + warm-up", style.VIOLET, "--"),
        "latent_50": ("d = 50", style.AQUA, "-"),
        "latent_50_warmup": ("d = 50 + warm-up", style.AQUA, "--"),
        "strong_decoder_d50": ("d = 50, strong decoder", style.GOLD, "-"),
        "strong_decoder_d50_warmup": ("d = 50, strong decoder + warm-up", style.GOLD, "--"),
    }
    rec = {n: run(n) for n in runs if (RUNS_DIR / f"{n}.json").exists()}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for n, r in rec.items():
        label, colour, ls = runs[n]
        h = r["history"]
        ep = np.arange(1, len(h["val_kl"]) + 1)
        d = r["config"]["d_latent"]
        if d == 20:
            a1.plot(ep, h["val_kl"], color=colour, ls=ls, label=label)
        a2.plot(ep, np.array(h["val_active_units"]) / d, color=colour, ls=ls, label=label)
        var = np.sort(np.array(r["test"]["unit_variance"]))[::-1]
        a3.semilogy(np.arange(1, d + 1) / d, np.maximum(var, 1e-6), color=colour, ls=ls,
                    marker="o", ms=2.5, label=label)
    a1.axvspan(0, 10, color=style.GRID, alpha=0.5, lw=0)
    a1.text(5, a1.get_ylim()[1] * 0.97, "warm-up\nperiod", ha="center", va="top", fontsize=8.5,
            color=style.INK_2)
    a1.set_xlabel("epoch")
    a1.set_ylabel("KL term, nats (validation)")
    a1.set_title("KL to the prior, d = 20", loc="left")
    a1.legend(fontsize=8)
    a2.set_xlabel("epoch")
    a2.set_ylabel("fraction of units active")
    a2.set_ylim(0, 1.05)
    a2.set_title("Active units, validation", loc="left")
    a3.axhline(0.01, color=style.INK_2, lw=1, ls=":")
    a3.text(1.0, 0.0125, "threshold 0.01", ha="right", fontsize=8.5, color=style.INK_2)
    a3.set_xlabel("latent unit, sorted (as fraction of d)")
    a3.set_ylabel(r"Var$_x$ E[$z_u$ | x], test set")
    a3.set_title("Per-unit activity after training", loc="left")
    a1.get_legend().remove()
    handles, labels = a2.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.5)
    style.save(fig, "collapse.png")


def divergence():
    base = json.loads((RESULTS / "pixel_baseline.json").read_text())["test_nll"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.3))
    for name, label, colour in (("main_d20", "lr = 1e-3 (main model)", style.BLUE),
                                ("lr_1e-2", "lr = 1e-2", style.ORANGE),
                                ("lr_1e-1", "lr = 1e-1", style.RED)):
        loss = np.array(run(name)["step_losses"], dtype=float)[:3910]   # first 10 epochs
        steps = np.arange(1, len(loss) + 1)
        a1.plot(steps, loss, color=colour, lw=0.8, label=label)
        smooth = pd.Series(loss).rolling(100, min_periods=1).median()
        a2.plot(steps, smooth, color=colour, label=label)
    a1.set_yscale("log")
    a1.set_xlabel("step (batch of 128)")
    a1.set_ylabel("mini-batch loss (nats, log scale)")
    a1.set_title("Every step, first 10 epochs", loc="left")
    a1.legend()
    a2.axhline(base, color=style.INK_2, ls=":", lw=1.2)
    a2.text(3900, base + 3, "one probability per pixel, no z", ha="right", fontsize=8.5,
            color=style.INK_2)
    a2.set_ylim(90, 260)
    a2.set_xlabel("step (batch of 128)")
    a2.set_ylabel("rolling median of 100 steps (nats)")
    a2.set_title("Smoothed, linear scale", loc="left")
    fig.tight_layout()
    style.save(fig, "divergence.png")


def error_examples(data):
    """Worst-reconstructed test digits for the main model (by per-image −ELBO)."""
    model, _ = load_vae("main_d20")
    ev = model.negative_elbo(data["xb_test"], np.random.default_rng(EVAL_SEED_TEST), n_samples=10)
    order = np.argsort(ev["nelbo"])
    worst, best = order[::-1][:10], order[:10]
    med = order[len(order) // 2 - 5: len(order) // 2 + 5]
    fig, axes = plt.subplots(6, 1, figsize=(9, 6.4))
    for k, (idx, lab) in enumerate(((worst, "Worst 10 by −ELBO"), (med, "Median 10"),
                                    (best, "Best 10"))):
        x = data["xb_test"][idx]
        rec = model.decode_probs(model.encode(x)[0])
        nel = ", ".join(f"{v:.0f}" for v in ev["nelbo"][idx])
        image_axis(axes[2 * k], tile(x, 1, 10), f"{lab}: input  (−ELBO: {nel})")
        image_axis(axes[2 * k + 1], tile(rec, 1, 10), "reconstruction")
    fig.tight_layout()
    style.save(fig, "error_examples.png")
    info = {"worst_indices": worst.tolist(), "worst_nelbo": ev["nelbo"][worst].tolist(),
            "worst_labels": data["y_test"][worst].tolist(),
            "worst_ink_fraction": data["xb_test"][worst].mean(axis=1).tolist(),
            "median_nelbo": float(np.median(ev["nelbo"])),
            "best_nelbo": ev["nelbo"][best].tolist(), "best_labels": data["y_test"][best].tolist(),
            "mean_ink_fraction_all": float(data["xb_test"].mean()),
            "corr_nelbo_ink": float(np.corrcoef(ev["nelbo"], data["xb_test"].mean(axis=1))[0, 1]),
            "nelbo_by_digit": {int(d): float(ev["nelbo"][data["y_test"] == d].mean()) for d in range(10)}}
    (RESULTS / "error_examples.json").write_text(json.dumps(info, indent=1))


def pixel_baseline(data):
    """Baseline that ignores z: one Bernoulli probability per pixel, fitted on the
    training set (expected value of the binarised pixel = its mean grey level)."""
    p = np.clip(data["x_train"].mean(axis=0).astype(np.float64), 1e-6, 1 - 1e-6)
    x = data["xb_test"].astype(np.float64)
    nll = -(x * np.log(p) + (1 - x) * np.log(1 - p)).sum(axis=1)
    out = {"test_nll": float(nll.mean()), "test_nll_se": float(nll.std(ddof=1) / np.sqrt(len(nll)))}
    (RESULTS / "pixel_baseline.json").write_text(json.dumps(out, indent=1))
    print(f"  independent-pixel baseline: {out['test_nll']:.2f} nats")


def main() -> int:
    style.apply()
    data = load_binarised_mnist()
    pixel_baseline(data)
    for fn in (latent_space, reconstructions, interpolation, error_examples):
        fn(data)
    for fn in (samples, training_curves, gradcheck_figure, torch_figure, rate_distortion,
               collapse, divergence):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"  skipped {fn.__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
