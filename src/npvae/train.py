"""Training loops for the MLP classifier and the VAE, with run logging."""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .data import binarise
from .layers import mlp
from .losses import softmax_cross_entropy
from .metrics import active_units, per_unit_variance
from .optim import Adam
from .vae import VAE

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "results" / "runs"
WEIGHTS_DIR = ROOT / "results" / "weights"
EVAL_SEED_VAL, EVAL_SEED_TEST = 2001, 2002


# ---------------------------------------------------------------- classifier
@dataclass
class ClassifierConfig:
    hidden: Tuple[int, ...] = (256, 128)
    lr: float = 1e-3
    batch_size: int = 128
    epochs: int = 10
    seed: int = 0


def accuracy(net, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(net.forward(x).argmax(axis=1) == y))


def train_classifier(cfg: ClassifierConfig, data: Dict[str, np.ndarray],
                     log: Callable[[str], None] = print):
    """Plain MLP on greyscale MNIST with softmax cross-entropy and Adam."""
    rng = np.random.default_rng(cfg.seed)
    net = mlp([784] + list(cfg.hidden) + [10], rng, np.float32)
    opt = Adam(net.parameters(), lr=cfg.lr)
    x, y = data["x_train"], data["y_train"]
    hist: Dict[str, List[float]] = {"train_loss": [], "train_acc": [], "val_acc": []}
    t0 = time.time()
    for epoch in range(cfg.epochs):
        perm = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            loss, g = softmax_cross_entropy(net.forward(x[idx]), y[idx])
            net.backward(g.astype(np.float32))
            opt.step(net.gradients())
            losses.append(loss)
        hist["train_loss"].append(float(np.mean(losses)))
        hist["train_acc"].append(accuracy(net, x, y))
        hist["val_acc"].append(accuracy(net, data["x_val"], data["y_val"]))
        log(f"  epoch {epoch + 1:2d}  loss {hist['train_loss'][-1]:.4f}  "
            f"train acc {hist['train_acc'][-1]:.4f}  val acc {hist['val_acc'][-1]:.4f}")
    result = {"config": asdict(cfg), "history": hist, "seconds": time.time() - t0,
              "test_accuracy": accuracy(net, data["x_test"], data["y_test"]),
              "n_parameters": int(sum(p.size for p in net.parameters()))}
    return net, result


# ----------------------------------------------------------------------- VAE
@dataclass
class VAEConfig:
    """Everything that defines one VAE training run."""
    name: str
    d_latent: int = 20
    hidden: Tuple[int, ...] = (400,)
    beta: float = 1.0
    lr: float = 1e-3
    batch_size: int = 128
    epochs: int = 20
    warmup_epochs: float = 0.0        # linear KL weight ramp 0 -> beta over this many epochs
    dynamic_binarisation: bool = True  # fresh Bernoulli draw of the training set every epoch
    autoregressive: bool = False       # strong decoder (masked linear skip from the image)
    seed: int = 0
    record_steps: bool = False         # keep the loss of every step (for divergence plots)
    notes: str = ""
    extra: Dict = field(default_factory=dict)


def evaluate(model: VAE, xb: np.ndarray, seed: int, n_samples: int) -> Dict:
    """Negative ELBO (beta = 1), its parts, and latent diagnostics on a binarised set."""
    with np.errstate(over="ignore", invalid="ignore"):
        out = model.negative_elbo(xb, np.random.default_rng(seed), n_samples=n_samples)
    nelbo = out["nelbo"]
    var_u = per_unit_variance(out["mu"].astype(np.float64))
    return {"nelbo": float(nelbo.mean()), "nelbo_se": float(nelbo.std(ddof=1) / np.sqrt(len(nelbo))),
            "recon": float(out["recon"].mean()), "kl": float(out["kl"].mean()),
            "active_units": active_units(out["mu"].astype(np.float64)),
            "unit_variance": var_u.tolist()}


def train_vae(cfg: VAEConfig, data: Dict[str, np.ndarray], log: Callable[[str], None] = print,
              save: bool = True) -> Tuple[VAE, Dict]:
    """Train one VAE, evaluating on the validation set every epoch.

    Returns the model and a JSON-serialisable record. If the loss becomes
    non-finite, training stops and the record says where it diverged.
    """
    init_rng = np.random.default_rng(cfg.seed)
    data_rng = np.random.default_rng(cfg.seed + 1)
    noise_rng = np.random.default_rng(cfg.seed + 2)
    model = VAE(784, list(cfg.hidden), cfg.d_latent, init_rng, np.float32, cfg.autoregressive)
    opt = Adam(model.parameters(), lr=cfg.lr)
    x_grey = data["x_train"]
    n = len(x_grey)
    steps_per_epoch = int(np.ceil(n / cfg.batch_size))
    warm_steps = cfg.warmup_epochs * steps_per_epoch
    x_bin = binarise(x_grey, data_rng, np.uint8)   # 0/1 as bytes; cast per batch

    hist: Dict[str, List] = {k: [] for k in ("train_loss", "train_recon", "train_kl", "beta",
                                             "val_nelbo", "val_recon", "val_kl",
                                             "val_active_units", "epoch_seconds")}
    step_losses: List[float] = []
    diverged_at: Optional[int] = None
    step = 0
    t_start = time.time()
    log(f"[{cfg.name}] {model.n_parameters():,} parameters")
    for epoch in range(cfg.epochs):
        t0 = time.time()
        if cfg.dynamic_binarisation and epoch > 0:
            x_bin = binarise(x_grey, data_rng, np.uint8)
        perm = data_rng.permutation(n)
        sums = np.zeros(3)
        for start in range(0, n, cfg.batch_size):
            xb = x_bin[perm[start:start + cfg.batch_size]].astype(np.float32)
            beta_t = cfg.beta * min(1.0, step / warm_steps) if warm_steps > 0 else cfg.beta
            eps = noise_rng.standard_normal((xb.shape[0], cfg.d_latent), dtype=np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                out = model.loss_and_grads(xb, eps, beta_t)
            step += 1
            if cfg.record_steps:
                step_losses.append(out["loss"])
            if not np.isfinite(out["loss"]):
                diverged_at = step
                break
            opt.step(model.gradients())
            sums += (out["loss"], out["recon"], out["kl"])
        if diverged_at is not None:
            log(f"  diverged at step {diverged_at} (epoch {epoch + 1}): loss is not finite")
            break
        n_batches = steps_per_epoch
        ev = evaluate(model, data["xb_val"], EVAL_SEED_VAL, n_samples=1)
        hist["train_loss"].append(sums[0] / n_batches)
        hist["train_recon"].append(sums[1] / n_batches)
        hist["train_kl"].append(sums[2] / n_batches)
        hist["beta"].append(beta_t)
        hist["val_nelbo"].append(ev["nelbo"])
        hist["val_recon"].append(ev["recon"])
        hist["val_kl"].append(ev["kl"])
        hist["val_active_units"].append(ev["active_units"])
        hist["epoch_seconds"].append(time.time() - t0)
        log(f"  epoch {epoch + 1:3d}  train loss {hist['train_loss'][-1]:8.2f}  "
            f"val -ELBO {ev['nelbo']:8.2f} (recon {ev['recon']:7.2f}, KL {ev['kl']:6.2f})  "
            f"AU {ev['active_units']:2d}  beta {beta_t:.2f}  {hist['epoch_seconds'][-1]:.1f}s")

    record: Dict = {"config": asdict(cfg), "n_parameters": model.n_parameters(),
                    "history": hist, "diverged_at_step": diverged_at,
                    "train_seconds": time.time() - t_start}
    if cfg.record_steps:
        record["step_losses"] = [float(v) for v in step_losses]
    if diverged_at is None:
        record["val"] = evaluate(model, data["xb_val"], EVAL_SEED_VAL, n_samples=10)
        record["test"] = evaluate(model, data["xb_test"], EVAL_SEED_TEST, n_samples=10)
        t = record["test"]
        log(f"  test -ELBO {t['nelbo']:.2f} ± {t['nelbo_se']:.2f} (recon {t['recon']:.2f}, "
            f"KL {t['kl']:.2f}), active units {t['active_units']}/{cfg.d_latent}")
    if save:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        (RUNS_DIR / f"{cfg.name}.json").write_text(json.dumps(record, indent=1))
        if diverged_at is None:
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(WEIGHTS_DIR / f"{cfg.name}.npz", **model.state_dict())
    return model, record


def load_vae(name: str) -> Tuple[VAE, Dict]:
    """Rebuild a trained VAE from results/runs/<name>.json and its saved weights."""
    record = json.loads((RUNS_DIR / f"{name}.json").read_text())
    c = record["config"]
    model = VAE(784, list(c["hidden"]), c["d_latent"], np.random.default_rng(0), np.float32,
                c["autoregressive"])
    model.load_state_dict(dict(np.load(WEIGHTS_DIR / f"{name}.npz")))
    return model, record
