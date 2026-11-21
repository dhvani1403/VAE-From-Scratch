#!/usr/bin/env bash
# Run the whole pipeline from a clean checkout and print how long each step took.
# The version-history runs used in EVALS.md (v1, v2, v4) are listed at the end and
# are not part of the default pipeline; pass --with-history to run them as well.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}

step() {
  local name=$1; shift
  local t0=$(date +%s)
  echo "== $name"
  "$@"
  echo "== $name took $(( $(date +%s) - t0 )) s"
}

step "fetch data"        $PY scripts/fetch_data.py
step "tests"             $PY -m pytest -q
step "gradient checks"   $PY scripts/gradcheck.py
step "classifier"        $PY scripts/train_classifier.py
step "main VAEs"         bash -c "$PY scripts/train_vae.py --main main_d20 & $PY scripts/train_vae.py --main main_d2 & wait"
step "experiments"       $PY scripts/experiments.py --jobs 4
step "PyTorch check"     $PY scripts/torch_crosscheck.py
step "figures"           $PY scripts/make_figures.py

if [[ "${1:-}" == "--with-history" ]]; then
  step "v1 baseline"     $PY scripts/train_vae.py --name v1_baseline --epochs 10 --static-binarisation
  step "v2 longer"       $PY scripts/train_vae.py --name v2_longer --epochs 30 --static-binarisation
  step "v4 two layers"   $PY scripts/train_vae.py --name v4_two_layers --epochs 30 --hidden 512 256
fi
