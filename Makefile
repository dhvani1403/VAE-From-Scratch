# Reproduce everything:  make all   (or ./run_all.sh)
# Each step can also be run on its own, e.g.  make gradcheck
PY ?= python3
JOBS ?= 4

.PHONY: all data test gradcheck classifier vae experiments torch figures


all: data test gradcheck classifier vae experiments torch figures

data:
	$(PY) scripts/fetch_data.py

test:
	$(PY) -m pytest -q

gradcheck:
	$(PY) scripts/gradcheck.py

classifier:
	$(PY) scripts/train_classifier.py

vae:
	$(PY) scripts/train_vae.py --main main_d20 & $(PY) scripts/train_vae.py --main main_d2 & wait

experiments:
	$(PY) scripts/experiments.py --jobs $(JOBS)

torch:
	$(PY) scripts/torch_crosscheck.py

figures:
	$(PY) scripts/make_figures.py
