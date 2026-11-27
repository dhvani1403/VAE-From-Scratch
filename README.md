# VAE from Scratch

I wrote a variational autoencoder in NumPy and derived every gradient by hand, then trained it on MNIST to reconstruct and generate handwritten digits. What I cared about most was whether the maths and the code were right, so I checked the backward pass against finite differences and against PyTorch before trusting any result. After that I used the model to look at posterior collapse, the failure where a VAE stops using some or all of its latent variables.

![Two-dimensional latent space of the VAE](figures/latent_space.png)

*Left: where the encoder places each of the 10,000 test digits when the latent space has two dimensions, coloured by the true label, which the model never sees. Right: what the decoder draws at each point of the same plane.*

## What I found

The hand-derived gradients are correct. Against finite differences in float64, the largest relative error over all 61 parameter tensors is 2.1 × 10⁻⁸, under my target of 10⁻⁷. I also built a PyTorch twin of the model, gave it my starting weights, batches and noise, and trained the two side by side for 1,000 steps. In float64 their losses never differ by more than 1.1 × 10⁻¹³. In float32 they drift apart after about a hundred steps, and I traced that to a single hidden unit whose input at step 0 sits within 2.3 × 10⁻⁹ of zero, which NumPy and PyTorch round to opposite signs, so that unit is off in one framework and on in the other. That's why I did the exact comparison in float64.

The main model, with 20 latent dimensions, scores 99.75 nats per test image on the negative ELBO and uses all 20 of them. An ordinary PyTorch run with its own initialisation and seed gets 99.71, well within the noise, and a model with no latent variable at all needs 205.72. Published VAEs on binarised MNIST score in the same region, though different binarisations and model sizes mean the numbers don't compare directly. Adding dimensions helps up to about 20: going from 2 to 10 to 20 takes the score from 150.2 to 105.2 to 99.8 nats, while 50 dimensions gains only 0.7 more and leaves 18 of them unused.

I could cause posterior collapse in two ways. Raising β, the weight on the KL term, switches units off on purpose: active units fall from 20 to 18, 12 and 7 as β goes from 1 to 2, 4 and 8. Giving the decoder a strong autoregressive path from earlier pixels does it less obviously. That model improves the score by 8 nats, but its KL term drops from 27.5 to 15.9 nats, and with 50 dimensions it uses only 20 of them. As far as I can tell, that second case is partly an accident of training: early on, the KL penalty pushes units to the prior before the decoder has learned to use them. So warming up the KL term over the first 10 epochs keeps more of them alive (27 of 50 instead of 20). It barely helps at β = 8, though (7 units become 9), because there the objective itself is asking for fewer units, and I found that contrast the most useful thing in the project.

![Posterior collapse and warm-up](figures/collapse.png)

*Left: the KL term during training, with warm-up runs dashed. Middle: the share of latent units still active. Right: how much each unit's posterior mean varies across test images, sorted, with inactive units below the dotted line.*

I also kept one failed run in the results, because it shows what Adam's bias correction does to a learning rate that is too high. With a learning rate of 0.1, the first Adam step moves every weight by about 0.1, while the first-layer weights start no larger than 0.036. The loss reaches 253,246 nats on step 2 and never recovers, and the model ends up ignoring its latent variables and drawing the average digit.

## How it works

The encoder reads an image and outputs the mean and log-variance of a Gaussian over a latent vector $z$. The decoder turns $z$ back into one probability per pixel. Training minimises the negative ELBO, a reconstruction cost plus a KL penalty that keeps the encoder's Gaussian close to a standard normal prior:

$$L(x) = \mathbb{E}_{q(z\mid x)}\big[-\log p(x\mid z)\big] + \beta\,\mathrm{KL}\big(q(z\mid x)\,\|\,p(z)\big).$$

With β = 1 this is an upper bound on $-\log p(x)$, and I score every model that way, whatever β it was trained with. To get gradients through the random sample, I draw noise $\varepsilon \sim \mathcal{N}(0, I)$ and set $z = \mu + \sigma \odot \varepsilon$, which makes $z$ an ordinary differentiable function of the encoder's outputs.

The encoder is 784 → 400 → 2d and the decoder is d → 400 → 784, with ReLU in between. I trained on 50,000 MNIST images, chose every setting on 10,000 validation images, and kept the official 10,000 test images for the final numbers. I set each pixel to 1 with probability equal to its grey level and redraw the training bits every epoch, which cut overfitting. Each model trains for 30 epochs with my own Adam on a laptop CPU, and a rerun with the same seeds gives bit-identical weights.

[METHOD.md](METHOD.md) has the full derivations, from backpropagation in matrix form through to Adam's bias correction, along with the complete results tables and every check I ran. [EVALS.md](EVALS.md) logs each version I tried, including the ones I dropped.

## Limitations

The negative ELBO is only a bound on the likelihood, and an importance-weighted estimate would give a tighter number and show how big the gap is, which I haven't run yet. I trained each configuration once, so the standard errors cover test-set noise but not seed-to-seed variation, and differences of a nat or so might not hold up.

I kept the model small, with one hidden layer of 400 units, so that every experiment runs on a CPU in minutes. A two-layer version did 2.1 nats better on validation but took 1.8 times as long per epoch. Many samples from the prior come out blurry or half-formed, which is typical of a VAE with this kind of decoder. My strong decoder is a masked linear map, which switched off up to 30 of 50 units but never all of them; a non-linear one such as PixelCNN would show complete collapse more clearly. Every run also stops after a fixed 30 epochs, while the validation curves are still falling slowly.

## Running the code

Requires Python 3.9+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/fetch_data.py          # download MNIST from Hugging Face into data/ (~18 MB)
pytest                                # 49 tests (~10 s)
python scripts/gradcheck.py           # gradient-check table (~10 s)
python scripts/train_classifier.py    # MLP sanity check (~30 s)
python scripts/train_vae.py           # the two main models, d = 20 and d = 2 (~7 min each)
python scripts/experiments.py         # 14 more runs (~140 core-minutes; ~40 min with 4 processes)
python scripts/torch_crosscheck.py    # PyTorch comparison (~5 min)
python scripts/make_figures.py        # every figure
```

`./run_all.sh` (or `make all`) runs everything in order. I timed the runs on a shared laptop, so the times in `results/runs/*.json` include waiting for other processes. Before building the VAE, I tested the core on an ordinary task: an MLP classifier made from the same layers and Adam reaches 97.92% test accuracy on MNIST.

```
src/npvae/
  layers.py           Dense, MaskedDense, ReLU, Sigmoid, Sequential, with backward passes
  losses.py           BCE with logits, softmax cross-entropy, Gaussian KL and their gradients
  optim.py            Adam with bias correction
  vae.py              the VAE: forward, hand-derived backward, negative ELBO
  gradcheck.py        central-difference checks
  data.py             MNIST loading, splits, binarisation
  train.py            training loops and run records
  metrics.py          active units
  torch_reference.py  PyTorch twin, used only for the cross-check
scripts/              reproduce every number and figure
tests/                pytest suite
results/              run records (JSON), tables (CSV, Markdown)
figures/              generated figures
```

### References

* D. P. Kingma and M. Welling (2014). *Auto-Encoding Variational Bayes.* ICLR.
* D. J. Rezende, S. Mohamed and D. Wierstra (2014). *Stochastic Backpropagation and Approximate Inference in Deep Generative Models.* ICML.
* D. P. Kingma and J. Ba (2015). *Adam: A Method for Stochastic Optimization.* ICLR.

The full reference list is in [METHOD.md](METHOD.md#references).
