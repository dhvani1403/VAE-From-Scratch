# Evaluation log

This file records how I evaluated the VAE, every change I made and what it did, what did not work, and where the model still fails. Every number here was produced by a script in this repository and is saved in [`results/`](results/). Run records (config, per-epoch history, validation and test metrics) are in [`results/runs/`](results/runs/), one JSON file per run.

## 1. What I measure and why

| Metric | What it is | Why |
|---|---|---|
| **Test negative ELBO** (nats per image) | $\mathbb{E}_q[-\log p(x\mid z)] + \text{KL}(q(z\mid x)\,\|\,p(z))$ with $\beta = 1$, averaged over the 10,000 test images. The KL is exact. The reconstruction term is averaged over 10 draws of $\varepsilon$ per image. | It is an upper bound on $-\log p(x)$, so lower is better and it is comparable across models with the same data. It is the quantity the VAE is trained to minimise (for $\beta = 1$). I always report it with $\beta = 1$, even for models trained with another $\beta$, so that all runs are scored by the same yardstick. |
| Reconstruction and KL terms | The two parts of the negative ELBO, reported separately. | The total hides the trade-off. A model can lower one term by raising the other, which is what $\beta$ controls. |
| Standard error | Standard deviation of the per-image negative ELBO divided by $\sqrt{10{,}000}$. | Tells me which differences between runs are larger than test-set noise. It does not include run-to-run (seed) variation. |
| **Active units** | Number of latent dimensions $u$ with $\text{Var}_x\big(\mathbb{E}[z_u\mid x]\big) > 0.01$ over the test set (Burda et al., 2016). | The diagnostic for posterior collapse. A unit whose posterior mean does not move with $x$ carries no information about the image. |
| Gradient-check relative error | $\lVert g_{\text{analytic}} - g_{\text{numeric}}\rVert_2 / \max(\lVert g_{\text{analytic}}\rVert_2, \lVert g_{\text{numeric}}\rVert_2)$ per parameter tensor, float64, central differences. | Checks that the hand-derived backward pass is correct, independently of whether training "looks fine". |
| PyTorch agreement | Largest absolute difference in mini-batch loss and in parameters when NumPy and PyTorch train side by side from identical weights, batches and $\varepsilon$. | Checks gradients and optimiser together over many steps, against an independent implementation. |
| Classifier test accuracy | Accuracy of a plain MLP built from the same layers and Adam. | A sanity check of the core before the VAE is built on it. |

I do not report sample-quality scores such as FID. For MNIST they need a separately trained feature network, and they do not measure what I care about here, which is whether the maths and the code are right.

## 2. Test set

* **Source.** MNIST from Hugging Face (`ylecun/mnist`, parquet files), downloaded by [`scripts/fetch_data.py`](scripts/fetch_data.py) and cached in `data/` (not committed).
* **Splits.** Training: the first 50,000 of the 60,000 training images. Validation: the last 10,000 (the same split as the classic `mnist.pkl.gz`). Test: the official 10,000 test images. Every design decision in the results log was made on the validation numbers. The test set is used only for the numbers reported here and in the README.
* **Binarisation.** The Bernoulli decoder needs pixels in $\{0, 1\}$. Each pixel is set to 1 with probability equal to its grey level (stochastic binarisation). The validation and test sets are binarised once, with fixed seeds (1001 and 1002), so every model is scored on exactly the same bits.
* **Limits.**
  * MNIST is small, clean and easy. Good numbers here say little about harder images.
  * A single random binarisation of the test set adds noise of its own. Another seed would give slightly different numbers for every model, though the ranking of models should not change.
  * The negative ELBO is a bound, not the likelihood. A model can have a looser bound without being a worse density model. An importance-weighted estimate would be tighter (see Next steps).
  * My numbers are not directly comparable with papers that use the fixed binarisation of Larochelle and Murray (2011), or that report importance-weighted log-likelihoods.
  * Each configuration was trained once (one seed). The standard errors cover test-set noise only, not seed-to-seed variation.
  * Strictly, the test numbers for the version-history runs were computed and saved at the same time as the validation numbers, so I could see them. I made the decisions from the validation column.

## 3. Results log

Each row is one change I actually made, in the order I made it. Validation numbers drove the decisions; test numbers are given for reference. Run records: `results/runs/<run>.json`.

| Version | What changed | Metric | Result | Takeaway |
|---|---|---|---|---|
| v1 | Baseline: encoder 784-400-(20+20), decoder 20-400-784, Adam lr 10⁻³, batch 128, one fixed binarisation of the training set, 10 epochs (`v1_baseline`) | Val −ELBO | 104.38 (test 103.45 ± 0.27) | It trains, and was still improving when it stopped. |
| v2 | Train for 30 epochs (`v2_longer`) | Val −ELBO; final training loss | 101.37 (test 100.55); training 99.41 | 3 nats better, but the gap between training and validation grew to about 2 nats: the model was starting to fit the particular random bits of its one binarised training set. |
| v3 | Re-binarise the training set every epoch (`main_d20`, the main model) | Val −ELBO; final training loss | 100.62 (test 99.75 ± 0.25); training 100.02 | 0.75 nats better than v2 and the gap fell to 0.6 nats. Kept. |
| v4 | Two hidden layers, 512-256, in encoder and decoder (`v4_two_layers`, 1.08M parameters) | Val −ELBO; time per epoch; active units | 98.51 (test 97.98 ± 0.28); 27.6 s vs 15.3 s; 12 / 20 | 2.1 nats better, but 1.8 times slower per epoch and 8 of 20 latent units unused. Not adopted for the experiments (see section 4). |
| v5 | Gradient check step $h$: 10⁻⁶ → 10⁻⁵ for the small problems | Worst relative error, small VAE | 4.8 × 10⁻⁸ → 4.0 × 10⁻⁹ | At 10⁻⁶ the check was limited by round-off, not by the gradients. |
| v6 | Gradient check step for the full-size network: 10⁻⁵ → 10⁻⁴ | Worst relative error, full-size VAE | 2.0 × 10⁻⁷ → 2.1 × 10⁻⁸ | Its loss is about 550 nats per image, so round-off ($\epsilon_{\text{mach}}\lvert L\rvert/h$) is 50 times larger than for the small VAE. All 61 tensors now pass 10⁻⁷. |
| v7 | Exact PyTorch comparison in float64 instead of float32 | Largest loss difference over 1,000 lockstep steps | 0.54 → 1.1 × 10⁻¹³ | The float32 gap came from rounding (one ReLU input within 2.3 × 10⁻⁹ of zero fell on different sides in the two frameworks), not from a gradient error. |
| v8 | Binarise in chunks and store the bits as bytes, to cut memory per training process | Rerun of v1 | Every saved number reproduced exactly | Same results with far less memory. With eight runs at once the old version had pushed the machine into swap. |
| v9 | Latent dimension 50 (`latent_50`) | Test −ELBO; active units | 99.03 ± 0.24; 32 / 50 | Slightly better than $d = 20$, but 18 units switch off. |
| v10 | KL warm-up: $\beta$ rises linearly from 0 to 1 over the first 10 epochs (`latent_50_warmup`) | Test −ELBO; active units | 100.79 ± 0.24; 41 / 50 | Warm-up keeps 9 more units in use but costs 1.8 nats of ELBO after 30 epochs. |
| v11 | Strong decoder: add a masked linear map from the image to the decoder logits, so pixel $j$ also sees pixels $1..j-1$ (`strong_decoder`, $d = 20$) | Test −ELBO; KL; active units | 91.63 ± 0.22; 15.94 (was 27.45); 19 / 20 | 8 nats better likelihood, and the KL fell by 42%: the decoder now does part of the work that $z$ did. |
| v12 | Strong decoder with $d = 50$ (`strong_decoder_d50`) | Active units; KL | 20 / 50 (plain decoder: 32 / 50); 15.40 | The clearest partial collapse: 30 of 50 units carry no information. |
| v13 | Strong decoder + warm-up, $d = 20$ and $d = 50$ | Active units; test −ELBO | $d = 20$: 20 / 20, 92.55; $d = 50$: 27 / 50, 92.89 | Warm-up revives units (19 → 20 and 20 → 27) and raises the KL, at a cost of about 1 nat. |
| v14 | $\beta = 8$, without and with warm-up (`collapse_beta_8`, `collapse_beta_8_warmup`) | Active units; test −ELBO | 7 / 20 → 9 / 20; 139.79 → 138.56 | Large $\beta$ collapses most units, and warm-up barely helps (section 4). |

**Experiment grid.** Every run uses the main settings unless the row says otherwise, and is scored by the true negative ELBO ($\beta = 1$) on the test set. From [`experiments.md`](results/experiments.md):

| Run | $d$ | $\beta$ | lr | Warm-up (epochs) | Strong decoder | Test −ELBO (nats) | Recon | KL | Active units |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| main_d2 | 2 | 1 | 10⁻³ | 0 | no | 150.22 ± 0.49 | 144.10 | 6.12 | 2 / 2 |
| latent_10 | 10 | 1 | 10⁻³ | 0 | no | 105.23 ± 0.31 | 86.28 | 18.95 | 10 / 10 |
| **main_d20** | 20 | 1 | 10⁻³ | 0 | no | **99.75 ± 0.25** | 72.29 | 27.45 | 20 / 20 |
| latent_50 | 50 | 1 | 10⁻³ | 0 | no | 99.03 ± 0.24 | 69.48 | 29.56 | 32 / 50 |
| beta_0.5 | 20 | 0.5 | 10⁻³ | 0 | no | 102.53 ± 0.25 | 65.94 | 36.59 | 20 / 20 |
| beta_2 | 20 | 2 | 10⁻³ | 0 | no | 103.14 ± 0.27 | 85.50 | 17.64 | 18 / 20 |
| beta_4 | 20 | 4 | 10⁻³ | 0 | no | 116.01 ± 0.31 | 106.07 | 9.94 | 12 / 20 |
| collapse_beta_8 | 20 | 8 | 10⁻³ | 0 | no | 139.79 ± 0.38 | 134.99 | 4.79 | 7 / 20 |
| collapse_beta_8_warmup | 20 | 8 | 10⁻³ | 10 | no | 138.56 ± 0.37 | 133.42 | 5.14 | 9 / 20 |
| latent_50_warmup | 50 | 1 | 10⁻³ | 10 | no | 100.79 ± 0.24 | 68.31 | 32.48 | 41 / 50 |
| strong_decoder | 20 | 1 | 10⁻³ | 0 | yes | 91.63 ± 0.22 | 75.69 | 15.94 | 19 / 20 |
| strong_decoder_warmup | 20 | 1 | 10⁻³ | 10 | yes | 92.55 ± 0.22 | 74.04 | 18.51 | 20 / 20 |
| strong_decoder_d50 | 50 | 1 | 10⁻³ | 0 | yes | 91.72 ± 0.22 | 76.32 | 15.40 | 20 / 50 |
| strong_decoder_d50_warmup | 50 | 1 | 10⁻³ | 10 | yes | 92.89 ± 0.22 | 76.56 | 16.33 | 27 / 50 |
| lr_1e-2 (10 epochs) | 20 | 1 | 10⁻² | 0 | no | 114.10 ± 0.33 | 95.18 | 18.92 | 17 / 20 |
| lr_1e-1 (10 epochs) | 20 | 1 | 10⁻¹ | 0 | no | 221.84 ± 0.47 | 206.11 | 15.73 | 0 / 20 |
| *Baseline: one probability per pixel, no $z$* | – | – | – | – | – | 205.72 | – | – | – |

What the grid shows:

* **Latent size.** Going from 2 to 10 to 20 dimensions buys 45 and then 5.5 nats. Going to 50 buys only 0.7 more, and 18 of the extra units are switched off: the model uses about 30 dimensions however many it is given.
* **β.** $\beta = 1$ has the best test ELBO, as it should, because it is the only setting that trains on the quantity being measured. Lower $\beta$ moves along the trade-off towards better reconstruction (65.94 nats at $\beta = 0.5$) and a larger KL; higher $\beta$ the other way. The plot of reconstruction against KL ([`rate_distortion.png`](figures/rate_distortion.png)) shows both sweeps on one curve.
* **Collapse.** Units switch off as $\beta$ grows: 20, 18, 12 and 7 active units for $\beta$ = 1, 2, 4 and 8.

![Reconstruction against KL](figures/rate_distortion.png)

![Posterior collapse and warm-up](figures/collapse.png)

*Left: the KL term during training for $d = 20$. With warm-up the KL starts high, because the KL penalty is close to zero at first, and then settles. Middle: fraction of latent units that are active. Right: how much each unit's posterior mean varies across test images, sorted. Units below the dotted line (0.01) are counted as inactive.*

## 4. What did not work

* **One fixed binarisation of the training set (v1, v2).** With the same random bits every epoch, the gap between training and validation loss grew to about 2 nats by epoch 30. Re-binarising every epoch fixed most of it and is now the default.
* **A two-layer network for the experiments (v4).** It was 2.1 nats better on validation, but each epoch took 1.8 times as long and it left 8 of 20 units unused. On a shared CPU, the 16 runs in the experiment grid would have taken much longer. I kept one hidden layer so that every run uses the same architecture. The grid is about relative effects (β, latent size, warm-up), which should not depend on this choice, but I have not checked that.
* **Gradient checks with one step size for every problem (v5, v6).** At $h = 10^{-6}$ round-off dominated, and on the full-size network even $h = 10^{-5}$ gave 2 × 10⁻⁷, above my target. The fix was not to loosen the target but to understand the error: the absolute errors (1.1 × 10⁻⁸) matched $\epsilon_{\text{mach}}\lvert L\rvert/h$ exactly. I also found that $h = 10^{-4}$ fails on the small VAE for a different reason: one ReLU input is $8.4 \times 10^{-5}$, so the step crosses the kink.
* **Exact float32 agreement with PyTorch (v7).** I first expected float32 to match to about 10⁻⁶ throughout. It does for the first hundred steps, then drifts to about 0.1% because rounding differences grow during training. Float64 is the right setting for an exact check.
* **Running many processes with multi-threaded BLAS.** On a machine already busy with other jobs, multi-threaded OpenBLAS was much slower per step than single-threaded, because the threads compete for cores. I switched to one BLAS thread per process and ran experiments in parallel processes. This also made runs bit-for-bit reproducible.
* **Binarising the whole training set at once (v8).** The first version drew all 39 million uniform numbers in float64 every epoch. With eight runs at once the machine ran out of memory and started swapping, and epochs became many times slower. I stopped those runs and restarted them after the fix, which is why some runs appear twice in the logs. A test now checks that the chunked version gives exactly the same bits.
* **KL warm-up as a fix for large-β collapse.** Warm-up kept all 20 units active for the first 8 epochs, but once $\beta$ reached 8 they switched off again: 9 active units at the end, against 7 without warm-up, and only 1.2 nats better. This makes sense. With $\beta = 8$ the collapse is what the objective asks for, so no schedule can prevent it. Warm-up helps when collapse is an accident of early training, as with the strong decoder and $d = 50$.
* **Full posterior collapse with my strong decoder.** I expected the autoregressive decoder to make the model ignore $z$ completely, as reported for text VAEs with LSTM decoders. It did not: the KL fell from 27 to 16 nats and, with $d = 50$, 30 units switched off, but the remaining 20 stayed in use. A masked linear map is a weak autoregressive model (it can only add a weighted sum of earlier pixels to each logit), so $z$ is still worth its cost. A non-linear autoregressive decoder such as MADE or PixelCNN would be the next thing to try.

## 5. Error examples

**1. Badly reconstructed digits.** The ten test images with the highest negative ELBO under the main model cost 189 to 210 nats each, about twice the median of 100.6. Five of the ten are 8s. They are mostly unusually thick, large or oddly shaped: their fraction of "on" pixels is 0.13 to 0.27, against 0.13 on average, and across the whole test set the per-image negative ELBO correlates with ink fraction at 0.57. The reconstructions are recognisable but lose the unusual parts, such as the extra strokes of the left-most 3 and the gaps in the 8s. At the other end, all ten best images are thin, upright 1s (35 to 38 nats). Averaged by class, 1s cost 55.0 nats and 8s 117.7. Part of this is not an error at all: a Bernoulli likelihood charges for every "on" pixel that cannot be predicted exactly, so images with more ink cost more nats even when they are drawn well.

![Worst, median and best test images](figures/error_examples.png)

**2. The learning rate that was too high.** With lr = 10⁻¹ the loss jumped from 551 to 253,246 nats on the second step, spiked to 4 × 10¹⁸ at step 2,829, and otherwise sat at 210 to 240 nats. I did not record which term caused the spike; the likely source is a very large $\log\sigma^2$, which enters the KL through $e^{\log\sigma^2}$. It never became NaN, so my divergence check (stop on a non-finite loss) never fired. The final model has **no active units** and a reconstruction term of 206.11 nats, almost exactly the 205.72 nats of a model that predicts one fixed probability per pixel: the decoder ignores $z$ and draws the average digit. It still pays 15.73 nats of KL, because the encoder's variance did not return to 1. lr = 10⁻² learned faster for the first 500 steps but then levelled off higher: after 10 epochs its validation negative ELBO was 115.05 nats against 104.18 for the main model at the same point (test 114.10 nats, 17 active units).

![Learning rate too high](figures/divergence.png)

**3. Collapse at β = 8.** Only 7 of 20 units stay active and the reconstruction term is 134.99 nats, against 72.29 for the main model, so the latent code keeps far less detail about each image. This is the expected behaviour for a large β, not a bug, but it shows the cost of trading likelihood for a simpler latent code. The middle panel of the collapse figure shows when it happens: units switch off between epochs 3 and 6, and again between epochs 15 and 17.

## 6. Next steps

* **Tighter likelihood estimates.** Report the importance-weighted bound with $k = 5{,}000$ samples (Burda et al., 2016) alongside the ELBO, to measure the gap $\text{KL}(q\,\|\,p(z\mid x))$.
* **Several seeds per configuration**, so that differences of about a nat can be called significant or not.
* **A stronger decoder for a cleaner collapse experiment**, such as MADE, and **free bits** (a minimum KL per unit, Kingma et al., 2016) as a second fix alongside warm-up.
* **Check the experiment grid with the two-layer network** (v4) to confirm that the relative effects do not depend on the architecture.
* **Convolutional encoder and decoder**, with the backward pass of a convolution derived and checked the same way.
* **Train longer with a learning-rate schedule.** The validation curves were still falling at 30 epochs.
