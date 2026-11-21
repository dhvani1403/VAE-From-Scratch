# VAE from Scratch

A **variational autoencoder written from scratch in NumPy**, with every gradient derived by hand in matrix form, **checked against finite differences** (largest relative error 2.1 × 10⁻⁸) and **against PyTorch** (losses agree to within 1.1 × 10⁻¹³ nats over 1,000 training steps in float64), then trained on MNIST to reconstruct digits, generate new ones and map them onto a two-dimensional latent space.

![Two-dimensional latent space of the VAE](figures/latent_space.png)

*Left: where the encoder places each of the 10,000 test digits in a 2-D latent space, coloured by the true label (the model never sees labels). Right: what the decoder draws at each point of the same plane.*

The model code in [`src/npvae/`](src/npvae/) uses NumPy only: dense layers, activations, losses, the reparameterisation step, the backward pass and the Adam optimiser. PyTorch appears in exactly one place, a twin of the model used to cross-check mine.

**Contents**

1. [Results at a glance](#1-results-at-a-glance)
2. [Backpropagation in matrix form](#2-backpropagation-in-matrix-form)
3. [The variational autoencoder](#3-the-variational-autoencoder)
4. [Adam](#4-adam)
5. [Data, model and training](#5-data-model-and-training)
6. [Results](#6-results)
7. [What I checked](#7-what-i-checked)
8. [Limitations and next steps](#8-limitations-and-next-steps)
9. [Running the code](#9-running-the-code)

---

## 1. Results at a glance

| Question | Answer |
|---|---|
| Are the hand-derived gradients right? | Yes. Against central differences in float64, the largest relative error is **2.1 × 10⁻⁸** over 61 parameter tensors (2,596 entries), and below 4.1 × 10⁻⁹ wherever every entry is checked. Target: 10⁻⁷. ([table](#gradient-checks)) |
| Does the core work on an ordinary task first? | Yes. An MLP classifier built from the same layers and my Adam reaches **97.92%** test accuracy on MNIST. |
| Does it match PyTorch? | Same initial weights, mini-batches and noise, float64, 1,000 Adam steps: largest loss difference **1.1 × 10⁻¹³**, largest parameter difference **4.0 × 10⁻¹⁴**. An independent PyTorch run (own initialisation and seed) reaches 99.71 ± 0.25 nats against my 99.75 ± 0.25. |
| How good is the main model? | Latent dimension 20: test negative ELBO **99.75 ± 0.25 nats** per image (reconstruction 72.29 + KL 27.45), all 20 units active. A model with one probability per pixel and no latent variable needs 205.72. |
| Latent size and β | 2 → 10 → 20 dimensions: 150.2 → 105.2 → 99.8 nats; 50 dimensions gains only 0.7 more and leaves 18 units unused. $\beta = 1$ gives the best ELBO; $\beta$ trades reconstruction for KL along one curve. |
| Posterior collapse | Active units fall from 20 to 18, 12 and 7 of 20 as $\beta$ goes 1, 2, 4, 8. A strong autoregressive decoder cuts the KL from 27.5 to 15.9 nats, and with $d = 50$ leaves only 20 of 50 units active. KL warm-up raises that to 27 of 50 (and 32 → 41 of 50 with the plain decoder), but does not rescue $\beta = 8$ (7 → 9 units). |
| Learning rate too high | With lr = 10⁻¹ the loss jumps to 253,246 nats on step 2, spikes to 4 × 10¹⁸ later, and the model ends with no active units at 221.84 nats: it ignores $z$ and draws the average digit. |

The full evaluation log, including what did not work, is in [**EVALS.md**](EVALS.md).

## 2. Backpropagation in matrix form

A batch of $N$ inputs is stored as a matrix $X \in \mathbb{R}^{N \times d_{\text{in}}}$, one example per row. Every layer maps its input to an output, and in the backward pass it receives $G = \partial L/\partial(\text{output})$, a matrix of the same shape as the output, and must return $\partial L/\partial(\text{input})$ and the gradients of its own parameters. The chain rule then runs through the network one layer at a time.

**Dense layer.** $Y = XW + \mathbf{1}b^\top$ with $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$, that is, $Y_{nj} = \sum_i X_{ni}W_{ij} + b_j$. Each $W_{ij}$ affects $Y_{nj}$ for every example $n$, with $\partial Y_{nj}/\partial W_{ij} = X_{ni}$, so

$$\frac{\partial L}{\partial W_{ij}} = \sum_n G_{nj}X_{ni} \quad\Longrightarrow\quad \frac{\partial L}{\partial W} = X^\top G.$$

In the same way, $\partial Y_{nj}/\partial b_j = 1$ and $\partial Y_{nj}/\partial X_{ni} = W_{ij}$, which give

$$\frac{\partial L}{\partial b} = G^\top\mathbf{1} \;\;(\text{column sums of } G), \qquad \frac{\partial L}{\partial X} = G\,W^\top.$$

A quick shape check confirms each one: $X^\top G$ is $d_{\text{in}} \times d_{\text{out}}$ like $W$, and $GW^\top$ is $N \times d_{\text{in}}$ like $X$.

**Elementwise activations.** If $Y = f(A)$ elementwise, each output depends only on the matching input, so the Jacobian is diagonal and $\partial L/\partial A = G \odot f'(A)$.

* ReLU, $f(a) = \max(0,a)$: $f'(a) = \mathbf{1}[a > 0]$. (The derivative does not exist at $a = 0$; I use 0 there, as PyTorch does.)
* Sigmoid, $s(a) = 1/(1+e^{-a})$: $s'(a) = e^{-a}/(1+e^{-a})^2 = s(a)\,(1-s(a))$.

**Bernoulli likelihood with a sigmoid.** The decoder outputs a logit $l$ for each pixel, and $p(x=1) = s(l)$. The negative log-likelihood of a pixel value $x \in \{0,1\}$ is the binary cross-entropy

$$\ell(l, x) = -x\log s(l) - (1-x)\log\big(1-s(l)\big).$$

Using $\frac{d}{dl}\log s(l) = 1 - s(l)$ and $\frac{d}{dl}\log(1-s(l)) = -s(l)$,

$$\frac{\partial \ell}{\partial l} = -x\,(1-s(l)) + (1-x)\,s(l) = s(l) - x.$$

The sigmoid's own derivative cancels, which is why the sigmoid is folded into the loss rather than applied as a separate layer. For the forward pass, $-\log s(l) = \log(1+e^{-l})$ and $-\log(1-s(l)) = l + \log(1+e^{-l})$, which combine to the form I implement:

$$\ell(l, x) = \max(l, 0) - l\,x + \log\big(1 + e^{-|l|}\big).$$

It never takes the log of zero or exponentiates a large positive number, so it is finite for any logit (a test checks $l = \pm 800$).

**Softmax cross-entropy** (used for the classifier). With $p = \text{softmax}(l)$ and true class $y$, the loss $-\log p_y = -l_y + \log\sum_k e^{l_k}$ has gradient $p - \text{onehot}(y)$, by the same cancellation.

Code: [`layers.py`](src/npvae/layers.py), [`losses.py`](src/npvae/losses.py).

## 3. The variational autoencoder

### The model

A latent variable $z \in \mathbb{R}^d$ is drawn from the prior $p(z) = \mathcal{N}(0, I)$, and an image is generated pixel by pixel from the decoder, $p_\theta(x \mid z) = \prod_{j=1}^{784}\text{Bernoulli}\big(x_j;\, s(l_j(z))\big)$, where the logits $l(z)$ come from an MLP with parameters $\theta$. Training should maximise the log-likelihood $\log p_\theta(x) = \log\int p_\theta(x\mid z)\,p(z)\,dz$, but this integral over $z$ has no closed form.

### The ELBO

Introduce an encoder $q_\phi(z \mid x) = \mathcal{N}\big(\mu_\phi(x), \text{diag}\,\sigma^2_\phi(x)\big)$, another MLP, that guesses which $z$ could have produced $x$. Multiply and divide by it inside the integral, then apply Jensen's inequality ($\log$ is concave, so $\log\mathbb{E}[Y] \ge \mathbb{E}[\log Y]$):

$$\log p_\theta(x) = \log \mathbb{E}_{q_\phi(z\mid x)}\!\left[\frac{p_\theta(x\mid z)\,p(z)}{q_\phi(z\mid x)}\right] \;\ge\; \mathbb{E}_{q_\phi(z\mid x)}\!\left[\log\frac{p_\theta(x\mid z)\,p(z)}{q_\phi(z\mid x)}\right] = \underbrace{\mathbb{E}_{q_\phi}\big[\log p_\theta(x\mid z)\big] - \text{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big)}_{\text{ELBO}(x)}.$$

The size of the gap follows from writing $p_\theta(x\mid z)p(z) = p_\theta(z\mid x)p_\theta(x)$ inside the ELBO:

$$\log p_\theta(x) = \text{ELBO}(x) + \text{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big).$$

So maximising the ELBO over $\phi$ pushes $q$ towards the true posterior, and maximising over $\theta$ raises a lower bound on the likelihood. The loss I minimise for one image is the negative ELBO, with an optional weight $\beta$ on the KL term ($\beta = 1$ is the true bound):

$$L(x) = \underbrace{\mathbb{E}_{q_\phi}\Big[\textstyle\sum_j \ell\big(l_j(z), x_j\big)\Big]}_{\text{reconstruction}} + \beta\,\underbrace{\text{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big)}_{\text{KL}}.$$

All test numbers in this project are reported with $\beta = 1$, in nats per image, whatever $\beta$ was used for training.

### The KL term in closed form

Both distributions are diagonal Gaussians, so the KL is a sum over the $d$ dimensions. For one dimension with $q = \mathcal{N}(\mu, \sigma^2)$ and $p = \mathcal{N}(0,1)$:

$$\text{KL} = \mathbb{E}_q\big[\log q(z) - \log p(z)\big] = \mathbb{E}_q\!\left[-\tfrac12\log\sigma^2 - \frac{(z-\mu)^2}{2\sigma^2} + \frac{z^2}{2}\right] = -\tfrac12\log\sigma^2 - \tfrac12 + \tfrac12\big(\mu^2 + \sigma^2\big),$$

using $\mathbb{E}_q[(z-\mu)^2] = \sigma^2$ and $\mathbb{E}_q[z^2] = \mu^2 + \sigma^2$ (the $\log 2\pi$ terms cancel). The encoder outputs $\mu$ and $v = \log\sigma^2$ rather than $\sigma$, because $v$ can be any real number while $\sigma$ must stay positive. In these variables,

$$\text{KL} = \tfrac12\sum_{k=1}^d\big(\mu_k^2 + e^{v_k} - 1 - v_k\big), \qquad \frac{\partial\,\text{KL}}{\partial\mu_k} = \mu_k, \qquad \frac{\partial\,\text{KL}}{\partial v_k} = \tfrac12\big(e^{v_k} - 1\big).$$

Both gradients vanish exactly at $\mu = 0$, $v = 0$, which is $q = p$, where the KL is zero. A test compares the closed form with a Monte Carlo estimate from 400,000 samples.

### Why the reparameterisation trick is needed

The reconstruction term is an expectation over $q_\phi$, and the distribution itself depends on $\phi$:

$$\nabla_\phi\,\mathbb{E}_{z\sim q_\phi}\big[f(z)\big] = \nabla_\phi\int q_\phi(z)\,f(z)\,dz.$$

The gradient cannot be moved inside an average over samples of $z$, because the samples were drawn from a distribution that $\phi$ controls, and "draw a sample" is not a differentiable operation. The fix is to move the randomness into a fixed distribution. Draw $\varepsilon \sim \mathcal{N}(0, I)$, which does not depend on $\phi$, and set

$$z = \mu_\phi(x) + \sigma_\phi(x)\odot\varepsilon, \qquad \sigma = e^{v/2}.$$

This $z$ has exactly the distribution $q_\phi(z\mid x)$, and now

$$\nabla_\phi\,\mathbb{E}_{q_\phi}\big[f(z)\big] = \nabla_\phi\,\mathbb{E}_{\varepsilon}\big[f(\mu_\phi + \sigma_\phi\odot\varepsilon)\big] = \mathbb{E}_{\varepsilon}\big[\nabla_\phi f(\mu_\phi + \sigma_\phi\odot\varepsilon)\big],$$

since the expectation is now over a distribution that does not change with $\phi$. One draw of $\varepsilon$ per image gives an unbiased estimate of the gradient, and $z$ is an ordinary differentiable function of the encoder outputs. (The alternative, the score-function or REINFORCE estimator $\mathbb{E}_q[f(z)\nabla_\phi\log q_\phi(z)]$, is also unbiased but has much higher variance.)

### The gradient through the sampling step

Per dimension, $z_k = \mu_k + e^{v_k/2}\varepsilon_k$, so

$$\frac{\partial z_k}{\partial\mu_k} = 1, \qquad \frac{\partial z_k}{\partial v_k} = \tfrac12\,e^{v_k/2}\,\varepsilon_k = \tfrac12\,\sigma_k\,\varepsilon_k.$$

### The whole backward pass

For a mini-batch of $N$ images the training loss is the batch mean of $L(x)$ with one $\varepsilon$ per image. Going backwards:

1. Decoder output: $\partial L/\partial l = (s(l) - x)/N$, from §2.
2. Backpropagate through the decoder layers (§2) to get $G_z = \partial L/\partial z$, an $N \times d$ matrix.
3. Encoder outputs: the reconstruction reaches $\mu$ and $v$ only through $z$, and the KL depends on them directly, so

$$\frac{\partial L}{\partial \mu} = G_z + \frac{\beta}{N}\,\mu, \qquad \frac{\partial L}{\partial v} = G_z\odot\tfrac12\,\sigma\odot\varepsilon + \frac{\beta}{2N}\big(e^{v} - 1\big).$$

4. Stack these two $N\times d$ matrices side by side (the encoder's last layer outputs $[\mu, v]$) and backpropagate through the encoder.

Code: [`vae.py`](src/npvae/vae.py). The method `VAE.backward` is exactly these four steps.

## 4. Adam

Adam keeps exponential moving averages of each parameter's gradient $g_t$ and squared gradient, and scales each step by their ratio:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad u_t = \beta_2 u_{t-1} + (1-\beta_2)\,g_t^2, \qquad m_0 = u_0 = 0.$$

(I write $u$ for the second moment to avoid a clash with $v = \log\sigma^2$.) Because both averages start at zero they are biased towards zero early on. Unrolling the recursion, $m_t = (1-\beta_1)\sum_{i=1}^t\beta_1^{t-i}g_i$, so if the gradients have a constant mean $\mathbb{E}[g]$,

$$\mathbb{E}[m_t] = \mathbb{E}[g]\,(1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i} = \mathbb{E}[g]\,\big(1-\beta_1^t\big),$$

and similarly $\mathbb{E}[u_t] = \mathbb{E}[g^2](1-\beta_2^t)$. Dividing out these factors gives the bias-corrected estimates and the update:

$$\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat u_t = \frac{u_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \alpha\,\frac{\hat m_t}{\sqrt{\hat u_t} + \epsilon}.$$

At $t = 1$ this gives $\hat m_1 = g_1$ and $\hat u_1 = g_1^2$, so every parameter moves by almost exactly $\alpha$ in the direction of $-\text{sign}(g_1)$. Without the correction the first step would be $\alpha\,(0.1\,g_1)/(\sqrt{0.001}\,|g_1|) \approx 3.2\,\alpha$ per parameter with the default $\beta_1 = 0.9$, $\beta_2 = 0.999$. I use $\alpha = 10^{-3}$ and $\epsilon = 10^{-8}$. A test checks the first and second steps against these formulas by hand.

Code: [`optim.py`](src/npvae/optim.py).

## 5. Data, model and training

* **Data.** MNIST from Hugging Face ([`ylecun/mnist`](https://huggingface.co/datasets/ylecun/mnist)), downloaded by [`fetch_data.py`](scripts/fetch_data.py). I train on the first 50,000 training images, use the last 10,000 for validation (every choice in [EVALS.md](EVALS.md) was made on these), and keep the official 10,000 test images for the final numbers.
* **Binarisation.** The Bernoulli decoder needs pixels in $\{0,1\}$, so each pixel is set to 1 with probability equal to its grey level. The training set is re-binarised every epoch (this acts as data augmentation and reduced overfitting, see [EVALS.md](EVALS.md)). The validation and test sets are binarised once with fixed seeds, so every model is scored on the same bits.
* **Architecture.** Encoder 784 → 400 (ReLU) → $2d$ outputs ($\mu$ and $\log\sigma^2$). Decoder $d$ → 400 (ReLU) → 784 logits. For $d = 20$ that is 652,824 parameters. Weights and biases start from $U(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$, the same scheme as PyTorch's `nn.Linear`.
* **Training.** Adam with $\alpha = 10^{-3}$, mini-batches of 128, 30 epochs, float32, one draw of $\varepsilon$ per image per step. All seeds are fixed. BLAS runs single-threaded, which makes runs bit-for-bit reproducible: rerunning a configuration gives exactly the same numbers.
* **Evaluation.** The negative ELBO with $\beta = 1$ on the test set, in nats per image. The KL term is exact; the reconstruction term is averaged over 10 draws of $\varepsilon$ per image.

Code: [`data.py`](src/npvae/data.py), [`train.py`](src/npvae/train.py), [`train_vae.py`](scripts/train_vae.py).

## 6. Results

### Main model, latent dimension 20

| Model | Test −ELBO (nats) | Reconstruction | KL | Active units |
|---|---:|---:|---:|---:|
| NumPy VAE, $d = 20$ (main) | **99.75 ± 0.25** | 72.29 | 27.45 | 20 / 20 |
| PyTorch, same settings, own initialisation and seed | 99.71 ± 0.25 | 72.62 | 27.09 | – |
| NumPy VAE, $d = 2$ | 150.22 ± 0.49 | 144.10 | 6.12 | 2 / 2 |

(± is one standard error over the 10,000 test images.) For scale, a model with no latent variable that predicts one fixed probability per pixel needs 205.72 nats. Published numbers for similar VAEs on binarised MNIST are in the same region, but they are not directly comparable: they use different binarisations, model sizes and training lengths, and often report a tighter importance-weighted bound.

![Training curves](figures/training_curves.png)

The validation negative ELBO is still falling slowly after 30 epochs, and the gap between training and validation stays below one nat. The dotted lines are the same model trained on one fixed binarisation of the training set (v2 in [EVALS.md](EVALS.md)): there the gap opens to about two nats, which is why I re-binarise every epoch. On the right, the KL term rises during the first few epochs as the encoder learns to put information into $z$, and then stays near 27 nats while the reconstruction term keeps improving.

**Reconstructions.** With 20 latent dimensions the reconstructions keep the identity, slant and thickness of each digit, and smooth away the pixel noise from binarisation. With only 2 dimensions the model keeps the rough shape but confuses similar digits: in this sample, both 4s come back as 9s and the 5s as a 9 and a 3.

![Reconstructions](figures/reconstructions.png)

**New digits.** Decoding $z \sim \mathcal{N}(0, I)$ gives new images. Most are recognisable digits; some are blends of two classes or broken strokes, from regions of latent space that no training image maps to. The images show Bernoulli means $s(l)$, not binary samples.

![Samples from the prior](figures/samples.png)

**The 2-D latent space** (top of this page). The model never sees labels, yet the test digits form clear clusters by class. Zeros, ones, sixes and twos are well separated, while 4, 7 and 9 overlap heavily, as do 3, 5 and 8, the same groups that the 2-D reconstructions confuse. The decoded grid shows how the digit morphs continuously as $z$ moves: zeros on the left, ones on the right, and 6, 2, 3, 8, 9 and 7 in between, in the same arrangement as the clusters on the left.

**Interpolation.** Decoding points on the straight line between the encoder means of two test digits gives a smooth path between them. The 3-to-8 and 1-to-7 paths look like plausible digits at every step. The 0-to-6 path goes through faint, broken images in the middle, which suggests the region between those two clusters is not well covered by the encoder.

![Latent interpolation](figures/interpolation.png)

### Latent size, β, collapse and warm-up

All of these runs use the main settings with one thing changed, and all are scored by the true negative ELBO ($\beta = 1$) on the test set. The full table and discussion are in [EVALS.md](EVALS.md).

| Run | Test −ELBO (nats) | Recon | KL | Active units |
|---|---:|---:|---:|---:|
| $d = 2$ | 150.22 ± 0.49 | 144.10 | 6.12 | 2 / 2 |
| $d = 10$ | 105.23 ± 0.31 | 86.28 | 18.95 | 10 / 10 |
| $d = 20$ (main) | 99.75 ± 0.25 | 72.29 | 27.45 | 20 / 20 |
| $d = 50$ | 99.03 ± 0.24 | 69.48 | 29.56 | 32 / 50 |
| $\beta = 0.5$ | 102.53 ± 0.25 | 65.94 | 36.59 | 20 / 20 |
| $\beta = 2$ | 103.14 ± 0.27 | 85.50 | 17.64 | 18 / 20 |
| $\beta = 4$ | 116.01 ± 0.31 | 106.07 | 9.94 | 12 / 20 |
| $\beta = 8$ | 139.79 ± 0.38 | 134.99 | 4.79 | 7 / 20 |
| $\beta = 8$ + warm-up | 138.56 ± 0.37 | 133.42 | 5.14 | 9 / 20 |
| $d = 50$ + warm-up | 100.79 ± 0.24 | 68.31 | 32.48 | 41 / 50 |
| strong decoder, $d = 20$ | 91.63 ± 0.22 | 75.69 | 15.94 | 19 / 20 |
| strong decoder, $d = 50$ | 91.72 ± 0.22 | 76.32 | 15.40 | 20 / 50 |
| strong decoder, $d = 50$ + warm-up | 92.89 ± 0.22 | 76.56 | 16.33 | 27 / 50 |

More latent dimensions help up to about 20; beyond that the model leaves the extra units unused. $\beta = 1$ has the best test ELBO, as it should, since it is the only setting that trains on the quantity being measured. Other values of $\beta$ move the model along a trade-off: lower $\beta$ buys better reconstructions with a larger KL, higher $\beta$ the reverse. Both sweeps fall on roughly one curve:

![Reconstruction against KL](figures/rate_distortion.png)

A **unit is active** if its posterior mean varies across images, $\text{Var}_x\big(\mathbb{E}[z_u\mid x]\big) > 0.01$. An inactive unit has $q(z_u \mid x) \approx p(z_u)$ for every $x$: it costs no KL and carries no information. This is **posterior collapse**, and these runs produce it in two ways.

* **Large β.** The KL term costs $\beta$ times as much, so the cheapest solution switches units off. Here collapse is what the objective asks for, and KL warm-up (ramping $\beta$ from 0 over the first 10 epochs) only delays it: once $\beta$ reaches 8 the units switch off again.
* **A strong decoder.** I added a masked linear map from the image to the decoder logits, $l = \text{MLP}(z) + x\,(W \odot M)$ with $M$ strictly upper triangular, so pixel $j$ can also use pixels $1, \dots, j-1$. This is a valid likelihood, $p(x\mid z) = \prod_j p(x_j \mid x_{<j}, z)$, and it improves the ELBO by 8 nats, but the decoder can now explain much of each image without $z$. The KL falls from 27.5 to 15.9 nats, and with 50 latent dimensions 30 units switch off. I read this case as partly an accident of training: early on, the KL penalty pushes units to the prior before the decoder has learned to use them. Warm-up removes that early pressure and keeps more units alive (27 instead of 20 of 50), at a cost of about 1 nat of ELBO after 30 epochs.

![Posterior collapse and warm-up](figures/collapse.png)

*Left: the KL term during training, $d = 20$ (warm-up runs dashed). Middle: fraction of latent units active. Right: how much each unit's posterior mean varies across test images, sorted; units below the dotted line are inactive.*

The decoder here was not strong enough for complete collapse, where every unit switches off; see [EVALS.md](EVALS.md) for what I would try next.

### A learning rate that is too high

With lr = 10⁻² training is faster for the first few hundred steps and then levels off higher. With lr = 10⁻¹ the very first Adam step throws the weights far away: thanks to bias correction every weight moves by about 0.1 (§4), while the first-layer weights start no larger than $1/\sqrt{784} \approx 0.036$. The loss reaches 253,246 nats on step 2. The run never produces a NaN, but it never recovers either. The model ends with no active units and a reconstruction cost of 206.11 nats, almost exactly the 205.72 of a model that predicts one fixed probability per pixel.

![Learning rate too high](figures/divergence.png)

## 7. What I checked

### Gradient checks

Every hand-derived gradient is compared with a central difference, $\big(f(\theta + h e_i) - f(\theta - h e_i)\big)/2h$, in float64. A layer on its own is tested through the scalar $f = \sum R \odot \text{layer}(X)$ with a fixed random matrix $R$, so the upstream gradient is dense and generic. The full VAE loss is tested with $\varepsilon$ held fixed, which makes it an ordinary deterministic function of the weights. The error for one parameter tensor is

$$\text{rel. error} = \frac{\lVert g_{\text{analytic}} - g_{\text{numeric}}\rVert_2}{\max\big(\lVert g_{\text{analytic}}\rVert_2,\, \lVert g_{\text{numeric}}\rVert_2\big)}.$$

| Check | $h$ | Tensors | Entries checked | Max relative error | Max absolute error |
|---|---:|---:|---:|---:|---:|
| Dense layer (input, $W$, $b$) | 1e-5 | 3 | 82 | 5.1e-11 | 9.2e-11 |
| Masked dense layer (strong decoder) | 1e-5 | 2 | 91 | 3.9e-11 | 1.7e-10 |
| ReLU | 1e-5 | 1 | 42 | 1.4e-11 | 2.2e-11 |
| Sigmoid | 1e-5 | 1 | 42 | 5.5e-11 | 1.1e-11 |
| BCE with logits | 1e-5 | 1 | 54 | 5.0e-10 | 6.5e-10 |
| Softmax cross-entropy | 1e-5 | 1 | 60 | 2.6e-10 | 3.2e-11 |
| Gaussian KL ($\mu$, $\log\sigma^2$) | 1e-5 | 2 | 48 | 1.4e-10 | 3.3e-10 |
| Reparameterisation $z = \mu + \sigma\odot\varepsilon$ | 1e-5 | 2 | 48 | 8.3e-11 | 4.4e-11 |
| MLP classifier loss, all parameters | 1e-5 | 6 | 181 | 3.0e-09 | 4.3e-11 |
| Small VAE, $\beta = 1$, every entry | 1e-5 | 12 | 526 | 4.0e-09 | 1.8e-10 |
| Small VAE, $\beta = 2$, strong decoder, every entry | 1e-5 | 13 | 592 | 2.0e-09 | 1.6e-10 |
| Full-size MNIST VAE, 50 random entries per tensor | 1e-4 | 8 | 390 | 2.1e-08 | 2.0e-09 |
| Full-size MNIST VAE, strong decoder | 1e-4 | 9 | 440 | 1.6e-08 | 2.0e-09 |

All 61 tensors are below the 10⁻⁷ target. Full table: [`gradcheck.md`](results/gradcheck.md), per tensor: [`gradcheck.csv`](results/gradcheck.csv).

![Gradient check results](figures/gradcheck.png)

**Choosing $h$.** The error of a central difference has two parts: truncation, of order $h^2 f'''$, which shrinks with $h$, and round-off, of order $\epsilon_{\text{mach}}|f|/h$, which grows as $h$ shrinks. The right panel shows the resulting V shape for the small VAE, with its minimum at $h = 10^{-5}$. For $h \ge 10^{-4}$ the worst tensor jumps to about 10⁻³. That is not truncation: I traced it to one ReLU input of $8.4\times10^{-5}$, so a step of $10^{-4}$ crosses the kink, where the function is not differentiable. The full-size network is a different case. Its loss is about 550 nats per image instead of about 10, so the round-off floor is roughly 50 times higher. At $h = 10^{-5}$ its errors are 1.4–2.0 × 10⁻⁷ with absolute errors of 1.1 × 10⁻⁸, which matches $\epsilon_{\text{mach}}\cdot 550/10^{-5} \approx 1.2\times10^{-8}$. I therefore use $h = 10^{-4}$ for it; both sets of rows are saved in the results.

### Cross-check against PyTorch

[`torch_crosscheck.py`](scripts/torch_crosscheck.py) builds the same network in PyTorch, copies my initial weights into it, and trains both models side by side for 1,000 steps on the same mini-batches with the same $\varepsilon$ draws, using `torch.optim.Adam` against my Adam.

| | float64 | float32 |
|---|---:|---:|
| Gradient difference at step 0 (max abs.) | 4.4e-16 | 1.7e-03 (one ReLU flip, see below) |
| Loss difference, first 100 steps (max abs.) | 1.1e-13 | 6.1e-05 |
| Loss difference, first 100 steps (max rel.) | 2.2e-16 | 2.0e-07 |
| Loss difference, all 1,000 steps (max abs.) | 1.1e-13 | 0.54 |
| Parameter difference after 1,000 steps (max abs.) | 4.0e-14 | 0.28 |

In float64 the two implementations agree to machine precision for the whole run: the largest relative difference in the loss is 4 × 10⁻¹⁶. In float32 they agree to the last bit or two for the first hundred steps and then drift apart. The cause is visible at step 0: one hidden unit's input is within 2.3 × 10⁻⁹ of zero, and NumPy and PyTorch round it to opposite signs, so the unit is off in one framework and on in the other. That changes one column of the first-layer gradient. After that, ordinary rounding differences grow during training, as they would between any two float32 implementations that sum in a different order. Over the last 100 steps the losses differ by a median of 0.14%. This is why the exact comparison is done in float64.

The looser check is an ordinary PyTorch run with PyTorch's own initialisation, seed, shuffling and noise, trained with the same settings for 30 epochs. Its test negative ELBO is **99.71 ± 0.25** nats against **99.75 ± 0.25** for my NumPy model, a difference well inside the noise (right panel below).

![PyTorch cross-check](figures/torch_crosscheck.png)

### Tests

`pytest` runs 49 tests in about 10 seconds, independently of the trained models and of the downloaded data:

| Check | How |
|---|---|
| Layer and loss gradients | Every layer type and loss term against central differences, several seeds. |
| Full VAE gradients | Small VAEs with $\beta = 1$ (three seeds), and with the strong decoder at $\beta = 0.5$ and $\beta = 4$. |
| KL formula | Closed form against a Monte Carlo estimate of $\mathbb{E}_q[\log q - \log p]$ with 400,000 samples, within 4 standard errors. |
| Adam | First and second steps against hand calculation; convergence on an ill-conditioned quadratic (condition number 10⁴); 500 steps against `torch.optim.Adam` to 10⁻¹². |
| PyTorch match | Loss and all gradients at initialisation to 10⁻¹⁰ relative; 50 lockstep training steps to 10⁻⁹. |
| Shapes and plumbing | Output shapes, parameter count, $\text{loss} = \text{recon} + \beta\,\text{KL}$, $\varepsilon = 0$ decodes $\mu$, the masked layer is truly autoregressive and its masked weights never move. |
| Numerics | BCE with logits of ±800 stays finite; sigmoid at ±1000. |
| Reproducibility | Two training runs with the same seeds give bit-identical weights; chunked binarisation gives the same bits as one big draw. |

The classifier in [`train_classifier.py`](scripts/train_classifier.py) was the first end-to-end test of the core: an MLP 784-256-128-10 built from the same layers and Adam reaches **97.92%** test accuracy after 10 epochs (97.95% on validation).

## 8. Limitations and next steps

* **The ELBO is only a bound.** I report $-\text{ELBO}$, which overstates $-\log p(x)$ by the gap $\text{KL}(q\,\|\,p(z\mid x))$. An importance-weighted estimate with a few thousand samples per image (Burda et al., 2016) would give a tighter number and show how large that gap is.
* **One seed per configuration.** The standard errors cover test-set noise only. Differences of a nat or so between runs could change with another seed.
* **A small, plain model.** One hidden layer of 400 units and a factorised Bernoulli decoder. A two-layer network did 2.1 nats better on validation (see [EVALS.md](EVALS.md)) but took 1.8 times as long per epoch, and I kept the smaller one so that every experiment could run on a CPU in minutes. Convolutional layers would do much better on images.
* **Blurry samples.** Many samples from the prior are not clean digits. This is typical for a VAE with a factorised decoder: it puts mass in regions of latent space that no training image maps to, and the pictures show Bernoulli means, which average over pixel noise.
* **The strong decoder did not fully collapse the posterior.** It switched off up to 30 of 50 units but never all of them. A masked linear map is a weak autoregressive model; a non-linear one such as MADE or PixelCNN would show complete collapse more clearly, and would let me test free bits as a second fix.
* **No convergence to a strict tolerance.** All runs stop after a fixed 30 epochs. The validation curves are still falling slowly at that point, so longer training would lower every number a little.
* **CPU only.** Runs were timed on a shared laptop, so the times in `results/runs/*.json` include waiting for other processes.

## 9. Running the code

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

`./run_all.sh` (or `make all`) runs everything in order and prints how long each step took. All the training in this repository together took about 190 core-minutes on an Apple M4 (CPU only, one BLAS thread per process), measured while the machine was also busy with other work. The version-history runs from EVALS.md are rerun with `./run_all.sh --with-history`.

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
* Y. Burda, R. Grosse and R. Salakhutdinov (2016). *Importance Weighted Autoencoders.* ICLR.
* S. R. Bowman et al. (2016). *Generating Sentences from a Continuous Space.* CoNLL.
* C. K. Sønderby et al. (2016). *Ladder Variational Autoencoders.* NeurIPS.
* I. Higgins et al. (2017). *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR.
* H. Larochelle and I. Murray (2011). *The Neural Autoregressive Distribution Estimator.* AISTATS.
