| Check | h | Tensors | Entries checked | Max relative error | Max absolute error |
|---|---:|---:|---:|---:|---:|
| Dense | 1e-05 | 3 | 82 | 5.1e-11 | 9.2e-11 |
| MaskedDense | 1e-05 | 2 | 91 | 3.9e-11 | 1.7e-10 |
| ReLU | 1e-05 | 1 | 42 | 1.4e-11 | 2.2e-11 |
| Sigmoid | 1e-05 | 1 | 42 | 5.5e-11 | 1.1e-11 |
| BCE with logits | 1e-05 | 1 | 54 | 5.0e-10 | 6.5e-10 |
| Softmax cross-entropy | 1e-05 | 1 | 60 | 2.6e-10 | 3.2e-11 |
| Gaussian KL | 1e-05 | 2 | 48 | 1.4e-10 | 3.3e-10 |
| Reparameterisation z = mu + sigma*eps | 1e-05 | 2 | 48 | 8.3e-11 | 4.4e-11 |
| MLP classifier loss | 1e-05 | 6 | 181 | 3.0e-09 | 4.3e-11 |
| Small VAE, beta = 1 | 1e-05 | 12 | 526 | 4.0e-09 | 1.8e-10 |
| Small VAE, beta = 2 (strong decoder) | 1e-05 | 13 | 592 | 2.0e-09 | 1.6e-10 |
| Full-size MNIST VAE | 1e-04 | 8 | 390 | 2.1e-08 | 2.0e-09 |
| Full-size MNIST VAE (strong decoder) | 1e-04 | 9 | 440 | 1.6e-08 | 2.0e-09 |
| Full-size MNIST VAE | 1e-05 | 8 | 390 | 2.0e-07 | 1.1e-08 |
| Full-size MNIST VAE (strong decoder) | 1e-05 | 9 | 440 | 1.4e-07 | 1.1e-08 |
