"""npvae: a variational autoencoder written from scratch in NumPy.

Modules
-------
layers      dense, masked dense, ReLU and sigmoid layers with hand-written backward passes
losses      Bernoulli (BCE-with-logits), softmax cross-entropy and Gaussian KL terms
optim       Adam with bias correction
vae         the VAE: encoder, reparameterisation, decoder, loss and gradients
gradcheck   central-difference gradient checking
data        MNIST loading, train/validation split and binarisation
train       training loops for the classifier and the VAE
metrics     evaluation: negative ELBO, active units
"""

__version__ = "1.0.0"
