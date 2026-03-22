import numpy as np
import matplotlib.pyplot as plt
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils import sigmoid, sample_bernoulli
from load_data import lire_alpha_digit

#Building an object RBM, we could also use an array but we consider this a more organized approach
#We are using its __init__ as a little replacement of init_RBM
class RBM:
    def __init__(self, n_visible, n_hidden):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.w = np.random.randn(n_visible, n_hidden) * 0.01
        self.a = np.zeros((1, n_visible))
        self.b = np.zeros((1, n_hidden))
    

def entree_sortie_RBM(rbm, v):
    return sigmoid(v @ rbm.w + rbm.b)
    
def sortie_entree_RBM(rbm, h):
    return sigmoid(h @ rbm.w.T + rbm.a)
    
def train_RBM(rbm, X, epochs=100, lr=0.1, batch_size=10, verbose=True):
    n_samples = X.shape[0]
    errors = []

    for epoch in range(epochs + 1):
        idx = np.random.permutation(n_samples)
        x_shuffled = X[idx]

        epoch_error = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            v0 = x_shuffled[start: start + batch_size]
            B = v0.shape[0]

            ph0 = entree_sortie_RBM(rbm, v0)
            
            h0 = sample_bernoulli(ph0)

            pv1 = sortie_entree_RBM(rbm, h0)

            v1 = sample_bernoulli(pv1)

            ph1 = entree_sortie_RBM(rbm, v1)

            rbm.w += lr * (v0.T @ ph0 - v1.T @ ph1) / B
            rbm.a += lr * np.mean(v0-v1, axis=0, keepdims=True)
            rbm.b += lr * np.mean(ph0-ph1, axis=0, keepdims=True)

            epoch_error += np.mean((v0-pv1) ** 2)
            n_batches += 1

        mean_error = epoch_error / n_batches
        errors.append(mean_error)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"Epoch {epoch:3d}/{epochs} - MSE of the reconstruction: {mean_error:5f}")

    rbm.errors = errors
    return rbm

def generer_image_RBM(rbm, n_gibbs=1000, n_images=10, img_shape=(20,16)):
    n_visible = rbm.w.shape[0]

    v = sample_bernoulli(0.5 * np.ones((n_images, n_visible)))

    for _ in range(n_gibbs):
        ph = entree_sortie_RBM(rbm, v)
        h = sample_bernoulli(ph)
        pv = sortie_entree_RBM(rbm, h)
        v = sample_bernoulli(pv)

    fig, axes = plt.subplots(1, n_images, figsize=(n_images * 1.5, 2))
    for i, ax in enumerate(axes):
        ax.imshow(v[i].reshape(img_shape), cmap="gray", interpolation="nearest")
        ax.axis("off")

    plt.suptitle(f"Generated images ({n_gibbs} Gibbs steps)", fontsize=10)
    plt.tight_layout()
    plt.show()

    return v

if __name__ == "__main__":
    DATASET_INDEX = 0

    N_GIBBS = 10

    N_EPOCHS = 100 # I prefer 200
    L_RATE = 0.1

    X = lire_alpha_digit(DATASET_INDEX)
    print(X.shape)
    print(X.min())
    print(X.max())
    print(X.mean())

    plt.imshow(X[0].reshape(20, 16), cmap="gray")
    plt.show()
    
    rbm = RBM(X.shape[1], 200)
    train_RBM(rbm, X, epochs=N_EPOCHS, lr=L_RATE)
    
    generated = generer_image_RBM(rbm, n_images=10,n_gibbs= N_GIBBS,
                                  img_shape=(20, 16))