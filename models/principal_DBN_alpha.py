import numpy as np
import matplotlib.pyplot as plt
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from utils import sigmoid, sample_bernoulli
from load_data import lire_alpha_digit
from models.principal_RBM_alpha import RBM, entree_sortie_RBM, sortie_entree_RBM, train_RBM

def init_DBN(layer_sizes):
    dbn = []
    for i in range(len(layer_sizes) - 1):
        rbm = RBM(layer_sizes[i], layer_sizes[i+1])
        dbn.append(rbm)
    return dbn

def train_DBN(dbn, X, epochs=100, lr=0.1, batch_size=10, verbose=True):
    
    h_input = X

    for i, rbm in enumerate(dbn):
        if verbose:
            print(f"\nTraining RBM layer {i+1}/{len(dbn)}"
                  f"({rbm.n_visible} -> {rbm.n_hidden}) ...")
        
        train_RBM(rbm, h_input, epochs=epochs, lr=lr,
            batch_size=batch_size, verbose=verbose)

        #For this part we prefered to use probabilities instead of a sample, for a more stable training
        h_input = entree_sortie_RBM(rbm, h_input)

    return dbn

def generer_image_DBN(dbn, n_gibbs=1000, n_images=10, img_shape=(20,16)):
    top_rbm = dbn[-1]
    n_top_visible = top_rbm.n_visible

    v_top = sample_bernoulli(0.5 * np.ones((n_images, n_top_visible)))

    for _ in range(n_gibbs):
        ph = entree_sortie_RBM(top_rbm, v_top)
        h = sample_bernoulli(ph)
        pv = sortie_entree_RBM(top_rbm, h)
        v_top = sample_bernoulli(pv)

    v = v_top
    for rbm in reversed(dbn[:-1]):
        pv = sortie_entree_RBM(rbm, v)
        v = sample_bernoulli(pv)

    #Display

    fig, axes = plt.subplots(1, n_images, figsize=(n_images * 1.5, 2))
    for i, ax in enumerate(axes):
        ax.imshow(v[i].reshape(img_shape), cmap="gray", interpolation="nearest")
        ax.axis("off")
 
    plt.suptitle(f"DBN generated images ({n_gibbs} Gibbs steps, "
                 f"{len(dbn)} layers)", fontsize=10)
    plt.tight_layout()
    plt.show()
 
    return v

if __name__ == "__main__":
    X_INDEX = 15
    LAYER_SIZES = [320, 200, 100]
    EPOCHS = 100
    LR = 0.1
    BATCH_SIZE = 5
    N_GIBBS = 100

    X = lire_alpha_digit(X_INDEX)

    dbn = init_DBN(LAYER_SIZES)

    print(f"\nTraining DBN with layers: {LAYER_SIZES}")
    dbn = init_DBN(LAYER_SIZES)

    dbn = train_DBN(dbn, X, epochs=EPOCHS, lr=LR,
                    batch_size=BATCH_SIZE, verbose=True)

    generated = generer_image_DBN(dbn, n_gibbs=N_GIBBS,
                                  n_images=10)