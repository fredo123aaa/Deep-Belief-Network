import numpy as np
import matplotlib.pyplot as plt
from utils import sigmoid, sample_bernoulli

class RBM:
    def __init__(self, n_visible, n_hidden):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.w = np.random.randn(n_visible, n_hidden) * 0.01
        self.a = np.zeros((1, n_visible))
        self.b = np.zeros((1, n_hidden))
    

def entree_sortie_RBM(rbm, v):
    return sigmoid(v @ rbm.W + rbm.b)
    
def sortie_entree_RBM(rbm, h):
    return sigmoid(h @ rbm.W.T + rbm.a)
    
def train(rbm, X, epochs=100, lr=0.1, batch_size=128, verbose=True):
    n_samples = X.shape[0]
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

            ph1 = sortie_entree_RBM(rbm, v1)

    return rbm