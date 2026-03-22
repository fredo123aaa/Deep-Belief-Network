import numpy as np
import matplotlib.pyplot as plt
from utils import sigmoid

class DBN:
    def __init__(self, n_visible, n_hidden):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.w = np.random.randn(n_visible, n_hidden) * 0.01
        self.a = np.zeros((1, n_visible))
        self.b = np.zeros((1, n_hidden))
    

def entree_sortie(RBM, v):
    return sigmoid(v @ RBM.W + RBM.b)
    
def sortie_entree(RBM, h):
    return sigmoid(h @ RBM.W.T + RBM.a)
    
def train