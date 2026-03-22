import numpy as np

def sigmoid(x):
    return 1.0/(1.0 + np.exp(-np.clip(x, -500, 500)))

def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e/e.sum(axis=1, keepdims=True)

def sample_bernoulli(probs):
    return (np.random.rand(*probs.shape) < probs).astype(float)

def cross_entropy(y_pred, y_true):
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-8), axis=1))