import numpy as np

def sigmoid(x):
    """
    sigmoid function
    """
    return 1.0/(1.0 + np.exp(-np.clip(x, -500, 500)))

def softmax(x):
    """
    Row-wise softmax
    """
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e/e.sum(axis=1, keepdims=True)

def sample_bernoulli(probs):
    return (np.random.rand(*probs.shape) < probs).astype(float)