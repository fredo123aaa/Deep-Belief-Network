import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

mat = sio.loadmat('binaryalphadigs.mat')

def lire_alpha_digit(c):
    mat = sio.loadmat('binaryalphadigs.mat')
    data = mat['dat'][c]
    samples = np.array([data[i] for i in range(len(data))])
    print(samples.shape)
    X = samples.reshape(-1, 20*16)
    print(X.shape)
    return X
       
if __name__ == "__main__":
    index = 15
    X = lire_alpha_digit(index)
    n = len(X)
    fig, axes = plt.subplots(3, n//3, figsize=(40, 9))
    for i, ax in enumerate (axes.flatten()):
        ax.imshow(X[i].reshape(20, 16), cmap='binary')
        ax.axis('off')
        ax.set_title(f'Sample {i}')
    plt.suptitle(f"Binary Alpha Digs dataset for the index {index}")
    plt.tight_layout()
    plt.show()
