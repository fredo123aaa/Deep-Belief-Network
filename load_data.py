import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def lire_alpha_digit(c, path=None):
    path = Path(path) if path is not None else Path(__file__).parent / 'binaryalphadigs.mat'
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See README.md for dataset setup.")
    mat = sio.loadmat(path)
    data = mat['dat']
    if isinstance(c, int):#We made this to generalize the input of 
        c = [c]
    
    images = []
    for idx in c:
        for i in range(len(data[idx])):
            images.append(data[idx][i].flatten())
    
    return np.array(images, dtype=float)
       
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
