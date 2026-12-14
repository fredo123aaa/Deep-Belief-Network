import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from pathlib import Path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from utils import sigmoid, softmax, sample_bernoulli, cross_entropy
from models.principal_RBM_alpha import RBM, entree_sortie_RBM, sortie_entree_RBM
from models.principal_DBN_alpha import init_DBN, train_DBN

def init_DNN(layer_sizes):
    return init_DBN(layer_sizes)

def pretrain_DNN(dnn, X, epochs = 100, lr=0.1, batch_size=10, verbose=True):
    train_DBN(dnn[:-1], X, epochs=epochs, lr=lr,
              batch_size=batch_size, verbose=verbose)
    return dnn

def calcul_softmax(rbm, x):
    return softmax(x @ rbm.w + rbm.b)

def entree_sortie_reseau(dnn, X):
    layers = [X]
    current = X

    for rbm in dnn[:-1]:
        current = entree_sortie_RBM(rbm, current)
        layers.append(current)

    probs = calcul_softmax(dnn[-1], current)
    layers.append(probs)

    return layers

def retropropagation(dnn, X, Y, epochs=100, lr=0.1, batch_size=10):
    n_samples = X.shape[0]
    losses = []
    
    for epoch in range(1, epochs + 1):
        idx = np.random.permutation(n_samples)
        X_shuffled = X[idx]
        Y_shuffled = Y[idx]

        for start in range(0, n_samples, batch_size):
            x_batch = X_shuffled[start : start + batch_size]
            y_batch = Y_shuffled[start : start + batch_size]
            B = x_batch.shape[0]

            layers = entree_sortie_reseau(dnn, x_batch)

            delta = layers[-1] - y_batch

            gradients = [None] * len(dnn)
            for k in range(len(dnn) - 1, -1, -1):
                x_k = layers[k]

                dW = x_k.T @ delta / B
                db = np.mean(delta, axis=0, keepdims=True)
                gradients[k] = (dW, db)

                if k > 0:
                    delta = (delta @ dnn[k].w.T) * layers[k] * (1 - layers[k])

            # Every gradient uses the parameters from the same forward pass.
            # RBM visible biases are not part of this discriminative network.
            for layer, (dW, db) in zip(dnn, gradients):
                layer.w -= lr * dW
                layer.b -= lr * db

        all_layers = entree_sortie_reseau(dnn, X)
        loss = cross_entropy(all_layers[-1], Y)
        losses.append(loss)

        print(f"Epoch {epoch:3d}/{epochs} - cross-entropy: {loss:.5f}")

    return dnn, losses

def test_DNN(dnn, X, Y):
    layers = entree_sortie_reseau(dnn, X)
    probs = layers[-1]

    predicted = np.argmax(probs, axis=1)
    true_labels = np.argmax(Y, axis=1)

    error_rate = np.mean(predicted != true_labels)

    return error_rate

def load_mnist(path=None, n_train=None, binarize=True):

    path = Path(path) if path is not None else Path(__file__).resolve().parents[1] / "mnist.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See README.md for dataset setup.")
    data = np.load(path)
    X_train = data["x_train"].reshape(-1, 784).astype(float)
    X_test  = data["x_test"].reshape(-1, 784).astype(float)
    y_train = data["y_train"]
    y_test  = data["y_test"]

    if binarize:
        X_train = (X_train >= 127).astype(float)
        X_test  = (X_test  >= 127).astype(float)

    n_classes = 10
    Y_train = np.zeros((len(y_train), n_classes))
    Y_train[np.arange(len(y_train)), y_train] = 1
 
    Y_test = np.zeros((len(y_test), n_classes))
    Y_test[np.arange(len(y_test)), y_test] = 1

    if n_train is not None:
        X_train = X_train[:n_train]
        Y_train = Y_train[:n_train]

    return X_train, Y_train, X_test, Y_test

#Additional function just for personal testing
def run_experiment(layer_sizes, X_tr, Y_tr, X_test, Y_test,
                   epochs_rbm=100, epochs_bp=200, lr=0.1, batch_size=10):
    np.random.seed(42)
    dnn_pre = init_DNN(layer_sizes)
    np.random.seed(42)
    dnn_rnd = init_DNN(layer_sizes)

    pretrain_DNN(dnn_pre, X_tr, epochs=epochs_rbm,
                 lr=lr, batch_size=batch_size, verbose=False)

    dnn_pre, losses_pre = retropropagation(
        dnn_pre, X_tr, Y_tr, epochs=epochs_bp,
        lr=lr, batch_size=batch_size)

    dnn_rnd, losses_rnd = retropropagation(
        dnn_rnd, X_tr, Y_tr, epochs=epochs_bp,
        lr=lr, batch_size=batch_size)

    err_pre = test_DNN(dnn_pre, X_test, Y_test)
    err_rnd = test_DNN(dnn_rnd, X_test, Y_test)

    return err_pre, err_rnd, losses_pre, losses_rnd


if __name__ == "__main__":
    LAYER_SIZES  = [784, 200, 200, 10]
    N_TRAIN = None
    EPOCHS_RBM = 100
    EPOCHS_BP = 200
    LR = 0.1
    BATCH_SIZE = 10

    X_train, Y_train, X_test, Y_test = load_mnist(n_train=N_TRAIN)

    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")
    
    np.random.seed(42)
    dnn_pretrained = init_DNN(LAYER_SIZES)

    np.random.seed(42)
    dnn_random = init_DNN(LAYER_SIZES)
    
    #pretraining DNN 1 (unsupervised)
    print("\nPre-training DNN 1 (unsupervised) ...")
    pretrain_DNN(dnn_pretrained, X_train, epochs=EPOCHS_RBM,
                 lr=LR, batch_size=BATCH_SIZE)

    #Supervised finetuning in both DNN 1 (pre_trained + backprop)
    print("\nFine-tuning DNN 1 (pre-trained + backprop) ...")
    dnn_pretrained, losses_pretrained = retropropagation(
        dnn_pretrained, X_train, Y_train,
        epochs=EPOCHS_BP, lr=LR, batch_size=BATCH_SIZE)
    
    print("\nTraining DNN 2 (random init + backprop only) ...")
    dnn_random, losses_random = retropropagation(
        dnn_random, X_train, Y_train,
        epochs=EPOCHS_BP, lr=LR, batch_size=BATCH_SIZE)
    
    print ("\nResults:")
    err_pretrained_train = test_DNN(dnn_pretrained, X_train, Y_train)
    err_pretrained_test  = test_DNN(dnn_pretrained, X_test,  Y_test)
    err_random_train     = test_DNN(dnn_random,     X_train, Y_train)
    err_random_test      = test_DNN(dnn_random,     X_test,  Y_test)

    print(f"Pre-trained DNN  —  train error: {err_pretrained_train:.4f}  "
          f"test error: {err_pretrained_test:.4f}")
    print(f"Random init DNN  —  train error: {err_random_train:.4f}  "
          f"test error: {err_random_test:.4f}")
    
    plt.figure(figsize=(8, 4))
    plt.plot(losses_pretrained, label="Pre-trained + backprop")
    plt.plot(losses_random,     label="Random init + backprop")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Supervised training — cross-entropy")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\nOutput probabilities on 5 test samples:")
    layers = entree_sortie_reseau(dnn_pretrained, X_test[:5])
    probs  = layers[-1]
    for i in range(5):
        true_label = np.argmax(Y_test[i])
        pred_label = np.argmax(probs[i])
        print(f"  Sample {i}  true: {true_label}  "
              f"pred: {pred_label}  "
              f"confidence: {probs[i][pred_label]:.3f}")
