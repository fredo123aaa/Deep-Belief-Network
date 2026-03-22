import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time
import sys
import os

sys.path.append(os.path.dirname(__file__))

from utils import sigmoid, sample_bernoulli
from load_data import lire_alpha_digit
from models.principal_RBM_alpha import RBM, entree_sortie_RBM, sortie_entree_RBM, train_RBM
from models.principal_DBN_alpha import init_DBN, train_DBN, generer_image_DBN
from models.principal_DNN_MNIST import (init_DNN, pretrain_DNN, retropropagation,
                        test_DNN, entree_sortie_reseau, load_mnist,
                        run_experiment)

OUT = "results"
os.makedirs(OUT, exist_ok=True)

LR         = 0.1
BATCH_SIZE = 10
EPOCHS_RBM = 100
EPOCHS_BP  = 200
N_GIBBS    = 1000
IMG_SHAPE  = (20, 16)

log = open(os.path.join(OUT, "results.txt"), "w")

def tee(msg):
    print(msg)
    log.write(msg + "\n")
    log.flush()

tee("PART 1 — Binary AlphaDigits")

tee("\nRBM on 1 character (digit 2)")
X1 = lire_alpha_digit([2])
tee(f"Dataset shape: {X1.shape}")

rbm1 = RBM(X1.shape[1], 200)
rbm1 = train_RBM(rbm1, X1, epochs=EPOCHS_RBM, lr=LR,
                    batch_size=BATCH_SIZE, verbose=True)

# MSE curve
plt.figure(figsize=(7, 3))
plt.plot(rbm1.errors)
plt.xlabel("Epoch")
plt.ylabel("Reconstruction MSE")
plt.title("RBM training — 1 character (digit 2)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "rbm_mse_1char.png"), dpi=150)
plt.close()
tee("Saved: results/rbm_mse_1char.png")

# Generated images
n_imgs = 10
n_visible = rbm1.w.shape[0]
v = sample_bernoulli(0.5 * np.ones((n_imgs, n_visible)))
for _ in range(N_GIBBS):
    ph = entree_sortie_RBM(rbm1, v)
    h  = sample_bernoulli(ph)
    pv = sortie_entree_RBM(rbm1, h)
    v  = sample_bernoulli(pv)

fig, axes = plt.subplots(1, n_imgs, figsize=(n_imgs * 1.5, 2))
for i, ax in enumerate(axes):
    ax.imshow(v[i].reshape(IMG_SHAPE), cmap="gray", interpolation="nearest")
    ax.axis("off")
plt.suptitle("RBM generated — 1 character (digit 2)", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "rbm_generated_1char.png"), dpi=150)
plt.close()
tee("Saved: results/rbm_generated_1char.png")

# 1b. RBM on 10 characters
tee("\nRBM on 10 characters (digits 0-9)")
X10 = lire_alpha_digit(list(range(10)))
tee(f"Dataset shape: {X10.shape}")

rbm10 = RBM(X10.shape[1], 200)
rbm10 = train_RBM(rbm10, X10, epochs=EPOCHS_RBM, lr=LR,
                     batch_size=BATCH_SIZE, verbose=True)

# MSE curve
plt.figure(figsize=(7, 3))
plt.plot(rbm10.errors)
plt.xlabel("Epoch")
plt.ylabel("Reconstruction MSE")
plt.title("RBM training — 10 characters (digits 0-9)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "rbm_mse_10chars.png"), dpi=150)
plt.close()
tee("Saved: results/rbm_mse_10chars.png")

# Generated images
v = sample_bernoulli(0.5 * np.ones((n_imgs, n_visible)))
for _ in range(N_GIBBS):
    ph = entree_sortie_RBM(rbm10, v)
    h  = sample_bernoulli(ph)
    pv = sortie_entree_RBM(rbm10, h)
    v  = sample_bernoulli(pv)

fig, axes = plt.subplots(1, n_imgs, figsize=(n_imgs * 1.5, 2))
for i, ax in enumerate(axes):
    ax.imshow(v[i].reshape(IMG_SHAPE), cmap="gray", interpolation="nearest")
    ax.axis("off")
plt.suptitle("RBM generated — 10 characters (digits 0-9)", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "rbm_generated_10chars.png"), dpi=150)
plt.close()
tee("Saved: results/rbm_generated_10chars.png")

# 1c. DBN on 10 characters
tee("\nDBN on 10 characters (digits 0-9)")
dbn = init_DBN([320, 200, 100])
train_DBN(dbn, X10, epochs=EPOCHS_RBM, lr=LR,
          batch_size=BATCH_SIZE, verbose=True)

# Generated images
top_rbm = dbn[-1]
v_top = sample_bernoulli(0.5 * np.ones((n_imgs, top_rbm.n_visible)))
for _ in range(N_GIBBS):
    ph = entree_sortie_RBM(top_rbm, v_top)
    h  = sample_bernoulli(ph)
    pv = sortie_entree_RBM(top_rbm, h)
    v_top = sample_bernoulli(pv)
v = v_top
for rbm in reversed(dbn[:-1]):
    pv = sortie_entree_RBM(rbm, v)
    v  = sample_bernoulli(pv)

fig, axes = plt.subplots(1, n_imgs, figsize=(n_imgs * 1.5, 2))
for i, ax in enumerate(axes):
    ax.imshow(v[i].reshape(IMG_SHAPE), cmap="gray", interpolation="nearest")
    ax.axis("off")
plt.suptitle("DBN generated — 10 characters [320, 200, 100]", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "dbn_generated_10chars.png"), dpi=150)
plt.close()
tee("Saved: results/dbn_generated_10chars.png")

#  PART 2 — MNIST analysis

tee("PART 2 — MNIST Analysis")

tee("\nLoading MNIST ...")
X_train, Y_train, X_test, Y_test = load_mnist("mnist.npz", n_train=5000)
tee(f"  Train: {X_train.shape}  Test: {X_test.shape}")

def run_and_log(layer_sizes, X_tr, Y_tr, label=""):
    tee(f"\n  Config: {layer_sizes}  {label}")
    np.random.seed(42)
    dnn_pre = init_DNN(layer_sizes)
    np.random.seed(42)
    dnn_rnd = init_DNN(layer_sizes)

    tee("  Pre-training ...")
    t0 = time.time()
    pretrain_DNN(dnn_pre, X_tr, epochs=EPOCHS_RBM,
                 lr=LR, batch_size=BATCH_SIZE, verbose=True)
    tee(f"  Pre-training done in {time.time()-t0:.1f}s")

    tee("  Backprop (pre-trained) ...")
    t0 = time.time()
    dnn_pre, losses_pre = retropropagation(
        dnn_pre, X_tr, Y_tr, epochs=EPOCHS_BP,
        lr=LR, batch_size=BATCH_SIZE)
    tee(f"  Backprop (pre-trained) done in {time.time()-t0:.1f}s")

    tee("  Backprop (random) ...")
    t0 = time.time()
    dnn_rnd, losses_rnd = retropropagation(
        dnn_rnd, X_tr, Y_tr, epochs=EPOCHS_BP,
        lr=LR, batch_size=BATCH_SIZE)
    tee(f"  Backprop (random) done in {time.time()-t0:.1f}s")

    err_pre_train = test_DNN(dnn_pre, X_tr, Y_tr)
    err_pre_test  = test_DNN(dnn_pre, X_test, Y_test)
    err_rnd_train = test_DNN(dnn_rnd, X_tr, Y_tr)
    err_rnd_test  = test_DNN(dnn_rnd, X_test, Y_test)

    tee(f"  Pre-trained — train: {err_pre_train:.4f}  test: {err_pre_test:.4f}")
    tee(f"  Random      — train: {err_rnd_train:.4f}  test: {err_rnd_test:.4f}")

    return err_pre_test, err_rnd_test, losses_pre, losses_rnd

# Fig 1 — Error vs number of layers
tee("Fig 1 — Error rate vs number of layers (200 neurons/layer)")

n_layers_list = [2, 3, 4, 5]
errs_pre_fig1, errs_rnd_fig1 = [], []

for n_hidden in n_layers_list:
    sizes = [784] + [200] * n_hidden + [10]
    ep, er, _, _ = run_and_log(sizes, X_train, Y_train)
    errs_pre_fig1.append(ep)
    errs_rnd_fig1.append(er)

plt.figure(figsize=(7, 4))
plt.plot(n_layers_list, errs_pre_fig1, "o-", label="Pre-trained + backprop")
plt.plot(n_layers_list, errs_rnd_fig1, "s-", label="Random init + backprop")
plt.xlabel("Number of hidden layers")
plt.ylabel("Test error rate")
plt.title("Error rate vs number of layers (200 neurons/layer)")
plt.xticks(n_layers_list)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig1_layers.png"), dpi=150)
plt.close()
tee("Saved: results/fig1_layers.png")

# Fig 2 — Error vs neurons per layer
tee("Fig 2 — Error rate vs neurons per layer (2 hidden layers)")

neurons_list = [100, 200, 300, 500, 700]
errs_pre_fig2, errs_rnd_fig2 = [], []

for n_neurons in neurons_list:
    sizes = [784, n_neurons, n_neurons, 10]
    ep, er, _, _ = run_and_log(sizes, X_train, Y_train)
    errs_pre_fig2.append(ep)
    errs_rnd_fig2.append(er)

plt.figure(figsize=(7, 4))
plt.plot(neurons_list, errs_pre_fig2, "o-", label="Pre-trained + backprop")
plt.plot(neurons_list, errs_rnd_fig2, "s-", label="Random init + backprop")
plt.xlabel("Neurons per hidden layer")
plt.ylabel("Test error rate")
plt.title("Error rate vs neurons per layer (2 hidden layers)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_neurons.png"), dpi=150)
plt.close()
tee("Saved: results/fig2_neurons.png")

# Fig 3 — Error vs training set size 
tee("Fig 3 — Error rate vs training set size (2 layers of 200)")

n_train_list = [1000, 3000, 7000, 10000, 30000, 60000]
errs_pre_fig3, errs_rnd_fig3 = [], []

for n_train in n_train_list:
    ep, er, _, _ = run_and_log(
        [784, 200, 200, 10],
        X_train[:n_train], Y_train[:n_train],
        label=f"({n_train} samples)")
    errs_pre_fig3.append(ep)
    errs_rnd_fig3.append(er)

plt.figure(figsize=(7, 4))
plt.plot(n_train_list, errs_pre_fig3, "o-", label="Pre-trained + backprop")
plt.plot(n_train_list, errs_rnd_fig3, "s-", label="Random init + backprop")
plt.xlabel("Number of training samples")
plt.ylabel("Test error rate")
plt.title("Error rate vs training set size (2 layers of 200)")
plt.xscale("log")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_trainsize.png"), dpi=150)
plt.close()
tee("Saved: results/fig3_trainsize.png")

# Cross-entropy training curves for the default config
tee("\nTraining curves for default config [784, 200, 200, 10]")
_, _, losses_pre, losses_rnd = run_and_log(
    [784, 200, 200, 10], X_train, Y_train, label="(full dataset)")

plt.figure(figsize=(7, 4))
plt.plot(losses_pre, label="Pre-trained + backprop")
plt.plot(losses_rnd, label="Random init + backprop")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("Supervised training — cross-entropy [784, 200, 200, 10]")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "training_curves.png"), dpi=150)
plt.close()
tee("Saved: results/training_curves.png")

# Summary table
tee("SUMMARY")

tee("\nFig 1 — layers:")
tee(f"  {'Layers':<10} {'Pre-trained':>14} {'Random':>10}")
for i, n in enumerate(n_layers_list):
    tee(f"  {n:<10} {errs_pre_fig1[i]:>14.4f} {errs_rnd_fig1[i]:>10.4f}")

tee("\nFig 2 — neurons:")
tee(f"  {'Neurons':<10} {'Pre-trained':>14} {'Random':>10}")
for i, n in enumerate(neurons_list):
    tee(f"  {n:<10} {errs_pre_fig2[i]:>14.4f} {errs_rnd_fig2[i]:>10.4f}")

tee("\nFig 3 — training set size:")
tee(f"  {'N train':<10} {'Pre-trained':>14} {'Random':>10}")
for i, n in enumerate(n_train_list):
    tee(f"  {n:<10} {errs_pre_fig3[i]:>14.4f} {errs_rnd_fig3[i]:>10.4f}")

log.close()
tee("\nAll done. Results saved in the 'results/' folder.")