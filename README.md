# Deep Belief Network

NumPy implementation of RBM pretraining and supervised DNN training for the Deep Learning II course.

## Setup and data

Use Python 3.12 and install `python -m pip install -r requirements.txt`.
Run commands from this repository root. Supply these datasets locally; they are not included in Git:

- `binaryalphadigs.mat`: the Binary Alphadigits MATLAB dataset (Sam Roweis dataset collection, https://cs.nyu.edu/~roweis/data.html). It must contain the `dat` MATLAB cell array of 36 classes, with 20 by 16 binary images. Follow the source's attribution and usage terms.
- `mnist.npz`: the Keras-format MNIST archive, available at https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz. It must contain `x_train`, `y_train`, `x_test`, `y_test`. Images are 28 by 28, labels 0–9. MNIST attribution: LeCun, Cortes and Burges.

The default loaders resolve files relative to the repository, independent of the shell's current directory. Both accept explicit `path=` overrides. Importing the modules does not read datasets. Run `python main.py` for the original experiment; reduce epoch/sample settings for a small trial.

## Correctness and results

Backpropagation now computes all layer gradients before updating parameters. RBM visible biases are not updated by the discriminative loss. Check every weight/bias gradient against finite differences with `python -m pytest -q`.

Historical experiment outputs have not been reproduced after this correction. Rerun both pretrained and random-initialization baselines with identical data splits, seeds and training budgets before attributing performance differences to pretraining.

The tested Python 3.12 CPU-check package versions are recorded in `requirements-checks.txt`. This is separate from the full notebook/training dependency environment.
