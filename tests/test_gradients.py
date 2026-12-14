import numpy as np
import pytest
import load_data
from models.principal_DNN_MNIST import init_DNN, entree_sortie_reseau, retropropagation, load_mnist


def test_backprop_matches_finite_differences_for_every_layer():
    np.random.seed(2)
    network = init_DNN([3, 4, 2])
    x = np.array([[.1, .8, .3], [.9, .2, .7]])
    y = np.eye(2)
    expected = []
    for layer in network:
        grads = []
        for param in [layer.w, layer.b]:
            grad = np.zeros_like(param)
            for index in np.ndindex(param.shape):
                value = param[index]
                param[index] = value + 1e-5
                plus = -np.mean(np.sum(y * np.log(entree_sortie_reseau(network, x)[-1]), axis=1))
                param[index] = value - 1e-5
                minus = -np.mean(np.sum(y * np.log(entree_sortie_reseau(network, x)[-1]), axis=1))
                param[index] = value
                grad[index] = (plus - minus) / 2e-5
            grads.append(grad)
        expected.append(grads)
    before = [(l.w.copy(), l.b.copy(), l.a.copy()) for l in network]
    retropropagation(network, x, y, epochs=1, lr=.01, batch_size=2)
    for layer, old, grads in zip(network, before, expected):
        np.testing.assert_allclose((old[0] - layer.w) / .01, grads[0], atol=1e-7)
        np.testing.assert_allclose((old[1] - layer.b) / .01, grads[1], atol=1e-7)
        np.testing.assert_array_equal(old[2], layer.a)


def test_dataset_loading_is_lazy_and_errors_explain_setup(tmp_path):
    with pytest.raises(FileNotFoundError, match='README'):
        load_data.lire_alpha_digit(0, tmp_path / 'absent.mat')
    with pytest.raises(FileNotFoundError, match='README'):
        load_mnist(tmp_path / 'absent.npz')
