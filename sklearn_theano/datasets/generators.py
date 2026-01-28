# In sklearn_theano/datasets/generators.py

import numpy as np
from joblib import load
from sklearn.utils import check_random_state

def _normalize(X):
    return (X - X.min(axis=1)[:, np.newaxis]) / (X.max(axis=1) - X.min(axis=1))[:, np.newaxis]

def fetch_mnist_generated(n_samples=1000, random_state=None):
    """
    Generated MNIST digits based on the paper:

    I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair,
    A. Courville, Y. Bengio. Generative Adversarial Networks, June 2014.

    Parameters
    ----------
    n_samples : positive integer

    random_state : positive integer or None, default None

    Returns
    -------
    X : array-like, shape = [n_samples, 28, 28]

        Returns a number of images from the generative network, based on random
        input.

    """
    rng = check_random_state(random_state)
    generator_func = _get_mnist_fprop()
    X = 2 * np.sqrt(3) * rng.rand(n_samples, 100).astype('float32') - np.sqrt(3)
    X_tf = generator_func(X)[0]
    X_tf = _normalize(X_tf)
    X_tf = X_tf.reshape(len(X_tf), 28, 28)
    return X_tf
