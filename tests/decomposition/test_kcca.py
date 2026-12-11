import numpy as np
from numpy.testing import assert_equal, assert_allclose

import deeptime as dt

def test_kcca_sanity():
    ds = dt.data.bickley_jet(200).endpoints_dataset()
    kernel = dt.kernels.GaussianKernel(.7)
    kcca = dt.decomposition.KernelCCA(kernel, n_eigs=5, epsilon=1e-3)
    kcca_model = kcca.fit((ds.data, ds.data_lagged)).fetch_model()

    assert_equal(kcca_model.eigenvalues.shape, (5,))
    assert_equal(kcca_model.eigenvectors.shape, (200, 5))


def test_kcca_transform_training_data():
    # the eigenvectors are the canonical functions evaluated on the training data
    rng = np.random.default_rng(42)
    x = rng.uniform(-2, 2, size=(150, 2))
    y = x + .3 * rng.normal(size=x.shape)
    kcca = dt.decomposition.KernelCCA(dt.kernels.GaussianKernel(1.), n_eigs=4, epsilon=1e-3)
    model = kcca.fit((x, y)).fetch_model()
    assert_allclose(model.transform(x), model.eigenvectors, atol=1e-8)


def test_kcca_model_coefficients():
    rng = np.random.default_rng(42)
    x = rng.uniform(-2, 2, size=(150, 2))
    y = x + .3 * rng.normal(size=x.shape)
    kernel = dt.kernels.GaussianKernel(1.)
    for epsilon in [1e-3, 1e-8]:
        model = dt.decomposition.KernelCCA(kernel, n_eigs=4, epsilon=epsilon).fit((x, y)).fetch_model()
        out = model.transform(y)
        assert_equal(out.dtype, model.eigenvectors.dtype)
        assert_allclose(out, kernel.apply(y, x) @ model.coefficients + model.offset)
    # a model without coefficients expands in the eigenvectors
    model = dt.decomposition.KernelCCAModel(x, kernel, model.eigenvalues, model.eigenvectors)
    assert_equal(model.transform(y), kernel.apply(y, x) @ model.eigenvectors)
