import numpy as np
from numpy.testing import assert_allclose

import deeptime as dt


def test_whitening_is_centered():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(500, 3)) @ rng.normal(size=(3, 3)) + [5., -3., 2.]  # correlated with nonzero mean
    y = x + .1 * rng.normal(size=x.shape)
    model = dt.decomposition.KVAD(dt.kernels.GaussianKernel(1.)).fit((x, y)).fetch_model()
    whitened = model.covariances.whiten(x)
    assert_allclose(whitened.mean(axis=0), 0., atol=1e-10)
    assert_allclose(np.cov(whitened, rowvar=False), np.eye(3), atol=1e-8)
