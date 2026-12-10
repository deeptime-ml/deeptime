import numpy as np
from numpy.testing import assert_, assert_equal

import deeptime as dt


def test_sanity():
    data = dt.data.ellipsoids(seed=17).observations(500)
    kernel = dt.kernels.GaussianKernel(1.)
    # further eigenvalues are not separated from the rest of the spectrum, the eigensolver may not converge
    kedmd = dt.decomposition.KernelEDMD(kernel, epsilon=1e-5, n_eigs=2)
    model = kedmd.fit((data[:-1], data[1:])).fetch_model()
    phi = model.transform(data[:-1])
    assert_equal(phi.shape, (499, 2))
    assert_(np.abs(model.eigenvalues)[0] > 0)
    assert_(np.abs(model.eigenvalues)[1] > 0)
