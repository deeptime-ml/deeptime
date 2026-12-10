import unittest

import numpy as np
import pytest
from tests.markov.tools.numeric import assert_allclose
import scipy.sparse

from deeptime.markov.tools.estimation import log_likelihood

"""Unit tests for the transition_matrix module"""


class TestTransitionMatrix(unittest.TestCase):
    def setUp(self):
        """Small test cases"""
        self.C1 = scipy.sparse.csr_matrix([[1, 3], [3, 1]])

        self.T1 = scipy.sparse.csr_matrix([[0.8, 0.2], [0.9, 0.1]])

        """Zero row sum throws an error"""
        self.T0 = scipy.sparse.csr_matrix([[0, 1], [0.9, 0.1]])

    def tearDown(self):
        pass

    def test_count_matrix(self):
        """Small test cases"""
        log = log_likelihood(self.C1, self.T1)
        assert_allclose(log, np.log(0.8 * 0.2 ** 3 * 0.9 ** 3 * 0.1))

    def test_sparse_array(self):
        C = scipy.sparse.csr_array(self.C1)
        T = scipy.sparse.csr_array(self.T1)
        log = log_likelihood(C, T)
        assert_allclose(log, np.log(0.8 * 0.2 ** 3 * 0.9 ** 3 * 0.1))


def test_counts_on_impossible_transition():
    C = np.array([[3., 1.], [1., 3.]])
    T = np.array([[1., 0.], [.25, .75]])
    assert log_likelihood(C, T) == -np.inf


@pytest.mark.parametrize("sparse_fmt", [scipy.sparse.csr_matrix, scipy.sparse.csr_array, scipy.sparse.coo_array])
@pytest.mark.parametrize("sparse_arg", ["C", "T"])
def test_mixed_dense_sparse(sparse_fmt, sparse_arg):
    C = np.array([[58, 7, 0], [6, 0, 4], [0, 3, 21]])
    T = np.array([[0.9, 0.1, 0.0], [0.5, 0.0, 0.5], [0.0, 0.1, 0.9]])
    nz = C.nonzero()
    expected = np.dot(C[nz], np.log(T[nz]))
    if sparse_arg == "C":
        C = sparse_fmt(C)
    else:
        T = sparse_fmt(T)
    assert_allclose(log_likelihood(C, T), expected)
