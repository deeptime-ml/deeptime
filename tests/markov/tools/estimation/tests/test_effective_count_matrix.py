import unittest

import numpy as np
import os
from os.path import abspath, join
from os import pardir

import pytest

import deeptime
from deeptime.markov.tools.estimation import count_matrix, effective_count_matrix
from deeptime.util.stats import statistical_inefficiency

"""Unit tests for the transition_matrix module"""


class TestEffectiveCountMatrix(unittest.TestCase):

    def setUp(self):
        testpath = abspath(join(abspath(__file__), pardir)) + '/testfiles/'
        self.dtraj_long = np.loadtxt(testpath + 'dtraj.dat', dtype=int)

    def test_singletraj(self):
        # lag 1
        C = count_matrix(self.dtraj_long, 1)
        Ceff = effective_count_matrix(self.dtraj_long, 1)
        assert np.array_equal(Ceff.shape, C.shape)
        assert np.array_equal(C.nonzero(), Ceff.nonzero())
        assert np.all(Ceff.toarray() <= C.toarray())
        # lag 100
        C = count_matrix(self.dtraj_long, 100)
        Ceff = effective_count_matrix(self.dtraj_long, 100)
        assert np.array_equal(Ceff.shape, C.shape)
        assert np.array_equal(C.nonzero(), Ceff.nonzero())
        assert np.all(Ceff.toarray() <= C.toarray())

    def test_multitraj(self):
        dtrajs = [[1, 0, 1, 0, 1, 1, 0, 0, 0, 1], [2], [0, 1, 0, 1]]
        # lag 1
        C = count_matrix(dtrajs, 1)
        Ceff = effective_count_matrix(dtrajs, 1)
        assert np.array_equal(Ceff.shape, C.shape)
        assert np.array_equal(C.nonzero(), Ceff.nonzero())
        assert np.all(Ceff.toarray() <= C.toarray())
        # lag 2
        C = count_matrix(dtrajs, 2)
        Ceff = effective_count_matrix(dtrajs, 2)
        assert np.array_equal(Ceff.shape, C.shape)
        assert np.array_equal(C.nonzero(), Ceff.nonzero())
        assert np.all(Ceff.toarray() <= C.toarray())

    def test_multitraj_njobs(self):
        dtrajs = [[1, 0, 1, 0, 1, 1, 0, 0, 0, 1], [2], [0, 1, 0, 1]]
        # lag 1
        C = count_matrix(dtrajs, 1)
        Ceff = effective_count_matrix(dtrajs, 1, n_jobs=1)
        assert np.array_equal(Ceff.shape, C.shape)
        assert np.array_equal(C.nonzero(), Ceff.nonzero())
        assert np.all(Ceff.toarray() <= C.toarray())

        Ceff2 = effective_count_matrix(dtrajs, 1, n_jobs=2)
        np.testing.assert_equal(Ceff2.toarray(), Ceff.toarray())
        np.testing.assert_allclose(Ceff2.toarray(), Ceff.toarray())
        assert np.array_equal(Ceff2.shape, C.shape)
        assert np.array_equal(C.nonzero(), Ceff2.nonzero())
        assert np.all(Ceff2.toarray() <= C.toarray())

        # lag 2
        C = count_matrix(dtrajs, 2)
        Ceff2 = effective_count_matrix(dtrajs, 2)
        assert np.array_equal(Ceff2.shape, C.shape)
        assert np.array_equal(C.nonzero(), Ceff2.nonzero())
        assert np.all(Ceff2.toarray() <= C.toarray())

    def test_njobs_consistency_nondefault_mact(self):
        # regression: the parallel path passed mact=truncate_acf (a bool, == 1.0) instead of
        # mact=mact, so n_jobs>1 silently used a different ACF multiplier than the serial path.
        # With the default mact=1.0 the bug is invisible; use a non-default mact so it bites.
        Ceff1 = effective_count_matrix(self.dtraj_long, 10, mact=2.0, n_jobs=1)
        Ceff2 = effective_count_matrix(self.dtraj_long, 10, mact=2.0, n_jobs=2)
        np.testing.assert_allclose(Ceff2.toarray(), Ceff1.toarray())

    @pytest.mark.skip('need physical cores')
    def test_njobs_speedup(self):
        artificial_dtraj = [np.random.randint(0, 100, size=10000) for _ in range(10)]
        import time
        class timing(object):
            def __enter__(self):
                self.start = time.time()
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                self.stop = time.time()
                self.diff = self.stop - self.start

        lag = 100
        with timing() as serial:
            ceff = effective_count_matrix(artificial_dtraj, lag=lag)
        for n_jobs in (2, 3, 4):
            with timing() as parallel:
                ceff_parallel = effective_count_matrix(artificial_dtraj, lag=lag, n_jobs=n_jobs)
            self.assertLess(parallel.diff, serial.diff / n_jobs + 0.5, msg='does not scale for njobs=%s' % n_jobs)
            np.testing.assert_allclose(ceff_parallel.toarray(), ceff.toarray(), atol=1e-14,
                                       err_msg='different result for njobs=%s' % n_jobs)


def test_statistical_inefficiency_does_not_depend_on_the_mean():
    random_state = np.random.RandomState(1)
    x = np.zeros(20000)
    for t in range(1, len(x)):
        x[t] = 0.9 * x[t - 1] + random_state.normal()
    for shift in (0., 5.):  # an autoregressive process has the inefficiency (1 - a) / (1 + a)
        np.testing.assert_allclose(statistical_inefficiency([x + shift]), 0.1 / 1.9, rtol=0.2)
    for constant in (0., 0.1, 1.):
        assert statistical_inefficiency([np.full(1000, constant)]) == 1.


def test_effective_counts_of_a_markov_chain():
    P = np.array([[.97, .03, 0.], [.02, .95, .03], [0., .04, .96]])
    lag = 5
    dtraj = deeptime.markov.msm.MarkovStateModel(P).simulate(100000, start=0, seed=3)
    power = np.linalg.matrix_power
    T = power(P, lag)
    # variance of the sliding window estimate of T relative to that of independent counts
    inflation = 1 + 2 * sum(np.diag(power(P, k))[:, None] * power(P, lag - k) * (np.diag(power(P, k))[None, :] - T)
                            for k in range(1, lag)) / (T * (1 - T))
    expected = count_matrix(dtraj, lag).toarray().sum(1) * (T / inflation).sum(1)
    np.testing.assert_allclose(effective_count_matrix(dtraj, lag).toarray().sum(1), expected, rtol=0.1)


class TestEffectiveCountMatrixReference(unittest.TestCase):

    def test_compare_with_reference(self):
        # dtraj_n6good is pyemma.datasets.load_2well_discrete().dtraj_T100K_dt10_n6good
        Ceff_ref = np.array([[6.21851234e+03, 6.00237544e+02, 1.30228103e+02,
                              4.38375734e+01, 1.09192491e+01, 3.21154384e+00],
                             [1.05998180e+03, 2.14981416e+02, 1.03328851e+02,
                              5.33865732e+01, 3.21467538e+01, 1.49252785e+01],
                             [2.81788177e+02, 1.15875512e+02, 6.68259346e+01,
                              6.32048248e+01, 4.67452350e+01, 6.68259346e+01],
                             [7.60984468e+01, 5.47537605e+01, 6.55807753e+01,
                              6.46527455e+01, 7.02209245e+01, 2.38194325e+02],
                             [1.93295012e+01, 1.86223243e+01, 4.14877099e+01,
                              6.17601136e+01, 1.36720862e+02, 7.24149118e+02],
                             [4.00247664e+00, 8.31283610e+00, 2.86331021e+01,
                              1.10683873e+02, 4.80605080e+02, 6.01064233e+03]])
        ref_dtraj = deeptime.data.double_well_discrete().dtraj_n6good
        Ceff = effective_count_matrix(ref_dtraj, lag=10, average='row', mact=1.0).toarray()
        Ceff2 = effective_count_matrix(ref_dtraj, lag=10, average='row', mact=1.0, n_jobs=2).toarray()

        np.testing.assert_allclose(Ceff, Ceff_ref, atol=1e-15, rtol=1e-8)
        np.testing.assert_allclose(Ceff2, Ceff_ref, atol=1e-15, rtol=1e-8)
