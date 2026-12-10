import unittest

import numpy as np
import os
from os.path import abspath, join
from os import pardir

import pytest
from hypothesis import given, strategies as st
from hypothesis.extra import numpy as hnp

import deeptime
from deeptime.markov.tools.estimation import count_matrix, effective_count_matrix
from deeptime.util.stats import statistical_inefficiency
from tests.testing_utilities import fuzz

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


def test_statistical_inefficiency_by_hand():
    # m values followed by m others: the autocorrelation at lag k is (2m - 3k) / (2m - k), positive for k < 6
    step = np.repeat([3., 5.], 8)
    np.testing.assert_allclose(statistical_inefficiency([step]), 8 / 43)
    np.testing.assert_allclose(statistical_inefficiency([step], mact=2.), 4 / 39)
    # two constant trajectories on different levels are two samples
    np.testing.assert_allclose(statistical_inefficiency([np.zeros(8), np.ones(8)]), 1 / 8)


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


@st.composite
def integer_signals(draw):
    """Small integers and a power of two as total length: means and products are exact, ties in the truncation too."""
    n = 2 ** draw(st.integers(1, 7))
    values = draw(st.sampled_from([st.integers(0, 1), st.integers(-4, 4)]))
    x = draw(hnp.arrays(np.float64, n, elements=values.map(float)))
    return np.split(x, sorted(draw(st.lists(st.integers(1, n - 1), max_size=3, unique=True))))


@fuzz
@given(integer_signals(), st.integers(-3, 3).filter(bool), st.integers(-8, 8))
def test_statistical_inefficiency_of_affine_maps(trajs, scale, shift):
    inefficiency = statistical_inefficiency(trajs)
    assert 0 < inefficiency <= 1
    np.testing.assert_allclose(statistical_inefficiency([scale * x + shift for x in trajs]), inefficiency, rtol=1e-12)


@st.composite
def discrete_trajectories(draw):
    """Trajectories over a few states, a lag time with at least one transition, a relabeling of the visited states."""
    states = st.integers(0, draw(st.integers(0, 4)))
    dtrajs = [draw(hnp.arrays(np.int64, st.integers(2, 40), elements=states))]
    dtrajs += draw(st.lists(hnp.arrays(np.int64, st.integers(1, 40), elements=states), max_size=2))
    lag = draw(st.integers(1, len(dtrajs[0]) - 1))
    visited = np.unique(np.concatenate(dtrajs))
    relabeling = np.arange(visited[-1] + 1)
    relabeling[visited] = draw(st.permutations(list(visited)))
    return dtrajs, lag, relabeling


@fuzz
@given(discrete_trajectories())
def test_effective_counts_scale_rows_and_follow_relabeling(data):
    dtrajs, lag, relabeling = data
    C = count_matrix(dtrajs, lag).toarray()
    Ceff = effective_count_matrix(dtrajs, lag).toarray()
    row_counts = C.sum(axis=1, keepdims=True)
    factor = Ceff.sum(axis=1, keepdims=True) / np.maximum(row_counts, 1)
    assert np.all((factor > 0) == (row_counts > 0)) and np.all(factor <= 1 + 1e-12)
    np.testing.assert_allclose(Ceff, factor * C, rtol=1e-12)
    relabeled = effective_count_matrix([relabeling[dtraj] for dtraj in dtrajs], lag).toarray()
    np.testing.assert_allclose(relabeled[np.ix_(relabeling, relabeling)], Ceff, rtol=1e-12)
