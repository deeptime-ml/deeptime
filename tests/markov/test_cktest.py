import numpy as np
import pytest
from scipy.sparse import csr_matrix
import deeptime as dt
from flaky import flaky
from numpy.testing import assert_allclose, assert_equal, assert_raises

from tests.testing_utilities import estimate_markov_model


@flaky(max_runs=3, min_passes=1)
@pytest.mark.parametrize("lagtimes", [[1], [1, 10]], ids=lambda x: f"lagtimes={x}")
@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("bayesian", [False, True])
def test_cktest_double_well(hidden, bayesian, lagtimes):
    # maximum-likelihood estimates
    estref = np.array([[[1., 0.],
                        [0., 1.]],
                       [[0.89806859, 0.10193141],
                        [0.10003466, 0.89996534]],
                       [[0.64851782, 0.35148218],
                        [0.34411751, 0.65588249]]])
    predref = np.array([[[1., 0.],
                         [0., 1.]],
                        [[0.89806859, 0.10193141],
                         [0.10003466, 0.89996534]],
                        [[0.62613723, 0.37386277],
                         [0.3669059, 0.6330941]]])
    dtraj = dt.data.double_well_discrete().dtraj_n6good

    models = []
    for lag in lagtimes:
        models.append(estimate_markov_model(lag, dtraj, hidden=hidden, bayesian=bayesian, n_hidden=2))

    if hidden:
        cktest = models[0].ck_test(models=models, err_est=True)
    else:
        cktest = models[0].ck_test(models=models, n_metastable_sets=2)
    assert_equal(cktest.lagtimes, [0] + lagtimes)

    ix = []
    if 0 in cktest.lagtimes:
        ix.append(0)
    if 1 in cktest.lagtimes:
        ix.append(1)
    if 10 in cktest.lagtimes:
        ix.append(2)
    ix = np.array(ix, dtype=int)

    assert_allclose(cktest.estimates, estref[ix], rtol=.1, atol=10.)
    assert_allclose(cktest.predictions, predref[ix], rtol=.1, atol=10.)


@pytest.mark.parametrize("hidden", [False, True])
def test_cktest_err_est_sample_counts(hidden):
    dtraj = dt.data.double_well_discrete().dtraj_n6good
    models = [estimate_markov_model(lag, dtraj, hidden=hidden, bayesian=True) for lag in [1, 10]]
    if hidden:
        cktest = models[0].ck_test(models=models, err_est=True)
    else:
        cktest = models[0].ck_test(models=models, n_metastable_sets=2, err_est=True)
    n_samples = [len(m.samples) for m in models]
    assert_equal([len(s) for s in cktest.estimates_samples], [1] + n_samples)


@pytest.mark.parametrize("bayesian", [False, True])
def test_cktest_integer_lag_multiples(bayesian):
    dtraj = dt.data.double_well_discrete().dtraj_n6good
    models = [estimate_markov_model(lag, dtraj, hidden=False, bayesian=bayesian) for lag in np.arange(1, 4)]
    cktest = models[0].ck_test(models=models, n_metastable_sets=2, err_est=bayesian)
    assert np.isrealobj(cktest.predictions)
    assert all(np.isrealobj(s) for s in cktest.predictions_samples)


@pytest.mark.parametrize("sparse", [False, True])
def test_cktest_model_with_states_unknown_to_test_model(sparse):
    X = np.random.default_rng(4).uniform(size=(9, 9)) * 0.02 + np.kron(np.eye(3), np.ones((3, 3)))
    X += X.T
    P = X / X.sum(1, keepdims=True)

    def msm(transition_matrix, lag, symbols):
        counts = dt.markov.TransitionCountModel(np.ones((len(symbols),) * 2), lagtime=lag, state_symbols=symbols,
                                                count_matrix_full=np.ones((9, 9)))
        transition_matrix = transition_matrix / transition_matrix.sum(1, keepdims=True)
        return dt.markov.msm.MarkovStateModel(csr_matrix(transition_matrix) if sparse else transition_matrix,
                                              count_model=counts)

    test_model = msm(P[1:, 1:], 1, np.arange(1, 9))
    P2 = np.linalg.matrix_power(P, 2)
    cktest = test_model.ck_test([msm(P2, 2, np.arange(9))], n_metastable_sets=3, include_lag0=False)
    memberships = test_model.pcca(3).memberships
    p0 = memberships * test_model.stationary_distribution[:, None]
    p0 /= p0.sum(axis=0)
    expected = p0.T @ (P2[1:, 1:] / P2[1:, 1:].sum(1, keepdims=True)) @ memberships
    assert_allclose(cktest.estimates[0], expected)


@pytest.mark.parametrize("bayesian", [False, True])
@pytest.mark.parametrize("dtraj", ["dtraj_n6good", "dtraj"])
def test_cktest_sparse(dtraj, bayesian):
    dtraj = getattr(dt.data.double_well_discrete(), dtraj)
    cktests = []
    for sparse in [False, True]:
        estimator = dt.markov.msm.BayesianMSM(n_samples=5, sparse=sparse) if bayesian \
            else dt.markov.msm.MaximumLikelihoodMSM(sparse=sparse)
        models = [estimator.fit_fetch(dt.markov.TransitionCountEstimator(lag, 'effective', sparse=sparse).fit_fetch(dtraj))
                  for lag in [1, 2, 3]]
        cktests.append(models[0].ck_test(models, n_metastable_sets=2, err_est=bayesian))
    assert np.isrealobj(cktests[1].predictions)
    assert_allclose(cktests[1].predictions, cktests[0].predictions, atol=1e-6)
    assert_allclose(cktests[1].estimates, cktests[0].estimates, atol=1e-6)


def test_cktest_sparse_fractional_lag_multiple():
    dtraj = dt.data.double_well_discrete().dtraj_n6good
    models = [dt.markov.msm.MaximumLikelihoodMSM(sparse=True).fit_fetch(
        dt.markov.TransitionCountEstimator(lag, 'effective', sparse=True).fit_fetch(dtraj)) for lag in [2, 3]]
    with pytest.raises(ValueError, match="sparse transition matrix"):
        models[0].ck_test(models, n_metastable_sets=2)
