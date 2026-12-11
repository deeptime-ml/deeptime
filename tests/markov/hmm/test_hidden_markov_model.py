import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from deeptime.markov.hmm import HiddenMarkovModel


@pytest.fixture
def hmm():
    count_matrix = np.array([[8., 1.5, .5], [1.5, 7.5, 1.], [.5, 1., 7.5]])
    transition_matrix = count_matrix / count_matrix.sum(axis=1, keepdims=True)
    output_probabilities = np.array([[.7, .2, .1, 0.], [.1, .6, .2, .1], [0., .1, .3, .6]])
    return HiddenMarkovModel(transition_matrix, output_probabilities)


def test_propagate(hmm):
    pi_obs = hmm.stationary_distribution_obs
    assert_allclose(hmm.propagate(pi_obs, 5), pi_obs)
    p0 = np.array([1., 0., 0., 0.])
    assert_allclose(hmm.propagate(p0, 3), p0 @ hmm.transition_matrix_obs(3))


def test_relaxation_obs(hmm):
    a = np.array([1., 2., 3., 4.])
    pi_obs = hmm.stationary_distribution_obs
    # in equilibrium the relaxation is constant and only the stationary process has an amplitude
    assert_allclose(hmm.relaxation_obs(pi_obs, a, maxtime=10)[1], hmm.expectation_obs(a))
    assert_allclose(hmm.fingerprint_relaxation_obs(pi_obs, a)[1][1:], 0., atol=1e-12)
    # otherwise it is the expectation with respect to the propagated distribution
    p0 = np.array([.5, .5, 0., 0.])
    relaxation = hmm.relaxation_obs(p0, a, maxtime=10)[1]
    assert_allclose(relaxation[1:], [hmm.propagate(p0, k) @ a for k in range(1, len(relaxation))])


def test_submodel_relabels_hidden_states(hmm):
    gammas = [np.array([[.2, .5, .3], [.2, .7, .1], [0., 0., 1.]])]
    hmm = HiddenMarkovModel(hmm.transition_model, hmm.output_model, state_probabilities=gammas,
                            hidden_state_trajectories=[np.array([0, 1, 2, 2, 1, 0], dtype=np.int32)])
    sub = hmm.submodel(states=np.array([2, 1]))
    assert_array_equal(sub.hidden_state_trajectories[0], [-1, 1, 0, 0, 1, -1])
    assert sub.hidden_state_trajectories[0].dtype == np.int32
    assert_allclose(sub.state_probabilities[0], [[.375, .625], [.125, .875], [1., 0.]])
    # nothing changes if all hidden states are kept
    sub = hmm.submodel(obs=np.array([0, 1, 2]))
    assert_array_equal(sub.hidden_state_trajectories[0], hmm.hidden_state_trajectories[0])
    assert sub.hidden_state_trajectories[0].dtype == np.int32
    assert_array_equal(sub.state_probabilities[0], gammas[0])
