import unittest
from unittest import TestCase
import numpy as np
import pytest

from deeptime.clustering import MiniBatchKMeans


def cluster_mini_batch_kmeans(X, k=100, max_iter=10000):
    est = MiniBatchKMeans(n_clusters=k, max_iter=max_iter)
    if isinstance(X, (list, tuple)):
        for x in X:
            est.partial_fit(x)
    else:
        est.fit(X)
    model = est.fetch_model()
    return est, model


@pytest.mark.parametrize("init_strategy", ["kmeans++", "uniform"])
@pytest.mark.parametrize("data, dim", [(np.random.randn(100), 1),
                                       ([np.random.randn(50, 2), np.random.randn(50, 2)], 2)], ids=["1d", "list"])
def test_partial_fit_picks_centers_from_any_data_shape(init_strategy, data, dim):
    est = MiniBatchKMeans(n_clusters=3, init_strategy=init_strategy)
    est.partial_fit(data)
    np.testing.assert_equal(est.fetch_model().cluster_centers.shape, (3, dim))


class TestMiniBatchKmeans(TestCase):
    def test_3gaussian_1d_singletraj(self):
        # generate 1D data from three gaussians
        X = [np.random.randn(200) - 2.0,
             np.random.randn(300),
             np.random.randn(400) + 2.0]
        X = np.hstack(X)
        estimator, model = cluster_mini_batch_kmeans(X, k=100, max_iter=10)
        cc = model.cluster_centers
        assert (np.any(cc < 1.0))
        assert (np.any((cc > -1.0) * (cc < 1.0)))
        assert (np.any(cc > -1.0))

    def test_3gaussian_2d_multitraj(self):
        # generate 1D data from three gaussians
        X1 = np.zeros((200, 2))
        X1[:, 0] = np.random.randn(200) - 2.0
        X2 = np.zeros((300, 2))
        X2[:, 0] = np.random.randn(300)
        X3 = np.zeros((400, 2))
        X3[:, 0] = np.random.randn(400) + 2.0
        estimator, model = cluster_mini_batch_kmeans([X1, X2, X3], k=100, max_iter=10000)
        cc = model.cluster_centers
        assert (np.any(cc < 1.0))
        assert (np.any((cc > -1.0) * (cc < 1.0)))
        assert (np.any(cc > -1.0))


class TestMiniBatchKmeansResume(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        state = np.random.RandomState(32)
        # three gaussians
        X = [state.randn(1000) - 2.0,
             state.randn(1000),
             state.randn(1000) + 2.0]
        cls.X = np.atleast_2d(np.hstack(X)).T

    def test_resume(self):
        """ check that we can continue with the iteration by passing centers"""
        # centers are far off
        initial_centers = np.array([[1, 2, 3]]).T

        est = MiniBatchKMeans(n_clusters=3, max_iter=2, initial_centers=initial_centers)
        est.partial_fit(self.X)

        resume_centers = np.copy(est.fetch_model().cluster_centers)
        est.partial_fit(self.X)
        new_centers = np.copy(est.fetch_model().cluster_centers)

        true = np.array([[-2, 0, 2]]).T
        d0 = true - resume_centers
        d1 = true - new_centers

        diff = np.linalg.norm(d0)
        diff_next = np.linalg.norm(d1)

        self.assertLess(diff_next, diff, 'resume_centers=%s, new_centers=%s' % (resume_centers, new_centers))
