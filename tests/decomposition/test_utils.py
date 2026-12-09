import pytest
import numpy as np

from deeptime.decomposition import vamp_score_cv, blocksplit_trajs, VAMP


@pytest.mark.parametrize('dim', [1, 2, 3])
@pytest.mark.parametrize('random_state', [False, True])
@pytest.mark.parametrize('n_jobs', [1, 2])
def test_score_cv(dim, random_state, n_jobs):
    random_state = None if not random_state else np.random.RandomState(53)
    data = [np.random.uniform(size=(100, 3)) for _ in range(25)]
    estimator = VAMP(lagtime=5, dim=1)
    vamp_score_cv(estimator, data, blocksize=20, random_state=random_state, n_jobs=n_jobs)


def test_score_cv_parallel_folds():
    data = [np.random.RandomState(i).normal(size=(300, 2)).cumsum(0) for i in range(3)]
    serial, parallel = (vamp_score_cv(VAMP(lagtime=3), data, blocksize=3, n=4, random_state=2, n_jobs=n_jobs)
                        for n_jobs in (1, 2))
    assert len(np.unique(serial)) == 4
    np.testing.assert_allclose(parallel, serial)


def test_blocksplit_trajs_multidimensional():
    traj = np.zeros((15, 2))
    for seed in range(50):
        assert len(blocksplit_trajs([traj], blocksize=10, sliding=False, random_state=seed)) > 0
