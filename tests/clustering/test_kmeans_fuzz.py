"""The properties of test_kmeans_properties on cases generated from fixed seeds, the same ones in every run.

More seeds: DEEPTIME_FUZZ_SEEDS=5000 pytest tests/clustering/test_kmeans_fuzz.py
Another build of the bindings: DEEPTIME_KMEANS_IMPL=DIR_WITH_SO, see test_kmeans_properties.
"""
import os

import numpy as np
import pytest

from tests.clustering import test_kmeans_properties as properties

N_SEEDS = int(os.environ.get('DEEPTIME_FUZZ_SEEDS', 100))
SEEDS_PER_TEST = 25


def seeded_case(seed, max_frames=3000, max_work=4e7):
    rng = np.random.default_rng(seed)
    dtype = str(rng.choice(['float64', 'float32']))
    kind = str(rng.choice(properties.KINDS))
    dim = int(rng.choice(properties.DIMS))
    n = int(np.exp(rng.uniform(0, np.log(max_frames))))
    k = int(rng.choice(properties.KS))
    k = n if k == 0 else min(k, n)
    n = properties.limit_frames(n, dim, k, max_work)
    non_finite = ()
    if rng.random() < 0.06:
        values = sorted(properties.NON_FINITE)
        non_finite = tuple((int(rng.integers(n)), int(rng.integers(dim)), str(rng.choice(values)))
                           for _ in range(int(rng.integers(1, 4))))
    return properties.Case(dtype, kind, n, dim, k, init=str(rng.choice(properties.INITS)),
                           threads=int(rng.choice(properties.THREADS)), max_iter=int(rng.choice([0, 1, 2, 5, 12, 40])),
                           tolerance=float(rng.choice([-1., 0., 1e-5, 1e-2])), seed=int(rng.integers(0, 2 ** 32)),
                           kmpp_seed=int(rng.integers(0, 2 ** 31)), non_finite=non_finite)


def failures(case):
    if case.non_finite:
        tests = [properties.test_non_finite_frames]
    else:
        tests = [properties.test_step, properties.test_loop, properties.test_kmeans_plusplus]
    failed = []
    for test in tests:
        try:
            test.check(case)
        except Exception as error:
            failed.append(f"{test.__name__}: {type(error).__name__}: {error}")
    return failed


@pytest.mark.fuzz
@pytest.mark.parametrize("first", range(0, N_SEEDS, SEEDS_PER_TEST))
def test_seeds(first):
    failed = []
    for seed in range(first, min(first + SEEDS_PER_TEST, N_SEEDS)):
        case = seeded_case(seed)
        for failure in failures(case):
            failed.append(f"seed {seed}: {case}\n    {failure}")
    assert not failed, "\n".join(failed)
