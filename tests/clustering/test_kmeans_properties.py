"""Hypothesis properties of the k-means bindings.

Small cases draw every value, so failures shrink to a few frames. Large cases draw the parameters of a data set
(kind, size, dimension, k, initialization, threads, iterations) and a seed that generates it, so they reach the
blocked distance kernels (16 and more centers or dimensions) and the bounds of the Lloyd loop.

CI runs each property for about a second. To fuzz for longer:  pytest tests/clustering -m fuzz --fuzz-seconds 600
Failures are shrunk and saved to .hypothesis/, the next run replays them first.
Another build of the bindings (e.g. with sanitizers): DEEPTIME_KMEANS_IMPL=DIR_WITH_SO pytest ...
"""
import glob
import importlib.machinery
import importlib.util
import math
import os
import sys

import numpy as np
import pytest
from hypothesis import example, target, strategies as st
from hypothesis.extra import numpy as hnp
from numpy.testing import assert_array_equal
from scipy.spatial.distance import cdist

from tests.testing_utilities import fuzz


def load_impl(path=None):
    if not path:
        import deeptime.clustering
        return deeptime.clustering.metrics['euclidean']
    so = glob.glob(path + '/_clustering_bindings*.so')[0]
    loader = importlib.machinery.ExtensionFileLoader('_clustering_bindings', so)
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader('_clustering_bindings', loader))
    loader.exec_module(mod)
    return mod.euclidean


impl = load_impl(os.environ.get('DEEPTIME_KMEANS_IMPL'))


# ---------------------------------------------------------------------------------------------------------------------
# small cases, every value drawn

@st.composite
def frames_and_centers(draw, max_frames=64, max_dim=6, max_k=12, min_magnitude=0.):
    """min_magnitude > 0: nonzero values at least that large, so that squared differences do not underflow."""
    dtype = np.dtype(draw(st.sampled_from([np.float32, np.float64])))
    n = draw(st.integers(1, max_frames))
    dim = draw(st.integers(1, max_dim))
    width = 8 * dtype.itemsize
    if min_magnitude > 0:
        magnitudes = st.floats(min_magnitude, 1e3, width=width)
        floats = st.one_of(st.just(0.), magnitudes, magnitudes.map(lambda x: -x))
    else:
        floats = st.floats(-1e3, 1e3, width=width, allow_nan=False, allow_infinity=False)
    # small integers give exact ties, floats everything else
    elements = st.one_of(st.integers(-8, 8).map(float), floats)
    X = draw(hnp.arrays(dtype, (n, dim), elements=elements))
    if draw(st.booleans()):
        k = draw(st.integers(1, min(n, max_k)))
        C = X[draw(st.lists(st.integers(0, n - 1), min_size=k, max_size=k))]
    else:
        C = draw(hnp.arrays(dtype, (draw(st.integers(1, max_k)), dim), elements=elements))
    return np.ascontiguousarray(X), np.ascontiguousarray(C)


def squared_distances(X, C):
    X, C = X.astype(np.float64), C.astype(np.float64)
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)


def assert_nearest(X, C, labels):
    """Every frame is assigned to a closest center, up to the rounding error of a float distance."""
    d2 = squared_distances(X, C)
    eps = np.finfo(X.dtype).eps
    scale = (X.astype(np.float64) ** 2).sum(1) + (C.astype(np.float64) ** 2).sum(1).max()
    allowed = 4 * (X.shape[1] + 2) * eps * scale + 1e3 * np.finfo(X.dtype).tiny
    excess = d2[np.arange(len(X)), labels] - d2.min(1)
    assert (excess <= allowed).all(), f"frame {np.argmax(excess - allowed)} not assigned to a closest center"


def target_near_ties(X, C):
    if len(C) > 1:
        d2 = np.sort(squared_distances(X, C), axis=1)
        target(-float(np.min((d2[:, 1] - d2[:, 0]) / (d2[:, 1] + 1e-300))), label="relative gap to 2nd center")


@fuzz(frames_and_centers(), st.sampled_from([1, 2, 3]))
def test_assign_is_nearest(data, n_threads):
    X, C = data
    target_near_ties(X, C)
    labels = impl.assign(X, C, n_threads)
    assert labels.shape == (len(X),) and labels.min() >= 0 and labels.max() < len(C)
    assert_nearest(X, C, labels)


@fuzz(frames_and_centers(), st.sampled_from([1, 2, 3]))
def test_step_moves_centers_to_means(data, n_threads):
    X, C = data
    target_near_ties(X, C)
    new_centers, labels = impl.kmeans.cluster(X, C, n_threads)
    assert new_centers.shape == C.shape and new_centers.dtype == X.dtype
    assert_nearest(X, C, labels)
    allowed = 4 * len(X) * np.finfo(X.dtype).eps * np.abs(X).max(initial=0) + 1e3 * np.finfo(X.dtype).tiny
    for j in range(len(C)):
        members = X[labels == j]
        if len(members) == 0:
            assert_array_equal(new_centers[j], C[j], err_msg=f"center {j} without frames moved")
        else:
            np.testing.assert_allclose(new_centers[j], members.astype(np.float64).mean(0), rtol=0, atol=allowed,
                                       err_msg=f"center {j} is not the mean of its frames")


@fuzz(frames_and_centers(), st.integers(1, 6))
def test_loop_equals_steps(data, max_iter):
    X, C = data
    # tolerance -1 never converges, so the loop runs max_iter steps
    centers, code, iterations, inertias = impl.kmeans.cluster_loop(X, C.copy(), 1, max_iter, -1., None)
    assert (code, iterations, len(inertias)) == (1, max_iter, max_iter)
    step = C
    for _ in range(max_iter):
        step, _ = impl.kmeans.cluster(X, step, 1)
    assert_array_equal(centers, step)


@fuzz(frames_and_centers(), st.integers(1, 6), st.sampled_from([1, 2, 3]))
def test_inertias(data, max_iter, n_threads):
    """Lloyd never increases the cost; the reported inertia is the cost of the returned centers."""
    X, C = data
    centers, _, _, inertias = impl.kmeans.cluster_loop(X, C.copy(), n_threads, max_iter, -1., None)
    inertias = inertias.astype(np.float64)
    cost = squared_distances(X, centers).min(1).sum()
    slack = 8 * (len(X) + X.shape[1]) * np.finfo(X.dtype).eps * max(inertias.max(), cost) + 1e3 * np.finfo(X.dtype).tiny
    assert (np.diff(inertias) <= slack).all(), f"inertia increased: {inertias}"
    assert abs(inertias[-1] - cost) <= slack, f"inertia {inertias[-1]}, cost of the returned centers {cost}"


@fuzz(frames_and_centers(), st.integers(0, 2 ** 31 - 1))
def test_kmeans_plusplus_picks_frames(data, seed):
    X, C = data
    k = min(len(C), len(X))
    centers = impl.kmeans.init_centers_kmpp(X, k, seed, 1, None)
    assert centers.shape == (k, X.shape[1])
    assert (centers[:, None, :] == X[None, :, :]).all(-1).any(1).all(), "a center is not a frame"
    assert_array_equal(centers, impl.kmeans.init_centers_kmpp(X, k, seed, 1, None), err_msg="not reproducible")


@fuzz(frames_and_centers(min_magnitude=2. ** -10), st.integers(-20, 20), st.integers(1, 30),
      st.sampled_from([0., 1e-5, -1.]), st.integers(0, 2 ** 31 - 1))
def test_power_of_two_scaling_is_exact(data, exponent, max_iter, tolerance, seed):
    """Scaling by 2**m is exact in floating point and commutes with every operation of k-means, bit by bit."""
    X, C = data
    s = X.dtype.type(2.) ** exponent
    k = min(len(C), len(X))
    assert_array_equal(impl.kmeans.init_centers_kmpp(X * s, k, seed, 1, None),
                       impl.kmeans.init_centers_kmpp(X, k, seed, 1, None) * s, err_msg="k-means++")
    centers, code, iterations, inertias = impl.kmeans.cluster_loop(X, C.copy(), 1, max_iter, tolerance, None)
    scaled = impl.kmeans.cluster_loop(X * s, C * s, 1, max_iter, tolerance, None)
    assert (scaled[1], scaled[2]) == (code, iterations)
    assert_array_equal(scaled[0], centers * s, err_msg="centers")
    assert_array_equal(scaled[3], inertias * s * s, err_msg="inertias")


@fuzz(frames_and_centers(), st.sampled_from([1, 2, 3]))
def test_converged_centers_are_a_fixed_point(data, n_threads):
    """Converged centers are the means of the frames closest to them, so one more step does not move them."""
    X, C = data
    centers, code, _, _ = impl.kmeans.cluster_loop(X, C.copy(), n_threads, 300, 0., None)
    if code != 0:
        return
    target_near_ties(X, centers)
    stepped, _ = impl.kmeans.cluster(X, centers, n_threads)
    allowed = 4 * len(X) * np.finfo(X.dtype).eps * np.abs(X).max(initial=0) + 1e3 * np.finfo(X.dtype).tiny
    np.testing.assert_allclose(stepped, centers, rtol=0, atol=allowed, err_msg="converged, but a step moves centers")


# ---------------------------------------------------------------------------------------------------------------------
# large cases: drawn parameters, data generated from a drawn seed

DIMS = [1, 1, 2, 2, 3, 5, 5, 8, 15, 16, 17, 30, 64, 100]
KS = [1, 2, 3, 5, 7, 15, 16, 17, 31, 40, 100, 255, 256, 300, 0]  # 0: as many centers as frames
THREADS = [0, 1, 1, 2, 3, 5, 16]
KINDS = ['blobs', 'blobs', 'uniform', 'grid', 'grid', 'duplicates', 'line', 'offset', 'scales', 'constant', 'heavy']
INITS = ['frames', 'frames', 'box', 'far', 'dup', 'same', 'kmpp', 'kmpp']
NON_FINITE = {'nan': np.nan, 'inf': np.inf, '-inf': -np.inf}


def make_data(rng, kind, n, dim, dtype):
    """Returns data and whether it is integer valued with small magnitude (all distances exact in float32)."""
    exact = False
    if kind == 'blobs':
        m = int(rng.integers(1, 9))
        centers = rng.normal(scale=rng.choice([0.5, 3., 30.]), size=(m, dim))
        X = centers[rng.integers(m, size=n)] + rng.normal(size=(n, dim))
    elif kind == 'uniform':
        X = rng.uniform(-1, 1, size=(n, dim))
    elif kind == 'grid':
        # few integer values per coordinate: many exact ties and duplicated frames
        hi = int(rng.choice([1, 2, 3, 10]))
        X = rng.integers(-hi, hi + 1, size=(n, dim)).astype(float)
        exact = True
    elif kind == 'duplicates':
        m = int(rng.integers(1, 12))
        X = rng.integers(-5, 6, size=(m, dim)).astype(float)[rng.integers(m, size=n)]
        exact = True
    elif kind == 'line':
        direction = rng.normal(size=dim)
        X = np.outer(rng.integers(-20, 21, size=n), direction)
    elif kind == 'offset':
        X = rng.normal(size=(n, dim)) + rng.choice([1e2, 1e3, 1e5]) * rng.normal(size=dim)
    elif kind == 'scales':
        X = rng.normal(size=(n, dim)) * 10. ** rng.uniform(-3, 3, size=dim)
    elif kind == 'constant':
        X = np.tile(rng.normal(size=dim), (n, 1))
    elif kind == 'heavy':
        X = rng.standard_t(1.5, size=(n, dim))
    else:
        raise ValueError(kind)
    if not exact and rng.random() < 0.25:
        X = X * 10. ** rng.integers(-6, 7)
    return np.ascontiguousarray(X.astype(dtype)), exact


def make_centers(rng, X, k, init, exact):
    n, dim = X.shape
    if init == 'kmpp' and n >= k:
        return impl.kmeans.init_centers_kmpp(X, k, int(rng.integers(0, 2 ** 31)), int(rng.choice([1, 3])), None)
    if init == 'box' and not exact:
        lo, hi = X.min(0).astype(float), X.max(0).astype(float)
        return np.ascontiguousarray(rng.uniform(lo, hi + (hi == lo), size=(k, dim)).astype(X.dtype))
    c = X[rng.choice(n, k, replace=n < k)].copy()
    if init == 'far':
        c[-1] = X.max() + (1000 if exact else 1e3 * (1 + abs(float(X.max()))))
    elif init == 'dup' and k > 1:
        c[int(rng.integers(1, k))] = c[0]
    elif init == 'same':
        c[:] = c[0]
    return np.ascontiguousarray(c)


class Case:
    def __init__(self, dtype, kind, n, dim, k, init, threads, max_iter, tolerance, seed, kmpp_seed, non_finite=()):
        self.params = dict(dtype=dtype, kind=kind, n=n, dim=dim, k=k, init=init, threads=threads, max_iter=max_iter,
                           tolerance=tolerance, seed=seed, kmpp_seed=kmpp_seed, non_finite=tuple(non_finite))
        self.n, self.dim, self.k, self.init, self.threads = n, dim, k, init, threads
        self.max_iter, self.tolerance, self.kmpp_seed, self.non_finite = max_iter, tolerance, kmpp_seed, non_finite
        rng = np.random.default_rng(seed)
        self.X, exact = make_data(rng, kind, n, dim, np.dtype(dtype))
        self.centers = make_centers(rng, self.X, k, init, exact)
        # centers from frames of integer data are integer valued, too
        self.exact = exact and init != 'box'

    def __repr__(self):
        # pastes into @example(...)
        return "Case(" + ", ".join(f"{key}={value!r}" for key, value in self.params.items()) + ")"


def limit_frames(n, dim, k, max_work):
    """Number of frames that keeps a case affordable."""
    if k * dim * n > max_work:
        n = max(k, int(max_work / (k * dim)))
    if k * n > 3e7:
        n = max(k, int(3e7 / k))
    return n


@st.composite
def cases(draw, non_finite=False, max_frames=3000, max_work=4e7):
    dtype = draw(st.sampled_from(['float64', 'float32']))
    kind = draw(st.sampled_from(KINDS))
    dim = draw(st.sampled_from(DIMS))
    # about uniform in log(n)
    bits = draw(st.integers(0, int(math.log2(max_frames))))
    n = draw(st.integers(2 ** bits, min(2 ** (bits + 1) - 1, max_frames)))
    k = draw(st.sampled_from(KS))
    k = n if k == 0 else min(k, n)
    n = limit_frames(n, dim, k, max_work)
    entries = ()
    if non_finite:
        entries = draw(st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, dim - 1),
                                          st.sampled_from(sorted(NON_FINITE))), min_size=1, max_size=3))
    return Case(dtype, kind, n, dim, k, draw(st.sampled_from(INITS)), draw(st.sampled_from(THREADS)),
                draw(st.sampled_from([0, 1, 2, 5, 12, 40])), draw(st.sampled_from([-1., 0., 1e-5, 1e-2])),
                draw(st.integers(0, 2 ** 32 - 1)), draw(st.integers(0, 2 ** 31 - 1)), entries)


# boundaries of the kernels and corner cases, run every time
BOUNDARY_CASES = [
    Case('float32', 'blobs', n=600, dim=17, k=256, init='kmpp', threads=3, max_iter=12, tolerance=0., seed=1,
         kmpp_seed=2),
    Case('float64', 'grid', n=500, dim=16, k=17, init='same', threads=16, max_iter=40, tolerance=-1., seed=3,
         kmpp_seed=4),
    Case('float32', 'offset', n=2000, dim=15, k=16, init='far', threads=2, max_iter=5, tolerance=1e-5, seed=5,
         kmpp_seed=6),
    Case('float64', 'duplicates', n=300, dim=2, k=300, init='dup', threads=0, max_iter=12, tolerance=0., seed=7,
         kmpp_seed=8),
    Case('float32', 'scales', n=1000, dim=64, k=255, init='box', threads=5, max_iter=5, tolerance=1e-2, seed=9,
         kmpp_seed=10),
]


def boundary_cases(test):
    for case in BOUNDARY_CASES:
        test = example(case)(test)
    return test


# ---------------------------------------------------------------------------------------------------------------------
# references

def roundoff(dtype, dim):
    return (dim + 8) * float(np.finfo(dtype).eps)


def reference_means(X, assignments, centers):
    """Means of the assigned frames in float64, centers without frames stay."""
    k, dim = centers.shape
    counts = np.bincount(assignments, minlength=k)
    sums = np.zeros((k, dim))
    np.add.at(sums, assignments, X.astype(np.float64))
    out = centers.astype(np.float64).copy()
    out[counts > 0] = sums[counts > 0] / counts[counts > 0, None]
    return out, counts


def thread_range(n, tid, n_workers):
    size, rest = divmod(n, n_workers)
    begin = tid * size + min(tid, rest)
    return begin, begin + size + (1 if tid < rest else 0)


def step_means(X, assignments, centers, n_threads):
    """Means the way the step computes them: frames added up one after the other in the precision of the input
    per thread, threads in order, centers without frames stay."""
    k, dim = centers.shape
    sums, counts = np.zeros((k, dim), X.dtype), np.zeros(k, np.int64)
    n_workers = max(n_threads, 1)
    for tid in range(n_workers):
        begin, end = thread_range(len(X), tid, n_workers)
        part = np.zeros((k, dim), X.dtype)
        np.add.at(part, assignments[begin:end], X[begin:end])
        sums += part
        counts += np.bincount(assignments[begin:end], minlength=k)
    out = centers.copy()
    out[counts > 0] = sums[counts > 0] / counts[counts > 0, None].astype(X.dtype)
    return out


def mt19937_canonical(seed):
    """std::generate_canonical<double, 53> on std::mt19937(seed), after one draw for the first center."""
    bitgen = np.random.MT19937()
    bitgen._legacy_seeding(seed)
    first = int(bitgen.random_raw())

    def draw():
        lo, hi = int(bitgen.random_raw()), int(bitgen.random_raw())
        value = (float(lo) + float(hi) * 4294967296.) / 18446744073709551616.
        return value if value < 1. else math.nextafter(1., 0.)
    return first, draw


def sequential_sum(a):
    """Sum along the last axis in double, one element after the other like a C++ loop."""
    return np.cumsum(a.astype(np.float64), axis=-1)[..., -1]


def lower_bound(a, first, value):
    """std::lower_bound on a[first:], same probes also if a is not sorted (np.searchsorted probes differently)."""
    length = len(a) - first
    while length > 0:
        half = length >> 1
        if a[first + half] < value:
            first += half + 1
            length -= half + 1
        else:
            length = half
    return first


def blocked_sum(a, block=1024):
    """Sum in double: blocks of frames one element after the other, then the blocks in order."""
    return float(sequential_sum(np.array([sequential_sum(a[i:i + block]) for i in range(0, len(a), block)])))


def reference_kmeans_plusplus(X, k, seed, first_center, exact):
    """Port of initKmeansPlusPlus with one thread, same arithmetic: for data whose squared distances are exact, or
    in fewer than 16 dimensions where xx - 2xy + yy is used. Returns None if it does not apply.
    Mirrors the number of trials, the block size of the potential sums and the random numbers of the C++ code."""
    n, dim = X.shape
    T = X.dtype.type
    if dim < 16:
        norms = sequential_sum(X * X)

        def squared_distances_to(i):
            # inner product of the products in the precision of the input, summed up in double
            result = sequential_sum(X[i] * X).astype(T)
            result = (result.astype(np.float64) * -2.).astype(T)
            return (result.astype(np.float64) + (norms[i] + norms)).astype(T)
    elif exact:
        def squared_distances_to(i):
            return ((X.astype(np.float64) - X[i].astype(np.float64)) ** 2).sum(axis=1).astype(T)
    else:
        return None
    n_trials = int(2 + math.log(k))
    _, canonical = mt19937_canonical(seed)
    matches = np.nonzero((X == first_center).all(axis=1))[0]
    if len(matches) == 0:
        return None
    centers = [X[matches[0]]]
    distances = np.minimum(squared_distances_to(matches[0]), np.finfo(T).max)
    # negative values (rounding) do not enter the cumulative sum
    cumsum = np.cumsum(np.maximum(distances.astype(np.float64), 0.))
    potential = cumsum[-1]
    for _ in range(1, k):
        trials = sorted(potential * canonical() for _ in range(n_trials))
        ids, lower = [], 0
        for value in trials:
            lower = lower_bound(cumsum, lower, value)
            ids.append(lower if lower < n else n - 1)
        candidates = [np.minimum(squared_distances_to(i), distances) for i in ids]
        potentials = [blocked_sum(c) for c in candidates]
        best = int(np.argmin(potentials))
        potential, distances = potentials[best], candidates[best]
        cumsum = np.cumsum(np.maximum(distances.astype(np.float64), 0.))
        centers.append(X[ids[best]])
    return np.array(centers)


_PORT_IN_SYNC = {}


def port_in_sync():
    """The port relies on how the standard library turns random bits into doubles; checked once on a small case."""
    if id(impl) not in _PORT_IN_SYNC:
        X = np.random.default_rng(0).integers(-9, 10, size=(200, 3)).astype(np.float64)
        centers = impl.kmeans.init_centers_kmpp(X, 20, 1234, 1, None)
        ref = reference_kmeans_plusplus(X, 20, 1234, centers[0], True)
        _PORT_IN_SYNC[id(impl)] = ref is not None and np.array_equal(ref, centers)
    return _PORT_IN_SYNC[id(impl)]


def stopping_rule_holds(inertias, tolerance, code, iterations, max_iter):
    """Replays the convergence test of cluster_loop on the returned inertias, in their precision."""
    T = inertias.dtype.type
    previous, converged_at = T(0), None
    for i, cost in enumerate(inertias):
        change = np.abs(cost - previous) / cost if cost != 0 else T(0)
        previous = cost
        if change <= T(tolerance):
            converged_at = i
            break
    if converged_at is not None:
        return iterations == converged_at + 1 and code == 0
    return iterations == max_iter and code == 1


# ---------------------------------------------------------------------------------------------------------------------
# properties of large cases

@fuzz(cases())
@boundary_cases
def test_step(case):
    """Single Lloyd step: assignment optimal up to rounding (exact including ties for integer data), means as the
    step sums them, centers without frames stay, independent of the number of threads, same assignment as assign."""
    X, c, nt = case.X, case.centers, case.threads
    k, dim = c.shape
    new_centers, assignments = impl.kmeans.cluster(X, c, nt)
    assert new_centers.shape == c.shape and new_centers.dtype == X.dtype and assignments.shape == (len(X),)
    assert 0 <= assignments.min() and assignments.max() < k

    D = cdist(X.astype(np.float64), c.astype(np.float64), 'sqeuclidean')
    closest = D.min(axis=1)
    if case.exact:
        # distances are exact in both precisions: the first of the closest centers has to be chosen
        wrong = np.nonzero(assignments != D.argmin(axis=1))[0]
        assert not len(wrong), f"{len(wrong)} frames not assigned to the first closest center, e.g. {wrong[0]}"
    else:
        assigned = D[np.arange(len(X)), assignments]
        slack = closest * 8 * roundoff(X.dtype, dim) + 1e3 * float(np.finfo(X.dtype).tiny)
        wrong = np.nonzero(assigned > closest + slack)[0]
        assert not len(wrong), f"{len(wrong)} frames not assigned to a closest center, e.g. {wrong[0]}"

    empty = np.bincount(assignments, minlength=k) == 0
    assert_array_equal(new_centers[empty], c[empty], err_msg="center without frames moved")
    with np.errstate(all='ignore'):
        assert_array_equal(new_centers, step_means(X, assignments, c, nt), err_msg="means")
    if case.exact and np.abs(X).max() * len(X) < 2 ** 24:
        # sums of small integers are exact: independent of the order they are added up in
        assert_array_equal(new_centers, reference_means(X, assignments, c)[0].astype(X.dtype),
                           err_msg="means of integer data not exact")

    for other in sorted({0, 1, 2, 7} - {nt}):
        centers2, assignments2 = impl.kmeans.cluster(X, c, other)
        assert_array_equal(assignments2, assignments, err_msg=f"assignment with {other} instead of {nt} threads")
        with np.errstate(all='ignore'):
            assert_array_equal(centers2, step_means(X, assignments, c, other),
                               err_msg=f"means with {other} threads are not the sums of {max(other, 1)} blocks")
    for other in (1, 3):
        assert_array_equal(impl.assign(X, c, other), assignments,
                           err_msg=f"assign() with {other} threads differs from the assignment of the step")


@fuzz(cases())
@boundary_cases
def test_loop(case):
    """The loop, which skips frames by bounds, equals repeated single steps bit by bit; each inertia is the cost of
    the centers of its iteration; the stopping rule; float64 centers against a numpy Lloyd."""
    X, c, nt, max_iter, tolerance = case.X, case.centers, case.threads, case.max_iter, case.tolerance
    centers, code, iterations, inertias = impl.kmeans.cluster_loop(X, c.copy(), nt, max_iter, tolerance, None)
    assert centers.shape == c.shape and centers.dtype == X.dtype
    assert len(inertias) == iterations and inertias.dtype == X.dtype
    if max_iter == 0:
        assert (iterations, code) == (0, 0)
        assert_array_equal(centers, c)
        return
    assert 1 <= iterations <= max_iter and code in (0, 1)
    assert stopping_rule_holds(inertias, tolerance, code, iterations, max_iter), \
        f"stopping rule violated, code {code}, {iterations}/{max_iter} iterations, inertias {inertias[-3:]}"

    # the same number of single steps, which do not use bounds
    step_centers = c.copy()
    X64 = X.astype(np.float64)
    for i in range(iterations):
        step_centers, _ = impl.kmeans.cluster(X, step_centers, nt)
        assignments = impl.assign(X, step_centers, nt)
        cost = ((X64 - step_centers.astype(np.float64)[assignments]) ** 2).sum()
        allowed = (4 * len(X) + 64) * float(np.finfo(X.dtype).eps) * cost + 1e3 * float(np.finfo(X.dtype).tiny)
        assert abs(float(inertias[i]) - cost) <= allowed, f"inertia {i} is {inertias[i]:.9g}, from steps {cost:.9g}"
    assert_array_equal(centers, step_centers, err_msg=f"centers after {iterations} iterations vs single steps")

    # float64 against an independent Lloyd; skipped if a frame is about equally close to two centers on the way
    if X.dtype == np.float64 and len(c) > 1:
        ref, clear = c.copy(), True
        for _ in range(iterations):
            D = cdist(X, ref, 'sqeuclidean')
            part = np.partition(D, 1, axis=1)
            clear &= bool(np.all(part[:, 1] - part[:, 0] > 1e-9 * part[:, 1]))
            ref, _ = reference_means(X, D.argmin(axis=1), ref)
        if clear:
            scale = np.abs(X).max() + 1e-300
            assert np.abs(centers - ref).max() <= 1e-8 * scale, \
                f"centers differ from the numpy Lloyd by {np.abs(centers - ref).max():.3g} (scale {scale:.3g})"


@fuzz(cases())
@boundary_cases
def test_kmeans_plusplus(case):
    """k-means++: centers are frames, reproducible, independent of the number of threads, equal to a port of the
    algorithm for integer data and for any data in fewer than 16 dimensions."""
    X, k, seed = case.X, case.k, case.kmpp_seed
    if len(X) < k + 1:
        with pytest.raises((ValueError, RuntimeError)):
            impl.kmeans.init_centers_kmpp(X, len(X) + 1, seed, 1, None)
    centers = impl.kmeans.init_centers_kmpp(X, k, seed, case.threads if case.threads > 0 else 1, None)
    assert centers.shape == (k, X.shape[1]) and centers.dtype == X.dtype
    rows = {row.tobytes() for row in X}
    assert all(row.tobytes() in rows for row in centers), "center is not a frame of the data"
    for other in (1, 2, 5):
        assert_array_equal(impl.kmeans.init_centers_kmpp(X, k, seed, other, None), centers,
                           err_msg=f"differs with {other} threads")
    serial = impl.kmeans.init_centers_kmpp(X, k, seed, 1, None)
    with np.errstate(all='ignore'):
        ref = reference_kmeans_plusplus(X, k, seed, serial[0], case.exact) if port_in_sync() else None
    if ref is not None:
        assert_array_equal(serial, ref, err_msg="differs from the reference port")
    if case.exact:
        other = np.float32 if X.dtype == np.float64 else np.float64
        assert_array_equal(impl.kmeans.init_centers_kmpp(X.astype(other), k, seed, 1, None).astype(np.float64),
                           centers.astype(np.float64), err_msg="float32 and float64 differ on integer data")


@fuzz(cases(non_finite=True))
def test_non_finite_frames(case):
    """Non-finite values in a few frames: terminates, loop and single steps agree, finite frames are assigned."""
    X = case.X.copy()
    for row, col, value in case.non_finite:
        X[row, col] = NON_FINITE[value]
    c, nt = case.centers, case.threads
    centers, code, iterations, inertias = impl.kmeans.cluster_loop(X, c.copy(), nt, max(case.max_iter, 1),
                                                                   case.tolerance, None)
    step_centers = c.copy()
    for _ in range(iterations):
        step_centers, _ = impl.kmeans.cluster(X, step_centers, nt)
    assert_array_equal(centers, step_centers, err_msg="loop differs from single steps")
    dtraj = impl.assign(X, c, nt if nt > 0 else 1)
    if np.isfinite(c).all():
        assert (dtraj[np.isfinite(X).all(axis=1)] >= 0).all(), "finite frame not assigned"
    assert dtraj.min() >= -1 and dtraj.max() < len(c), "assignment out of range"
    if case.n >= case.k:
        impl.kmeans.init_centers_kmpp(X, case.k, case.kmpp_seed, 1, None)


def test_reference_port_in_sync():
    if sys.platform != 'linux':
        pytest.skip("random number distributions of other standard libraries may differ")
    assert port_in_sync()
