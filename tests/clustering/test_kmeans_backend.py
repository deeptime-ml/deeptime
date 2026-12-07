"""The `backend` argument of the k-means estimators and of the cluster models."""
import signal
import sys
import threading

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from deeptime.clustering import ClusterModel, KMeans, KMeansModel, MiniBatchKMeans, kmeans_plusplus, metrics
from deeptime.clustering._backend import BACKENDS


def blobs(dtype=np.float64, n=3000, dim=3, k=6):
    """Frames around k means that are far apart, and one frame of each blob to start from."""
    rng = np.random.default_rng(0)
    labels = rng.integers(k, size=n)
    frames = (50. * labels[:, None] + rng.normal(size=(n, dim))).astype(dtype)
    return frames, frames[[np.flatnonzero(labels == j)[0] for j in range(k)]]


def rounding(frames):
    """What the mean of all frames can be off by."""
    return 4 * len(frames) * np.finfo(frames.dtype).eps * np.abs(frames).max()


def fit(backend, frames, start, **kw):
    return KMeans(len(start), initial_centers=start, backend=backend, **kw).fit(frames).fetch_model()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_jobs", [1, 3])
def test_backends_agree(dtype, n_jobs):
    frames, start = blobs(dtype)
    cpp, zig = [fit(backend, frames, start, n_jobs=n_jobs) for backend in BACKENDS]
    assert (cpp.backend, zig.backend) == BACKENDS
    assert cpp.converged and zig.converged
    assert zig.cluster_centers.dtype == cpp.cluster_centers.dtype == dtype
    assert_allclose(zig.cluster_centers, cpp.cluster_centers, rtol=0, atol=rounding(frames))
    relative = 4 * len(frames) * np.finfo(dtype).eps
    assert_allclose(zig.inertias, cpp.inertias, rtol=relative)
    assert_allclose(zig.inertia, zig.score(frames, n_jobs=n_jobs), rtol=relative)
    assert_array_equal(zig.transform(frames, n_jobs=n_jobs), cpp.transform(frames, n_jobs=n_jobs))


def test_backends_take_the_same_steps():
    frames, _ = blobs()
    # several of these start in the same blob, so that the centers move for some steps
    start = frames[np.random.default_rng(1).choice(len(frames), 6, replace=False)]
    cpp, zig = [fit(backend, frames, start, max_iter=10, tolerance=-1.) for backend in BACKENDS]
    assert not np.allclose(zig.cluster_centers, start, rtol=0, atol=1.)
    assert_allclose(zig.cluster_centers, cpp.cluster_centers, rtol=0, atol=rounding(frames))
    # not the same inertias: c++ takes the frames as they were assigned before the centers moved
    assert len(zig.inertias) == len(cpp.inertias) == 10 and (np.diff(zig.inertias) <= 0).all()
    assert_allclose(zig.inertia, zig.score(frames), rtol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_kmeans_plusplus_finds_the_blobs(backend):
    frames, _ = blobs()
    for seed in range(5):
        centers = kmeans_plusplus(frames, 6, seed=seed, backend=backend)
        assert_array_equal(np.sort(np.rint(centers[:, 0] / 50.)), np.arange(6))
    model = KMeans(6, fixed_seed=True, backend=backend).fit(frames).fetch_model()
    assert_array_equal(np.sort(np.rint(model.cluster_centers[:, 0] / 50.)), np.arange(6))


@pytest.mark.parametrize("backend", BACKENDS)
def test_kmeans_plusplus_draws(backend):
    # from 0, the frame at 2 is drawn 4 times as often as the one at -1 and is the better one: taken 24 times in 25
    frames = np.zeros((1000, 1))
    frames[400], frames[900] = 2, -1
    picks = [kmeans_plusplus(frames, 2, seed=seed, n_jobs=1, backend=backend) for seed in range(1000)]
    second = np.array([centers[1, 0] for centers in picks if centers[0, 0] == 0])
    assert .93 < np.mean(second == 2) < .99


@pytest.mark.parametrize("backend", BACKENDS)
def test_kmeans_plusplus_takes_each_point_once(backend):
    points = np.arange(40.)[:, None] * [1., -2., .5]
    frames = np.random.default_rng(0).permutation(np.repeat(points, 30, axis=0))
    for seed in range(5):
        centers = kmeans_plusplus(frames, 40, seed=seed, backend=backend)
        assert_array_equal(centers[np.argsort(centers[:, 0])], points)


def test_zig_kmeans_plusplus_seed():
    frames, _ = blobs(n=20000)  # enough for the passes to run on several threads
    centers = kmeans_plusplus(frames, 30, seed=5, backend='zig')
    assert_array_equal(centers, kmeans_plusplus(frames, 30, seed=5, n_jobs=3, backend='zig'))
    assert not np.array_equal(centers[0], kmeans_plusplus(frames, 30, seed=6, backend='zig')[0])
    assert not np.array_equal(kmeans_plusplus(frames, 30, backend='zig'), kmeans_plusplus(frames, 30, backend='zig'))


@pytest.mark.parametrize("backend", BACKENDS)
def test_init_callback(backend):
    frames, _ = blobs()
    calls = []
    KMeans(6, backend=backend).fit(frames, callback_init_centers=lambda: calls.append(1))
    assert len(calls) == 6

    def callback():
        raise KeyError("from the callback")

    with pytest.raises(KeyError, match="from the callback"):
        KMeans(6, backend=backend).fit(frames, callback_init_centers=callback)


@pytest.mark.parametrize("backend", BACKENDS)
def test_more_centers_than_frames(backend):
    with pytest.raises(ValueError):
        kmeans_plusplus(np.ones((3, 2)), 4, backend=backend)


def test_zig_sums_in_double():
    # added up in float32, a large frame would swallow the small ones after it
    start = np.zeros((1, 1), dtype=np.float32)
    frames = np.array([2 ** 25] + 1000 * [1], dtype=np.float32)[:, None]
    model = fit('zig', frames, start, max_iter=1, n_jobs=1)
    assert model.cluster_centers[0, 0] == np.float32(frames.mean(dtype=np.float64))
    frames = np.array([2 ** 13, -2 ** 13] + 500 * [1, -1], dtype=np.float32)[:, None]
    model = fit('zig', frames, start, max_iter=1, n_jobs=1)
    assert model.inertia == np.float32((frames.astype(np.float64) ** 2).sum())


def test_mini_batch():
    frames, start = blobs()
    models = []
    for backend in BACKENDS:
        np.random.seed(3)  # the fit shuffles the frames with the global generator
        estimator = MiniBatchKMeans(len(start), batch_size=500, max_iter=3, initial_centers=start, backend=backend)
        models.append(estimator.fit(frames).fetch_model())
    assert models[1].backend == 'zig'
    assert_allclose(models[1].cluster_centers, models[0].cluster_centers, rtol=0, atol=rounding(frames))
    assert_allclose(models[1].inertias, models[0].inertias, rtol=1e-10)


@pytest.mark.parametrize("make", [
    lambda: KMeans(2, backend='fortran'),
    lambda: MiniBatchKMeans(2, backend='fortran'),
    lambda: KMeansModel(np.eye(2), 'euclidean', backend='fortran'),
    lambda: ClusterModel(np.eye(2), backend='fortran'),
], ids=["KMeans", "MiniBatchKMeans", "KMeansModel", "ClusterModel"])
def test_unknown_backend(make):
    with pytest.raises(ValueError, match="backend"):
        make()


def test_zig_has_the_euclidean_metric_only(monkeypatch):
    monkeypatch.setitem(metrics._mapping, 'other', metrics['euclidean'])
    frames, start = blobs()
    fit('c++', frames, start, metric='other')
    with pytest.raises(ValueError, match="euclidean"):
        fit('zig', frames, start, metric='other')
    with pytest.raises(ValueError, match="euclidean"):
        ClusterModel(start, metric='other', backend='zig').transform(frames)


@pytest.mark.parametrize("backend", BACKENDS)
def test_loop_callback(backend):
    frames, start = blobs()
    calls = []
    estimator = KMeans(len(start), initial_centers=start, max_iter=4, tolerance=-1., backend=backend)
    estimator.fit(frames, callback_loop=lambda: calls.append(1))
    assert len(calls) == 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_error_of_the_loop_callback(backend):
    frames, start = blobs()
    calls = []

    def callback():
        calls.append(1)
        raise KeyError("from the callback")

    estimator = KMeans(len(start), initial_centers=start, max_iter=4, tolerance=-1., backend=backend)
    with pytest.raises(KeyError, match="from the callback"):
        estimator.fit(frames, callback_loop=callback)
    assert len(calls) == 1


@pytest.mark.skipif(sys.platform == 'win32', reason="needs a signal from another thread")
def test_interrupt_during_a_zig_step():
    """The handler of a signal runs when the loop calls back into Python; what it raises must come out of fit."""
    frames, start = blobs()

    class Interrupt(Exception):
        pass

    def handler(*_):
        raise Interrupt

    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(0.05, signal.raise_signal, [signal.SIGINT])
    try:
        timer.start()
        with pytest.raises(Interrupt):
            # more steps than fit in a minute: the test fails instead of hanging if the interrupt is lost
            KMeans(len(start), initial_centers=start, max_iter=10 ** 7, tolerance=-1., backend='zig').fit(frames)
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize("kind, dtype", [
    ("strided", np.float64), ("fortran", np.float64), ("list", np.float64), ("one dimension", np.float64),
    ("int64", np.float64), ("int16", np.float32), ("float32 frames, float64 centers", np.float64),
])
def test_input_kinds(kind, dtype):
    frames, start = blobs()
    data = {
        "strided": lambda: np.repeat(frames, 2, axis=0)[::2],
        "fortran": lambda: np.asfortranarray(frames),
        "list": lambda: [frames[:1000], frames[1000:]],
        "one dimension": lambda: frames[:, 0],
        "int64": lambda: np.rint(frames).astype(np.int64),
        "int16": lambda: np.rint(frames).astype(np.int16),
        "float32 frames, float64 centers": lambda: frames.astype(np.float32),
    }[kind]()
    if kind == "one dimension":
        start = start[:, :1]
    elif kind.startswith("int"):
        start = np.rint(start).astype(data.dtype)
    cpp, zig = [fit(backend, data, start) for backend in BACKENDS]
    assert zig.cluster_centers.dtype == cpp.cluster_centers.dtype == dtype
    assert_allclose(zig.cluster_centers, cpp.cluster_centers, rtol=0, atol=rounding(frames.astype(dtype)))
    if kind != "list":
        assert_array_equal(zig.transform(data), cpp.transform(data))


def test_no_iterations():
    frames, start = blobs()
    cpp, zig = [fit(backend, frames, start, max_iter=0) for backend in BACKENDS]
    assert_array_equal(zig.cluster_centers, start)
    assert zig.converged == cpp.converged and len(zig.inertias) == len(cpp.inertias) == 0


@pytest.mark.parametrize("model", [KMeansModel, ClusterModel])
def test_model_transform(model):
    frames, start = blobs()
    labels = model(start, 'euclidean', backend='zig').transform(frames, n_jobs=2)
    assert_array_equal(labels, model(start, 'euclidean').transform(frames))
    assert_array_equal(labels, np.rint(frames[:, 0] / 50.))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [(50, 0), (0, 3)], ids=["no dimensions", "no frames"])
def test_empty_data(backend, shape):
    labels = ClusterModel(np.ones((15, shape[1])), backend=backend).transform(np.ones(shape))
    assert labels.shape == (shape[0],) and not labels.any()
