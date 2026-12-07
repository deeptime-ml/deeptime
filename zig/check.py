"""Checks the Zig k-means against NumPy on random data.

usage: python check.py [LIBRARY], default is the build that suits the CPU
"""
import ctypes as C
import itertools
import sys

import numpy as np

import zkm


def data(kind, n, dim, k, dtype, rng):
    if kind == 'blobs':
        means = rng.normal(scale=6., size=(12, dim))
        frames = means[rng.integers(12, size=n)] + rng.normal(size=(n, dim))
    else:  # grid: distances of small integers are exact, and many of them tie
        frames = rng.integers(-3, 4, size=(n, dim))
    frames = np.ascontiguousarray(frames, dtype=dtype)
    return frames, frames[rng.choice(n, k, replace=False)].copy()


def squared_distances(frames, centers):
    return ((frames[:, None, :].astype(np.float64) - centers[None, :, :]) ** 2).sum(-1)


def check_step(frames, centers, new_centers, assignment, exact):
    """The assignment is to a closest center, on a grid the first one, and the new centers are the means."""
    eps = np.finfo(frames.dtype).eps
    distances = squared_distances(frames, centers)
    if exact:
        assert np.array_equal(assignment, distances.argmin(1))
    chosen = distances[np.arange(len(frames)), assignment]
    assert np.all(chosen <= distances.min(1) * (1 + 4 * (frames.shape[1] + 8) * eps))
    counts = np.bincount(assignment, minlength=len(centers))[:, None]
    sums = np.zeros(centers.shape)
    np.add.at(sums, assignment, frames)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), centers)
    assert np.allclose(new_centers, means, rtol=0, atol=len(frames) * eps * (1 + np.abs(frames).max()))


def check_loop(lib, frames, centers, threads, steps=8):
    """The loop takes the same steps as the step, and reports their costs."""
    out_centers, assignment, converged, iterations, inertias = lib.loop(frames, centers, threads, steps)
    assert (iterations, converged) == (steps, False)
    for inertia in inertias:
        centers, _ = lib.step(frames, centers, threads)
        cost = squared_distances(frames, centers).min(1).sum()
        assert abs(inertia - cost) <= 4 * len(frames) * np.finfo(frames.dtype).eps * cost
    assert np.array_equal(out_centers, centers)
    assert np.array_equal(assignment, lib.assign(frames, centers, threads))


def check_stopping(lib, frames, centers, threads, max_iter=25):
    """The loop stops by the rule of deeptime's C++ loop, and calls back after every other step."""
    inertias = lib.loop(frames, centers, threads, max_iter)[4]
    for tolerance in (0.3, 1e-2, 1e-4, 0.):
        float_type, previous, expected = frames.dtype.type, 0, (max_iter, False)
        for i, cost in enumerate(inertias):
            change = abs(cost - previous) / cost if cost != 0 else 0
            previous = cost
            if change <= float_type(tolerance):
                expected = (i + 1, True)
                break
        calls = []
        out_centers, _, converged, iterations, out_inertias = lib.loop(frames, centers, threads, max_iter, tolerance,
                                                                       lambda: calls.append(1))
        assert (iterations, converged) == expected and len(calls) == iterations - converged
        assert np.array_equal(out_inertias, inertias[:iterations])
        assert np.array_equal(out_centers, lib.loop(frames, centers, threads, iterations)[0])
    out_centers, assignment, converged, iterations, _ = lib.loop(frames, centers, threads, 0)
    assert np.array_equal(out_centers, centers) and converged and iterations == 0
    assert np.array_equal(assignment, lib.assign(frames, centers, threads))


def metrics(dtype):
    """The Euclidean metric as the two kinds of C function that the step takes."""
    c_float = C.c_float if dtype == np.float32 else C.c_double
    pointer = C.POINTER(c_float)

    def distances(x, ys, k, dim):
        return np.sqrt(squared_distances(np.ctypeslib.as_array(x, (1, dim)), np.ctypeslib.as_array(ys, (k, dim)))[0])

    @C.CFUNCTYPE(c_float, C.c_void_p, pointer, pointer, C.c_size_t)
    def pair(_, x, y, dim):
        return distances(x, y, 1, dim)[0]

    @C.CFUNCTYPE(None, C.c_void_p, pointer, pointer, C.c_size_t, C.c_size_t, pointer)
    def batch(_, x, ys, k, dim, out):
        np.ctypeslib.as_array(out, (k,))[:] = distances(x, ys, k, dim)

    return {'pair': pair, 'batch': batch}


def main():
    lib = zkm.Lib(sys.argv[1]) if len(sys.argv) > 1 else zkm.load()
    rng = np.random.default_rng(0)
    cases = list(itertools.product(('blobs', 'grid'), (np.float32, np.float64), (2, 3, 5, 30), (1, 7, 150), (1, 3)))
    for kind, dtype, dim, k, threads in cases:
        frames, centers = data(kind, 2000, dim, k, dtype, rng)
        assignment = lib.assign(frames, centers, threads)
        new_centers, step_assignment = lib.step(frames, centers, threads)
        assert np.array_equal(assignment, step_assignment)
        check_step(frames, centers, new_centers, assignment, exact=kind == 'grid')
        for metric_kind, metric in metrics(dtype).items():
            few = frames[:150]
            check_step(few, centers, *lib.step(few, centers, threads, metric, metric_kind), exact=kind == 'grid')
        check_loop(lib, frames, centers, threads)
        check_stopping(lib, frames, centers, threads)
        for empty in (frames[:, :0], centers[:0]):
            try:
                lib.assign(frames if empty.shape[1] else empty, empty, threads)
            except ValueError:
                continue
            raise AssertionError('no dimensions or no centers must be refused')
    print(f'{lib.info()}: {len(cases)} cases passed')


if __name__ == '__main__':
    main()
