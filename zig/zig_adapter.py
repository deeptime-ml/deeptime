"""pytest plugin: deeptime's Euclidean k-means step, loop and assignment run in the Zig library.

ZKM_LIB names the build, default is the one that suits the CPU. ZKM_BREAK makes the step wrong, as a control.
"""
import os

import numpy as np

import deeptime.clustering as dc
import zkm

_lib = zkm.Lib(os.environ['ZKM_LIB']) if os.environ.get('ZKM_LIB') else zkm.load()
_break = bool(os.environ.get('ZKM_BREAK'))
_base = dc.metrics['euclidean']


def _prepare(chunk, centers, n_threads):
    """Contiguous arrays, a thread count, and whether the Zig library takes them: the C++ code reports the rest."""
    chunk, centers = np.ascontiguousarray(chunk), np.ascontiguousarray(centers)
    ok = (chunk.ndim == 2 and centers.ndim == 2 and chunk.dtype == centers.dtype and len(centers) > 0
          and chunk.dtype in (np.float32, np.float64) and chunk.shape[1] == centers.shape[1] > 0)
    return chunk, centers, max(int(n_threads), 1), ok


class _KMeans:
    def __getattr__(self, name):
        return getattr(_base.kmeans, name)

    def cluster(self, chunk, centers, n_threads):
        chunk, centers, threads, ok = _prepare(chunk, centers, n_threads)
        if not ok:
            return _base.kmeans.cluster(chunk, centers, n_threads)
        new_centers, assignment = _lib.step(chunk, centers, threads)
        if _break and new_centers.size:
            new_centers[0, 0] += 1  # control: the tests have to notice
        return new_centers, assignment

    def cluster_loop(self, chunk, centers, n_threads, max_iter, tolerance, callback):
        chunk, centers, threads, ok = _prepare(chunk, centers, n_threads)
        if not ok:
            return _base.kmeans.cluster_loop(chunk, centers, n_threads, max_iter, tolerance, callback)
        new_centers, _, converged, iterations, inertias = _lib.loop(chunk, centers, threads, int(max_iter),
                                                                    tolerance, callback)
        return new_centers, 0 if converged else 1, iterations, inertias


class _Adapter:
    kmeans = _KMeans()

    def __getattr__(self, name):
        return getattr(_base, name)

    def assign(self, chunk, centers, n_threads):
        chunk, centers, threads, ok = _prepare(chunk, centers, n_threads)
        if not ok:
            return _base.assign(chunk, centers, n_threads)
        return _lib.assign(chunk, centers, threads)


dc.metrics.register('euclidean', _Adapter())
