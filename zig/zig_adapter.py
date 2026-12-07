"""pytest plugin: deeptime's Euclidean k-means step and loop run in the Zig prototype (ZKM_LIB, ZKM_VARIANT)."""
import os

import numpy as np

import deeptime.clustering as dc
from zkm import Lib

_lib = Lib(os.environ['ZKM_LIB'])
_variant = int(os.environ.get('ZKM_VARIANT', '1'))
_break = bool(os.environ.get('ZKM_BREAK'))
_base = dc.metrics['euclidean']


def _prepare(chunk, centers):
    chunk, centers = np.ascontiguousarray(chunk), np.ascontiguousarray(centers)
    ok = (chunk.ndim == 2 and centers.ndim == 2 and chunk.dtype == centers.dtype
          and chunk.dtype in (np.float32, np.float64) and chunk.shape[1] == centers.shape[1])
    return chunk, centers, ok


class _KMeans:
    def __getattr__(self, name):
        return getattr(_base.kmeans, name)

    def cluster(self, chunk, centers, n_threads):
        chunk, centers, ok = _prepare(chunk, centers)
        if not ok:
            return _base.kmeans.cluster(chunk, centers, n_threads)
        new_centers, assignments, _ = _lib.step(chunk, centers, max(int(n_threads), 1), _variant)
        if _break and new_centers.size:
            new_centers[0, 0] += 1  # control: the tests have to notice
        return new_centers, assignments

    def cluster_loop(self, chunk, centers, n_threads, max_iter, tolerance, callback):
        chunk, centers, ok = _prepare(chunk, centers)
        if not ok or max_iter <= 0:
            return _base.kmeans.cluster_loop(chunk, centers, n_threads, max_iter, tolerance, callback)
        threads = max(int(n_threads), 1)
        T = chunk.dtype.type
        out = _lib.loop(chunk, centers, threads, int(max_iter), _variant)
        inertias = out[2].astype(chunk.dtype)
        # the stopping rule of the C++ loop, applied to the inertias afterwards
        prev, iterations, converged = T(0), int(max_iter), False
        with np.errstate(all='ignore'):
            for i, cost in enumerate(inertias):
                rel = abs(cost - prev) / cost if cost != 0 else T(0)
                prev = cost
                if rel <= T(tolerance):
                    iterations, converged = i + 1, True
                    break
        if iterations < max_iter:
            out = _lib.loop(chunk, centers, threads, iterations, _variant)
        if callback is not None:
            for _ in range(iterations - (1 if converged else 0)):
                callback()
        return out[0], 0 if converged else 1, iterations, inertias[:iterations]


class _Adapter:
    kmeans = _KMeans()

    def __getattr__(self, name):
        return getattr(_base, name)

    def assign(self, chunk, centers, n_threads):
        if os.environ.get('ZKM_CPP_ASSIGN'):
            return _base.assign(chunk, centers, n_threads)
        chunk, centers, ok = _prepare(chunk, centers)
        if not ok:
            return _base.assign(chunk, centers, n_threads)
        return _lib.step(chunk, centers, max(int(n_threads), 1), _variant)[1]


dc.metrics.register('euclidean', _Adapter())
