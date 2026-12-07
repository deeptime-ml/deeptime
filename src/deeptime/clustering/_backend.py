"""The code that runs a clustering: the bindings registered for its metric, or the Zig library."""
import functools
import secrets

import numpy as np

from . import _clustering_bindings as _bd
from . import _zig
from ._metric import metrics

BACKENDS = ('c++', 'zig')


def check_backend(backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend}, available backends: {BACKENDS}")
    return backend


def implementation(metric: str, backend: str = 'c++'):
    """The implementation of `metric` in the layout of the bindings: `assign`, `kmeans.cluster_loop` and so on."""
    if check_backend(backend) == 'c++':
        return metrics[metric]
    if metric != 'euclidean':
        raise ValueError(f"The zig backend only has the euclidean metric, not {metric}.")
    return _zig_euclidean


@functools.cache
def _library():
    # loaded at first use, from where the build installs it: next to the extension modules
    from . import __path__ as directories
    return _zig.load(directories)


def _arrays(*arrays):
    """Each in the float type the bindings pick: float32 if all convert to it without loss, else float64."""
    arrays = [np.asarray(a) for a in arrays]
    dtype = np.float32 if all(np.can_cast(a.dtype, np.float32) for a in arrays) else np.float64
    return [a.astype(dtype, order='C', casting='safe', copy=False) for a in arrays]


def _init_centers_kmpp(chunk, k, random_seed, n_threads, callback):
    seed = secrets.randbits(64) if random_seed < 0 else random_seed
    return _library().init_centers(*_arrays(chunk), k, n_threads, seed, callback)


def _assign(chunk, centers, n_threads):
    return _library().assign(*_arrays(chunk, centers), n_threads)


def _cluster(chunk, centers, n_threads):
    return _library().step(*_arrays(chunk, centers), n_threads)


def _cluster_loop(chunk, centers, n_threads, max_iter, tolerance, callback):
    centers, _, converged, iterations, inertias = _library().loop(*_arrays(chunk, centers), n_threads, max_iter,
                                                                  tolerance, callback)
    return centers, 0 if converged else 1, iterations, inertias


class _Overlay:
    """`base` with some of its attributes replaced."""

    def __init__(self, base, **replaced):
        self._base = base
        vars(self).update(replaced)

    def __getattr__(self, name):
        return getattr(self._base, name)


# k-means++, assignment, step and loop of the Zig library; cost, distances and regspace of the bindings
_zig_euclidean = _Overlay(_bd.euclidean, assign=_assign,
                          kmeans=_Overlay(_bd.euclidean.kmeans, init_centers_kmpp=_init_centers_kmpp,
                                          cluster=_cluster, cluster_loop=_cluster_loop))
