"""ctypes wrapper of the Zig k-means."""
import ctypes as C
import os
import sys

import numpy as np

_FLOAT = {np.dtype(np.float32): ('f32', C.c_float), np.dtype(np.float64): ('f64', C.c_double)}
_ERRORS = {-1: (MemoryError, 'k-means ran out of memory'),
           -2: (ValueError, 'k-means needs at least one center and one dimension')}
_CALLBACK = C.CFUNCTYPE(None, C.c_void_p)


class _Input(C.Structure):
    _fields_ = [('frames', C.c_void_p), ('n', C.c_size_t), ('dim', C.c_size_t),
                ('centers', C.c_void_p), ('k', C.c_size_t), ('threads', C.c_int)]


class Lib:
    """One build of the library. Frames (n x dim) and centers (k x dim) are C-contiguous and of one float type."""

    def __init__(self, path):
        self.lib = C.CDLL(path)
        self.lib.km_info.restype = C.c_char_p
        self.lib.km_best_build.restype = C.c_char_p

    def info(self):
        return self.lib.km_info().decode()

    def _call(self, name, frames, centers, threads, *args):
        if not (frames.ndim == centers.ndim == 2 and frames.shape[1] == centers.shape[1]
                and frames.dtype == centers.dtype and frames.flags.c_contiguous and centers.flags.c_contiguous):
            raise ValueError('frames and centers must be C-contiguous 2d arrays of one dtype and dimension')
        function = getattr(self.lib, f'km_{name}_{_FLOAT[frames.dtype][0]}')
        given = _Input(frames.ctypes.data, len(frames), frames.shape[1], centers.ctypes.data, len(centers), threads)
        result = function(C.byref(given), *args)
        if result < 0:
            error, message = _ERRORS[result]
            raise error(message)
        return result

    def assign(self, frames, centers, threads):
        """The closest center of each frame."""
        assignment = np.empty(len(frames), dtype=np.int32)
        self._call('assign', frames, centers, threads, assignment.ctypes)
        return assignment

    def step(self, frames, centers, threads, metric=None, kind='pair'):
        """-> the means of the frames of each center, the closest center of each frame.

        metric is a C function pointer: kind 'pair' takes (ctx, frame, center, dim) and returns the distance,
        kind 'batch' takes (ctx, frame, centers, k, dim, out) and writes the distances to all centers.
        """
        new_centers, assignment = np.empty_like(centers), np.empty(len(frames), dtype=np.int32)
        if metric is None:
            self._call('step', frames, centers, threads, new_centers.ctypes, assignment.ctypes)
        else:
            self._call(f'step_{kind}', frames, centers, threads, new_centers.ctypes, assignment.ctypes, metric, None)
        return new_centers, assignment

    def loop(self, frames, centers, threads, max_iter, tolerance=-1., callback=None):
        """Steps until the cost changes by at most `tolerance` relative to itself, never with a negative one.

        -> centers, their assignment, whether the tolerance was met, the steps taken, the cost after each step.
        The callback is called without arguments after each step that did not meet the tolerance.
        """
        centers_out, assignment = np.empty_like(centers), np.empty(len(frames), dtype=np.int32)
        inertias = np.empty(max(max_iter, 0), dtype=frames.dtype)
        iterations = C.c_int()
        code = self._call('loop', frames, centers, threads, C.c_int(max_iter), _FLOAT[frames.dtype][1](tolerance),
                          _CALLBACK(lambda _: callback()) if callback is not None else None, None,
                          centers_out.ctypes, assignment.ctypes, inertias.ctypes, C.byref(iterations))
        return centers_out, assignment, code == 0, iterations.value, inertias[:iterations.value]


def load(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'zig-out', 'lib')):
    """The build in `directory`, where `zig build` puts them, that suits this CPU."""
    file = os.path.join(directory, 'libkm_{}.dylib' if sys.platform == 'darwin' else 'libkm_{}.so')
    baseline = Lib(file.format('baseline'))
    best = baseline.lib.km_best_build().decode()
    return baseline if best == 'baseline' else Lib(file.format(best))
