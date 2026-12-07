"""ctypes wrapper of the Zig k-means prototype."""
import ctypes as C
import numpy as np

_P = C.c_void_p
_SZ = C.c_size_t


class Lib:
    def __init__(self, path):
        self.lib = lib = C.CDLL(path)
        lib.km_pool_new.restype = _P
        lib.km_pool_new.argtypes = [C.c_int]
        lib.km_pool_free.argtypes = [_P]
        lib.km_info.restype = C.c_char_p
        lib.km_fallbacks.restype = C.c_uint64
        for t in ('f32', 'f64'):
            f = getattr(lib, f'km_step_{t}')
            f.restype = C.c_int
            f.argtypes = [_P, _P, _SZ, _SZ, _P, _SZ, _P, _P, _P, C.c_int]
            f = getattr(lib, f'km_step_cb_{t}')
            f.restype = C.c_int
            f.argtypes = [_P, _P, _SZ, _SZ, _P, _SZ, _P, _P, _P, C.c_int, _P, _P]
            f = getattr(lib, f'km_loop_{t}')
            f.restype = C.c_int
            f.argtypes = [_P, _P, _SZ, _SZ, _P, _SZ, C.c_int, _P, _P, _P, _P, C.c_int]
        self.pools = {}

    def fallbacks(self):
        return self.lib.km_fallbacks()

    def info(self):
        return self.lib.km_info().decode()

    def pool(self, threads):
        if threads not in self.pools:
            self.pools[threads] = self.lib.km_pool_new(threads)
        return self.pools[threads]

    @staticmethod
    def _args(X, centers):
        assert X.flags.c_contiguous and centers.flags.c_contiguous and X.dtype == centers.dtype
        t = {np.dtype(np.float32): 'f32', np.dtype(np.float64): 'f64'}[X.dtype]
        return t, X.shape[0], X.shape[1], centers.shape[0]

    def step(self, X, centers, threads, variant=0):
        t, n, dim, k = self._args(X, centers)
        out_c = np.empty_like(centers)
        out_a = np.empty(n, dtype=np.int32)
        cost = C.c_double()
        r = getattr(self.lib, f'km_step_{t}')(self.pool(threads), X.ctypes.data, n, dim, centers.ctypes.data, k,
                                              out_c.ctypes.data, out_a.ctypes.data, C.addressof(cost), variant)
        assert r == 0
        return out_c, out_a, cost.value

    def step_cb(self, X, centers, threads, kind, fptr, ctx=None):
        t, n, dim, k = self._args(X, centers)
        out_c = np.empty_like(centers)
        out_a = np.empty(n, dtype=np.int32)
        cost = C.c_double()
        r = getattr(self.lib, f'km_step_cb_{t}')(self.pool(threads), X.ctypes.data, n, dim, centers.ctypes.data, k,
                                                 out_c.ctypes.data, out_a.ctypes.data, C.addressof(cost), kind,
                                                 fptr, ctx)
        assert r == 0
        return out_c, out_a, cost.value

    def loop(self, X, centers, threads, iters=10, variant=0):
        t, n, dim, k = self._args(X, centers)
        out_c = np.empty_like(centers)
        out_a = np.empty(n, dtype=np.int32)
        inertias = np.empty(iters, dtype=np.float64)
        searched = np.empty(iters + 1, dtype=np.uint64)
        r = getattr(self.lib, f'km_loop_{t}')(self.pool(threads), X.ctypes.data, n, dim, centers.ctypes.data, k,
                                              iters, out_c.ctypes.data, out_a.ctypes.data, inertias.ctypes.data,
                                              searched.ctypes.data, variant)
        assert r == 0
        return out_c, out_a, inertias, searched

