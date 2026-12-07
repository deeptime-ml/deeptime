"""Times the Zig loop against scikit-learn: 10 Lloyd iterations from the same centers.

usage: OMP_NUM_THREADS=T python bench.py T [LIBRARY ...], without libraries the build in zig-out that suits the CPU
"""
import os
import sys
import time
import warnings

import numpy as np
import sklearn.cluster

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src', 'deeptime', 'clustering'))
import _zig  # noqa: E402, the ctypes module of the package, without the package


def blobs(n, dim, k, dtype):
    rng = np.random.default_rng(1)
    c = rng.normal(scale=6., size=(40, dim))
    X = (c[rng.integers(40, size=n)] + rng.normal(size=(n, dim))).astype(dtype)
    return X, X[np.random.default_rng(2).choice(n, k, replace=False)].copy()


def shifted(n, dim, k, dtype):
    rng = np.random.default_rng(7)
    X = (rng.standard_normal((n, dim)) * rng.uniform(0.2, 5., size=dim) + 50.).astype(dtype)
    return X, X[np.random.default_rng(8).choice(n, k, replace=False)].copy()


CASES = ((blobs, 1_000_000, 2, 100), (blobs, 200_000, 30, 500), (blobs, 200_000, 3, 1000),
         (shifted, 500_000, 10, 200), (shifted, 100_000, 64, 300))


def best(f, warmup=3, reps=5):
    for _ in range(warmup):
        f()
    times, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t0)
    return min(times), out


def main():
    warnings.filterwarnings('ignore')
    threads = int(sys.argv[1])
    libs = ({os.path.basename(p)[len('libkm_'):-len('.so')]: _zig.Library(p) for p in sys.argv[2:]}
            or {'zig': _zig.load([os.path.join(HERE, 'zig-out', 'lib')])})
    for make, n, dim, k in CASES:
        for dtype in ('float32', 'float64'):
            X, start = make(n, dim, k, dtype)
            fits = [sklearn.cluster.KMeans(n_clusters=k, init=start, n_init=1, max_iter=10, tol=0, algorithm=algo).fit
                    for algo in ('lloyd', 'elkan')]
            t_sk = min(best(lambda: fit(X), warmup=1, reps=3)[0] for fit in fits)
            line = f"{threads:2d} threads  {make.__name__} {n}x{dim} k={k} {dtype}: scikit-learn {t_sk * 1e3:7.1f} ms"
            for name, lib in libs.items():
                t, _ = best(lambda: lib.loop(X, start, threads, 10))
                line += f" | {name} {t * 1e3:7.1f} ms ({t_sk / t:.2f}x)"
            print(line, flush=True)


if __name__ == '__main__':
    main()
