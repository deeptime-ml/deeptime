import numpy as _np
import numpy as np
from scipy import sparse as _sparse


def finite_difference_coefficients(x_bar, xs, k=1):
    r"""Calculates finite difference coefficients. The coefficients are computed so that

    .. math::
        f^{(k)}(\bar{x}) \approx f(x) * \mathrm{fd\_coeff}(x, \mathrm{window\_around}(\bar{x}), k).

    It is required that `len(x) > k`.

    See `here <https://epubs.siam.org/doi/10.1137/S0036144596322507>`_ for details.

    Parameters
    ----------
    x_bar : float
        The evaluation point of the derivative.
    xs : ndarray of float
        :math:`n` grid points so that :math:`x_1 \leq\ldots\leq\bar{x}\leq\ldots\leq x_n`.
    k : int, default=1
        k-th derivative.

    Returns
    -------
    weights : ndarray
        An array `w` with weights so that the dot product :math:`w \cdot f(\mathrm{xs}) \approx f^{(k)}(\bar{x})`
        is approximately the function's `k`-th derivative at :math:`\bar{x}`.
    """
    xs = _np.asarray(xs)
    n = xs.shape[0]
    if k >= n:
        raise ValueError("length(xs) = {} has to be larger than k = {}".format(n, k))

    # windows may be batched along trailing axes of xs, with one x_bar per window
    if _np.any(xs.min(axis=0) > x_bar) or _np.any(xs.max(axis=0) < x_bar):
        raise ValueError("the grid xs has to be so that min(xs) <= xbar <= max(xs)")

    # change to m = n - 1 to compute coeffs for all derivatives, then output C
    m = k

    batch_shape = xs.shape[1:]
    dx = xs - x_bar
    # node_diffs[i, j] = xs[i] - xs[j]
    node_diffs = xs[:, None] - xs[None, :]
    # orders above i are still zero at step i, so every step can update all orders
    s = _np.arange(m + 1).reshape((m + 1,) + (1,) * len(batch_shape))
    c1 = 1
    # C[:, 0] is a zero padding for order -1, so the earlier nodes update all orders at once
    C = _np.zeros(shape=(n, m + 2) + batch_shape)
    C[0, 1] = 1
    for i in range(1, n):
        c3 = node_diffs[i, :i]
        c2 = c3.prod(axis=0)
        c4, c5 = dx[i], dx[i - 1]
        C[i, 2:] = c1 * (s[1:] * C[i - 1, 1:-1] - c5 * C[i - 1, 2:]) / c2
        C[i, 1] = -c1 * c5 * C[i - 1, 1] / c2
        C[:i, 1:] = (c4 * C[:i, 1:] - s * C[:i, :-1]) / c3[:, None]
        c1 = c2
    c = C[:, -1]
    return c


def finite_difference_operator_midpoints(xs, k=1, window_radius=2):
    r""" Yields a finite difference operator on midpoints. The midpoints are derived from the `xs` grid, first and
    last node are extrapolated.

    Parameters
    ----------
    xs : ndarray
        Grid points.
    k
    window_radius

    Returns
    -------
    """
    n_nodes = len(xs)
    entries_per_row = 2 * window_radius + 1
    data = _np.empty(shape=(entries_per_row * (n_nodes-1),), dtype=_np.result_type(xs.dtype, _np.float32))
    if n_nodes < entries_per_row:
        raise ValueError(f"the sequence needs to have at least length 2*radius+1 but has length={n_nodes}.")
    if n_nodes < 2:
        raise ValueError(f"the grid needs to have at least two nodes but has length={n_nodes}.")

    rows = _np.arange(n_nodes - 1)
    starts = _np.clip(rows - window_radius, 0, n_nodes - entries_per_row)
    # one window per column, matching the batch axis of finite_difference_coefficients
    windows = starts + _np.arange(entries_per_row)[:, None]
    midpoints = .5 * (xs[:-1] + xs[1:])
    data[:] = finite_difference_coefficients(midpoints, xs[windows], k=k).T.ravel()

    indptr = _np.arange(0, len(data) + 1, entries_per_row)
    operator = _sparse.csr_matrix((data, windows.T.ravel(), indptr), shape=(n_nodes-1, n_nodes))
    return operator.tocsc()


def _cumtrapz_operator(xs):
    r""" Returns matrix representation of the cumulative trapezoidal rule.
    This means that it approximates :math:`\int_0^x f` for values of `f` in the provided grid points.

    Parameters
    ----------
    xs : ndarray
        The grid.

    Returns
    -------
    operator : sparse matrix
        A `(n-1, n)`-shaped matrix where `n` is the number of grid points.
    """
    n = len(xs)
    data = _np.zeros(shape=(int(.5 * (n ** 2 + n) - 1),))
    row_data = _np.empty_like(data)
    col_data = _np.empty_like(data)

    current_row = _np.zeros(1)

    offset = 0
    for row in range(n - 1):
        dx = xs[row + 1] - xs[row]
        current_row[-1] += dx
        current_row = _np.append(current_row, dx)
        data[offset:offset + len(current_row)] = current_row
        row_data[offset:offset + len(current_row)] = row
        col_data[offset:offset + len(current_row)] = _np.array([range(len(current_row))])
        offset += len(current_row)
    data *= .5
    assert (len(data) == offset)
    return _sparse.csc_matrix((data, (row_data, col_data)), shape=(n - 1, n))


def tv_derivative(xs, ys, u0=None, alpha=10., tol=None, maxit=1000, fd_window_radius=5, epsilon=1e-6,
                  sparse=True, progress=None):
    r""" Total-variation regularized derivative. Note that this is currently only implemented for one-dimensional
    functions. See :footcite:`chartrand2011numerical` for theory and algorithmic details.

    .. plot:: out/examples/plot_tv_derivative.py

    Parameters
    ----------
    xs : ndarray
        Grid points.
    ys : ndarray
        Function values, must be of same length as `xs`.
    u0 : ndarray, optional, default=None
        Initial guess. May be left `None`, in which case the
        `numpy.gradient <https://numpy.org/doc/stable/reference/generated/numpy.gradient.html>`_ with `edge_order=2`
        is used.
    alpha : float, default=10
        Regularization parameter. Is required to be positive.
    tol : float, optional, default=None
        Tolerance on the relative change of the solution update. If given, the algorithm may return early.
    maxit : int, default=1000
        Maximum number of iterations before termination of the algorithm.
    fd_window_radius : int, default=5
        Radius in which the finite differences are computed. For example, a value of `2` means that the local gradient
        at :math:`x_n` is approximated using grid nodes :math:`x_{n-2}, x_{n-1}, x_n, x_{n+1}, x_{n+2}`.
    epsilon : float, default=1e-6
        Small constant that is added to the norm of the current iterate of the TV-regularized derivative so it can
        safely be normalized.
    sparse : bool, default=True
        Whether to use sparse matrices for finite difference, integration, and normalization operators.
    progress : ProgressBar, optional, default=None
        Optional progress bar, tested for tqdm.

    Returns
    -------
    derivative : ndarray
        The regularized derivative values on given grid nodes.

    References
    ----------
    .. footbibliography::
    """
    from deeptime.util.platform import handle_progress_bar
    assert alpha > 0, "Regularization parameter may only be positive."
    progress = handle_progress_bar(progress)
    data = _np.asarray(ys, dtype=_np.float64).squeeze()
    xs = _np.asarray(xs, dtype=_np.float64).squeeze()
    n = data.shape[0]
    assert xs.shape[0] == n, "the grid must have the same dimension as data"

    # grid of midpoints between xs, extrapolating first and last node:
    #
    #    x--|--x--|---x---|-x-|-x
    #
    midpoints = _np.concatenate((
        [xs[0] - .5 * (xs[1] - xs[0])],
        .5 * (xs[1:] + xs[:-1]),
        [xs[-1] + .5 * (xs[-1] - xs[-2])]
    )).squeeze()
    assert midpoints.shape[0] == n + 1

    diff = finite_difference_operator_midpoints(midpoints, k=1, window_radius=fd_window_radius)
    if not sparse:
        diff = diff.toarray()
    assert diff.shape[0] == n
    assert diff.shape[1] == n + 1

    if sparse:
        diff_t = diff.transpose().tocsc()
    else:
        diff_t = diff.T
    assert diff.shape[0] == n
    assert diff.shape[1] == n + 1

    A = _cumtrapz_operator(midpoints)
    if not sparse:
        A = A.toarray()
    AT = A.T
    ATA = AT @ A

    if u0 is None:
        df = _np.gradient(data, edge_order=2)
        u0 = _np.concatenate(([0], .5 * (df[1:] + df[:-1]), [0]))
    if len(u0) == n:
        u0 = _np.concatenate(([0], .5 * (u0[1:] + u0[:-1]), [0]))
    u = u0
    Aadj_offset = AT @ (data[0] - data)

    if sparse:
        E_n = _sparse.dia_matrix((n, n), dtype=xs.dtype)
    else:
        E_n = np.zeros((n, n), dtype=xs.dtype)
    midpoints_diff = _np.gradient(midpoints, edge_order=2)

    for _ in progress(range(1, maxit + 1)):
        diagonal = midpoints_diff * (1. / _np.sqrt(_np.gradient(u, edge_order=2) ** 2.0 + epsilon))
        if sparse:
            E_n.setdiag(diagonal)
        else:
            np.fill_diagonal(E_n, diagonal)
        L = diff_t @ E_n @ diff
        g = ATA @ u + Aadj_offset + alpha * L @ u

        # solve linear equation.
        lhs = alpha * L + ATA
        if sparse:
            lhs = lhs.toarray()
        s = _np.linalg.solve(lhs.astype(_np.float64), -g.astype(_np.float64))

        relative_change = _np.linalg.norm(s) / _np.linalg.norm(u)
        #print(f'iteration {ii:4d}: relative change = {relative_change:.3e},'
        #      f' gradient norm = {_np.linalg.norm(g):.3e}')

        # Update current solution
        u = u + s
        if tol is not None and relative_change < tol:
            break

    return .5 * (u[1:] + u[:-1])  # project back onto grid points
