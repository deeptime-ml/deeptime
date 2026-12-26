import numpy as np
import pytest
from numpy.testing import assert_equal, assert_, assert_raises
from scipy.integrate import odeint
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import deeptime as dt
from deeptime.sindy import SINDy, STLSQ


@pytest.fixture
def data_lorenz():
    def lorenz(z, t):
        return [
            10 * (z[1] - z[0]),
            z[0] * (28 - z[2]) - z[1],
            z[0] * z[1] - 8 / 3 * z[2],
        ]

    t = np.linspace(0, 5, 500)
    x0 = [8, 27, -7]
    x = odeint(lorenz, x0, t)
    x_dot = np.array([lorenz(xi, 1) for xi in x])
    return np.array(x), np.array(x_dot), t


@pytest.fixture
def data_inhomogeneous_ode():
    def ode(z, t):
        return [2 + (1 - z[0]) * z[1], 1 + z[0]]

    t = np.linspace(0, 5, 500)
    x0 = [0.5, 0.5]
    x = odeint(ode, x0, t)
    x_dot = np.array([ode(xi, 1) for xi in x])
    return np.array(x), x_dot, t


def test_learned_coefficients(data_lorenz):
    x, x_dot, _ = data_lorenz
    model = SINDy().fit(x, y=x_dot).fetch_model()

    true_coef = np.zeros((3, 10))
    true_coef[0, 1] = -10
    true_coef[0, 2] = 10
    true_coef[1, 1] = 28
    true_coef[1, 2] = -1
    true_coef[1, 6] = -1
    true_coef[2, 3] = -8 / 3
    true_coef[2, 5] = 1

    model_coef = model.coefficients

    np.testing.assert_almost_equal(true_coef, model_coef, decimal=3)


def test_n_output_features(data_lorenz):
    # regression: n_output_features_ used `x_transformed[1]` (the second row of the feature
    # matrix) instead of `x_transformed.shape[1]` (the number of library features).
    x, x_dot, _ = data_lorenz
    library = PolynomialFeatures(degree=2)
    est = SINDy(library=library).fit(x, y=x_dot)
    expected = PolynomialFeatures(degree=2).fit(x).transform(x).shape[1]
    assert np.isscalar(est.n_output_features_)
    assert est.n_output_features_ == expected


def test_removed_args_error():
    with assert_raises(RuntimeError):
        STLSQ(normalize=True)


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_stlsq_single_target(fit_intercept):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 3))
    y = 2. * x[:, 0] - 3. * x[:, 2] + (1.5 if fit_intercept else 0.)
    optimizer = STLSQ(threshold=0.1, alpha=0., fit_intercept=fit_intercept).fit(x, y)
    column = STLSQ(threshold=0.1, alpha=0., fit_intercept=fit_intercept).fit(x, y[:, np.newaxis])
    reference = LinearRegression(fit_intercept=fit_intercept).fit(x, y)
    assert_equal(optimizer.coef_.shape, reference.coef_.shape)
    assert_equal(np.shape(optimizer.intercept_), np.shape(reference.intercept_))
    np.testing.assert_allclose(optimizer.coef_, column.coef_[0])
    np.testing.assert_allclose(optimizer.coef_, [2., 0., -3.], atol=1e-10)
    np.testing.assert_allclose(optimizer.predict(x), reference.predict(x), atol=1e-10)


def test_sindy_1d_derivative():
    t = np.linspace(0, 2, 400)
    x = np.exp(-0.7 * t)[:, np.newaxis]
    model = SINDy(optimizer=STLSQ(threshold=0.1)).fit(x, y=-0.7 * x[:, 0]).fetch_model()
    column = SINDy(optimizer=STLSQ(threshold=0.1)).fit(x, y=-0.7 * x).fetch_model()
    assert_equal(model.coefficients.shape, column.coefficients.shape)
    np.testing.assert_allclose(model.coefficients, column.coefficients)
    assert_equal(model.predict(x).shape, (400, 1))
    assert_equal(model.equations(), column.equations())


def test_refit_other_dimension():
    rng = np.random.default_rng(0)
    x2, x3 = rng.normal(size=(50, 2)), rng.normal(size=(50, 3))
    est = SINDy(library=PolynomialFeatures(degree=1), optimizer=STLSQ(threshold=0.0))
    est.fit(x2, y=x2)
    model = est.fit(x3, y=x3).fetch_model()
    fresh = SINDy(library=PolynomialFeatures(degree=1), optimizer=STLSQ(threshold=0.0)).fit(x3, y=x3).fetch_model()
    assert_(est.input_features is None)
    assert_equal(model.equations(), fresh.equations())


@pytest.mark.parametrize("make", [
    lambda: SINDy(library=PolynomialFeatures(degree=1), optimizer=STLSQ(threshold=0.0)),
    lambda: SINDy(library=make_pipeline(StandardScaler(), PolynomialFeatures(degree=1)),
                  optimizer=STLSQ(threshold=0.0)),
    lambda: SINDy(library=PolynomialFeatures(degree=1), optimizer=Lasso(alpha=1e-3, warm_start=True)),
], ids=["stlsq", "fitted_library", "warm_start"])
def test_fetched_model_survives_refit(make):
    rng = np.random.default_rng(0)
    x, x_other = rng.normal(size=(50, 2)), 5 + 3 * rng.normal(size=(50, 2))
    est = make()
    model = est.fit(x, y=x).fetch_model()
    expected = make().fit(x, y=x).fetch_model()
    est.fit(x_other, y=-x_other)
    np.testing.assert_allclose(model.predict(x), expected.predict(x))
    assert_equal(model.equations(), expected.equations())
    if not isinstance(est.optimizer, Lasso):  # warm-started Lasso cannot change shape
        est.fit(x_other[:, :1], y=x_other[:, :1])
        np.testing.assert_allclose(model.predict(x), expected.predict(x))


def test_score(data_lorenz):
    x, x_dot, t = data_lorenz
    model = SINDy().fit(x, y=x_dot).fetch_model()

    assert model.score(x, y=x_dot) > 0.9

    # score method should approximate derivative itself
    assert model.score(x, t=t) > 0.9


def test_equations(data_lorenz):
    x, x_dot, _ = data_lorenz
    model = SINDy().fit(x, y=x_dot).fetch_model()
    new_coef = np.zeros_like(model.coef_)

    new_coef[0, 0] = 1
    new_coef[1, 1] = -1
    new_coef[1, 2] = 2
    new_coef[2, 4] = 5
    model.coef_ = new_coef

    expected_equations = ["1.000 1", "-1.000 x0 + 2.000 x1", "5.000 x0^2"]

    assert_equal(model.equations(precision=3), expected_equations)


def test_equations_include_intercept(capsys):
    x = np.random.default_rng(0).normal(size=(50, 2))
    y = np.stack([2. * x[:, 0] + 3., -1. * x[:, 1]], axis=1)
    library = PolynomialFeatures(degree=1, include_bias=False)
    optimizer = STLSQ(alpha=0., fit_intercept=True)

    model = SINDy(library=library, optimizer=optimizer).fit(x, y=y).fetch_model()
    model.intercept_ = np.round(model.intercept_, 10)  # exactly 0 for the second equation

    assert_equal(model.equations(precision=2), ["2.00 x0 + 3.00", "-1.00 x1"])
    model.print(precision=1)
    assert_equal(capsys.readouterr().out.splitlines(), ["x0' = 2.0 x0 + 3.0", "x1' = -1.0 x1"])


def test_predict(data_lorenz):
    x, _, _ = data_lorenz
    # Learn the identity map
    model = SINDy().fit(x, y=x).fetch_model()

    np.testing.assert_almost_equal(x, model.predict(x), decimal=4)


def test_simulate(data_lorenz):
    x, x_dot, t = data_lorenz
    model = SINDy().fit(x, y=x_dot).fetch_model()

    x_sim = model.simulate(x[0], t)

    assert x_sim.shape == x.shape


# Ensure the model can learn an inhomogeneous ODE
@pytest.mark.parametrize("library", [PolynomialFeatures(include_bias=False), dt.basis.Monomials(2, 2)])
def test_inhomogeneous_ode(data_inhomogeneous_ode, library):
    x, x_dot, _ = data_inhomogeneous_ode

    # Prevent constant term from being included in library,
    # but allow optimizer to include bias term.
    est = SINDy(
        library=library,
        optimizer=STLSQ(fit_intercept=True),
    )
    model = est.fit(x, y=x_dot).fetch_model()
    model.transform(x)

    assert model.score(x, y=x_dot) > 0.9


@pytest.mark.parametrize("library", [PolynomialFeatures(degree=2), dt.basis.Monomials(2, 3)])
@pytest.mark.parametrize("lhs", [None, ['dx0', 'dx1', 'dx2']])
@pytest.mark.parametrize("precision", [1, 2, 3, 4, 5])
def test_print(capsys, data_lorenz, library, lhs, precision):
    x, x_dot, _ = data_lorenz
    model = SINDy(library=library).fit(x, y=x_dot).fetch_model()

    true_coef = np.zeros((3, 10))
    true_coef[0, 1] = -10
    true_coef[0, 2] = 10
    true_coef[1, 1] = 28
    true_coef[1, 2] = -1
    true_coef[1, 6] = -1
    true_coef[2, 3] = -8 / 3
    true_coef[2, 5] = 1

    model_coef = model.coefficients

    lhs_ref = ["x0", "x1", "x2"] if lhs is None else lhs

    np.testing.assert_almost_equal(true_coef, model_coef, decimal=3)
    capsys.readouterr()  # ignore, this resets the buffers
    model.print(lhs=lhs, precision=precision)
    captured = capsys.readouterr()
    printed = captured.out
    lines = [line for line in printed.split('\n') if len(line) > 0]
    assert_equal(len(lines), 3)
    for i in range(3):
        assert_(f"{lhs_ref[i]}'" in lines[i])
    assert_(f"{model_coef[0, 1]:.{precision}f} x0" in lines[0])
    assert_(f"{model_coef[0, 2]:.{precision}f} x1" in lines[0])
    assert_(f"{model_coef[1, 1]:.{precision}f} x0" in lines[1])
    assert_(f"{model_coef[1, 2]:.{precision}f} x1" in lines[1])
    assert_(f"{model_coef[1, 6]:.{precision}f} x0 x2" in lines[1])
    assert_(f"{model_coef[2, 3]:.{precision}f} x2" in lines[2])
    assert_(f"{model_coef[2, 5]:.{precision}f} x0 x1" in lines[2])
