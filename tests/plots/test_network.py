import matplotlib
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import pytest
from matplotlib.patches import FancyArrowPatch
from numpy.testing import assert_raises
from scipy.sparse import csr_matrix

from deeptime.plots.network import Network, plot_markov_model
from deeptime.markov.msm import MarkovStateModel

matplotlib.use('Agg')


@pytest.mark.parametrize("cmap", ["nipy_spectral", plt.cm.nipy_spectral, None])
@pytest.mark.parametrize("labels", [None, np.array([["juhu"] * 5] * 5), 'weights'], ids=['None', 'strs', 'weights'])
def test_network(labels, cmap):
    P = np.array([[0.8, 0.15, 0.05, 0.0, 0.0],
                  [0.1, 0.75, 0.05, 0.05, 0.05],
                  [0.05, 0.1, 0.8, 0.0, 0.05],
                  [0.0, 0.2, 0.0, 0.8, 0.0],
                  [0.0, 0.02, 0.02, 0.0, 0.96]])
    from scipy import sparse
    Psparse = sparse.csr_matrix(P)

    flux = MarkovStateModel(Psparse).reactive_flux([2], [3])

    positions = nx.planar_layout(nx.from_scipy_sparse_array(flux.gross_flux))
    pl = Network(flux.gross_flux, positions, edge_curvature=2., edge_labels=labels,
                 state_colors=np.linspace(0, 1, num=flux.n_states), cmap=cmap)
    ax = pl.plot()
    ax.set_aspect('equal')


def test_network_invalid_args():
    msm = MarkovStateModel(np.eye(3))
    with assert_raises(ValueError):
        Network(msm.transition_matrix, pos=np.zeros((2, 2)))  # not enough positions
    network = Network(msm.transition_matrix, pos=np.zeros((3, 2)))
    with assert_raises(ValueError):
        network.edge_labels = np.array([["hi"] * 2] * 2)  # not enough labels
    with assert_raises(ValueError):
        network.edge_labels = 'bogus'  # may be 'weights'
    network.state_sizes = [1., 2., 3.]
    with assert_raises(ValueError):
        network.state_sizes = [1., 2.]
    network.state_labels = ["1", "2", "3"]
    with assert_raises(ValueError):
        network.state_labels = ["1", "2"]
    network.state_colors = np.random.uniform(size=(3, 3))
    network.state_colors = np.random.uniform(size=(3, 4))
    with assert_raises(ValueError):
        network.state_colors = np.random.uniform(size=(3, 5))
    with assert_raises(ValueError):
        network.state_colors = np.random.uniform(size=(2, 4))
    with assert_raises(ValueError):
        network.state_colors = ['red', 'green']  # not enough colors
    with assert_raises(ValueError):
        network.state_colors = ['red', 'green', 'bogus']
    network.plot()


@pytest.mark.parametrize("state_colors", [
    ['mediumpurple', 'mediumseagreen', 'yellow'],
    np.array(['mediumpurple', 'mediumseagreen', 'yellow']),
    ['g', [.23, .34, .35], '#ff5500'],
    [(.1, .2, .3), (.4, .5, .6), (.7, .8, .9)],
], ids=['names', 'name array', 'mixed', 'rgb'])
def test_state_colors_per_state(state_colors):
    from matplotlib.colors import to_rgba
    P = np.array([[0.8, 0.15, 0.05], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]])
    network = Network(P, pos=np.random.uniform(size=(3, 2)), state_colors=state_colors)
    np.testing.assert_allclose(network.state_colors, [to_rgba(c) for c in state_colors])

    from deeptime.plots import plot_flux
    plot_markov_model(P, state_colors=state_colors)
    plot_flux(MarkovStateModel(P).reactive_flux([0], [2]), state_colors=state_colors)


def test_state_colors_scalars_use_cmap():
    network = Network(np.eye(3), pos=np.zeros((3, 2)), state_colors=[0., .5, 1.], cmap='coolwarm')
    np.testing.assert_allclose(network.state_colors, plt.get_cmap('coolwarm')([0., .5, 1.]))


def test_msm():
    P = np.array([[0.8, 0.15, 0.05, 0.0, 0.0],
                  [0.1, 0.75, 0.05, 0.05, 0.05],
                  [0.05, 0.1, 0.8, 0.0, 0.05],
                  [0.0, 0.2, 0.0, 0.8, 0.0],
                  [1e-7, 0.02 - 1e-7, 0.02, 0.0, 0.96]])
    from scipy import sparse
    Psparse = sparse.csr_matrix(P)

    f, (ax1, ax2) = plt.subplots(1, 2)
    ax1.set_aspect('equal')
    ax2.set_aspect('equal')

    plot_markov_model(Psparse, ax=ax1)
    plot_markov_model(P, ax=ax2)


def test_flux():
    import numpy as np
    P = np.array([[0.8, 0.15, 0.05, 0.0, 0.0],
                  [0.1, 0.75, 0.05, 0.05, 0.05],
                  [0.05, 0.1, 0.8, 0.0, 0.05],
                  [0.0, 0.2, 0.0, 0.8, 0.0],
                  [0.0, 0.02, 0.02, 0.0, 0.96]])
    msm = MarkovStateModel(P)
    flux = msm.reactive_flux([2], [3])
    from deeptime.plots import plot_flux
    ax, _ = plot_flux(flux, flux_scale=100)
    ax.set_aspect('equal')


@pytest.mark.parametrize("sparse", [False, True], ids=lambda x: f"sparse={x}")
@pytest.mark.parametrize("minflux,n_arrows", [(0.01, 2), (0.02, 0)])
def test_msm_minflux(sparse, minflux, n_arrows):
    P = np.array([[0.98, 0.02], [0.5, 0.5]])  # off-diagonal fluxes are 0.019
    ax = plt.figure().gca()
    plot_markov_model(csr_matrix(P) if sparse else P, pos=np.array([[0., 0.], [1., 1.]]), minflux=minflux, ax=ax)
    assert sum(isinstance(patch, FancyArrowPatch) for patch in ax.patches) == n_arrows
