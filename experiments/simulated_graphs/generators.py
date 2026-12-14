"""Graph generators for the simulated-graph experiments (dict dispatch via GENERATORS).

Every generator takes keyword parameters plus `seed` and returns (networkx.Graph, node_labels or None).
All graphs are unweighted and generated directly (no point clouds, no kNN graphs).
"""
import numpy as np
import networkx as nx
from scipy.spatial.distance import pdist, squareform


def _rng(seed):
    return np.random.default_rng(seed)


def _from_upper(n, P, rng):
    """Bernoulli edges with probability matrix P (only the strict upper triangle is used)."""
    iu = np.triu_indices(n, 1)
    keep = rng.random(iu[0].size) < P[iu]
    g = nx.empty_graph(n)
    g.add_edges_from(zip(iu[0][keep].tolist(), iu[1][keep].tolist()))
    return g


def sbm(n, c, eps, seed):
    """Two equal blocks, p_in = c_in/n, p_out = c_out/n, mean degree c = (c_in + c_out)/2, eps = c_out/c_in."""
    c_in = 2 * c / (1 + eps)
    c_out = eps * c_in
    g = np.repeat([0, 1], [n // 2, n - n // 2])
    P = np.where(g[:, None] == g[None, :], c_in / n, c_out / n)
    return _from_upper(n, P, _rng(seed)), g


def powerlaw_theta(n, groups, seed, exponent=2.5):
    """Degree propensities theta ~ Pareto(exponent) (x_min = 1), normalised so that sum_{i in g} theta_i = |g|."""
    rng = _rng(seed)
    theta = (1.0 - rng.random(n)) ** (-1.0 / (exponent - 1.0))      # P(theta > x) = x^-(exponent - 1)
    for b in np.unique(groups):
        m = groups == b
        theta[m] *= m.sum() / theta[m].sum()
    return theta


def dcsbm(n, c, eps, seed, theta_seed):
    """Degree-corrected SBM: P_ij = min(1, theta_i theta_j omega_{g_i g_j}); theta fixed along the sweep (theta_seed)."""
    c_in = 2 * c / (1 + eps)
    c_out = eps * c_in
    g = np.repeat([0, 1], [n // 2, n - n // 2])
    theta = powerlaw_theta(n, g, theta_seed)
    omega = np.where(g[:, None] == g[None, :], c_in / n, c_out / n)
    P = np.minimum(1.0, np.outer(theta, theta) * omega)
    return _from_upper(n, P, _rng(seed)), g


def ws(n, k, p, seed):
    return nx.watts_strogatz_graph(n, k, p, seed=int(seed)), None


def tree(n, seed):
    return nx.random_labeled_tree(n, seed=int(seed)), None


def barbell(m1=50, m2=20, seed=None):
    return nx.barbell_graph(m1, m2), None


def grid2d(side=32, seed=None):
    return nx.convert_node_labels_to_integers(nx.grid_2d_graph(side, side)), None


def ring(n, k, seed=None):
    return nx.watts_strogatz_graph(n, k, 0.0), None


def regular(n, d, seed):
    return nx.random_regular_graph(d, n, seed=int(seed)), None


def er(n, mean_degree, seed):
    return nx.fast_gnp_random_graph(n, mean_degree / (n - 1), seed=int(seed)), None


def ba(n, m, seed):
    return nx.barabasi_albert_graph(n, m, seed=int(seed)), None


def _rgg_from_points(X, r):
    D = squareform(pdist(X))
    A = (D <= r) & ~np.eye(len(X), dtype=bool)
    return nx.from_numpy_array(A.astype(np.int8))


def rgg(n, dim, seed, radius=None, mean_degree=None):
    """Random geometric graph in [0,1]^dim.  Either a radius, or a target mean degree matched by bisection on r."""
    X = _rng(seed).random((n, dim))
    if radius is None:
        D = squareform(pdist(X))
        lo, hi = 0.0, np.sqrt(dim)
        for _ in range(60):
            r = 0.5 * (lo + hi)
            lo, hi = (r, hi) if ((D <= r).sum() - n) / n < mean_degree else (lo, r)
        radius = hi
    return _rgg_from_points(X, radius), None


GENERATORS = {
    "sbm": sbm, "dcsbm": dcsbm, "ws": ws, "tree": tree, "barbell": barbell, "grid2d": grid2d, "ring": ring,
    "regular": regular, "er": er, "ba": ba, "rgg": rgg,
}


def make(family, **kw):
    return GENERATORS[family](**kw)
