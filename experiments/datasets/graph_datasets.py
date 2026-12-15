"""The fixed set of datasets reused by every later analysis.

    python graph_datasets.py          # (re)builds the .npz files in this folder
    from graph_datasets import load_dataset, GRAPHS
    g = load_dataset("iris", "thesis")   # dict: W (dense, float), edges, weights, labels, X, meta

Graphs (seed 0):
  ER, ring, WS_p0.01, WS_p0.1, SBM      -- simulated graphs, construction "graph"
  gauss3d, iris, mixture (point clouds) -- constructions "thesis" and "knn10"

"thesis" is the Chapter 4 construction imported from the reproduction code (ctdlimit.isaac): mutual kNN from k = 5 upward
until at most 5 components, closest-pair bridging, Gaussian kernel with sigma = median mutual-kNN edge length.
"knn10" is symmetric kNN (i ~ j if either is among the other's 10 nearest neighbours), unweighted, largest component.
"""
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / "ctd-limit-analysis" / "scripts" / "lib"))
from ctdlimit import isaac  # noqa: E402

SEED = 0
SIMULATED = ["ER", "ring", "WS_p0.01", "WS_p0.1", "SBM"]
FROM_DATA = ["gauss3d", "iris", "mixture"]
GRAPHS = [*[(name, "graph") for name in SIMULATED],
          *[(name, c) for name in ("gauss3d", "iris", "mixture") for c in ("thesis", "knn10")]]


# ------------------------------------------------------------------ generators
def _lcc(A):
    _, lab = connected_components(A > 0, directed=False)
    return np.flatnonzero(lab == np.bincount(lab).argmax())


def er():
    g = nx.fast_gnp_random_graph(1000, 20 / 999, seed=SEED)
    return nx.to_numpy_array(g), None, None, {}


def ring():
    g = nx.watts_strogatz_graph(1000, 10, 0.0, seed=SEED)
    return nx.to_numpy_array(g), None, None, {}


def ws(p):
    """Watts-Strogatz small world: the ring above with each edge rewired with probability p (resampled until connected)."""
    g = nx.connected_watts_strogatz_graph(1000, 10, p, seed=SEED)
    return nx.to_numpy_array(g), None, None, dict(p=p, k=10)


def sbm(n=1000, c=10, ratio=20):
    c_out = 2 * c / (ratio + 1)
    c_in = ratio * c_out
    p_in, p_out = c_in / n, c_out / n          # mean degree = (n/2)(p_in + p_out) = c
    g = nx.stochastic_block_model([n // 2, n // 2], [[p_in, p_out], [p_out, p_in]], seed=SEED)
    y = np.repeat([0, 1], n // 2)
    return nx.to_numpy_array(g), y, None, dict(c_in=c_in, c_out=c_out, p_in=p_in, p_out=p_out)


def points(name):
    rng = np.random.default_rng(SEED)
    if name == "gauss3d":
        return rng.standard_normal((500, 3)), None
    if name == "iris":
        from sklearn.datasets import load_iris
        d = load_iris()
        X = (d.data - d.data.mean(0)) / d.data.std(0)
        return X, d.target
    return isaac.mixture(rng)                  # the thesis mixture: d = 10^4, n = 500, 5 components


def thesis(X):
    W, info = isaac.build_graph(X)
    M = isaac.mutual_rank(squareform(pdist(X)))
    bridge_edges = np.argwhere(np.triu((W > 0) & (M > info["k_star"]), 1))      # edges added by closest-pair bridging
    assert len(bridge_edges) == info["merged"]
    return W, dict(k_star=int(info["k_star"]), sigma_star=float(info["sigma_star"]), bridges=int(info["merged"]),
                   bridge_edges=bridge_edges.tolist())


def knn10(X, k=10):
    Dx = squareform(pdist(X))
    nn = np.argsort(Dx + np.diag(np.full(len(X), np.inf)), 1)[:, :k]
    A = np.zeros_like(Dx)
    A[np.repeat(np.arange(len(X)), k), nn.ravel()] = 1
    return np.maximum(A, A.T), dict(k=k)


GENERATORS = {"ER": er, "ring": ring, "WS_p0.01": lambda: ws(0.01), "WS_p0.1": lambda: ws(0.1), "SBM": sbm}
CONSTRUCTIONS = {"thesis": thesis, "knn10": knn10}


def build(name, construction):
    if construction == "graph":
        W, y, X, meta = GENERATORS[name]()
    else:
        X, y = points(name)
        W, meta = CONSTRUCTIONS[construction](X)
    n0 = len(W)
    keep = _lcc(W)
    W = W[np.ix_(keep, keep)]
    meta.update(name=name, construction=construction, seed=SEED, n_original=n0, n_lcc=len(keep), weighted=bool(np.any((W > 0) & (W != 1))))
    out = dict(W=W, labels=None if y is None else np.asarray(y)[keep], X=None if X is None else X[keep], nodes=keep, meta=meta)
    return out


def save(g):
    m = g["meta"]
    i, j = np.nonzero(np.triu(g["W"], 1))
    arrays = dict(edges=np.c_[i, j].astype(np.int32), weights=g["W"][i, j], nodes=g["nodes"], meta=json.dumps(m))
    if g["labels"] is not None:
        arrays["labels"] = g["labels"]
    if g["X"] is not None and g["X"].shape[1] <= 10:        # coordinates for plotting (the mixture's 10^4 dims are regenerated)
        arrays["X"] = g["X"]
    np.savez_compressed(HERE / f"{m['name']}_{m['construction']}.npz", **arrays)


def load_dataset(name, construction="graph"):
    """Load one of the fixed graphs.  Returns dict(W, edges, weights, labels, X, meta); W is the dense weight matrix."""
    f = np.load(HERE / f"{name}_{construction}.npz")
    meta = json.loads(str(f["meta"]))
    n = meta["n_lcc"]
    W = np.zeros((n, n))
    e = f["edges"]
    W[e[:, 0], e[:, 1]] = W[e[:, 1], e[:, 0]] = f["weights"]
    X = f["X"] if "X" in f else None
    if X is None and name == "mixture":
        X = points("mixture")[0][f["nodes"]]
    return dict(W=W, edges=e, weights=f["weights"], labels=f["labels"] if "labels" in f else None, X=X, meta=meta)


if __name__ == "__main__":
    for name, c in GRAPHS:
        g = build(name, c)
        save(g)
        print(name, c, g["meta"])
