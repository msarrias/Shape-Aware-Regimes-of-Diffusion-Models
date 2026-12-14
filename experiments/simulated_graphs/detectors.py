"""Detectors, regime statistics, change-point rules and community recovery for the simulated-graph experiments.

One dense eigh of L_sym per graph is shared by SAGD (CTD), SGD and NetLSD.  The SAGD normalisations call the repo's
`lib.stats.normalize`; the Wasserstein distance is the repo's choice (1-Wasserstein between empirical distributions),
evaluated on a fixed grid of Q order statistics.
"""
import sys
from pathlib import Path

import numpy as np
import networkx as nx
import scipy.linalg as sla
from scipy.cluster.vq import kmeans2
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from lib.stats import normalize, scale_and_shift  # noqa: E402  (repo code)

Q = 2000                                    # order statistics kept per distribution
PROBS = (np.arange(Q) + 0.5) / Q
TAUS = np.geomspace(1e-2, 1e2, 64)          # NetLSD heat-trace scales


# ------------------------------------------------------------------ SAGD normalisations (dict dispatch)
def _guard(x, f):
    return np.zeros_like(x) if np.ptp(x) == 0 else f(x)


NORMS = {
    # repo default: what SAGD runs use (scripts/run/run_gaussian_model.sh): 5/95 % clip, log1p, min-max
    "repo": lambda x: _guard(np.log1p(np.clip(x, *np.percentile(x, [5, 95]))),
                             lambda _: normalize(x, "log_scale_and_shift", clipping=True)),
    "mean": lambda x: normalize(x, "norm_wrt_avg_ctd"),             # c / mean c
    "logmean": lambda x: np.log(normalize(x, "norm_wrt_avg_ctd")),  # log(c / mean c), the spec's stated default
    "minmax": lambda x: _guard(x, scale_and_shift),
}
DETECTORS = ("SAGD", "SAGD_lim", "SAGD_res", "DEG", "SGD", "NetLSD")


def order_stats(sorted_x):
    """Q order statistics of an already sorted sample (exact quantiles of the empirical distribution)."""
    return sorted_x[np.minimum((PROBS * len(sorted_x)).astype(int), len(sorted_x) - 1)]


def w1_grid(a, b):
    """W_1 between two distributions given by Q order statistics each (mean |F^-1 - G^-1|)."""
    return np.abs(a - b).mean()


# ------------------------------------------------------------------ spectra and CTD
def lcc_nodes(g):
    return np.array(sorted(max(nx.connected_components(g), key=len)))


def adjacency(g, nodes):
    return nx.to_numpy_array(g, nodelist=nodes.tolist(), dtype=np.float64)


def lsym_eigh(A):
    d = A.sum(1)
    s = 1.0 / np.sqrt(d)
    lam, psi = sla.eigh(np.eye(len(A)) - s[:, None] * A * s[None, :], driver="evd")
    return d, lam, psi


def ctd_matrix(d, lam, psi):
    """c_ij = vol * sum_{a>=2} (psi_ai / sqrt d_i - psi_aj / sqrt d_j)^2 / lambda_a  (L_sym eigenpairs)."""
    Y = psi[:, 1:] / np.sqrt(d)[:, None] / np.sqrt(lam[1:])[None, :]
    q = np.einsum("ij,ij->i", Y, Y)
    C = q[:, None] + q[None, :] - 2.0 * (Y @ Y.T)
    np.fill_diagonal(C, 0.0)
    return d.sum() * C


def ctd_pinv(A):
    """Reference: c_ij = vol (L+_ii + L+_jj - 2 L+_ij) with L+ from eigh of the unnormalised L."""
    L = np.diag(A.sum(1)) - A
    lam, U = sla.eigh(L)
    Lp = (U[:, 1:] / lam[1:]) @ U[:, 1:].T
    g = np.diag(Lp)
    C = g[:, None] + g[None, :] - 2 * Lp
    np.fill_diagonal(C, 0.0)
    return A.sum() * C


def sgd_matrix(d, lam, psi, dtype=np.float32):
    """Random-walk eigenvectors phi = D^-1/2 psi (trivial one dropped), min-max normalised column-wise, columns sorted."""
    Phi = psi[:, 1:] / np.sqrt(d)[:, None]
    lo, hi = Phi.min(axis=0), Phi.max(axis=0)
    return np.sort((Phi - lo) / (hi - lo), axis=0).astype(dtype)     # float32 in sweeps (memory); float64 in S0


def sgd(Sa, Sb):
    """SGD = mean_r min_{+-} W1 over r = 1..min(N, N')-1 (as in the thesis code, which allows N != N').

    The sign flip of a min-max normalised column v is 1 - v (sorted: 1 - v[::-1]).  Equal N: W1 = mean |a - b| of the
    sorted columns.  Unequal N: exact W1 = integral of |F^-1 - G^-1|, evaluated on the union of the two quantile
    breakpoint grids {i/N} and {j/N'} (the same for every column, so it is vectorised over r)."""
    R = min(Sa.shape[1], Sb.shape[1])
    A, B = Sa[:, :R], Sb[:, :R]
    Bf = 1.0 - B[::-1]
    n, m = len(A), len(B)
    if n == m:
        same, flip = np.abs(A - B).mean(0), np.abs(A - Bf).mean(0)
    else:
        t = np.union1d(np.arange(1, n + 1) / n, np.arange(1, m + 1) / m)
        dt = np.diff(np.r_[0.0, t])
        mid = t - dt / 2
        ia, ib = np.minimum((mid * n).astype(int), n - 1), np.minimum((mid * m).astype(int), m - 1)
        same = dt @ np.abs(A[ia] - B[ib])
        flip = dt @ np.abs(A[ia] - Bf[ib])
    return float(np.minimum(same, flip).mean())


def heat_trace(lam):
    return np.exp(-np.outer(TAUS, lam)).mean(1)


# ------------------------------------------------------------------ community recovery (S3/S4)
def overlap(pred, truth):
    acc = np.mean(pred.astype(int) == truth)
    return 2 * (max(acc, 1 - acc) - 0.5)


def _two_means(X, seed):
    X = X.reshape(len(X), -1)
    return kmeans2(X, 2, minit="++", seed=int(seed))[1]


def recovery(A, d, lam, psi, truth, seed):
    r = np.sqrt(d.mean())
    H = (r ** 2 - 1) * np.eye(len(A)) - r * A + np.diag(d)
    bh = sla.eigh(H, subset_by_index=[0, 1])[1][:, 1]
    emb = psi[:, 1:3] / np.sqrt(d)[:, None] / np.sqrt(lam[1:3])[None, :]
    preds = {"BetheHessian": bh > 0, "Laplacian": psi[:, 1] > 0, "CTD_embedding": _two_means(emb, seed),
             "Degree": _two_means(d.astype(float), seed)}
    return {k: overlap(v, truth) for k, v in preds.items()}


# ------------------------------------------------------------------ per-graph summary
def summarise(g, *, truth=None, seed=0, controls=False, with_sgd=True):
    """Everything a sweep needs from one graph; the full CTD matrix is discarded after this call."""
    nodes = lcc_nodes(g)
    A = adjacency(g, nodes)
    d, lam, psi = lsym_eigh(A)
    iu = np.triu_indices(len(A), 1)
    C = ctd_matrix(d, lam, psi)
    c = C[iu]
    inv = 1.0 / d
    clim = d.sum() * (inv[:, None] + inv[None, :])[iu]
    res = c / clim - 1.0
    order = np.argsort(c, kind="stable")
    cs, ls = c[order], np.sort(clim)
    out = {
        "q": {**{("SAGD", k): order_stats(f(cs)) for k, f in NORMS.items()},
              **{("SAGD_lim", k): order_stats(f(ls)) for k, f in NORMS.items()},
              ("SAGD_res", "raw"): order_stats(np.sort(res)), ("DEG", "raw"): order_stats(np.sort(d / d.mean()))},
        "heat": heat_trace(lam),
        "stats": {"n_lcc": len(nodes), "n": g.number_of_nodes(), "mean_degree": d.mean(), "degree_cv": d.std() / d.mean(),
                  "dmin": d.min(), "lambda2": lam[1], "prop5": (1 / d.min()) * (1 / lam[1] + 2),
                  "delta_lim": np.median(np.abs(res)), "delta_lim_p95": np.percentile(np.abs(res), 95),
                  "frac_c_above_lim": np.mean(res > 0)},
    }
    if controls:
        spd = shortest_path(A, unweighted=True, directed=False)[iu]
        out["stats"].update(corr_c_spd=np.corrcoef(c, spd)[0, 1], spearman_c_spd=spearmanr(c, spd).statistic,
                            corr_c_lim=np.corrcoef(c, clim)[0, 1] if np.ptp(clim) > 0 else np.nan,
                            tree_identity_err=np.abs(c - A.sum() * spd).max() / c.max())
    if truth is not None:
        out["recovery"] = recovery(A, d, lam, psi, np.asarray(truth)[nodes], seed)
    if with_sgd:
        out["sgd"] = sgd_matrix(d, lam, psi)
    return out


# ------------------------------------------------------------------ pairwise distance matrices
def distance_matrices(summaries, norms=tuple(NORMS)):
    """{(detector, norm): m x m matrix} for one sweep (one seed)."""
    m = len(summaries)
    keys = [("SAGD", k) for k in norms] + [("SAGD_lim", k) for k in norms] + [("SAGD_res", "raw"), ("DEG", "raw")]
    out = {key: np.zeros((m, m)) for key in keys + [("SGD", "-"), ("NetLSD", "-")]}
    for i in range(m):
        for j in range(i + 1, m):
            for key in keys:
                out[key][i, j] = w1_grid(summaries[i]["q"][key], summaries[j]["q"][key])
            out[("NetLSD", "-")][i, j] = np.linalg.norm(summaries[i]["heat"] - summaries[j]["heat"])
            if "sgd" in summaries[i]:
                out[("SGD", "-")][i, j] = sgd(summaries[i]["sgd"], summaries[j]["sgd"])
    for M in out.values():
        M += M.T
    return out


# ------------------------------------------------------------------ change points (identical for every detector)
def rule_speed(D, x):
    """Rule A: s_i = D(i, i+1) / dx_i, 3-point moving average, argmax, located at the interval midpoint (x is the
    sweep coordinate: theta, or log theta for log-spaced grids)."""
    s = np.diag(D, 1) / np.diff(x)
    s = np.convolve(np.pad(s, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    i = int(np.argmax(s))
    return 0.5 * (x[i] + x[i + 1]), s


def rule_foote(D, x, w):
    """Rule B: Foote novelty with a Gaussian-tapered checkerboard kernel of half-width w on the distance matrix.
    Score at the boundary between points b-1 and b: weighted mean of cross-block distances minus the average of the
    two within-block weighted means (blocks truncated at the edges, weights renormalised; each block needs >= 2
    points, so the first and last boundaries are not scored)."""
    m = len(D)
    off = np.arange(-w, w) + 0.5
    taper = np.exp(-0.5 * (off[:, None] ** 2 + off[None, :] ** 2) / (w / 2) ** 2)
    nov = np.full(m - 1, np.nan)
    for b in range(1, m):
        idx = np.arange(b - w, b + w)
        ok = (idx >= 0) & (idx < m)
        past = (idx < b) & ok
        fut = (idx >= b) & ok
        if past.sum() < 2 or fut.sum() < 2:          # a 1-point block has no within-block distances (edge artefact)
            continue
        sub = D[np.ix_(idx[ok], idx[ok])]
        T = taper[np.ix_(ok, ok)]
        P, F = past[ok], fut[ok]

        def wmean(mask):
            W = T * mask
            return (W * sub).sum() / W.sum() if W.sum() > 0 else 0.0
        cross = wmean(np.outer(P, F) | np.outer(F, P))
        within = 0.5 * (wmean(np.outer(P, P) & ~np.eye(len(P), dtype=bool)) + wmean(np.outer(F, F) & ~np.eye(len(F), dtype=bool)))
        nov[b - 1] = cross - within
    i = int(np.nanargmax(nov))
    return 0.5 * (x[i] + x[i + 1]), nov


CP_VERSION = 2      # 2: Foote blocks need >= 2 points per side


def change_points(D, x):
    a, speed = rule_speed(D, x)
    b3, nov3 = rule_foote(D, x, 3)
    b5, nov5 = rule_foote(D, x, 5)
    med = np.nanmedian(nov3)
    return {"A": a, "B3": b3, "B5": b5, "amp": np.nanmax(nov3) / med if med > 0 else np.nan,
            "amp_speed": speed.max() / np.median(speed) if np.median(speed) > 0 else np.nan,
            "speed": speed, "nov3": nov3, "nov5": nov5}
