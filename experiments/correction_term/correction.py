"""Exact split of the commute-time distance into a degree term and a correction, on the thesis kNN graphs.

    c_ij = vol (1/d_i + 1/d_j)  +  vol sum_{a>=2} (1/lam_a - 1) Delta_{a,ij}^2,
    Delta_{a,ij} = v_ai / sqrt(d_i) - v_aj / sqrt(d_j)          ((lam_a, v_a) eigenpairs of L_sym).

Graph construction is imported, never copied:
  * ctdlimit.isaac (~/ctd-limit-analysis): the Chapter 4 construction (mutual kNN from k = 5, k* = smallest k with at
    most 5 components, sigma* = median mutual-kNN edge length, closest-pair bridging of the remaining components,
    Gaussian weights).  It was reverse-engineered and validated against the thesis in isaac_reproduction.ipynb;
  * lib.adaptive_knn.AdaptiveKNNGraph: this repo's own construction (symmetric kNN, recursive refinement), as a
    construction variant;
  * lib.distances.ctd_matrix: the repo CTD (the C0 check).
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from scipy.stats import skew

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "scripts", Path.home() / "ctd-limit-analysis" / "scripts" / "lib"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ctdlimit import isaac                      # noqa: E402
from lib.adaptive_knn import AdaptiveKNNGraph   # noqa: E402
from lib.distances import ctd_matrix            # noqa: E402
from lib.stats import normalize, scale_and_shift  # noqa: E402

Q = 2000                                   # quantile grid per distribution
QGRID = (np.arange(Q) + 0.5) / Q
N_PAIRS = 2000
T_MAX = 50
T_REPORT = (1, 2, 5)
GAP_WINDOW = 20                            # m* = largest eigengap among lambda_2 .. lambda_21
DEGENERATE_LAMBDA2 = 1e-8                  # below this, D + R = c fails at 1e-8 (Iris, small sigma: numerically disconnected)

# SAGD normalisations: repo default (what the SAGD runs use: 5/95 % clip, log1p, min-max) and the thesis one (c / mean c)
NORMS = {
    "repo": lambda x: normalize(x, "log_scale_and_shift", clipping=True),
    "thesis": lambda x: normalize(x, "norm_wrt_avg_ctd"),
}
SAGD_INPUTS = ("c", "D", "D+Rout", "r")


# ------------------------------------------------------------------ data and graphs
def dataset(name, rep):
    """(X, labels or None).  Seeds: SeedSequence([2026, set id, rep])."""
    if name == "iris":
        from sklearn.datasets import load_iris
        d = load_iris()
        return d.data, d.target
    rng = np.random.default_rng(np.random.SeedSequence([2026, {"gauss": 1, "mix": 2}[name], rep]))
    return (isaac.gaussian(rng), None) if name == "gauss" else isaac.mixture(rng)


def directed_hubness(Dx, k):
    """Skewness of the in-degree of the directed kNN relation (N_k)."""
    nn = np.argsort(Dx + np.diag(np.full(len(Dx), np.inf)), 1, kind="stable")[:, :k]
    return float(skew(np.bincount(nn.ravel(), minlength=len(Dx))))


def thesis_knn(X, k=None, sigma=None):
    """isaac.build_graph, step by step, so that the bridging edges are known.  Asserts W equals build_graph's."""
    Dx = squareform(pdist(X))
    M = isaac.mutual_rank(Dx)
    k_star, s_star = isaac.calibrate(Dx, M)
    k = k_star if k is None else int(k)
    A0 = M <= k
    sigma = float(np.median(Dx[np.triu(A0, 1)])) if sigma is None else float(sigma)
    n_comp0 = connected_components(A0, directed=False)[0]
    A, added = isaac.merge_components(A0, Dx)
    W = np.where(A, np.exp(-Dx ** 2 / (2 * sigma ** 2)), 0.0)
    np.fill_diagonal(W, 0.0)
    W_ref, _ = isaac.build_graph(D=Dx, k=k, sigma=sigma)
    assert np.array_equal(W, W_ref)
    bridges = np.argwhere(np.triu(A & ~A0, 1))
    info = dict(k=k, sigma=sigma, k_star_data=k_star, sigma_star_data=s_star, n_comp_before=int(n_comp0),
                n_bridges=int(added), bridge_weight=float(W[bridges[:, 0], bridges[:, 1]].sum()) if added else 0.0,
                hubness=directed_hubness(Dx, k), weighted=True)
    return W, bridges, Dx, info


def adaptive_knn(X):
    g = AdaptiveKNNGraph(X)
    W = g.compute_W()
    np.fill_diagonal(W, 0.0)
    Dx = g.dist_matrix
    info = dict(k=int(g.k), sigma=float(g.sigma), k_star_data=int(g.k), sigma_star_data=float(g.sigma), n_comp_before=1,
                n_bridges=0, bridge_weight=0.0, hubness=directed_hubness(Dx, g.k), weighted=True)
    return W, np.zeros((0, 2), int), Dx, info


def ws_graph(p, rep):
    rng = np.random.default_rng(np.random.SeedSequence([2026, 3, int(round(p * 100)), rep]))
    g = isaac.ws_connected(p, rng)
    W = nx.to_numpy_array(g, nodelist=range(isaac.WS_N))
    info = dict(k=isaac.WS_K, sigma=np.nan, k_star_data=np.nan, sigma_star_data=np.nan, n_comp_before=1, n_bridges=0,
                bridge_weight=0.0, hubness=np.nan, weighted=False, p=p)
    return W, np.zeros((0, 2), int), None, info


def build(spec):
    """spec -> (W, bridges, Dx or None, labels or None, info).  Dispatch on spec['set']."""
    if spec["set"] == "ws":
        W, br, Dx, info = ws_graph(spec["p"], spec["rep"])
        return W, br, Dx, None, info
    X, y = dataset(spec["data"], spec["rep"])
    W, br, Dx, info = (adaptive_knn(X) if spec["set"] == "adaptive" else thesis_knn(X, spec.get("k"), spec.get("sigma")))
    return W, br, Dx, y, info


# ------------------------------------------------------------------ spectral decomposition
def spectrum(W):
    d = W.sum(1)
    s = 1.0 / np.sqrt(d)
    lam, V = sla.eigh(np.eye(len(W)) - s[:, None] * W * s[None, :], driver="evd")
    return d, lam, V


def m_eigengap(lam):
    """Number of outlier modes: the largest gap among lambda_2..lambda_{GAP_WINDOW+1} (gap after lambda_{m+1})."""
    top = lam[1:GAP_WINDOW + 1]
    return int(np.argmax(np.diff(top))) + 1


def modal(U, g, modes):
    """Full matrix sum_{a in modes} g_a (U_ia - U_ja)^2  (without the vol factor)."""
    Us = U[:, modes]
    M = (Us * g[modes]) @ Us.T
    q = np.diag(M)
    out = q[:, None] + q[None, :] - 2 * M
    np.fill_diagonal(out, 0.0)
    return out


def modal_pairs(Delta2, g, modes):
    return Delta2[:, modes] @ g[modes]


def sample_pairs(n, labels, rng, n_pairs=N_PAIRS):
    iu = np.triu_indices(n, 1)
    if labels is None:
        sel = rng.choice(len(iu[0]), size=min(n_pairs, len(iu[0])), replace=False)
    else:
        same = labels[iu[0]] == labels[iu[1]]
        sel = np.r_[rng.choice(np.flatnonzero(same), n_pairs // 2, replace=False),
                    rng.choice(np.flatnonzero(~same), n_pairs // 2, replace=False)]
    return iu[0][sel], iu[1][sel]


def expansion_matvec(W, d, i, j, T=T_MAX):
    """vol * sum_{t=1..T} [P^t_ii/d_i + P^t_jj/d_j - 2 P^t_ij/d_j] for the pairs (i, j), by sparse P times a block of
    vectors (P^t is never formed).  Returns (T, n_pairs) cumulative sums."""
    P = sp.csr_matrix(W / d[:, None])
    cols = np.arange(len(i))
    X = np.zeros((len(W), len(i)))
    X[i, cols] = 1.0 / d[i]
    X[j, cols] = -1.0 / d[j]
    out = np.empty((T, len(i)))
    acc = np.zeros(len(i))
    for t in range(T):
        X = P @ X
        acc = acc + X[i, cols] - X[j, cols]
        out[t] = acc
    return d.sum() * out


def geometric_partial(lam_modes, T=T_MAX):
    """G_T(a) = sum_{t=1..T} (1 - lam_a)^t for T = 1..T_MAX, shape (T, modes)."""
    x = 1.0 - lam_modes
    return np.cumsum(x[None, :] ** np.arange(1, T + 1)[:, None], axis=0)


def quantiles(x):
    return np.quantile(x, QGRID)


def degree_stats(W, d):
    k_eff = d ** 2 / (W ** 2).sum(1)
    return dict(N=len(W), n_edges=int((W > 0).sum() // 2), d_min=d.min(), d_mean=d.mean(), d_hmean=len(d) / np.sum(1 / d),
                d_cv=d.std() / d.mean(), k_eff=k_eff.mean(), k_eff_min=k_eff.min(), vol=d.sum())


def decompose(W, m_main=None, light=False, labels=None, Dx=None, bridges=None, pair_seed=0, n_classes=None):
    """All per-graph quantities.  light=True: summary numbers only (variants and twins)."""
    n = len(W)
    if connected_components(sp.csr_matrix(W > 0), directed=False)[0] > 1:
        return dict(disconnected=True, **degree_stats(W, W.sum(1)))
    d, lam, V = spectrum(W)
    vol = d.sum()
    U = V[:, 1:] / np.sqrt(d)[:, None]
    lam_ = lam[1:]
    g = 1.0 / lam_ - 1.0
    m_star = m_eigengap(lam)
    ms = {"gap": m_star, "1": 1, "10": 10}
    if n_classes:
        ms["ncls"] = n_classes - 1
    if m_main is not None:
        ms["main"] = m_main
    iu = np.triu_indices(n, 1)
    Dm = vol * (1 / d[:, None] + 1 / d[None, :])
    c = vol * modal(U, 1.0 / lam_, np.arange(n - 1))
    R = vol * modal(U, g, np.arange(n - 1))
    cv, Dv, Rv = c[iu], Dm[iu], R[iu]
    r = Rv / Dv
    K = np.sum(1 / lam_)
    st = dict(degree_stats(W, d), lambda2=lam[1], N_lambda2=n * lam[1], lambda_max=lam[-1], kemeny=K, m_star=m_star,
              degenerate=bool(lam[1] < DEGENERATE_LAMBDA2), bipartite_like=bool(lam[-1] > 1.99),
              s_bulk=np.sqrt(np.sum((1 - lam_) ** 2) / (n - 1)),
              spec_identity_err=abs(np.sum((1 - lam) ** 2) - np.sum(W ** 2 / (d[:, None] * d[None, :]))),
              DR_err=np.max(np.abs(Dv + Rv - cv) / cv),
              r_median=np.median(r), r_mean=r.mean(), r_absmedian=np.median(np.abs(r)), r_p5=np.percentile(r, 5),
              r_p95=np.percentile(r, 95), D_over_c=Dv.mean() / cv.mean(), R_mean=Rv.mean(), R_var=Rv.var())
    adj = (W[iu] > 0)
    st.update(frac_R_neg=np.mean(Rv < 0), frac_R_neg_adj=np.mean(Rv[adj] < 0), frac_R_neg_nonadj=np.mean(Rv[~adj] < 0),
              share_neg_on_adj=np.mean(adj[Rv < 0]) if (Rv < 0).any() else np.nan, frac_adj=adj.mean())
    Rout_full = {}
    for name, m in ms.items():
        out_modes = np.arange(m)
        Ro = vol * modal(U, g, out_modes)[iu]
        Rb = Rv - Ro
        st[f"rho_m[{name}]"] = np.sum(1 / lam_[out_modes]) / K
        st[f"Rout_share[{name}]"] = Ro.mean() / Rv.mean()
        st[f"Rout_var_share[{name}]"] = Ro.var() / Rv.var()
        st[f"Rbulk_var_share[{name}]"] = Rb.var() / Rv.var()
        st[f"m[{name}]"] = m
        Rout_full[name] = Ro
    out = dict(stats=st, lam=lam, disconnected=False)
    if light:
        out["q_r"] = quantiles(r)
        return out

    # checks against the repo CTD (with its +1e-10 eigenvalue regulariser) and the exact pseudoinverse
    try:
        c_repo = ctd_matrix(W, laplacian_type="unnormalized")[iu]
        st["repo_ctd_err"] = np.max(np.abs(c_repo - cv) / cv)
    except ValueError:
        st["repo_ctd_err"] = np.nan
    L = np.diag(d) - W
    Lp = np.linalg.pinv(L, hermitian=True)
    c_pinv = vol * (np.diag(Lp)[:, None] + np.diag(Lp)[None, :] - 2 * Lp)[iu]
    st["pinv_ctd_err"] = np.max(np.abs(c_pinv - cv) / cv)
    lamL = np.linalg.eigvalsh(L)
    st["repo_reg_bound"] = 1e-10 / lamL[1]          # expected size of the repo's regulariser bias

    # distributions on the quantile grid; normalised SAGD inputs
    Ro, Rb = Rout_full["gap"], Rv - Rout_full["gap"]
    out["q"] = {k: quantiles(v) for k, v in dict(c=cv, D=Dv, R=Rv, r=r, Rout=Ro, Rbulk=Rb, rout=Ro / Dv,
                                                  rbulk=Rb / Dv).items()}
    base = {"c": cv, "D": Dv, "D+Rout": Dv + Ro, "r": r}
    out["q_sagd"] = {}
    for nm, f in NORMS.items():
        for k, v in base.items():
            x = scale_and_shift(v) if (nm == "thesis" and k == "r") else f(v)
            out["q_sagd"][(k, nm)] = quantiles(x)

    # 2000-pair subsample
    rng = np.random.default_rng(pair_seed)
    i, j = sample_pairs(n, labels, rng)
    Delta2 = (U[i] - U[j]) ** 2
    pairs = dict(i=i, j=j, c=c[i, j], D=Dm[i, j], R=R[i, j], adjacent=W[i, j] > 0,
                 delta_identity_err=np.max(np.abs(Delta2.sum(1) - (1 / d[i] + 1 / d[j])) / (1 / d[i] + 1 / d[j])))
    for name, m in ms.items():
        pairs[f"Rout[{name}]"] = vol * modal_pairs(Delta2, g, np.arange(m))
        pairs[f"Rbulk[{name}]"] = pairs["R"] - pairs[f"Rout[{name}]"]
    if Dx is not None:
        pairs["euclid"] = Dx[i, j]
    if labels is not None:
        pairs["same_class"] = labels[i] == labels[j]
    # random-walk expansion: partial sums of R up to T, by sparse matvec and from the eigendecomposition
    mv = expansion_matvec(W, d, i, j)
    G = geometric_partial(lam_)
    eig_T = vol * (Delta2 @ G.T).T                                # (T, pairs)
    pairs["R_T"] = mv
    pairs["R_T_out"] = vol * (Delta2[:, :m_star] @ G[:, :m_star].T).T
    pairs["R_T_bulk"] = eig_T - pairs["R_T_out"]
    st["expansion_matvec_vs_eig"] = np.max(np.abs(mv - eig_T)) / np.max(np.abs(pairs["R"]))
    st["expansion_T50_remainder"] = np.median(np.abs(mv[-1] - pairs["R"]) / np.abs(pairs["R"]))
    st["delta_identity_err"] = pairs["delta_identity_err"]
    out["pairs"] = pairs

    # outlier-mode localisation: IPR and mass on bridge-incident nodes; class alignment (eta^2)
    nb = max(m_star, 10)
    Vout = V[:, 1:nb + 1]
    loc = dict(ipr=np.sum(Vout ** 4, 0), ipr_delocalised=1.0 / n)
    if bridges is not None and len(bridges):
        B = np.unique(bridges.ravel())
        loc["bridge_mass"] = np.sum(Vout[B] ** 2, 0)
        loc["bridge_node_share"] = len(B) / n
    if labels is not None:
        Uo = U[:, :nb]
        tot = ((Uo - Uo.mean(0)) ** 2).sum(0)
        between = sum((labels == c_).sum() * (Uo[labels == c_].mean(0) - Uo.mean(0)) ** 2 for c_ in np.unique(labels))
        loc["eta2_class"] = between / tot
    out["loc"] = loc
    return out


# ------------------------------------------------------------------ variants (C4) and twins (C3)
def remove_bridges(W, bridges):
    W = W.copy()
    W[bridges[:, 0], bridges[:, 1]] = W[bridges[:, 1], bridges[:, 0]] = 0.0
    n_c, lab = connected_components(sp.csr_matrix(W > 0), directed=False)
    keep = np.flatnonzero(lab == np.bincount(lab).argmax())
    return W[np.ix_(keep, keep)]


def double_bridges(W, bridges):
    W = W.copy()
    W[bridges[:, 0], bridges[:, 1]] *= 2
    W[bridges[:, 1], bridges[:, 0]] *= 2
    return W


VARIANTS = {
    "unweighted": lambda W, br: (W > 0).astype(float),
    "no_bridges": remove_bridges,
    "bridges_x2": double_bridges,
}


def rewired_twin(W, seed, swaps_per_edge=10):
    """Degree-preserving twin: nx.connected_double_edge_swap with swaps_per_edge*|E| attempted swaps on the unweighted
    structure, then the original edge weights reassigned to the new edges uniformly at random."""
    rng = np.random.default_rng(seed)
    G = nx.from_numpy_array((W > 0).astype(int))
    m = G.number_of_edges()
    done = nx.connected_double_edge_swap(G, nswap=swaps_per_edge * m, seed=int(rng.integers(2 ** 31)))
    iu = np.triu_indices(len(W), 1)
    w = W[iu][W[iu] > 0]
    T = np.zeros_like(W)
    e = np.array(G.edges())
    T[e[:, 0], e[:, 1]] = rng.permutation(w)
    T = T + T.T
    return T, dict(swaps_done=int(done), swaps_attempted=swaps_per_edge * m, n_edges=m)


def twin_pairs(T, i, j, m):
    """R, R_out(m), R_bulk(m), lambda_2 and median |r| of a twin, on given pairs, plus the quantile grid of r."""
    d, lam, V = spectrum(T)
    vol = d.sum()
    U = V[:, 1:] / np.sqrt(d)[:, None]
    g = 1.0 / lam[1:] - 1.0
    R_full = vol * modal(U, g, np.arange(len(T) - 1))
    iu = np.triu_indices(len(T), 1)
    Dv = vol * (1 / d[:, None] + 1 / d[None, :])[iu]
    r = R_full[iu] / Dv
    Delta2 = (U[i] - U[j]) ** 2
    Rout = vol * modal_pairs(Delta2, g, np.arange(m))
    R = R_full[i, j]
    return dict(R=R, Rout=Rout, Rbulk=R - Rout, c=R + vol * (1 / d[i] + 1 / d[j]), q_r=quantiles(r), lambda2=lam[1],
                k_eff=np.mean(d ** 2 / (T ** 2).sum(1)), d_mean=d.mean(), d_min=d.min(),
                r_absmedian=np.median(np.abs(r)), Rout_share=(vol * modal(U, g, np.arange(m))[iu]).mean() / R_full[iu].mean())


# ------------------------------------------------------------------ C0 toy checks
def toy_checks(seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    W = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    d, lam, V = spectrum(W)
    U = V[:, 1:] / np.sqrt(d)[:, None]
    c = d.sum() * modal(U, 1 / lam[1:], [0, 1])
    R = d.sum() * modal(U, 1 / lam[1:] - 1, [0, 1])
    out["path3"] = dict(c13=c[0, 2], c12=c[0, 1], R12=R[0, 1], R13=R[0, 2])
    T = nx.random_labeled_tree(60, seed=int(rng.integers(2 ** 31))) if hasattr(nx, "random_labeled_tree") \
        else nx.random_tree(60, seed=int(rng.integers(2 ** 31)))
    A = nx.to_numpy_array(T, nodelist=range(60))
    d, lam, V = spectrum(A)
    U = V[:, 1:] / np.sqrt(d)[:, None]
    c = d.sum() * modal(U, 1 / lam[1:], np.arange(59))
    spd = np.array(nx.floyd_warshall_numpy(T, nodelist=range(60)))
    iu = np.triu_indices(60, 1)
    out["tree_rel_err"] = np.max(np.abs(c[iu] - 2 * T.number_of_edges() * spd[iu]) / (2 * T.number_of_edges() * spd[iu]))
    return out
