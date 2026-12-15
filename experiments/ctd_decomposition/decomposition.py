"""Exact split of the commute-time distance c = D (degree term) + R_out (outlier modes) + R_bulk (remaining modes).

One numpy.linalg.eigh of L_sym; the trivial mode (lambda_1 = 0, v_1 ~ sqrt(d)) is dropped explicitly and nothing is
added to the eigenvalues (unlike lib.distances.ctd_matrix, whose +1e-10 biases c on near-disconnected graphs).
"""
import numpy as np

MAX_DENSE = 2000      # above this many nodes, pairwise quantities on N_PAIRS random pairs
N_PAIRS = 20_000
GAP_WINDOW = 20       # m = position of the largest gap among lambda_2 .. lambda_21


def spectrum(W):
    d = W.sum(1)
    s = 1.0 / np.sqrt(d)
    lam, V = np.linalg.eigh(np.eye(len(W)) - s[:, None] * W * s[None, :])
    assert lam[0] < 1e-10 and lam[1] > 1e-12, "graph must be connected"
    return d, lam[1:], V[:, 1:]                     # trivial mode dropped here


def outlier_count(lam):
    """lam excludes the trivial mode, so lam[0] = lambda_2."""
    return int(np.argmax(np.diff(lam[:GAP_WINDOW]))) + 1


def pairs(n, seed=0):
    if n <= MAX_DENSE:
        return np.triu_indices(n, 1)
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, (2, int(N_PAIRS * 1.1)))
    keep = i < j
    return i[keep][:N_PAIRS], j[keep][:N_PAIRS]


def decompose(W, seed=0):
    d, lam, V = spectrum(W)
    vol = d.sum()
    m = outlier_count(lam)
    i, j = pairs(len(W), seed)
    U = V / np.sqrt(d)[:, None]
    g = 1.0 / lam - 1.0
    D = vol * (1 / d[i] + 1 / d[j])
    if len(W) <= MAX_DENSE:
        # sum_a w_a (U_ia - U_ja)^2 = q_i + q_j - 2 M_ij with M = U diag(w) U^T (full matrices; no (pairs x modes) array)
        def modal(w, sl):
            M = (U[:, sl] * w[sl]) @ U[:, sl].T
            q = np.diag(M)
            return vol * (q[i] + q[j] - 2 * M[i, j])
    else:
        Delta2 = (U[i] - U[j]) ** 2                # (pairs, N-1) on the 20,000 sampled pairs

        def modal(w, sl):
            return vol * Delta2[:, sl] @ w[sl]
    R_out = modal(g, slice(0, m))
    R_bulk = modal(g, slice(m, None))
    c = modal(1.0 / lam, slice(None))              # independent of D, R: checks completeness sum Delta^2 = 1/d_i + 1/d_j
    return dict(i=i, j=j, c=c, D=D, R_out=R_out, R_bulk=R_bulk, R=R_out + R_bulk, d=d, lam=lam, m=m, vol=vol)


def ctd_pinv(W):
    """Reference CTD from the pseudoinverse of the unnormalised Laplacian (no regulariser)."""
    L = np.diag(W.sum(1)) - W
    Lp = np.linalg.pinv(L, hermitian=True)
    q = np.diag(Lp)
    return W.sum() * (q[:, None] + q[None, :] - 2 * Lp)


def summary(r, W):
    c, D, Ro, Rb = r["c"], r["D"], r["R_out"], r["R_bulk"]
    ref = ctd_pinv(W)[r["i"], r["j"]] if len(W) <= MAX_DENSE else c
    return dict(N=len(W), mean_degree=r["d"].mean(), min_degree=r["d"].min(), lambda2=r["lam"][0], m=r["m"],
                D_share=D.mean() / c.mean(), Rout_share=Ro.mean() / c.mean(), Rbulk_share=Rb.mean() / c.mean(),
                median_abs_R_over_D=np.median(np.abs((c - D) / D)),
                err_D_plus_R=np.max(np.abs(D + Ro + Rb - c) / c), err_vs_pinv=np.max(np.abs(c - ref) / ref))


def path3():
    W = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    r = decompose(W)
    C = dict(zip(zip(r["i"], r["j"]), r["c"]))
    return C[(0, 1)], C[(0, 2)]
