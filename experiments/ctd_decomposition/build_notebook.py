"""Writes ctd_decomposition.ipynb.  usage: python build_notebook.py OUT"""
import sys

import nbformat as nbf

from text import T

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))       # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))         # noqa: E731

md("""
# Commute-time distance: degree term vs correction, on the fixed datasets

The graphs are loaded from `experiments/datasets/` (built by `graph_datasets.py`, seed 0) with `load_dataset(name, construction)`.
""")
code(r"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")      # shared machine
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, networkx as nx
from IPython.display import display
HERE = Path.cwd()
sys.path[:0] = [str(HERE), str(HERE.parent / "datasets")]
from graph_datasets import load_dataset, GRAPHS, SIMULATED, FROM_DATA
import decomposition as dc

FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
mpl.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 9,
                     "legend.fontsize": 7, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 300,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")

SHARE_COL = {"degree": "#c9c8c3", "outlier": "#eb6834", "bulk": "#2a78d6"}
PAIR_COL = {"same class": "#2e8b57", "different class": "#7b3fa0", "all pairs": "#555555"}
LABEL_COL = ["#1f5fa8", "#d9822b", "#2e8b57", "#c0392b", "#7b3fa0"]
G = {f"{n}/{c}": load_dataset(n, c) for n, c in GRAPHS}
""")

# ------------------------------------------------------------------ 1. datasets
md("## 1. Datasets\n\n" + T["DATASETS"])
code(r"""
def row(key, g):
    W, m = g["W"], g["meta"]
    d = W.sum(axis=1)
    lam2 = np.linalg.eigvalsh(np.eye(len(W)) - W / np.sqrt(np.outer(d, d)))[1]
    return dict(graph=key, name=m["name"], construction=m["construction"], N=len(W),
                **{"N before LCC": m["n_original"]}, weighted=m["weighted"], **{"mean degree": d.mean(), "min degree": d.min()},
                lambda2=lam2, **{"k*": m.get("k_star", m.get("k", "–")), "sigma*": m.get("sigma_star", np.nan),
                                 "bridging edges": m.get("bridges", "–")}, labels="yes" if g["labels"] is not None else "no")
DATA = pd.DataFrame([row(k, g) for k, g in G.items()]).set_index("graph")
FAMILY = {k: ("simulated" if g["meta"]["construction"] == "graph" else "from data") for k, g in G.items()}
fmt = {"mean degree": "{:.3g}", "min degree": "{:.3g}", "lambda2": "{:.3g}", "sigma*": "{:.3g}"}
for fam in ("simulated", "from data"):
    sub = DATA[[FAMILY[k] == fam for k in DATA.index]]
    if fam == "simulated":
        sub = sub.drop(columns=["construction", "N before LCC", "weighted", "sigma*", "bridging edges"])
    print({"simulated": "Simulated graphs", "from data": "Graphs built from data"}[fam])
    display(sub.style.format({k: v for k, v in fmt.items() if k in sub}, na_rep="–"))
""")
code(r"""
def pca2(X):
    Xc = X - X.mean(0)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :2] * s[:2]

def node_colors(y):
    return "#555555" if y is None else [LABEL_COL[v % len(LABEL_COL)] for v in y]

def draw_graph(ax, P, W, y=None, bridges=(), lw=0.2, alpha=0.15, s=2):
    i, j = np.nonzero(np.triu(W, 1))
    ax.add_collection(mpl.collections.LineCollection(np.stack([P[i], P[j]], 1), colors="0.45", linewidths=lw, alpha=alpha, zorder=1))
    for a, b in bridges:
        ax.plot(*P[[a, b]].T, color="#e0301e", lw=1.3, zorder=3)
    ax.scatter(*P.T, s=s, c=node_colors(y), lw=0, zorder=2)
    ax.autoscale_view()

def draw_adjacency(ax, W, order=None, bridges=()):
    order = np.arange(len(W)) if order is None else order
    ax.spy(W[np.ix_(order, order)], markersize=0.25, color="k")
    if len(bridges):
        pos = np.argsort(order)                      # node -> position in the ordering
        b = np.asarray(bridges)
        ax.plot(pos[b[:, 1]], pos[b[:, 0]], "o", color="#e0301e", ms=3); ax.plot(pos[b[:, 0]], pos[b[:, 1]], "o", color="#e0301e", ms=3)
    ax.tick_params(labelsize=6, length=2)
    ax.set_xlabel("node", fontsize=7)
""")

# ---- simulated graphs
md("""
### Simulated graphs

**Top row:** each graph. ER and the SBM use a spring layout (seed 0); the ring and the two Watts–Strogatz graphs are drawn on a circle, so the rewired shortcuts show as chords. SBM nodes are coloured by block.

**Bottom row:** the adjacency matrix, in the generator's node order.
""")
code(r"""
SIM_LAYOUT = {"ER": "spring", "ring": "circle", "WS_p0.01": "circle", "WS_p0.1": "circle", "SBM": "spring"}
SIM_TITLE = {"ER": r"ER, $\bar d=20$", "ring": r"ring, $k=10$ (WS $p=0$)", "WS_p0.01": r"WS, $k=10$, $p=0.01$",
             "WS_p0.1": r"WS, $k=10$, $p=0.1$", "SBM": r"SBM, $c_{\mathrm{in}}/c_{\mathrm{out}}=20$"}
fig, axs = plt.subplots(2, len(SIMULATED), figsize=(11, 4.6), constrained_layout=True)
for col, name in enumerate(SIMULATED):
    g = G[f"{name}/graph"]
    nxg = nx.from_numpy_array(g["W"])
    lay = nx.spring_layout(nxg, seed=0) if SIM_LAYOUT[name] == "spring" else nx.circular_layout(nxg)
    P = np.array([lay[v] for v in range(len(g["W"]))])
    draw_graph(axs[0, col], P, g["W"], g["labels"], lw=0.15, alpha=0.12 if SIM_LAYOUT[name] == "spring" else 0.3, s=1.5)
    axs[0, col].set_aspect("equal"); axs[0, col].axis("off"); axs[0, col].set_title(SIM_TITLE[name])
    draw_adjacency(axs[1, col], g["W"])
save(fig, "data_simulated"); plt.show()
""")

# ---- graphs from data
md("""
### Graphs built from data

Each point cloud gives two graphs: `thesis` (the Chapter 4 construction) and `knn10` (symmetric $k=10$ kNN, unweighted, largest component).

**Top row:** the graph drawn on the data.
- gauss3d is shown in $(x_1, x_2)$; Iris (4-D) and the mixture ($10^4$-D) in their first two principal components. The mixture's clusters are about 400 apart and about 140 wide, so each cluster collapses to a dot.
- Nodes are coloured by class where there are labels.
- The thesis construction's bridging edges are drawn in red.

**Bottom row:** the adjacency matrix (structure only, ignoring weights), with nodes sorted by class and then by the first plotted coordinate. Bridging edges are marked in red.
""")
code(r"""
fig, axs = plt.subplots(2, 2 * len(FROM_DATA), figsize=(13, 4.8), constrained_layout=True)
for n, name in enumerate(FROM_DATA):
    for c, cons in enumerate(("thesis", "knn10")):
        col = 2 * n + c
        g = G[f"{name}/{cons}"]
        X, y, m = g["X"], g["labels"], g["meta"]
        P = X[:, :2] if name == "gauss3d" else pca2(X)
        br = m.get("bridge_edges", [])
        draw_graph(axs[0, col], P, g["W"], y, br, lw=0.25, alpha=0.25, s=3)
        info = (rf"$k^*={m['k_star']}$, $\sigma^*={m['sigma_star']:.3g}$, {m['bridges']} bridges" if cons == "thesis"
                else rf"$k=10$, LCC {m['n_lcc']}/{m['n_original']}")
        axs[0, col].set_title(f"{name} / {cons}\n" + info, fontsize=7.5)
        axs[0, col].set_xlabel("$x_1$" if name == "gauss3d" else "PC 1", fontsize=7); axs[0, col].tick_params(labelsize=6)
        order = np.lexsort((P[:, 0], np.zeros(len(P)) if y is None else y))
        draw_adjacency(axs[1, col], g["W"], order, br)
save(fig, "data_from_points"); plt.show()
""")

# ------------------------------------------------------------------ 2. decomposition
md(r"""
## 2. The decomposition

For a connected graph with degrees $d_i$, $\mathrm{vol}=\sum_i d_i$, and $L_{\mathrm{sym}}=I-D^{-1/2}WD^{-1/2}$ with eigenpairs $(\lambda_\alpha, v_\alpha)$, $\lambda_1=0$:
$$
c_{ij}=\underbrace{\mathrm{vol}\Big(\frac1{d_i}+\frac1{d_j}\Big)}_{D_{ij}\ \text{degree term}}
+\underbrace{\mathrm{vol}\sum_{\alpha\ge2}\Big(\frac1{\lambda_\alpha}-1\Big)\Delta_{\alpha,ij}^2}_{R_{ij}\ \text{correction}},
\qquad \Delta_{\alpha,ij}=\frac{v_{\alpha i}}{\sqrt{d_i}}-\frac{v_{\alpha j}}{\sqrt{d_j}} .
$$
The split is exact because $\sum_{\alpha\ge2}\Delta_{\alpha,ij}^2=1/d_i+1/d_j$.

The correction has two parts, $R=R^{\mathrm{out}}+R^{\mathrm{bulk}}$:
- the **outlier modes** $\alpha=2,\dots,m+1$, where $m$ is the position of the largest gap among $\lambda_2,\dots,\lambda_{21}$;
- the **bulk**, all the remaining modes.

Everything comes from one `numpy.linalg.eigh` of $L_{\mathrm{sym}}$, with the trivial mode dropped explicitly and no constant added to the eigenvalues.
""")

# ------------------------------------------------------------------ 3. main table
md("""
## 3. Main table

The checks come first:
- the 3-node path;
- $D+R=c$, where $c=\\mathrm{vol}\\sum_{\\alpha\\ge2}\\Delta^2/\\lambda$ is computed separately from $D$ and $R$;
- $c$ against the exact pseudoinverse of the unnormalised Laplacian.

The shares are of the mean CTD over all pairs $i<j$. No graph has more than 2000 nodes, so every pair is used.
""")
code(r"""
c12, c13 = dc.path3()
print(f"3-node path: c12 = {c12:.12f} (expected 4), c13 = {c13:.12f} (expected 8)")
assert abs(c12 - 4) < 1e-8 and abs(c13 - 8) < 1e-8
RES = {k: dc.decompose(g["W"]) for k, g in G.items()}
MAIN = pd.DataFrame({k: dc.summary(RES[k], G[k]["W"]) for k in G}).T
assert (MAIN.err_D_plus_R < 1e-8).all() and (MAIN.err_vs_pinv < 1e-8).all()
print(f"max |D + R - c| / c = {MAIN.err_D_plus_R.max():.1e};  max |c - c_pinv| / c_pinv = {MAIN.err_vs_pinv.max():.1e}")
TAB = MAIN[["D_share", "Rout_share", "Rbulk_share", "median_abs_R_over_D", "lambda2", "m"]].astype(float)
TAB["sum"] = TAB[["D_share", "Rout_share", "Rbulk_share"]].sum(axis=1)
TAB.columns = ["D̄/c̄", "R̄out/c̄", "R̄bulk/c̄", "median |R/D|", "λ2", "m", "sum of shares"]
display(TAB.style.format({"D̄/c̄": "{:.3f}", "R̄out/c̄": "{:.3f}", "R̄bulk/c̄": "{:.3f}", "median |R/D|": "{:.3g}", "λ2": "{:.3g}",
                          "m": "{:.0f}", "sum of shares": "{:.6f}"}))
TAB.to_csv(FIG / "main_table.csv")
""")

# ------------------------------------------------------------------ 4. main figure
md("## 4. Main figure")
code(r"""
order = list(TAB.index)
fig, ax = plt.subplots(figsize=(5.6, 3.0), constrained_layout=True)
y = np.arange(len(order))[::-1]
left = np.zeros(len(order))
for col, (lab, key) in zip(("D̄/c̄", "R̄out/c̄", "R̄bulk/c̄"), (("degree $D$", "degree"), (r"outlier $R^{\mathrm{out}}$", "outlier"), (r"bulk $R^{\mathrm{bulk}}$", "bulk"))):
    v = TAB[col].values
    ax.barh(y, v, left=left, color=SHARE_COL[key], label=lab, height=0.7, edgecolor="white", linewidth=0.8)
    left += v
ax.set_yticks(y, order); ax.set_xlim(0, 1); ax.set_xlabel(r"share of the mean CTD $\bar c$")
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
for yy, s in zip(y, TAB["R̄bulk/c̄"].values):
    if s < -0.005:
        ax.annotate(f"bulk {s:.3f}", (1.0, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6, annotation_clip=False)
save(fig, "shares"); plt.show()
""")

# ------------------------------------------------------------------ 5. small multiples
md(r"""
## 5. $c_{ij}$ against $D_{ij}$

Each panel plots up to 20,000 random pairs, with the line $c=D$. Pairs are coloured by same or different class where labels exist (SBM blocks, Iris species, mixture components).
""")
code(r"""
fig, axs = plt.subplots(3, 4, figsize=(10.5, 7.2), constrained_layout=True)
for ax in axs.ravel()[len(order):]: ax.axis("off")
rng = np.random.default_rng(0)
for ax, k in zip(axs.ravel(), order):
    r, y = RES[k], G[k]["labels"]
    sel = rng.choice(len(r["c"]), min(20_000, len(r["c"])), replace=False)
    c, D = r["c"][sel], r["D"][sel]
    if y is None:
        ax.scatter(D, c, s=1.5, color=PAIR_COL["all pairs"], lw=0, alpha=0.5, rasterized=True)
    else:
        same = y[r["i"][sel]] == y[r["j"][sel]]
        for lab, msk in (("different class", ~same), ("same class", same)):
            ax.scatter(D[msk], c[msk], s=1.5, color=PAIR_COL[lab], lw=0, alpha=0.5, label=lab, rasterized=True)
        ax.legend(markerscale=5, fontsize=6, loc="lower right")
    lo, hi = min(D.min(), c.min()), max(D.max(), c.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set(xscale="log", yscale="log", title=k)
for ax in axs.ravel()[len(order) - 4:len(order)]: ax.set_xlabel(r"$D_{ij}=\mathrm{vol}(1/d_i+1/d_j)$")
for ax in axs[:, 0]: ax.set_ylabel(r"$c_{ij}$")
save(fig, "c_vs_D"); plt.show()
""")

md("## 6. Result\n\n" + T["RESULT"])
md("## 7. Decisions\n\n" + T["DECISIONS"])

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "sar-dm", "display_name": "Python (SAR-DM .venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
