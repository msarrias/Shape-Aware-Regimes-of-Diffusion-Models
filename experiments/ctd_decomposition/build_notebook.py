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
from graph_datasets import load_dataset, GRAPHS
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
display(DATA.style.format({"mean degree": "{:.3g}", "min degree": "{:.3g}", "lambda2": "{:.3g}", "sigma*": "{:.3g}"}, na_rep="–"))
""")
md("""
### What the data look like

There is one figure per dataset:
- **Graphs:** a node–link drawing and the adjacency matrix.
- **Point clouds:** the points, and the `thesis` graph drawn on the same coordinates, with its bridging edges in red. The 4-D and $10^4$-D clouds are shown in their first two principal components.
""")
code(r"""
def pca2(X):
    Xc = X - X.mean(0)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :2] * s[:2]

def node_colors(y, n):
    return "#555555" if y is None else [LABEL_COL[v % len(LABEL_COL)] for v in y]

def draw_edges(ax, P, W, bridges=(), lw=0.25, alpha=0.25):
    i, j = np.nonzero(np.triu(W, 1))
    segs = np.stack([P[i], P[j]], 1)
    ax.add_collection(mpl.collections.LineCollection(segs, colors="0.45", linewidths=lw, alpha=alpha, zorder=1))
    for a, b in bridges:
        ax.plot(*P[[a, b]].T, color="#e0301e", lw=1.4, zorder=3)

LAYOUT = {"ER": lambda g: nx.spring_layout(g, seed=0), "SBM": lambda g: nx.spring_layout(g, seed=0),
          "ring": lambda g: nx.circular_layout(g)}
for name in ("ER", "ring", "SBM"):
    g = G[f"{name}/graph"]
    nxg = nx.from_numpy_array(g["W"])
    P = LAYOUT[name](nxg); P = np.array([P[v] for v in range(len(g["W"]))])
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), constrained_layout=True)
    draw_edges(axs[0], P, g["W"], lw=0.2, alpha=0.15)
    axs[0].scatter(*P.T, s=3, c=node_colors(g["labels"], len(P)), lw=0, zorder=2)
    axs[0].set_aspect("equal"); axs[0].axis("off"); axs[0].set_title(f"{name}: node–link drawing")
    axs[1].spy(g["W"], markersize=0.3, color="k"); axs[1].set_title("adjacency matrix"); axs[1].tick_params(labelsize=6)
    save(fig, f"data_{name}"); plt.show()

for name in ("gauss3d", "iris", "mixture"):
    g = G[f"{name}/thesis"]
    X, y = g["X"], g["labels"]
    fig = plt.figure(figsize=(6.4, 3.0), constrained_layout=True)
    if name == "gauss3d":
        ax0 = fig.add_subplot(1, 2, 1, projection="3d")
        ax0.scatter(*X.T, s=3, c="#555555", lw=0); ax0.set_xlabel("$x_1$"); ax0.set_ylabel("$x_2$"); ax0.set_zlabel("$x_3$")
        ax0.set_title(r"$\mathcal{N}(0, I_3)$, $N=500$")
        P = X[:, :2]; xl = ("$x_1$", "$x_2$")
    else:
        ax0 = fig.add_subplot(1, 2, 1)
        P = pca2(X); xl = ("PC 1", "PC 2")
        for v in np.unique(y):
            ax0.scatter(*P[y == v].T, s=5, color=LABEL_COL[v], lw=0, label=f"class {v}")
        ax0.set(xlabel=xl[0], ylabel=xl[1]); ax0.legend(markerscale=2, fontsize=6)
        ax0.set_title({"iris": "Iris (standardised), first 2 PCs", "mixture": r"5-Gaussian mixture ($d=10^4$), first 2 PCs"}[name])
    ax1 = fig.add_subplot(1, 2, 2)
    draw_edges(ax1, P, g["W"], g["meta"]["bridge_edges"])
    ax1.scatter(*P.T, s=4, c=node_colors(y, len(P)), lw=0, zorder=2)
    m = g["meta"]
    ax1.set(xlabel=xl[0], ylabel=xl[1], title=rf"thesis graph: $k^*={m['k_star']}$, $\sigma^*={m['sigma_star']:.3g}$, {m['bridges']} bridges (red)")
    save(fig, f"data_{name}"); plt.show()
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
fig, axs = plt.subplots(3, 3, figsize=(8.0, 7.2), constrained_layout=True)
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
for ax in axs[-1]: ax.set_xlabel(r"$D_{ij}=\mathrm{vol}(1/d_i+1/d_j)$")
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
