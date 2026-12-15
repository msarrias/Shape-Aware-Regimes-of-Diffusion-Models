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
md(r"""
### Simulated graphs: one example per model

Each model is shown with one example graph (top: drawing; bottom: adjacency matrix). The text panel states the comparison setting: what is held fixed and what is varied when these models are compared later.

| model | fixed | varied | example shown |
|---|---|---|---|
| Erdős–Rényi | $N=1000$ | mean degree $\bar d\in\{5, 10, 20, 40\}$ | $\bar d=20$ |
| Watts–Strogatz | $N=1000$, $k=10$ | rewiring $p\in\{0.1, 0.3, 0.5, 0.9\}$, plus the lattice $p=0$ and $p=0.01$ | $p=0.1$ |
| SBM (2 blocks) | $N=1000$, $\bar d=10$ | $c_{\mathrm{in}}/c_{\mathrm{out}}\in\{1, 2, 5, 10, 20\}$; Kesten–Stigum at $\approx1.9$ | ratio 20 |
""")
code(r"""
SIM_EXAMPLES = {
    "ER": dict(key="ER/graph", layout="spring", title=r"Erdős–Rényi, $\bar d=20$",
               setting="Erdős–Rényi\n\nfixed:  $N = 1000$\nvary:   mean degree\n           $\\bar d \\in \\{5, 10, 20, 40\\}$\n\nexample: $\\bar d = 20$"),
    "WS": dict(key="WS_p0.1/graph", layout="circle", title=r"Watts–Strogatz, $k=10$, $p=0.1$",
               setting="Watts–Strogatz\n\nfixed:  $N = 1000$, $k = 10$\nvary:   rewiring $p$\n           $p \\in \\{0.1, 0.3, 0.5, 0.9\\}$\n           (+ lattice $p=0$, $p=0.01$)\n\nexample: $p = 0.1$"),
    "SBM": dict(key="SBM/graph", layout="spring", title=r"SBM, $c_{\mathrm{in}}/c_{\mathrm{out}}=20$",
                setting="SBM, 2 equal blocks\n\nfixed:  $N = 1000$, $\\bar d = 10$\nvary:   $c_{\\mathrm{in}}/c_{\\mathrm{out}}$\n           $\\in \\{1, 2, 5, 10, 20\\}$\n           (Kesten–Stigum $\\approx 1.9$)\n\nexample: ratio 20"),
}

def example_figure(P, W, y, title, setting, bridges=(), order=None, xlabel=None, axis_off=False):
    # slide layout, one landscape row: graph | adjacency matrix | comparison setting
    fig, (ax_g, ax_a, ax_t) = plt.subplots(1, 3, figsize=(10, 3.5), constrained_layout=True,
                                           gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
    draw_graph(ax_g, P, W, y, bridges, lw=0.2, alpha=0.2, s=2)
    ax_g.set_title(title, fontsize=10)
    if axis_off:
        ax_g.set_aspect("equal"); ax_g.axis("off")
    else:
        ax_g.set_box_aspect(1)
        ax_g.set_xlabel(xlabel, fontsize=8); ax_g.tick_params(labelsize=7)
    draw_adjacency(ax_a, W, order, bridges)
    ax_a.set_title("adjacency matrix", fontsize=10); ax_a.xaxis.set_ticks_position("bottom"); ax_a.xaxis.set_label_position("bottom")
    ax_t.axis("off")
    ax_t.text(0.02, 0.5, setting, va="center", ha="left", fontsize=10, linespacing=1.45, transform=ax_t.transAxes,
              bbox=dict(boxstyle="round,pad=0.7", fc="#f4f4f2", ec="#c9c8c3"))
    return fig

for name, ex in SIM_EXAMPLES.items():
    g = G[ex["key"]]
    nxg = nx.from_numpy_array(g["W"])
    lay = nx.spring_layout(nxg, seed=0) if ex["layout"] == "spring" else nx.circular_layout(nxg)
    P = np.array([lay[v] for v in range(len(g["W"]))])
    fig = example_figure(P, g["W"], g["labels"], ex["title"], ex["setting"], axis_off=True)
    save(fig, f"example_{name}"); plt.show()
""")

# ---- graphs from data
md(r"""
### Graphs built from data: one example per dataset

Each dataset is shown with its `thesis` graph, drawn on the data:
- gauss3d is drawn in $(x_1,x_2)$; Iris and the mixture in their first two principal components;
- nodes are coloured by class where there are labels, and bridging edges are in red;
- in the adjacency matrix, nodes are sorted by class and then by the first coordinate.

The comparison settings follow the thesis's robustness experiments (Chapter 4): perturb one construction parameter at a time around the calibrated $(k^*, \sigma^*)$. The `knn10` graph is the alternative construction: fixed $k=10$, unweighted, no bridging.

| dataset | fixed | vary $k$ (at $\sigma^*$) | vary $\sigma$ (at $k^*$) | alternative |
|---|---|---|---|---|
| gauss3d, $\mathcal N(0,I_3)$ | $N=500$, $d=3$ | $k\in\{9,\dots,32\}$ | $\sigma\in[0.27, 0.63]$, 25 values | `knn10` |
| Iris (standardised) | $N=150$, $d=4$ | $k\in\{k^*-1,\dots,k^*+9\}$ | 25 values over the 5–95 % range of edge lengths | `knn10` |
| 5-Gaussian mixture | $N=500$, $d=10^4$ | $k\in\{46,\dots,70\}$ | $\sigma\in[136, 145]$, 19 values | `knn10` |

The thesis calibrated $k^*$ and $\sigma^*$ over many datasets: $(9, 0.43)$ for gauss3d and $(48, 140.5)$ for the mixture. The single seed-0 datasets here give their own values, shown in each figure. For Iris, standardisation changes the calibration from the thesis's $(12, 0.374)$ to $(9, 0.44)$.
""")
code(r"""
DATA_EXAMPLES = {
    "gauss3d": dict(title=r"$\mathcal{N}(0, I_3)$, thesis graph", xlabel="$x_1$",
                    setting="gauss3d: $\\mathcal{{N}}(0, I_3)$\n\nfixed:  $N = 500$, $d = 3$\nvary $k$:  $k \\in \\{{9,\\dots,32\\}}$ at $\\sigma^*$\nvary $\\sigma$:  $\\sigma \\in [0.27, 0.63]$ at $k^*$\nalt.:   knn10 (fixed $k = 10$)\n\nthis graph:\n$k^* = {k}$, $\\sigma^* = {s:.3g}$, {b} bridges"),
    "iris": dict(title="Iris (standardised), thesis graph", xlabel="PC 1",
                 setting="Iris (standardised)\n\nfixed:  $N = 150$, $d = 4$\nvary $k$:  $k^*-1, \\dots, k^*+9$ at $\\sigma^*$\nvary $\\sigma$:  5–95 % of edge lengths\n            at $k^*$ (25 values)\nalt.:   knn10 (fixed $k = 10$)\n\nthis graph:\n$k^* = {k}$, $\\sigma^* = {s:.3g}$, {b} bridges"),
    "mixture": dict(title=r"5-Gaussian mixture ($d=10^4$), thesis graph", xlabel="PC 1",
                    setting="5-Gaussian mixture\n\nfixed:  $N = 500$, $d = 10^4$\nvary $k$:  $k \\in \\{{46,\\dots,70\\}}$ at $\\sigma^*$\nvary $\\sigma$:  $\\sigma \\in [136, 145]$ at $k^*$\nalt.:   knn10 (fixed $k = 10$)\n\nthis graph:\n$k^* = {k}$, $\\sigma^* = {s:.4g}$, {b} bridges"),
}
for name, ex in DATA_EXAMPLES.items():
    g = G[f"{name}/thesis"]
    X, y, m = g["X"], g["labels"], g["meta"]
    P = X[:, :2] if name == "gauss3d" else pca2(X)
    order = np.lexsort((P[:, 0], np.zeros(len(P)) if y is None else y))
    setting = ex["setting"].format(k=m["k_star"], s=m["sigma_star"], b=m["bridges"])
    fig = example_figure(P, g["W"], y, ex["title"], setting, m["bridge_edges"], order, xlabel=ex["xlabel"])
    save(fig, f"example_{name}"); plt.show()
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
