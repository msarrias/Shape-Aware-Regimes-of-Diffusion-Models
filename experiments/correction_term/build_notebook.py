"""Writes correction_term.ipynb (load-and-present only; all heavy work is in run.py).  usage: python build_notebook.py OUT"""
import sys

import nbformat as nbf

from verdicts import V

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))       # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))         # noqa: E731

md("# The correction term of the commute-time distance on the thesis kNN graphs")
code(r"""
import sys, platform, warnings
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd, matplotlib, matplotlib.pyplot as plt, networkx as nx, scipy, sklearn, joblib
from IPython.display import display, Markdown
warnings.filterwarnings("ignore", category=np.exceptions.RankWarning)
HERE = Path.cwd()
sys.path.insert(0, str(HERE))
import analysis as an, correction as cr, run
an.style()
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
RUN_DATE = date.today().isoformat()
print(f"RUN_DATE {RUN_DATE} | python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | "
      f"networkx {nx.__version__} | sklearn {sklearn.__version__} | pandas {pd.__version__} | matplotlib {matplotlib.__version__}")
print("cache:", run.CACHE, "| Q =", cr.Q, "| pairs =", cr.N_PAIRS, "| T_MAX =", cr.T_MAX, "| version", run.VERSION)
DF = an.frame(); OK = DF[DF.ok]; C3 = an.c3_frame(); C3 = C3[~C3.degenerate]
fmt = lambda x: f"{x:.3g}"
""")

# ------------------------------------------------------------------ summary
md("## Summary\n\n" + V["SUMMARY"])
code(r"""
VT = an.verdict_table()
VT.to_csv(an.FIG / "verdict_table.csv")
display(VT)
""")
md(V["ANSWERS"])

# ------------------------------------------------------------------ background
md(r"""
## Background

For a connected graph with weights $w_{ij}$, degrees $d_i=\sum_j w_{ij}$, $\mathrm{vol}=\sum_i d_i$ and $L_{\mathrm{sym}}=I-D^{-1/2}WD^{-1/2}$ with eigenpairs $(\lambda_\alpha, v_\alpha)$, $\lambda_1=0$:
$$
c_{ij}=\underbrace{\mathrm{vol}\Big(\frac1{d_i}+\frac1{d_j}\Big)}_{D_{ij}}+\underbrace{\mathrm{vol}\sum_{\alpha\ge2}\Big(\frac1{\lambda_\alpha}-1\Big)\Delta_{\alpha,ij}^2}_{R_{ij}},\qquad
\Delta_{\alpha,ij}=\frac{v_{\alpha i}}{\sqrt{d_i}}-\frac{v_{\alpha j}}{\sqrt{d_j}},
$$
exact because $\sum_{\alpha\ge2}\Delta_{\alpha,ij}^2=1/d_i+1/d_j$. We write $r_{ij}=R_{ij}/D_{ij}$, and split $R=R^{\mathrm{out}}(m)+R^{\mathrm{bulk}}(m)$ at the $m$ smallest non-zero eigenvalues. Equivalently, with $P=D^{-1}W$,
$$\frac{c_{ij}}{\mathrm{vol}}=\sum_{t\ge0}\Big[\frac{P^t_{ii}}{d_i}+\frac{P^t_{jj}}{d_j}-\frac{2P^t_{ij}}{d_j}\Big],$$
where $t=0$ is the degree term and $t=1$ contributes $-2w_{ij}/(d_id_j)$, which is non-zero only on edges.

**Hypotheses.**
- **H1 (size).** $\mathrm{median}|r|\propto 1/k_{\mathrm{eff}}$ (not $1/\sqrt{k_{\mathrm{eff}}}$), with $k_{\mathrm{eff},i}=d_i^2/\sum_j w_{ij}^2$. The leading surviving term is the 2-step return $P^2_{ii}\approx1/k$. On simulated graphs $\mathrm{median}|r|\approx1.1/\bar d$.
- **H2 (source).** $R$ is a few outlier modes (small $\lambda$, bottlenecks or clusters) plus a bulk ($\lambda$ within $\sim1/\sqrt{k_{\mathrm{eff}}}$ of 1). Only $R^{\mathrm{out}}$ carries class structure; $R^{\mathrm{bulk}}$ is degree noise.
- **H3 (construction).** The size of $R$ is set by $k^*$, $d_{\min}$ and the bridging edges more than by the data.
""")

# ------------------------------------------------------------------ inventory
md("## Graph inventory\n\n" + V["INVENTORY"])
code(r"""
cnt = DF.groupby(["set", "data"]).size()
inv = pd.DataFrame([
    dict(set="Ch. 4: Iris", found="sklearn.datasets.load_iris; construction ctdlimit.isaac (isaac_reproduction.ipynb)", N=150, dim=4,
         construction="mutual kNN, k* = 12 (<= 5 components), σ* = 0.374, closest-pair bridging, Gaussian; σ-sweep 25 values over the 5–95 % edge lengths + σ*, k-sweep k*-1..k*+9",
         weighted=True, labels="3 species", source="rebuilt (deterministic)", subsampled="no", graphs=int(cnt["iris", "iris"])),
    dict(set="Ch. 4: N(0, I3)", found="generator ctdlimit.isaac.gaussian; (k*, σ*) from ~/ctd-limit-analysis/data/isaac/gauss/cal.jbl (500 datasets)", N=500, dim=3,
         construction="as above, k* = 9, σ* = 0.426; σ ∈ 0.27..0.63 (25) + σ*, k ∈ 9..32; 3 datasets", weighted=True, labels="none",
         source="rebuilt, seeds SeedSequence([2026, 1, rep])", subsampled="no", graphs=int(cnt["gauss", "gauss"])),
    dict(set="Ch. 4: 5-Gaussian mixture", found="generator ctdlimit.isaac.mixture; (k*, σ*) from .../isaac/mix/cal.jbl", N=500, dim=10_000,
         construction="as above, k* = 48, σ* = 140.5; σ ∈ 136..145 (19) + σ*, k ∈ 46..70; 3 datasets", weighted=True, labels="5 components",
         source="rebuilt, seeds SeedSequence([2026, 2, rep])", subsampled="no", graphs=int(cnt["mix", "mix"])),
    dict(set="repo AdaptiveKNNGraph (construction variant)", found="scripts/lib/adaptive_knn.py", N="150 / 500", dim="4 / 3 / 10^4",
         construction="symmetric kNN from k = 5 until connected, recursive refinement of sub-islands, σ = median k-th NN distance, weights floored at 1e-6",
         weighted=True, labels="Iris, mixture", source="built on the same Iris / N(0, I3) / mixture data", subsampled="no",
         graphs=int(cnt["adaptive"].sum())),
    dict(set="commute-time degeneracy simulation (ctd_degeneracy.py, 75 graphs)", found="NOT FOUND: no file, notebook, cache or git history mentions it in any repo under ~", N="–", dim="–",
         construction="mutual kNN k = 15 + bridging (per the task)", weighted="–", labels="–", source="absent", subsampled="–", graphs=0),
    dict(set="ResNet-18 / CIFAR-10 representations", found="NOT FOUND: only ImageNet resnet18 weights (~/.cache/torch) and scripts/lib/diffusion_model/resnet_classifier.py (an MNIST classifier); no CIFAR data, checkpoints or layer activations", N="–", dim="–",
         construction="–", weighted="–", labels="–", source="absent (not retrained, as instructed)", subsampled="–", graphs=0),
    dict(set="Watts–Strogatz (reference, not kNN)", found="Ch. 4.2 setting, ctdlimit.isaac.ws_connected", N=300, dim="–",
         construction="n = 300, k = 6, p ∈ 0..1 step 0.02 (51), resampled until connected; 3 replicates", weighted=False, labels="none",
         source="rebuilt, seeds SeedSequence([2026, 3, 100p, rep])", subsampled="no", graphs=int(cnt["ws", "ws"])),
])
display(inv.set_index("set"))
""")

# ------------------------------------------------------------------ C0
md(r"""
## C0 — Sanity

Five checks:
1. the completeness identity $\sum_{\alpha\ge2}\Delta^2_{\alpha,ij}=1/d_i+1/d_j$ on the 2000-pair sample of every graph;
2. $D+R=c$, plus $c$ against the repo CTD `lib.distances.ctd_matrix` and against the exact pseudoinverse;
3. the 3-node path;
4. the spectral identity $\sum_\alpha(1-\lambda_\alpha)^2=\sum_{ij}w_{ij}^2/(d_id_j)$;
5. on a random tree, $c_{ij}=2|E|\,\mathrm{SPD}(i,j)$.

We also check that the sparse-matvec expansion equals the eigen-expansion term by term.
""")
code(r"""
toy = joblib.load(run.CACHE / "c0.jbl")["toy"]
display(pd.DataFrame({"computed": [toy["path3"][k] for k in ("c13", "c12", "R12", "R13")] + [toy["tree_rel_err"]],
                      "expected": [8, 4, -2, 0, 0]}, index=["path: c13", "path: c12", "path: R12", "path: R13", "tree: max rel. err of c vs 2|E| SPD"]))
chk = ["delta_identity_err", "DR_err", "spec_identity_err", "pinv_ctd_err", "repo_ctd_err", "repo_reg_bound", "expansion_matvec_vs_eig"]
g = DF[~DF.disconnected].copy()
g["repo_err / regulariser bias"] = g.repo_ctd_err / g.repo_reg_bound
tab = g.groupby(["set", "degenerate"])[chk + ["repo_err / regulariser bias"]].max()
tab.insert(0, "graphs", g.groupby(["set", "degenerate"]).size())
display(tab.style.format("{:.1e}"))
bad = g[~g.degenerate.astype(bool)]
print(f"non-degenerate graphs: {len(bad)} | max delta-identity err {bad.delta_identity_err.max():.1e} | max |D+R-c|/c {bad.DR_err.max():.1e} "
      f"| max spectral-identity err {bad.spec_identity_err.max():.1e} | max matvec-vs-eigen {bad.expansion_matvec_vs_eig.max():.1e}")
print(f"repo CTD: median ratio (error / (1e-10 / mu_2(L))) = {bad['repo_err / regulariser bias'].median():.3f}; "
      f"graphs with error < 1e-8: {(bad.repo_ctd_err < 1e-8).sum()} of {len(bad)}")
print("numerically degenerate (lambda_2 < 1e-8):", ", ".join(DF[DF.degenerate == True].id))
""")
md(V["C0"])

# ------------------------------------------------------------------ C1
md(r"""
## C1 — How large is the correction? (H1)

For each graph we report the median and mean of $r$, the median of $|r|$, its 5th and 95th percentiles, and $\bar D/\bar c$. We fit $\log\mathrm{median}|r|$ against the log of four predictors: $1/\bar d$, $1/k_{\mathrm{eff}}$, $1/d_{\min}$ and $1/\sqrt{\bar d}$.

The fits are pooled over kNN graphs, done per set, and on the WS reference. The same fit is also done on:
- the degree-preserving twins of C3 (random graphs with the same degrees);
- the bulk part only, $|R^{\mathrm{bulk}}/D|$.

Numerically degenerate graphs are excluded.
""")
code(r"""
c1 = OK.groupby("set")[["N", "d_mean", "k_eff", "d_min", "r_median", "r_mean", "r_absmedian", "r_p5", "r_p95", "D_over_c"]].median()
c1["median|r| x d_mean"] = OK.assign(x=OK.r_absmedian * OK.d_mean).groupby("set").x.median()
c1["median|r| x k_eff"] = OK.assign(x=OK.r_absmedian * OK.k_eff).groupby("set").x.median()
print("medians over graphs:"); display(c1.style.format(fmt))
RB = an.bulk_abs_median(); OKb = OK.assign(rbulk=OK.id.map(RB))
groups = {"kNN pooled": OK[OK.kind == "kNN"], **{s: OK[OK.set == s] for s in ("iris", "gauss", "mix")}, "WS (reference)": OK[OK.set == "ws"]}
fits = an.c1_fits(OK, groups)
TW = C3.dropna(subset=["twin_k_eff"]).rename(columns={"twin_r_absmedian": "r_absmedian"})
tw_fit = pd.DataFrame([dict(group="rewired twins (C3)", predictor=p, **an.loglog_fit(1 / TW[c].values ** e, TW.r_absmedian.values))
                       for p, c, e in (("1/d_mean", "twin_d_mean", 1), ("1/k_eff", "twin_k_eff", 1), ("1/sqrt(d_mean)", "twin_d_mean", 0.5))])
bulk_fit = pd.DataFrame([dict(group=f"bulk only: {g_}", predictor="1/k_eff", **an.loglog_fit(1 / sub.k_eff.values, sub.rbulk.values))
                         for g_, sub in {"kNN pooled": OKb[OKb.kind == "kNN"], **{s: OKb[OKb.set == s] for s in ("iris", "gauss", "mix")}}.items()])
FITS = pd.concat([fits, tw_fit, bulk_fit], ignore_index=True)
display(FITS.pivot_table(index="group", columns="predictor", values=["slope", "R2"], sort=False).style.format(fmt))
print(f"twins: median|r| x k_eff = {np.median(TW.r_absmedian * TW.twin_k_eff):.2f} "
      f"[{np.percentile(TW.r_absmedian * TW.twin_k_eff, 5):.2f}–{np.percentile(TW.r_absmedian * TW.twin_k_eff, 95):.2f}], "
      f"x d_mean = {np.median(TW.r_absmedian * TW.twin_d_mean):.2f}; fit vs 1/k_eff: "
      + ", ".join(f"{k} {v:.3g}" for k, v in tw_fit.set_index("predictor").loc["1/k_eff", ["slope", "intercept", "R2"]].items()))
print(f"WS, p >= 0.5: median|r| x d = {(OK[(OK.set == 'ws') & (OK.p >= 0.5)].r_absmedian * 6).median():.2f}  (simulated-graph law: 1.1)")

fig, axs = plt.subplots(1, 4, figsize=(10, 2.7), constrained_layout=True, sharey=True)
xlab = {"1/d_mean": r"$1/\bar d$", "1/k_eff": r"$1/k_{\mathrm{eff}}$", "1/d_min": r"$1/d_{\min}$", "1/sqrt(d_mean)": r"$1/\sqrt{\bar d}$"}
twx = {"1/d_mean": 1 / TW.twin_d_mean, "1/k_eff": 1 / TW.twin_k_eff, "1/sqrt(d_mean)": 1 / np.sqrt(TW.twin_d_mean)}
for ax, (p, f) in zip(axs, an.PREDICTORS.items()):
    for s, sub in OK.groupby("set"):
        ax.scatter(f(sub), sub.r_absmedian, s=7, color=an.COL[s], label=an.SET_LABEL[s], alpha=0.8, lw=0)
    if p in twx:
        ax.scatter(twx[p], TW.r_absmedian, s=9, facecolor="none", edgecolor="k", lw=0.5, label="rewired twins")
    xx = np.geomspace(1e-2, 1, 10)
    ax.plot(xx, 1.1 * xx, color="k", ls="--", lw=0.8, label=r"$1.1\,x$")
    ax.set(xscale="log", yscale="log", xlabel=xlab[p])
axs[0].set_ylabel(r"median $|r_{ij}|$"); axs[0].legend(loc="upper left", fontsize=6)
an.save(fig, "c1_scaling"); plt.show()

fig, ax = plt.subplots(figsize=(3.4, 2.7), constrained_layout=True)
for s, sub in OKb.groupby("set"):
    ax.scatter(1 / sub.k_eff, sub.rbulk, s=7, color=an.COL[s], label=an.SET_LABEL[s], lw=0)
ax.scatter(1 / TW.twin_k_eff, TW.r_absmedian, s=9, facecolor="none", edgecolor="k", lw=0.5, label="rewired twins (total)")
xx = np.geomspace(1e-2, 0.3, 10); ax.plot(xx, 1.1 * xx, "k--", lw=0.8)
ax.set(xscale="log", yscale="log", xlabel=r"$1/k_{\mathrm{eff}}$", ylabel=r"median $|R^{\mathrm{bulk}}_{ij}/D_{ij}|$"); ax.legend(fontsize=6)
an.save(fig, "c1_bulk_scaling"); plt.show()
""")
md(V["C1"])

# ------------------------------------------------------------------ C2
md(r"""
## C2 — Where does the correction come from? (H2)

For each graph we compute:
- the outlier share of the mean correction, $\bar R^{\mathrm{out}}/\bar R$, and of its variance;
- the dependence of that share on $N\lambda_2$ and $\rho_m$;
- the random-walk expansion: how much of $R$, $R^{\mathrm{out}}$ and $R^{\mathrm{bulk}}$ is recovered by $T$ steps;
- the bulk width $s$ against $1/\sqrt{k_{\mathrm{eff}}}$;
- the sign structure of $R$.

The default $m$ is $m^*$ (the largest eigengap in $\lambda_2..\lambda_{21}$); sensitivity to $m$ is in the second table.
""")
code(r"""
c2 = OK.groupby("set")[["m_star", "N_lambda2", "rho_m[gap]", "Rout_share[gap]", "Rout_var_share[gap]", "Rbulk_var_share[gap]",
                        "rec_all_T1", "rec_all_T2", "rec_all_T5", "rec_all_T50", "rec_out_T5", "rec_bulk_T1", "rec_bulk_T2", "rec_bulk_T5",
                        "T90_bulk", "T90_out", "s_bulk"]].median()
c2["1/sqrt(k_eff)"] = OK.assign(x=1 / np.sqrt(OK.k_eff)).groupby("set").x.median()
c2["bipartite-like (lambda_max > 1.99)"] = OK.groupby("set").bipartite_like.sum()
print("medians over graphs (T90 = first T with >= 90 % of the component recovered; inf = not within T = 50):")
display(c2.T.style.format(fmt))
sens = OK.groupby("set")[[f"Rout_share[{m}]" for m in ("1", "gap", "ncls", "10")] + [f"Rout_var_share[{m}]" for m in ("1", "gap", "ncls", "10")]].median()
print("sensitivity of the outlier share to m (ncls = n_classes - 1, labelled sets only):"); display(sens.style.format(fmt))
sign = OK.groupby("set")[["frac_R_neg", "frac_adj", "frac_R_neg_adj", "frac_R_neg_nonadj", "share_neg_on_adj"]].median()
print("sign structure:"); display(sign.style.format(fmt))
print(f"s vs 1/sqrt(k_eff), all graphs: median ratio {np.median(OK.s_bulk * np.sqrt(OK.k_eff)):.3f} "
      f"[{np.percentile(OK.s_bulk * np.sqrt(OK.k_eff), 5):.3f}–{np.percentile(OK.s_bulk * np.sqrt(OK.k_eff), 95):.3f}]")

EC = an.expansion_curves()
fig, axs = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True)
for s, sub in OK.groupby("set"):
    axs[0].scatter(sub.N_lambda2, sub["Rout_share[gap]"], s=7, color=an.COL[s], label=an.SET_LABEL[s], lw=0)
axs[0].set(xscale="log", xlabel=r"$N\lambda_2$", ylabel=r"$\bar R^{\mathrm{out}}/\bar R$ ($m=m^*$)"); axs[0].axvline(1, color="0.6", lw=0.6, ls=":")
axs[0].legend(fontsize=6)
T = np.arange(1, cr.T_MAX + 1)
for s, d in EC.items():
    axs[1].plot(T, d["bulk"], color=an.COL[s], label=an.SET_LABEL[s])
    axs[1].plot(T, d["out"], color=an.COL[s], ls="--")
axs[1].set(xscale="log", xlabel="$T$ (random-walk steps)", ylabel="fraction recovered", ylim=(-0.6, 1.1))
axs[1].text(0.03, 0.95, "solid: bulk, dashed: outlier", transform=axs[1].transAxes, fontsize=6, va="top")
for s, sub in OK.groupby("set"):
    axs[2].scatter(1 / np.sqrt(sub.k_eff), sub.s_bulk, s=7, color=an.COL[s], lw=0)
xx = np.linspace(0.1, 0.5, 5); axs[2].plot(xx, xx, "k--", lw=0.8)
axs[2].set(xlabel=r"$1/\sqrt{k_{\mathrm{eff}}}$", ylabel="bulk width $s$")
an.save(fig, "c2_sources"); plt.show()
""")
md(V["C2"])

# ------------------------------------------------------------------ C3
md(r"""
## C3 — Is the correction signal or noise?

This test uses the labelled graphs only: Iris and the mixture (all sweep values), plus AdaptiveKNN on the same data. On the stratified 2000-pair sample (1000 within-class, 1000 between-class pairs) we compute the AUC for separating between-class pairs from within-class pairs. AUC > 0.5 means the quantity is larger between classes.

**Degree-preserving null.** For each graph we build 5 rewired twins with `nx.connected_double_edge_swap`, using $10|E|$ attempted swaps on the unweighted structure. The original edge weights are then reassigned to the new edges at random, since all these graphs are weighted. Each twin is evaluated at the same node pairs and the same $m$.
""")
code(r"""
cols = ["AUC_euclid", "AUC_c", "AUC_D", "AUC_R", "AUC_Rout[gap]", "AUC_Rbulk[gap]", "AUC_Rout[ncls]", "AUC_Rbulk[ncls]", "AUC_Rout[10]", "AUC_Rbulk[10]"]
grp = C3.groupby(["set", "data"])
display(grp[cols].median().style.format("{:.3f}"))
print("ranges over graphs:"); display(grp[["AUC_D", "AUC_Rout[gap]", "AUC_Rbulk[gap]"]].agg(["min", "max"]).style.format("{:.3f}"))
tw = grp[["twin_AUC_c", "twin_AUC_R", "twin_AUC_Rout", "twin_AUC_Rbulk", "W1_r_real_twin", "W1_r_twin_twin", "twin_r_absmedian",
          "twin_Rout_share", "twin_lambda2", "twin_swaps_done_frac"]].median()
tw.insert(0, "graphs", grp.size()); tw.insert(1, "weights", grp.twin_weights.first())
print("rewired twins (5 per graph; medians over graphs):"); display(tw.style.format(fmt, subset=tw.columns[2:]))
print("outlier modes vs classes: max over the m* outlier eigenvectors of eta^2 (class-explained variance):")
display(grp.eta2_out_max.median().to_frame().style.format("{:.3f}"))

fig, ax = plt.subplots(figsize=(6.2, 2.6), constrained_layout=True)
comps = [("euclid", "Euclid."), ("c", "$c$"), ("D", "$D$"), ("R", "$R$"), ("Rout[gap]", r"$R^{\mathrm{out}}$"), ("Rbulk[gap]", r"$R^{\mathrm{bulk}}$")]
twin_of = {"c": "twin_AUC_c", "R": "twin_AUC_R", "Rout[gap]": "twin_AUC_Rout", "Rbulk[gap]": "twin_AUC_Rbulk"}
keys = list(grp.groups)
for gi, key in enumerate(keys):
    sub = grp.get_group(key)
    off = (gi - (len(keys) - 1) / 2) * 0.17
    col, mk = an.COL[key[1]], ("D" if key[0] == "adaptive" else "o")
    lab = f"{'AdaptiveKNN' if key[0] == 'adaptive' else 'thesis kNN'}: {key[1]}"
    for ci, (c, _) in enumerate(comps):
        ax.scatter(ci + off, sub[f"AUC_{c}"].median(), color=col, marker=mk, s=18, label=lab if ci == 0 else None)
        if c in twin_of:
            ax.scatter(ci + off, sub[twin_of[c]].median(), facecolor="none", edgecolor=col, marker=mk, s=18)
ax.axhline(0.5, color="0.6", lw=0.6, ls=":")
ax.set_xticks(range(len(comps)), [l for _, l in comps]); ax.set_ylabel("AUC (between vs within)"); ax.set_ylim(0.35, 1.03)
ax.legend(fontsize=6, ncol=2, loc="lower left"); ax.set_title("filled: real graph, open: rewired twins", fontsize=7)
an.save(fig, "c3_auc"); plt.show()
""")
md(V["C3"])

# ------------------------------------------------------------------ C4
md(r"""
## C4 — Does construction drive it? (H3)

Four tests:
- **Sweeps.** Along the $k$- and $\sigma$-sweeps: median $|r|$, $\bar R^{\mathrm{out}}/\bar R$, $N\lambda_2$ and AUC($R^{\mathrm{out}}$). On the $x$ axes, $k/k^*$ and $\sigma/\sigma^*$ put all sets on one scale. The N(0, I₃) and mixture curves are means over the 3 datasets.
- **Bridging.** Each graph with bridging edges is recomputed with them removed (largest component only) and with them doubled in weight.
- **Localisation of the outlier modes.** The inverse participation ratio (IPR, relative to its delocalised value $1/N$) and the eigenvector mass on bridge-incident nodes, relative to their node share.
- **Weighting.** Each weighted graph with all its weights set to 1.
""")
code(r"""
S = OK[OK.set.isin(["iris", "gauss", "mix"])].copy()
S["x_k"] = S.k / S.set.map({"iris": 12, "gauss": 9, "mix": 48}); S["x_s"] = S.sigma / S.set.map(S[S.is_ref].groupby("set").sigma.first())
auc_map = C3.set_index("id")["AUC_Rout[gap]"]; S["AUC_Rout"] = S.id.map(auc_map)
panels = [("r_absmedian", r"median $|r|$", "log"), ("Rout_share[gap]", r"$\bar R^{\mathrm{out}}/\bar R$", "linear"),
          ("N_lambda2", r"$N\lambda_2$", "log"), ("AUC_Rout", r"AUC($R^{\mathrm{out}}$)", "linear")]
fig, axs = plt.subplots(2, 4, figsize=(10, 4.4), constrained_layout=True)
for row, (sweep, xcol, xl) in enumerate((("k", "x_k", "$k/k^*$"), ("sigma", "x_s", r"$\sigma/\sigma^*$"))):
    for ax, (col, yl, sc) in zip(axs[row], panels):
        for s, sub in S[(S.sweep == sweep) | S.is_ref].groupby("set"):
            m = sub.groupby(xcol)[col].mean()
            ax.plot(m.index, m.values, marker="o", ms=2.5, color=an.COL[s], label=an.SET_LABEL[s])
        ax.set(yscale=sc, xlabel=xl, ylabel=yl); ax.axvline(1, color="0.6", lw=0.6, ls=":")
axs[0, 0].legend(fontsize=6)
an.save(fig, "c4_sweeps"); plt.show()
sw = S.groupby(["set", "sweep"]).apply(lambda d: pd.Series({
    "rho(median|r|, k_eff)": d[["r_absmedian", "k_eff"]].corr("spearman").iloc[0, 1],
    "rho(median|r|, d_min)": d[["r_absmedian", "d_min"]].corr("spearman").iloc[0, 1],
    "rho(median|r|, N lambda2)": d[["r_absmedian", "N_lambda2"]].corr("spearman").iloc[0, 1],
    "rho(median|r|, n_bridges)": d[["r_absmedian", "info_n_bridges"]].corr("spearman").iloc[0, 1],
    "median|r| min": d.r_absmedian.min(), "median|r| max": d.r_absmedian.max(), "n_bridges range": f"{d.info_n_bridges.min()}–{d.info_n_bridges.max()}"}))
print("within-sweep Spearman correlations of median|r| with construction statistics:"); display(sw)
""")
code(r"""
VAR = an.variants_frame(); VAR = VAR[~VAR.degenerate.astype(bool)]
vt = VAR.groupby(["set", "variant"])[["N", "lambda2", "N_lambda2", "m_star", "r_absmedian", "D_over_c", "Rout_share", "Rout_share_main_m", "k_eff", "d_mean"]].median()
vt["k_eff / d_mean"] = vt.k_eff / vt.d_mean
print("variants (medians over graphs; Rout_share_main_m uses the original graph's m*):"); display(vt.style.format(fmt))
piv = VAR.pivot_table(index="id", columns="variant", values=["r_absmedian", "lambda2"])
for v in ("no_bridges", "bridges_x2", "unweighted"):
    rr = (piv["r_absmedian"][v] / piv["r_absmedian"]["original"]).dropna(); ll = (piv["lambda2"][v] / piv["lambda2"]["original"]).dropna()
    print(f"{v:>11}: median|r| ratio to original {rr.median():.3g} [{rr.min():.3g}–{rr.max():.3g}], lambda_2 ratio {ll.median():.3g} [{ll.min():.3g}–{ll.max():.3g}] ({len(rr)} graphs)")
LOC = an.localisation_frame(); LOC = LOC[~LOC.degenerate.astype(bool)]
LOC["IPR x N"] = LOC.ipr / LOC.ipr_deloc; LOC["bridge mass / node share"] = LOC.bridge_mass / LOC.bridge_node_share
print("outlier modes (alpha = 2..m*+1): localisation and class alignment, medians [max] over modes and graphs:")
display(LOC.groupby("set")[["IPR x N", "bridge_mass", "bridge_node_share", "bridge mass / node share", "eta2_class"]].agg(["median", "max"]).style.format(fmt))
FULL = DF[["id", "set", "sweep", "k", "sigma", "p", "ok", "info_n_comp_before", "info_n_bridges", "info_bridge_weight", "info_hubness", "d_min", "d_mean",
           "d_hmean", "d_cv", "k_eff", "lambda2", "N_lambda2", "kemeny", "m_star", "r_absmedian", "r_median", "r_mean", "D_over_c",
           "Rout_share[gap]", "rho_m[gap]", "s_bulk"]].merge(C3[["id", "AUC_D", "AUC_Rout[gap]", "AUC_Rbulk[gap]", "twin_AUC_Rout"]], on="id", how="left")
FULL.to_csv(an.FIG / "per_graph_table.csv", index=False)
print(f"per-graph table (one row per sweep value; {len(FULL)} graphs) saved to figures/per_graph_table.csv; reference graphs:")
display(FULL[DF.is_ref.values | (FULL.set == "adaptive")].set_index("id").style.format(fmt, subset=FULL.columns[6:].drop(["ok"], errors="ignore")))
""")
md(V["C4"])

# ------------------------------------------------------------------ C5
md(r"""
## C5 — What this does to SAGD

For each sweep family we compute the matrix of pairwise SAGDs between all graphs of the sweep, in four versions:
1. on $c$ (the real SAGD);
2. on $D$ alone;
3. on $D+R^{\mathrm{out}}$;
4. on $r=R/D$.

The headline normalisation is the repo's (clipped `log_scale_and_shift`, i.e. what the SAGD runs use). The thesis normalisation $c/\bar c$ is the robustness check; on $r$, whose mean can be near 0, it is replaced by min–max.

We report Spearman correlations between the upper triangles of the four matrices. As a sweep-ordering control, we also report each matrix's correlation with $|\Delta\theta|$, the distance along the sweep: two matrices that both just order the sweep correlate highly without sharing any other information.
""")
code(r"""
for norm in ("repo", "thesis"):
    t = an.c5_frame(norm)
    print(f"normalisation: {norm}")
    display(t.drop(columns=["set", "sweep"]).style.format(fmt, subset=t.columns[4:]))
fig, axs = plt.subplots(2, 4, figsize=(9, 4.4), constrained_layout=True)
for row, fam in enumerate(("mix_r0_k", "gauss_r0_sigma")):
    r = an.c5_results()[fam]
    for ax, inp in zip(axs[row], cr.SAGD_INPUTS):
        M = r["mats"][(inp, "repo")]
        im = ax.imshow(M, cmap="viridis"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title({"c": "SAGD($c$)", "D": "SAGD($D$)", "D+Rout": r"SAGD($D+R^{\mathrm{out}}$)", "r": "SAGD($r$)"}[inp] + f"  [{fam}]", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.7)
an.save(fig, "c5_sagd_matrices"); plt.show()
""")
md(V["C5"])

# ------------------------------------------------------------------ Decisions, unexpected, runtimes
md("## Decisions\n\n" + V["DECISIONS"])
md("## Unexpected findings, runtime per stage, unfinished tests\n\n" + V["UNEXPECTED"])
code(r"""
rt = an.runtimes()
display(rt.groupby("stage").seconds.agg(["count", "sum", "last"]).rename(columns={"count": "runs", "sum": "total s (all runs)", "last": "last run s"}).style.format("{:.0f}"))
per = DF.groupby("set").seconds.agg(["median", "max"]) if "seconds" in DF else None
""")
md(V["UNFINISHED"])

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "sar-dm", "display_name": "Python (SAR-DM .venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
