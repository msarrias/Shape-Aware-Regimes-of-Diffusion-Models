"""Write simulated_graphs.ipynb (loads cached results only).  Verdict text in verdicts.py."""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
from verdicts import V  # noqa: E402

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# When does the commute-time distance carry structure beyond degree?

SAGD compares graphs through the distribution of their pairwise commute-time distances (CTD). By von Luxburg, Radl & Hein (2014, Prop. 5), on any connected, non-bipartite graph

$$\Big|\frac{c_{ij}}{\mathrm{vol}(G)}-\Big(\frac{1}{d_i}+\frac{1}{d_j}\Big)\Big| \le \frac{w_{\max}}{d_{\min}}\Big(\frac{1}{1-\lambda_2(P)}+2\Big)\Big(\frac{1}{d_i}+\frac{1}{d_j}\Big),\qquad 1-\lambda_2(P)=\lambda_2(L_{\mathrm{sym}}).$$

We checked this form against arXiv:1003.1266v2 (Prop. 5, eq. 2, §4.2; proof in §6.1). There $\lambda_2$ is the second-largest eigenvalue of $P=D^{-1}W$, not the largest in absolute value.

**Questions.**
1. When does CTD carry information beyond degree?
2. Does SAGD then add anything over SGD and NetLSD?
3. Where do CTD-based methods stop seeing SBM blocks?

**Setup.** All graphs are generated directly and unweighted. Every number below is loaded from `cache/`, produced by `run.py`. The notebook only does light post-processing: amplitudes, and change points on 10-point sub-matrices.
""")
code(r"""
%matplotlib inline
import json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from IPython.display import display
import analysis as an, detectors as det
from run import SETTINGS, CACHE, P_GRID, EPS_GRID, S1_FAMILIES, key_of
an.style(); warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.precision", 3); pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
LAB = {"SAGD": "SAGD", "SAGD_lim": r"SAGD$_{\lim}$", "SAGD_res": r"SAGD$_{\mathrm{res}}$", "DEG": "DEG", "SGD": "SGD", "NetLSD": "NetLSD"}
""")

# ---------------------------------------------------------------- S0
md(r"""
## S0. Sanity and units

The checks:
- CTD from the $L_{\mathrm{sym}}$ formula vs CTD from $L^+$;
- mean CTD vs the Kirchhoff formula $\bar c=\frac{2\,\mathrm{vol}}{N-1}\sum_\alpha 1/\lambda_\alpha(L)$;
- SGD identities;
- equality of SGD under CTD scaling;
- $W_1$ via sorted arrays vs scipy;
- the Kesten–Stigum algebra.

We also time one `summarise` per graph: one dense `eigh` plus every per-graph detector object, with 2 BLAS threads.
""")
code(r"""
s0 = joblib.load(next((CACHE / "s0").glob("s0_*.jbl")))
checks = pd.Series({k: v for k, v in s0.items() if k not in ("ks", "timing", "seconds")}, dtype=float)
display(checks.to_frame("value"))
display(pd.DataFrame(s0["ks"]).set_index("c"))
display(pd.DataFrame(s0["timing"]).set_index("n"))
assert checks.ctd_rel_err < 1e-8 and abs(checks.mean_ctd / checks.kirchhoff_mean_ctd - 1) < 1e-10
assert checks.sgd_self == 0 and checks.sgd_perm < 1e-10 and checks.sgd_ctd_scaling_diff < 1e-10 and checks.sgd_unequal_vs_scipy < 1e-12
""")
md(V["S0"])

# ---------------------------------------------------------------- S1
md(r"""
## S1. Positive and negative controls

Each family uses $n\approx1000$ and 3 seeds where it is random. Per graph we compute:
- $\delta_{\lim}=\mathrm{median}_{i<j}|c_{ij}/c^{\lim}_{ij}-1|$;
- $\lambda_2(L_{\mathrm{sym}})$ and the Prop. 5 factor $\frac{1}{d_{\min}}\big(\frac{1}{\lambda_2}+2\big)$;
- Pearson and Spearman correlations of $c_{ij}$ with the shortest-path distance, and the Pearson correlation with $c^{\lim}_{ij}$.

For the tree we report the relative error of $c_{ij}=2|E|\,\mathrm{SPD}_{ij}$.
""")
code(r"""
s1 = pd.DataFrame([joblib.load(f) for f in (CACHE / "s1").glob("*.jbl")])
S1 = s1.groupby("family")[["n_lcc", "mean_degree", "degree_cv", "lambda2", "prop5", "delta_lim", "corr_c_spd", "spearman_c_spd", "corr_c_lim"]].mean().sort_values("lambda2")
S1["tree identity rel. err"] = s1.groupby("family").tree_identity_err.max()
display(S1)
fig, ax = plt.subplots(figsize=(4.2, 3.0), constrained_layout=True)
ax.scatter(S1.lambda2, S1.delta_lim, s=18, color="#1f5fa8")
for f, r in S1.iterrows():
    ax.annotate(f, (r.lambda2, r.delta_lim), xytext=(3, 3), textcoords="offset points", fontsize=7)
ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(0.1, color="0.6", ls=":", lw=0.8)
ax.set_xlabel(r"$\lambda_2(L_{\mathrm{sym}})$"); ax.set_ylabel(r"$\delta_{\lim}$")
an.save(fig, "S1_delta_vs_lambda2"); plt.show()
""")
md(V["S1"])
md(r"""
### Pooled regime relation (all S1–S4 graphs)

The fraction of graphs with $\delta_{\lim}<0.1$ and with $\delta_{\lim}>1$, binned by $\lambda_2(L_{\mathrm{sym}})$ and by the Prop. 5 factor $\frac{1}{d_{\min}}(\frac{1}{\lambda_2}+2)$. Also $\delta_{\lim}\cdot\bar d$ for well-connected graphs ($\lambda_2>0.3$).
""")
code(r"""
pool = [s1.assign(src="S1")]
for stage, pref in (("s2", "S2_k"), ("s3", "S3_c"), ("s4", "S4_c")):
    for setting in [k for k in SETTINGS if k.startswith(pref)]:
        R = an.load(stage, setting)
        if R: pool.append(an.stats_frame(R).assign(src=setting))
pool = pd.concat(pool, ignore_index=True)
bins = [0, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]
g = pool.groupby(pd.cut(pool.lambda2, bins), observed=True).delta_lim
display(pd.DataFrame({"graphs": g.size(), "median delta_lim": g.median(), "P(delta<0.1)": g.apply(lambda x: (x < 0.1).mean()), "P(delta>1)": g.apply(lambda x: (x > 1).mean())}))
pb = [0, 0.3, 0.5, 1, 3, 10, 100, 1e7]
g = pool.groupby(pd.cut(pool.prop5, pb), observed=True).delta_lim
display(pd.DataFrame({"graphs": g.size(), "median delta_lim": g.median(), "P(delta<0.1)": g.apply(lambda x: (x < 0.1).mean()), "P(delta>1)": g.apply(lambda x: (x > 1).mean())}))
wc = pool[pool.lambda2 > 0.3]
print(f"lambda2 > 0.3: delta_lim * mean degree = {np.median(wc.delta_lim * wc.mean_degree):.2f} (IQR {np.percentile(wc.delta_lim * wc.mean_degree, 25):.2f}-{np.percentile(wc.delta_lim * wc.mean_degree, 75):.2f}), n = {len(wc)}")
fig, ax = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
for src, d in pool.groupby(pool.src.str[:2]):
    ax.scatter(d.lambda2, d.delta_lim, s=3, alpha=0.4, label=src)
ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(0.1, color="0.5", ls=":", lw=0.8); ax.axhline(1, color="0.5", ls=":", lw=0.8)
ax.set_xlabel(r"$\lambda_2(L_{\mathrm{sym}})$"); ax.set_ylabel(r"$\delta_{\lim}$"); ax.legend(markerscale=3)
an.save(fig, "pooled_delta_vs_lambda2"); plt.show()
""")


# ---------------------------------------------------------------- sweep helpers
code(r"""
def novelty_panel(ax, results, setting, keys=an.MAIN, logx=False):
    th = results[0]["theta"]
    mid = np.sqrt(th[1:] * th[:-1]) if logx else 0.5 * (th[1:] + th[:-1])
    for k in keys:
        nov = np.nanmean([r["cps"][k]["nov3"] for r in results], 0)
        ax.plot(mid, nov / np.nanmax(np.abs(nov)), color=an.COL[k[0]], label=LAB[k[0]], lw=1.1)
    if logx: ax.set_xscale("log")
    ax.set_ylabel("novelty (w=3, scaled)")


def regime_panel(ax, results, logx=False):
    st = an.stats_frame(results).groupby("theta")[["delta_lim", "lambda2"]].mean()
    ax.plot(st.index, st.delta_lim, color="#1f5fa8", label=r"$\delta_{\lim}$")
    ax.plot(st.index, st.lambda2, color="#c0392b", label=r"$\lambda_2(L_{\mathrm{sym}})$")
    ax.axhline(0.1, color="0.6", ls=":", lw=0.8); ax.set_yscale("log")
    if logx: ax.set_xscale("log")


def sweep_table(results, setting, ref="DEG"):
    t = an.cp_summary(results, setting)
    for k in an.MAIN:
        m, s = an.spearman_with(results, k, (ref, "raw") if ref == "DEG" else (ref, "repo"))
        t.loc[k[0], f"rho(D, D_{ref})"] = m; t.loc[k[0], f"rho sd"] = s
    return t[["A", "B3", "B5", "B3_sd_idx", "A_vs_B3_flag", "amp", "amp_sd", f"rho(D, D_{ref})", "rho sd"]]


def ref_lines(ax, c):
    ax.axvline(an.ks(c), color="k", ls="--", lw=0.9, label=r"$\varepsilon_{\mathrm{KS}}$")
    ax.axvline(an.vl(c), color="0.45", ls=":", lw=0.9, label=r"$\varepsilon_{\mathrm{vL}}$ (order of magnitude)")


def sbm_section(stage, prefix):
    tabs, thr_rows = {}, []
    cs = (3, 5, 10, 20)
    fig, axs = plt.subplots(len(cs), 3, figsize=(8.6, 2.0 * len(cs)), constrained_layout=True, sharex=True)
    for row, c in zip(axs, cs):
        setting = f"{prefix}_c{c}"; R = an.load(stage, setting)
        rec = an.recovery_frame(R); m = rec.drop(columns="seed").groupby("theta").mean()
        for k in m:
            row[0].plot(m.index, m[k], color=an.COL[k], label=k)
        ref_lines(row[0], c); row[0].set_ylabel(f"overlap, c={c}")
        novelty_panel(row[1], R, setting); ref_lines(row[1], c)
        regime_panel(row[2], R); ref_lines(row[2], c)
        t = sweep_table(R, setting, ref="SAGD_lim" if prefix == "S3" else "DEG"); tabs[c] = t
        thr = an.recovery_thresholds(rec)
        thr_rows.append({"c": c, "eps_KS": an.ks(c), "eps_vL": an.vl(c), **{f"thr {k}": v for k, v in thr.items()},
                         **{f"B3 {d}": t.loc[d, "B3"] for d in t.index}})
    axs[0, 0].legend(fontsize=6); axs[0, 1].legend(fontsize=6, ncol=2); axs[0, 2].legend(fontsize=6)
    for a in axs[-1]: a.set_xlabel(r"$\varepsilon=c_{\mathrm{out}}/c_{\mathrm{in}}$")
    axs[0, 0].set_title("recovery overlap"); axs[0, 1].set_title(r"detector novelty, $\hat\varepsilon$ = argmax"); axs[0, 2].set_title("regime")
    an.save(fig, f"{prefix}_sbm_sweeps"); plt.show()
    for c, t in tabs.items():
        print(f"{prefix}, c = {c}:  eps_KS = {an.ks(c):.3f},  eps_vL = {an.vl(c):.3f}"); display(t)
    T = pd.DataFrame(thr_rows).set_index("c"); display(T)
    return tabs, T
""")

# ---------------------------------------------------------------- S3
md(r"""
## S3. Two-block SBM, homogeneous degrees

Setup: $n=2000$, two equal blocks, mean degree $c=(c_{\mathrm{in}}+c_{\mathrm{out}})/2$ fixed, $\varepsilon=c_{\mathrm{out}}/c_{\mathrm{in}}$ on 40 linear steps in $[0.01,1]$, 5 seeds. DEG is blind by construction, so SAGD$_{\lim}$ plays the role of the degree reference here.

Reference lines:
- $\varepsilon_{\mathrm{KS}}=\frac{c-\sqrt c}{c+\sqrt c}$;
- $\varepsilon_{\mathrm{vL}}=1/(2c-1)$. This is an **order-of-magnitude marker, not a sharp threshold**.

Rows: $c=3,5,10,20$. Left: recovery overlap of the four methods. Middle: Foote novelty ($w=3$, seed mean, scaled to max 1) per detector. Right: $\delta_{\lim}$ and $\lambda_2$.
""")
code(r"""S3_tabs, S3_thr = sbm_section("s3", "S3")""")
md(V["S3"])

# ---------------------------------------------------------------- S2
md(r"""
## S2. Watts–Strogatz rewiring sweep

Setup: $n=1000$, $k\in\{6,10,20\}$, $p$ on 40 log-spaced points in $[10^{-4},1]$, 5 seeds. All change points use $\log p$ (Rule A uses $\Delta\log p$). The dotted line marks where $\delta_{\lim}$ first drops below 0.1.
""")
code(r"""
S2_tabs = {}
fig, axs = plt.subplots(3, 2, figsize=(7.6, 6.2), constrained_layout=True, sharex=True)
rows = []
for row, k in zip(axs, (6, 10, 20)):
    setting = f"S2_k{k}"; R = an.load("s2", setting)
    st = an.stats_frame(R).groupby("theta").mean()
    below = st.index[st.delta_lim < 0.1]; p01 = below.min() if len(below) else np.nan
    novelty_panel(row[0], R, setting, logx=True); regime_panel(row[1], R, logx=True)
    for a in row:
        if np.isfinite(p01): a.axvline(p01, color="0.3", ls=":", lw=0.9)
    row[0].set_title(f"k = {k}: novelty"); row[1].set_title(f"k = {k}: regime")
    t = sweep_table(R, setting); S2_tabs[k] = t
    t["B3 vs p(delta<0.1)"] = np.where(np.isfinite(p01), np.where(t.B3 < p01, "before", "after"), "never < 0.1")
    print(f"S2, k = {k}: delta_lim range {st.delta_lim.min():.3f}-{st.delta_lim.max():.3f}; delta_lim < 0.1 from p = {p01}; "
          f"lambda2 {st.lambda2.min():.2e}-{st.lambda2.max():.3f}; degree CV {st.degree_cv.min():.3f}-{st.degree_cv.max():.3f}")
    display(t)
axs[0, 0].legend(fontsize=6, ncol=2); axs[0, 1].legend(fontsize=6)
for a in axs[-1]: a.set_xlabel("$p$")
an.save(fig, "S2_ws_sweeps"); plt.show()
""")
md(V["S2"])

# ---------------------------------------------------------------- S5
md(r"""
## S5. Degree-preserving null

On every fourth grid point (10 points) each graph's LCC is replaced by a rewired twin: `connected_double_edge_swap` with $10|E|$ attempts and a fixed seed. The twin has the same degree sequence and is otherwise random. We compare the real sweep, restricted to the same 10 points, with the twin sweep under the same rules.

A detector is **structural** if either:
- its amplitude drops by a factor $\ge2$ under rewiring; or
- its $\hat\theta$ (rule B3) moves by more than 3 seed standard deviations. The seed s.d. is floored at half a grid step.

Otherwise it is degree-driven. DEG is unchanged by construction and is omitted.

**Added statistics, not part of the spec's criterion.** In the SBM sweeps no detector has a reproducible change point, so the criterion above compares noise with noise there. We therefore also report:
- $\rho(D,|\Delta\theta|)$: does a detector's distance grow with parameter separation at all? This is computed for the real sweep and for the twin sweep.
- $\rho(D_{\mathrm{real}},D_{\mathrm{twin}})$: does that ordering survive rewiring?

A detector that orders the real sweep but not the twin sweep is seeing structure. One that orders both equally is seeing degrees.
""")
code(r"""
S5 = {}
for stage_real, setting in (("s2", "S2_k10"), ("s3", "S3_c5"), ("s3", "S3_c20"), ("s4", "S4_c5"), ("s4", "S4_c20")):
    try:
        t, _, tw = an.twin_comparison(stage_real, "s5" if stage_real != "s4" else "s5b", setting)
    except (StopIteration, IndexError, FileNotFoundError, KeyError):
        print(f"{setting}: not available"); continue
    S5[setting] = t
    sw = np.mean([i["swaps"] / i["edges"] for r in tw for i in r["info"]])
    print(f"{setting}: successful swaps per edge {sw:.2f}"); display(t)
""")
md(V["S5"])

# ---------------------------------------------------------------- S4
md(r"""
## S4. Degree-corrected SBM

Same sweep as S3, but with $P_{ij}=\min(1,\theta_i\theta_j\,\omega_{g_ig_j})$. Here $\theta$ follows a power law (exponent 2.5), normalised to sum to $|g|$ within each block, and is fixed along the sweep within a seed. DEG is now informative, so it is the degree reference again. There is no closed-form threshold; Bethe-Hessian is the empirical reference, and $\varepsilon_{\mathrm{KS}}$ and $\varepsilon_{\mathrm{vL}}$ are drawn for orientation only.
""")
code(r"""S4_tabs, S4_thr = sbm_section("s4", "S4")
gap = pd.DataFrame({"S3 BH - CTD_embedding": S3_thr["thr BetheHessian"] - S3_thr["thr CTD_embedding"],
                    "S4 BH - CTD_embedding": S4_thr["thr BetheHessian"] - S4_thr["thr CTD_embedding"],
                    "S3 BH - Laplacian": S3_thr["thr BetheHessian"] - S3_thr["thr Laplacian"],
                    "S4 BH - Laplacian": S4_thr["thr BetheHessian"] - S4_thr["thr Laplacian"]})
print("gap between recovery thresholds (in eps)"); display(gap)
""")
md(V["S4"])

# ---------------------------------------------------------------- S6
md(r"""
## S6. Robustness

One factor at a time, with 3 seeds:
- S3 at $c=10$ with $n\in\{500,1000,4000\}$;
- S2 at $k=10$ with $n\in\{500,2000\}$;
- SAGD normalisations: the repo default (clipped `log_scale_and_shift`), $c/\bar c$, $\log(c/\bar c)$ and min–max. These are computed for every sweep, so here they are shown for the main settings.
""")
code(r"""
rows = []
for setting, stage, ref in (("S6_sbm_n500", "s6", "SAGD_lim"), ("S6_sbm_n1000", "s6", "SAGD_lim"), ("S3_c10", "s3", "SAGD_lim"), ("S6_sbm_n4000", "s6", "SAGD_lim"),
                            ("S6_ws_n500", "s6", "DEG"), ("S2_k10", "s2", "DEG"), ("S6_ws_n2000", "s6", "DEG")):
    R = an.load(stage, setting)
    if not R:
        print(f"{setting}: not available"); continue
    t = an.cp_summary(R, setting)
    r = {"setting": setting, "n": SETTINGS[setting]["n"], "seeds": len(R)}
    for d in ("SAGD", "SAGD_res", "SGD", "NetLSD"):
        r[f"B3 {d}"] = t.loc[d, "B3"]; r[f"amp {d}"] = t.loc[d, "amp"]
    r["rho(SAGD, ref)"] = an.spearman_with(R, ("SAGD", "repo"), (ref, "raw") if ref == "DEG" else (ref, "repo"))[0]
    if SETTINGS[setting]["family"] != "ws":
        thr = an.recovery_thresholds(an.recovery_frame(R)); r.update({f"thr {k}": v for k, v in thr.items()})
    rows.append(r)
S6n = pd.DataFrame(rows).set_index("setting"); display(S6n)

rows = []
for setting, stage in (("S2_k10", "s2"), ("S3_c5", "s3"), ("S3_c20", "s3"), ("S4_c5", "s4"), ("S4_c20", "s4")):
    R = an.load(stage, setting)
    if not R: continue
    keys = [("SAGD", nm) for nm in det.NORMS]
    t = an.cp_summary(R, setting, keys=keys)
    for nm in det.NORMS:
        ref = ("DEG", "raw") if setting.startswith(("S2", "S4")) else ("SAGD_lim", nm)
        m, s = an.spearman_with(R, ("SAGD", nm), ref)
        lbl = "SAGD" if nm == "repo" else f"SAGD/{nm}"       # cp_summary names the repo default plainly "SAGD"
        rows.append({"setting": setting, "norm": nm, "B3": t.loc[lbl, "B3"], "B3_sd_idx": t.loc[lbl, "B3_sd_idx"],
                     "amp": t.loc[lbl, "amp"], "rho(D_SAGD, D_ref)": m, "sd": s, "ref": "/".join(ref)})
S6norm = pd.DataFrame(rows).set_index(["setting", "norm"]); display(S6norm)
""")
md(V["S6"])

# ---------------------------------------------------------------- verdict
md(r"""
## Verdict table

**best detector**: largest amplitude among SAGD, SAGD$_{\mathrm{res}}$, SGD and NetLSD whose rule-B3 change point is reproducible, meaning a seed s.d. of at most 2 grid steps. Without that filter, SGD wins everywhere on amplitude alone, even where its $\hat\theta$ is random.
""")
code(r"""
def verdict_rows():
    out = []
    for stage, prefix, vals, ref in (("s2", "S2_k", (6, 10, 20), "DEG"), ("s3", "S3_c", (3, 5, 10, 20), "SAGD_lim"), ("s4", "S4_c", (3, 5, 10, 20), "DEG")):
        for v in vals:
            setting = f"{prefix}{v}"; R = an.load(stage, setting)
            if not R: continue
            st = an.stats_frame(R); t = an.cp_summary(R, setting)
            rho, rsd = an.spearman_with(R, ("SAGD", "repo"), (ref, "raw") if ref == "DEG" else (ref, "repo"))
            spread = max(t.loc["SAGD", "B3_sd_idx"], t.loc[ref, "B3_sd_idx"], 0.5)
            same_cp = abs(t.loc["SAGD", "idx_B3"] - t.loc[ref, "idx_B3"]) <= spread
            s5 = S5.get(setting)
            ok = t.drop(index=["DEG", "SAGD_lim"]); ok = ok[ok.B3_sd_idx <= 2]     # reproducible change point only
            best = ok.amp.idxmax() if len(ok) else None
            row = {"setting": setting, "delta_lim range": f"{st.delta_lim.min():.2f}–{st.delta_lim.max():.2f}",
                   "SAGD ≈ DEG? (S3: SAGD_lim)": f"{'yes' if (rho > 0.9 and same_cp) else 'no'} (rho {rho:.2f}±{rsd:.2f})",
                   **{f"{d} structural (S5)": ("–" if s5 is None else ("yes" if s5.loc[d, "structural"] else "no")) for d in ("SAGD", "SAGD_res", "SGD", "NetLSD")},
                   "best detector (A, theta-hat)": f"{best} ({t.loc[best, 'amp']:.1f}, {t.loc[best, 'B3']:.3g})" if best else "none reproducible"}
            if prefix != "S2_k":
                thr = an.recovery_thresholds(an.recovery_frame(R))
                row["recovery thr (BH / Lap / CTD-emb) vs KS"] = f"{thr['BetheHessian']:.2f} / {thr['Laplacian']:.2f} / {thr['CTD_embedding']:.2f} vs {an.ks(v):.2f}"
            out.append(row)
    return pd.DataFrame(out).set_index("setting")
VERDICT = verdict_rows(); display(VERDICT)
VERDICT.to_csv("figures/verdict_table.csv")
""")
md(V["ANSWERS"])

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "sar-dm", "display_name": "Python (SAR-DM .venv)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
