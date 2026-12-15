"""Loading and light post-processing of the cached results (used by the notebook)."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.metrics import roc_auc_score

import correction as cr
import run

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
SET_LABEL = {"iris": "Iris", "gauss": r"$\mathcal{N}(0, I_3)$", "mix": "5-Gaussian mixture", "adaptive": "repo AdaptiveKNN",
             "ws": "Watts–Strogatz (reference)"}
COL = {"iris": "#1f5fa8", "gauss": "#d9822b", "mix": "#4c9a52", "adaptive": "#8e44ad", "ws": "#6b6b6b"}
COMPONENTS = ("c", "D", "R", "Rout", "Rbulk", "euclid")


def style():
    mpl.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 9,
                         "legend.fontsize": 7, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 300,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.3})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")


# ------------------------------------------------------------------ loading
@lru_cache(None)
def specs():
    return run.specs()


@lru_cache(None)
def main_results():
    return [run.load("main", s) for s in specs()]


def gid(s):
    """Short graph id."""
    if s["set"] == "ws":
        return f"ws r{s['rep']} p={s['p']:g}"
    if s["set"] == "adaptive":
        return f"adaptive {s['data']} r{s['rep']}"
    return f"{s['set']} r{s['rep']} k={s['k']} sigma={s['sigma']:.6g}"


def frame():
    """One row per graph: spec, construction info and all summary statistics."""
    rows = []
    for o in main_results():
        s = o["spec"]
        row = dict(id=gid(s), set=s["set"], data=s["data"], rep=s["rep"], sweep=s.get("sweep"), k=s.get("k", o["info"]["k"]),
                   sigma=s.get("sigma"), p=s.get("p"), is_ref=("k_ref" in s and s["k"] == s["k_ref"] and s["sigma"] == s["s_ref"]),
                   **{f"info_{k}": v for k, v in o["info"].items() if k not in ("k", "sigma", "p")},
                   disconnected=o["disconnected"])
        if not o["disconnected"]:
            row.update(o["stats"])
            e = o["expansion"]
            for comp in ("all", "out", "bulk"):
                for T in cr.T_REPORT:
                    row[f"rec_{comp}_T{T}"] = e[comp]["agg"][T - 1]
                hit = np.flatnonzero(e[comp]["agg"] >= 0.9)
                row[f"T90_{comp}"] = hit[0] + 1 if len(hit) else np.inf
            row["rec_all_T50"] = e["all"]["agg"][-1]
        rows.append(row)
    df = pd.DataFrame(rows)
    df["ok"] = ~df.disconnected & ~df.degenerate.astype(bool)
    df["kind"] = np.where(df.set == "ws", "reference (WS)", "kNN")
    return df


def auc(score, same):
    """AUC for between-class (positive) vs within-class pairs; > 0.5 means the quantity is larger between classes."""
    return roc_auc_score(~same, score)


def c3_frame():
    rows = []
    for o in main_results():
        p = o.get("pairs")
        if o["disconnected"] or p is None or "same_class" not in p:
            continue
        s = o["spec"]
        row = dict(id=gid(s), set=s["set"], data=s["data"], rep=s["rep"], sweep=s.get("sweep"), k=s.get("k"), sigma=s.get("sigma"),
                   degenerate=o["stats"]["degenerate"], m_star=o["stats"]["m_star"])
        same = p["same_class"]
        for comp in ("c", "D", "R", "euclid"):
            row[f"AUC_{comp}"] = auc(p[comp], same)
        for m in ("gap", "ncls", "1", "10"):
            row[f"AUC_Rout[{m}]"] = auc(p[f"Rout[{m}]"], same)
            row[f"AUC_Rbulk[{m}]"] = auc(p[f"Rbulk[{m}]"], same)
        tp = run.path("twins", s)
        if tp.exists():
            tw = joblib.load(tp)["twins"]
            for comp in ("c", "R", "Rout", "Rbulk"):
                row[f"twin_AUC_{comp}"] = np.mean([auc(t[comp], same) for t in tw])
                row[f"twin_AUC_{comp}_sd"] = np.std([auc(t[comp], same) for t in tw])
            q_real = o["q"]["r"]
            row["W1_r_real_twin"] = np.mean([np.mean(np.abs(q_real - t["q_r"])) for t in tw])
            row["twin_lambda2"] = np.mean([t["lambda2"] for t in tw])
            row["twin_r_absmedian"] = np.mean([t["r_absmedian"] for t in tw])
            row["twin_k_eff"] = np.mean([t["k_eff"] for t in tw])
            row["twin_d_mean"] = np.mean([t["d_mean"] for t in tw])
            row["k_eff"], row["d_mean"] = o["stats"]["k_eff"], o["stats"]["d_mean"]
            row["twin_Rout_share"] = np.mean([t["Rout_share"] for t in tw])
            row["twin_swaps_done_frac"] = np.mean([t["swaps_done"] / t["swaps_attempted"] for t in tw])
            row["twin_weights"] = tw[0]["weights"]
            # spread of the r distribution between twins: the null scale for W1(real, twin)
            qs = [t["q_r"] for t in tw]
            row["W1_r_twin_twin"] = np.mean([np.mean(np.abs(a - b)) for ii, a in enumerate(qs) for b in qs[ii + 1:]])
        loc = o["loc"]
        row["eta2_out_max"] = loc["eta2_class"][:o["stats"]["m_star"]].max()
        rows.append(row)
    return pd.DataFrame(rows)


def variants_frame():
    rows = []
    for o in main_results():
        s = o["spec"]
        vp = run.path("variants", s)
        if s["set"] == "ws" or o["disconnected"] or not vp.exists():
            continue
        st = o["stats"]
        base = dict(id=gid(s), set=s["set"], data=s["data"], rep=s["rep"], sweep=s.get("sweep"), k=s.get("k"), sigma=s.get("sigma"),
                    degenerate=st["degenerate"], n_bridges=o["info"]["n_bridges"], bridge_weight=o["info"]["bridge_weight"])
        rows.append(dict(base, variant="original", **{k: st[k] for k in ("N", "lambda2", "N_lambda2", "r_absmedian", "D_over_c",
                                                                          "k_eff", "d_mean", "d_min", "m_star")},
                         Rout_share=st["Rout_share[gap]"], Rout_share_main_m=st["Rout_share[gap]"]))
        for name, v in joblib.load(vp)["variants"].items():
            if v["disconnected"]:
                rows.append(dict(base, variant=name, disconnected=True))
                continue
            vs = v["stats"]
            rows.append(dict(base, variant=name, **{k: vs[k] for k in ("N", "lambda2", "N_lambda2", "r_absmedian", "D_over_c",
                                                                        "k_eff", "d_mean", "d_min", "m_star")},
                             Rout_share=vs["Rout_share[gap]"], Rout_share_main_m=vs["Rout_share[main]"]))
    return pd.DataFrame(rows)


def localisation_frame():
    rows = []
    for o in main_results():
        if o["disconnected"] or o["spec"]["set"] == "ws":
            continue
        s, loc, m = o["spec"], o["loc"], o["stats"]["m_star"]
        for a in range(m):
            row = dict(id=gid(s), set=s["set"], sweep=s.get("sweep"), degenerate=o["stats"]["degenerate"], mode=a + 2,
                       lam=o["lam"][a + 1], ipr=loc["ipr"][a], ipr_deloc=loc["ipr_delocalised"])
            if "bridge_mass" in loc:
                row.update(bridge_mass=loc["bridge_mass"][a], bridge_node_share=loc["bridge_node_share"])
            if "eta2_class" in loc:
                row["eta2_class"] = loc["eta2_class"][a]
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ fits (C1)
PREDICTORS = {"1/d_mean": lambda d: 1 / d.d_mean, "1/k_eff": lambda d: 1 / d.k_eff, "1/d_min": lambda d: 1 / d.d_min,
              "1/sqrt(d_mean)": lambda d: 1 / np.sqrt(d.d_mean)}


def loglog_fit(x, y):
    lx, ly = np.log(x), np.log(y)
    b, a = np.polyfit(lx, ly, 1)
    r2 = 1 - np.sum((ly - (a + b * lx)) ** 2) / np.sum((ly - ly.mean()) ** 2)
    return dict(slope=b, intercept=np.exp(a), R2=r2, n=len(x))


def c1_fits(df, groups):
    rows = []
    for gname, sub in groups.items():
        for pname, f in PREDICTORS.items():
            rows.append(dict(group=gname, predictor=pname, **loglog_fit(f(sub).values, sub.r_absmedian.values)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ C5
@lru_cache(None)
def c5_results():
    return {p.stem.rsplit("_", 1)[0]: joblib.load(p) for p in sorted((run.CACHE / "c5").glob("*.jbl"))}


def upper(M):
    return M[np.triu_indices(len(M), 1)]


def c5_frame(norm="repo"):
    """Spearman correlations between the upper triangles of the four SAGD matrices of each sweep family (numerically
    degenerate graphs already dropped in run.c5_job)."""
    rows = []
    for name, r in c5_results().items():
        mats = {k: r["mats"][(k, norm)] for k in cr.SAGD_INPUTS}
        row = dict(family=name, set=name.split("_")[0], sweep=name.rsplit("_", 1)[1], n_graphs=r["n"],
                   n_dropped=r["dropped_degenerate"])
        for a, b in (("c", "D"), ("c", "D+Rout"), ("c", "r"), ("D", "D+Rout"), ("D", "r"), ("D+Rout", "r")):
            row[f"rho({a},{b})"] = spearmanr(upper(mats[a]), upper(mats[b])).statistic
        par = {"k": "k", "sigma": "sigma", "p": "p"}[row["sweep"]]
        th = np.array([sp[par] for sp in r["specs"]], float)
        dth = upper(np.abs(th[:, None] - th[None, :]))
        for k in cr.SAGD_INPUTS:
            row[f"rho({k},|dtheta|)"] = spearmanr(upper(mats[k]), dth).statistic
        row["max SAGD(c)"] = upper(mats["c"]).max()
        row["max SAGD(D)"] = upper(mats["D"]).max()
        rows.append(row)
    return pd.DataFrame(rows).set_index("family")


def runtimes():
    p = run.CACHE / "runtimes.jsonl"
    return pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()]) if p.exists() else pd.DataFrame()


# ------------------------------------------------------------------ verdict table (Section 4)
def _rng(x, fmt):
    x = pd.Series(x).dropna()
    if not len(x):
        return "–"
    return (fmt % x.median()) if x.min() == x.max() or len(x) == 1 else f"{fmt % x.median()} [{fmt % x.min()}–{fmt % x.max()}]"


def verdict_table():
    df = frame()
    c3 = c3_frame()
    c5 = c5_frame()
    rows = []
    groups = [("Iris", "iris", None), ("N(0, I3)", "gauss", None), ("5-Gaussian mixture", "mix", None)]
    for label, s, _ in groups:
        for sweep in ("ref", "k", "sigma"):
            sub = df[(df.set == s) & df.ok & (df.is_ref if sweep == "ref" else (df.sweep == sweep) & ~df.is_ref)]
            cc = c3[(c3.set == s) & ~c3.degenerate & c3.id.isin(sub.id)] if len(c3) else c3
            fam = c5[(c5.set == s) & (c5.sweep == sweep)] if sweep != "ref" else None
            n_bad = int(((df.set == s) & ~df.ok & (df.sweep == sweep)).sum())
            rows.append(_row(f"{label}: {'reference (k*, σ*)' if sweep == 'ref' else sweep + '-sweep'}", sub, cc, fam, n_bad))
    for data in ("iris", "gauss", "mix"):
        sub = df[(df.set == "adaptive") & (df.data == data)]
        rows.append(_row(f"repo AdaptiveKNN on {data}", sub, c3[(c3.set == "adaptive") & (c3.data == data)], None, 0))
    rows.append(_row("Watts–Strogatz p-sweep (reference, not kNN)", df[df.set == "ws"], c3.iloc[:0], c5[c5.set == "ws"], 0))
    return pd.DataFrame(rows).set_index("set")


def _row(name, sub, cc, fam, n_bad):
    row = {"set": name, "graphs": f"{len(sub)}" + (f" (+{n_bad} degenerate)" if n_bad else ""),
           "k*": _rng(sub.k, "%d"),
           "d_min": _rng(sub.d_min, "%.3g"), "k_eff": _rng(sub.k_eff, "%.3g"), "median |r|": _rng(sub.r_absmedian, "%.3g"),
           "D̄/c̄": _rng(sub.D_over_c, "%.3g"), "Nλ2": _rng(sub.N_lambda2, "%.3g"),
           "R̄out/R̄": _rng(sub["Rout_share[gap]"], "%.3g")}
    if len(cc):
        row["AUC D / Rout / Rbulk"] = f"{cc.AUC_D.median():.2f} / {cc['AUC_Rout[gap]'].median():.2f} / {cc['AUC_Rbulk[gap]'].median():.2f}"
        row["survives rewiring?"] = (f"no: AUC(Rout) {cc['AUC_Rout[gap]'].median():.2f} → {cc.twin_AUC_Rout.median():.2f}; "
                                     f"median|r| {sub.r_absmedian.median():.3g} → {cc.twin_r_absmedian.median():.3g}")
    else:
        row["AUC D / Rout / Rbulk"] = "– (no labels)"
        row["survives rewiring?"] = "– (not run: no labels)"
    if fam is not None and len(fam):
        rho = fam["rho(c,D)"]
        row["SAGD ≈ SAGD(D)?"] = f"{'yes' if rho.min() > 0.9 else ('mixed' if rho.max() > 0.9 else 'no')} (ρ {_rng(rho, '%.2f')})"
    else:
        row["SAGD ≈ SAGD(D)?"] = "– (single graph)"
    return row


def expansion_curves():
    """{set: {component: (T_MAX,) median over non-degenerate graphs of the aggregate recovered fraction}}."""
    acc = {}
    for o in main_results():
        if o["disconnected"] or o["stats"]["degenerate"]:
            continue
        for comp, v in o["expansion"].items():
            acc.setdefault(o["spec"]["set"], {}).setdefault(comp, []).append(v["agg"])
    return {s: {c: np.median(np.array(v), 0) for c, v in d.items()} for s, d in acc.items()}


def bulk_abs_median():
    """median |R_bulk / D| per graph (from the quantile grid, which is an equal-weight sample of the distribution)."""
    return pd.Series({gid(o["spec"]): np.median(np.abs(o["q"]["rbulk"])) for o in main_results() if not o["disconnected"]})
