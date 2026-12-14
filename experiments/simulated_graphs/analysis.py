"""Loading and summarising the cached sweeps (used by the notebook and RESULTS.md).  Only light post-processing here:
change points on 10x10 sub-matrices for S5 and amplitudes from the stored novelty curves."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib as mpl
from scipy.stats import spearmanr

import detectors as det
from run import SETTINGS, CACHE, TWIN_EVERY, grid_of

FIG = Path(__file__).resolve().parent / "figures"
MAIN = [("SAGD", "repo"), ("SAGD_lim", "repo"), ("SAGD_res", "raw"), ("DEG", "raw"), ("SGD", "-"), ("NetLSD", "-")]
NAME = {k: k[0] for k in MAIN}
COL = {"SAGD": "#1f5fa8", "SAGD_lim": "#d9822b", "SAGD_res": "#8e44ad", "DEG": "#4c9a52", "SGD": "#c0392b", "NetLSD": "#6b6b6b",
       "BetheHessian": "#111111", "Laplacian": "#c0392b", "CTD_embedding": "#1f5fa8", "Degree": "#4c9a52"}


def style():
    mpl.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 9,
                         "legend.fontsize": 7, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 300,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.3})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")


def ks(c):
    return (c - np.sqrt(c)) / (c + np.sqrt(c))


def vl(c):
    return 1.0 / (2 * c - 1)


def load(stage, setting):
    return [joblib.load(f) for f in sorted((CACHE / stage / setting).glob("seed*.jbl"))]


def to_theta(spec, x):
    return np.exp(x) if spec["grid"] == "p" else x


def amplitude(nov):
    """A = max(novelty) / median(|novelty|)  (the spec's max/median is undefined when the median novelty is ~0)."""
    return np.nanmax(nov) / np.nanmedian(np.abs(nov))


def frac_index(x_grid, loc):
    return np.interp(loc, x_grid, np.arange(len(x_grid)))


def cp_summary(results, setting, keys=MAIN, cps_of=lambda r, k: r["cps"][k], x_of=lambda r: r["x"]):
    """Per detector: theta-hat for rules A, B3, B5 (mean and seed sd, in grid-index units too), amplitude, rule flags."""
    spec = SETTINGS[setting]
    rows = []
    for key in keys:
        per = []
        for r in results:
            cp, x = cps_of(r, key), x_of(r)
            per.append({rule: frac_index(x, cp[rule]) for rule in ("A", "B3", "B5")} | {"amp": amplitude(cp["nov3"])})
        P = pd.DataFrame(per)
        x0 = x_of(results[0])
        row = {"detector": key[0] if key in MAIN else "/".join(key)}
        for rule in ("A", "B3", "B5"):
            row[f"{rule}"] = to_theta(spec, np.interp(P[rule].mean(), np.arange(len(x0)), x0))
            row[f"{rule}_sd_idx"] = P[rule].std(ddof=0)
        row["amp"], row["amp_sd"] = P.amp.mean(), P.amp.std(ddof=0)
        row["idx_B3"] = P.B3.mean()
        row["A_vs_B3_flag"] = bool((np.abs(P.A - P.B3) > 2).any())
        rows.append(row)
    return pd.DataFrame(rows).set_index("detector")


def stats_frame(results):
    th = results[0]["theta"]
    return pd.DataFrame([dict(theta=th[i], seed=r["seed"], **r["stats"][i]) for r in results for i in range(len(th))])


def recovery_frame(results):
    th = results[0]["theta"]
    return pd.DataFrame([dict(theta=th[i], seed=r["seed"], **r["recovery"][i]) for r in results for i in range(len(th))])


def recovery_thresholds(rec):
    m = rec.drop(columns="seed").groupby("theta").mean()
    return {k: (m.index[m[k] > 0.1].max() if (m[k] > 0.1).any() else np.nan) for k in m}


def spearman_with(results, key, ref):
    iu = np.triu_indices(len(results[0]["theta"]), 1)
    rho = [spearmanr(r["D"][key][iu], r["D"][ref][iu]).statistic for r in results]
    return np.mean(rho), np.std(rho)


# ------------------------------------------------------------------ S5
def twin_comparison(stage_real, stage_twin, setting, keys=MAIN):
    """Real sweep restricted to the twin grid (every 4th point) vs the rewired-twin sweep, same rules."""
    real, twin = load(stage_real, setting), load(stage_twin, setting)
    idx = twin[0]["idx"]
    sub = [dict(r, x=r["x"][idx], cps={k: det.change_points(r["D"][k][np.ix_(idx, idx)], r["x"][idx]) for k in keys})
           for r in real]
    a, b = cp_summary(sub, setting, keys), cp_summary(twin, setting, keys)
    out = pd.DataFrame({"amp_real": a.amp, "amp_twin": b.amp, "amp_ratio": a.amp / b.amp,
                        "theta_real_B3": a.B3, "theta_twin_B3": b.B3, "shift_idx": (a.idx_B3 - b.idx_B3).abs(),
                        "seed_sd_idx": a.B3_sd_idx})
    out["structural"] = (out.amp_ratio >= 2) | (out.shift_idx > 3 * np.maximum(out.seed_sd_idx, 0.5))
    # additional, criterion-free statistics: does the detector order the sweep at all (rho with |dtheta|), and does
    # that ordering survive degree-preserving rewiring (rho of real vs twin distance matrices)?
    iu = np.triu_indices(len(idx), 1)
    xs = real[0]["x"][idx]
    dth = np.abs(xs[:, None] - xs[None, :])[iu]
    for k in keys:
        if k[0] == "DEG":
            continue
        rr = [r["D"][k][np.ix_(idx, idx)][iu] for r in real]
        tt = {t["seed"]: t["D"][k][iu] for t in twin}
        out.loc[k[0], "rho(D_real, |dtheta|)"] = np.mean([spearmanr(a, dth).statistic for a in rr])
        out.loc[k[0], "rho(D_twin, |dtheta|)"] = np.mean([spearmanr(t["D"][k][iu], dth).statistic for t in twin])
        out.loc[k[0], "rho(D_real, D_twin)"] = np.mean([spearmanr(a, tt[r["seed"]]).statistic for a, r in zip(rr, real) if r["seed"] in tt])
    return out.drop(index="DEG", errors="ignore"), sub, twin
