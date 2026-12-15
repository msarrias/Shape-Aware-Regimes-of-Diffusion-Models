"""Driver for the correction-term analysis.  usage: python run.py {c0,main,twins,variants,c5,all} [--jobs N]

Every per-graph result is cached with joblib under cache/<stage>/<key>.jbl, where the key hashes the full graph spec
(set, data, replicate, k, sigma or p) together with Q, the pair count, T_MAX, the m rule and VERSION, so changing any
of them never silently reuses a stale result.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import joblib
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import correction as cr  # noqa: E402

CACHE = HERE / "cache"
VERSION = "v2"     # v2: degenerate flag at lambda_2 < 1e-8
N_TWINS = 5
ISAAC = Path.home() / "ctd-limit-analysis" / "data" / "isaac"
T_KEEP = (1, 2, 3, 5, 10, 20, 50)


# ------------------------------------------------------------------ graph specs
def reference(name):
    """(k*, sigma*): Iris from its own calibration; the Monte Carlo sets from the reproduction's 500-dataset mean."""
    if name == "iris":
        from scipy.spatial.distance import pdist, squareform
        return cr.isaac.calibrate(squareform(pdist(cr.dataset("iris", 0)[0])))
    cal = joblib.load(ISAAC / name / "cal.jbl")
    return int(round(cal[:, 0].mean())), float(cal[:, 1].mean())


def sweep_grids(name):
    k_ref, s_ref = reference(name)
    if name == "iris":
        from scipy.spatial.distance import pdist, squareform
        X = cr.dataset("iris", 0)[0]
        Dx = squareform(pdist(X))
        e = Dx[np.triu(cr.isaac.mutual_rank(Dx) <= k_ref, 1)]
        s_grid = np.linspace(*np.percentile(e, [5, 95]), 25)
        k_grid = np.arange(k_ref - 1, k_ref + 10)
    else:
        s_grid = dict(gauss=np.round(np.linspace(0.27, 0.63, 25), 4), mix=np.round(np.linspace(136.0, 145.0, 19), 3))[name]
        k_grid = dict(gauss=np.arange(9, 33), mix=np.arange(46, 71))[name]
    return k_ref, s_ref, np.sort(np.r_[s_grid, s_ref]), k_grid


REPS = {"iris": (0,), "gauss": (0, 1, 2), "mix": (0, 1, 2)}
WS_REPS = (0, 1, 2)


def specs():
    out = []
    for name, reps in REPS.items():
        k_ref, s_ref, s_grid, k_grid = sweep_grids(name)
        for rep in reps:
            base = dict(set=name, data=name, rep=rep, k_ref=k_ref, s_ref=s_ref)
            out += [dict(base, sweep="sigma", k=int(k_ref), sigma=float(s)) for s in s_grid]
            out += [dict(base, sweep="k", k=int(k), sigma=float(s_ref)) for k in k_grid if k != k_ref]
    out += [dict(set="ws", data="ws", rep=rep, sweep="p", p=float(p)) for rep in WS_REPS for p in cr.isaac.WS_P]
    out += [dict(set="adaptive", data=name, rep=rep, sweep="none") for name, reps in REPS.items() for rep in reps]
    return out


def key_of(spec):
    meta = dict(spec, Q=cr.Q, n_pairs=cr.N_PAIRS, T_MAX=cr.T_MAX, m_rule=f"gap{cr.GAP_WINDOW}+1,ncls-1,10",
                norms=sorted(cr.NORMS), version=VERSION)
    return hashlib.sha1(json.dumps(meta, sort_keys=True, default=float).encode()).hexdigest()[:12]


def path(stage, spec):
    return CACHE / stage / f"{spec['set']}_{spec['data']}_r{spec['rep']}_{key_of(spec)}.jbl"


def cached(p, fn, *args):
    if p.exists():
        return p.name
    t0 = time.time()
    out = fn(*args)
    out["seconds"] = time.time() - t0
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, str(p) + ".tmp", compress=3)
    os.replace(str(p) + ".tmp", p)
    return p.name


def load(stage, spec):
    return joblib.load(path(stage, spec))


# ------------------------------------------------------------------ jobs
def n_classes(y):
    return None if y is None else len(np.unique(y))


def main_job(spec):
    W, br, Dx, y, info = cr.build(spec)
    o = cr.decompose(W, labels=y, Dx=Dx, bridges=br, pair_seed=int(key_of(spec)[:8], 16), n_classes=n_classes(y))
    o.update(spec=spec, info=info, bridges=br)
    if o["disconnected"]:
        return o
    p = o["pairs"]
    R = p["R"]
    curves = {}
    for comp, M in (("all", p["R_T"]), ("out", p["R_T_out"]), ("bulk", p["R_T_bulk"])):
        tot = R if comp == "all" else p["Rout[gap]" if comp == "out" else "Rbulk[gap]"]
        curves[comp] = dict(agg=M.mean(1) / tot.mean(), median=np.median(M / tot[None, :], 1))
    o["expansion"] = curves
    for comp in ("R_T", "R_T_out", "R_T_bulk"):
        p[comp] = p[comp][np.array(T_KEEP) - 1].astype(np.float32)
    return o


def twins_job(spec):
    W, br, Dx, y, info = cr.build(spec)
    m = load("main", spec)
    i, j, mstar = m["pairs"]["i"], m["pairs"]["j"], m["stats"]["m_star"]
    seed0 = int(key_of(spec)[:8], 16)
    out = []
    for t in range(N_TWINS):
        T, tinfo = cr.rewired_twin(W, seed0 + t)
        out.append(dict(cr.twin_pairs(T, i, j, mstar), **tinfo, weights="permuted" if info["weighted"] else "unweighted"))
    return dict(twins=out, spec=spec, m=mstar)


def variants_job(spec):
    W, br, Dx, y, info = cr.build(spec)
    m = load("main", spec)["stats"]["m_star"]
    out = {}
    for name, f in cr.VARIANTS.items():
        if name == "unweighted" and not info["weighted"]:
            continue
        if name != "unweighted" and not len(br):
            continue
        Wv = f(W, br)
        out[name] = cr.decompose(Wv, m_main=m, light=True)
        out[name]["N"] = len(Wv)
    return dict(variants=out, spec=spec)


def c0_job():
    out = dict(toy=cr.toy_checks())
    return out


# ------------------------------------------------------------------ C5: SAGD matrices per sweep family
def families():
    fam = {}
    for s in specs():
        if s["set"] in REPS:
            fam.setdefault(f"{s['set']}_r{s['rep']}_{s['sweep']}", []).append(s)
        elif s["set"] == "ws":
            fam.setdefault(f"ws_r{s['rep']}_p", []).append(s)
    for name, lst in fam.items():
        if name.endswith("_k"):          # the k sweep includes the reference graph (k*, sigma*)
            ref = next(s for s in specs() if s["set"] == lst[0]["set"] and s["rep"] == lst[0]["rep"] and s["sweep"] == "sigma"
                       and s["sigma"] == lst[0]["s_ref"])
            lst.append(ref)
        key = {"sigma": "sigma", "k": "k", "p": "p"}[name.rsplit("_", 1)[1]]
        lst.sort(key=lambda s: s[key])
    return fam


def c5_job(name, lst):
    res = [load("main", s) for s in lst]
    # numerically degenerate graphs (lambda_2 < 1e-8: c is not defined to working precision) are dropped like disconnected ones
    ok = np.array([not r["disconnected"] and not r["stats"]["degenerate"] for r in res])
    res = [r for r, o in zip(res, ok) if o]
    n = len(res)
    mats = {}
    for inp in cr.SAGD_INPUTS:
        for nm in cr.NORMS:
            # a constant array (D on a regular graph) is 0/0 under min-max; map it to 0, as simulated_graphs' _guard did
            Qm = np.nan_to_num(np.stack([r["q_sagd"][(inp, nm)] for r in res]), nan=0.0)
            mats[(inp, nm)] = np.abs(Qm[:, None, :] - Qm[None, :, :]).mean(-1)
    return dict(family=name, specs=[s for s, o in zip(lst, ok) if o], dropped_degenerate=int((~ok).sum()), mats=mats, n=n)


# ------------------------------------------------------------------ driver
def run_parallel(stage, jobs, todo):
    todo = [(p, f, a) for p, f, a in todo if not p.exists()]
    bar = tqdm(total=len(todo), desc=stage, file=sys.stdout, mininterval=5)
    for name in Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(cached)(p, f, *a) for p, f, a in todo):
        bar.set_description(f"{stage} | {name[:40]}")
        bar.update()
    bar.close()


def labelled(s):
    return s["data"] in ("iris", "mix")


STAGES = {
    "main": lambda: [(path("main", s), main_job, (s,)) for s in specs()],
    "twins": lambda: [(path("twins", s), twins_job, (s,)) for s in specs() if labelled(s) and s["set"] != "ws"
                      and not load("main", s)["disconnected"]],
    "variants": lambda: [(path("variants", s), variants_job, (s,)) for s in specs() if s["set"] != "ws"
                         and not load("main", s)["disconnected"]],
    "c5": lambda: [(CACHE / "c5" / f"{name}_{hashlib.sha1(''.join(key_of(s) for s in lst).encode()).hexdigest()[:10]}.jbl",
                    c5_job, (name, lst)) for name, lst in families().items()],
}


def run_stage(stage, jobs):
    t0 = time.time()
    if stage == "c0":
        cached(CACHE / "c0.jbl", c0_job)
    else:
        run_parallel(stage, jobs, STAGES[stage]())
    with open(CACHE / "runtimes.jsonl", "a") as f:
        f.write(json.dumps(dict(stage=stage, seconds=time.time() - t0, jobs=jobs, when=time.strftime("%F %T"))) + "\n")
    print(f"{stage}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["c0", *STAGES, "all"])
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    for st in (["c0", *STAGES] if a.stage == "all" else [a.stage]):
        run_stage(st, a.jobs)
