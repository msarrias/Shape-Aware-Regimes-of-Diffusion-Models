"""Driver for the simulated-graph experiments.  usage: python run.py {s0,s1,s3,s2,s5,s4,s6} [--jobs N]

Results are cached with joblib under cache/<stage>/..., keyed on every parameter (family, n, grid, seed, normalisations,
Q, tau grid, code version), so changing any of them never reuses stale results.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import joblib
import networkx as nx
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import wasserstein_distance
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import detectors as det  # noqa: E402
import generators as gen  # noqa: E402

CACHE = HERE / "cache"
VERSION = "v2"     # v2: SGD on each graph's own LCC (exact W1 for unequal N)
P_GRID = np.geomspace(1e-4, 1.0, 40)
EPS_GRID = np.round(np.linspace(0.01, 1.0, 40), 4)
TWIN_EVERY = 4

SETTINGS = {
    **{f"S3_c{c}": dict(family="sbm", n=2000, c=c, grid="eps", seeds=5) for c in (3, 5, 10, 20)},
    **{f"S2_k{k}": dict(family="ws", n=1000, k=k, grid="p", seeds=5) for k in (6, 10, 20)},
    **{f"S4_c{c}": dict(family="dcsbm", n=2000, c=c, grid="eps", seeds=5) for c in (3, 5, 10, 20)},
    **{f"S6_sbm_n{n}": dict(family="sbm", n=n, c=10, grid="eps", seeds=3) for n in (500, 1000, 4000)},
    **{f"S6_ws_n{n}": dict(family="ws", n=n, k=10, grid="p", seeds=3) for n in (500, 2000)},
}
STAGE_SETTINGS = {
    "s3": [k for k in SETTINGS if k.startswith("S3")], "s2": [k for k in SETTINGS if k.startswith("S2")],
    "s4": [k for k in SETTINGS if k.startswith("S4")], "s6": [k for k in SETTINGS if k.startswith("S6")],
}
TWIN_SETTINGS = {"s5": ["S2_k10", "S3_c5", "S3_c20"], "s5b": ["S4_c5", "S4_c20"]}


# ------------------------------------------------------------------ keys, seeds, cache
def key_of(params):
    meta = dict(params, Q=det.Q, taus=[float(det.TAUS[0]), float(det.TAUS[-1]), len(det.TAUS)],
                norms=sorted(det.NORMS), version=VERSION)
    return hashlib.sha1(json.dumps(meta, sort_keys=True, default=float).encode()).hexdigest()[:10]


def int_seed(*parts):
    return zlib.crc32(json.dumps(parts, default=float).encode()) & 0x7FFFFFFF


def cached(path, fn, *args):
    if path.exists():
        return joblib.load(path)
    t0 = time.time()
    out = fn(*args)
    out["seconds"] = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(out, str(path) + ".tmp", compress=3)
    os.replace(str(path) + ".tmp", path)
    return out


# ------------------------------------------------------------------ sweeps
def grid_of(spec):
    return (P_GRID, np.log(P_GRID)) if spec["grid"] == "p" else (EPS_GRID, EPS_GRID.astype(float))


def build(spec, theta, seed, i):
    s = int_seed(spec["family"], spec["n"], spec.get("c", spec.get("k")), seed, i)
    if spec["family"] == "ws":
        return gen.make("ws", n=spec["n"], k=spec["k"], p=float(theta), seed=s)
    if spec["family"] == "sbm":
        return gen.make("sbm", n=spec["n"], c=spec["c"], eps=float(theta), seed=s)
    return gen.make("dcsbm", n=spec["n"], c=spec["c"], eps=float(theta), seed=s,
                    theta_seed=int_seed("theta", spec["n"], spec["c"], seed))      # same theta along the sweep


def summarise_sweep(graphs, truths, seed):
    return [det.summarise(g, truth=t, seed=seed) for g, t in zip(graphs, truths)]


def analyse(sums, x):
    D = det.distance_matrices(sums)
    cps = {k: det.change_points(M, x) for k, M in D.items()}
    return D, cps


def sweep_job(setting, seed):
    spec = SETTINGS[setting]
    theta, x = grid_of(spec)
    built = [build(spec, t, seed, i) for i, t in enumerate(theta)]
    sums = summarise_sweep([g for g, _ in built], [t for _, t in built], seed)
    D, cps = analyse(sums, x)
    return dict(setting=setting, seed=seed, theta=theta, x=x, D=D, cps=cps, cp_version=det.CP_VERSION,
                stats=[s["stats"] for s in sums], recovery=[s.get("recovery") for s in sums])


def twin_job(setting, seed):
    """S5: degree-preserving rewired twins (connected_double_edge_swap, 10|E| attempts) on every 4th grid point."""
    spec = SETTINGS[setting]
    theta, x = grid_of(spec)
    idx = np.arange(0, len(theta), TWIN_EVERY)
    twins, truths, info = [], [], []
    for i in idx:
        g, t = build(spec, theta[i], seed, int(i))
        h = g.subgraph(det.lcc_nodes(g)).copy()
        m = h.number_of_edges()
        swaps = nx.connected_double_edge_swap(h, nswap=10 * m, seed=int_seed("twin", setting, seed, int(i)))
        twins.append(h)
        truths.append(t)
        info.append(dict(edges=m, swaps=swaps))
    sums = summarise_sweep(twins, truths, seed)
    D, cps = analyse(sums, x[idx])
    return dict(setting=setting, seed=seed, idx=idx, theta=theta[idx], x=x[idx], D=D, cps=cps, cp_version=det.CP_VERSION, stats=[s["stats"] for s in sums], recovery=[s.get("recovery") for s in sums],
                info=info)


def sweep_path(stage, setting, seed):
    spec = SETTINGS[setting]
    params = dict(spec, setting=setting, seed=seed, grid_values=grid_of(spec)[0].tolist(), stage=stage,
                  twin_every=TWIN_EVERY if stage.startswith("s5") else None)
    return CACHE / stage / setting / f"seed{seed}_{key_of(params)}.jbl"


# ------------------------------------------------------------------ S0 and S1
def s0_job():
    out, rng = {}, np.random.default_rng(0)
    g, g2 = (nx.fast_gnp_random_graph(200, 0.08, seed=sd) for sd in (1, 2))
    assert nx.is_connected(g) and nx.is_connected(g2)
    nodes = det.lcc_nodes(g)
    A = det.adjacency(g, nodes)
    d, lam, psi = det.lsym_eigh(A)
    C, Cp = det.ctd_matrix(d, lam, psi), det.ctd_pinv(A)
    out["ctd_rel_err"] = np.abs(C - Cp).max() / Cp.max()
    lamL = np.linalg.eigvalsh(np.diag(d) - A)[1:]
    iu = np.triu_indices(len(A), 1)
    out["mean_ctd"], out["kirchhoff_mean_ctd"] = C[iu].mean(), 2 * d.sum() / (len(A) - 1) * (1 / lamL).sum()
    S = det.sgd_matrix(d, lam, psi, np.float64)
    perm = rng.permutation(len(nodes))
    S_perm = det.sgd_matrix(*det.lsym_eigh(A[np.ix_(perm, perm)]), np.float64)
    S2 = det.sgd_matrix(*det.lsym_eigh(det.adjacency(g2, det.lcc_nodes(g2))), np.float64)
    out["sgd_self"] = det.sgd(S, S)
    out["sgd_perm"] = det.sgd(S, S_perm)
    out["sgd_sym"] = abs(det.sgd(S, S2) - det.sgd(S2, S))
    # thesis CTD scaling sqrt(vol / lambda_r) D^-1/2 psi_r: identical SGD after min-max normalisation
    Phi = np.sqrt(d.sum() / lam[1:])[None, :] * psi[:, 1:] / np.sqrt(d)[:, None]
    Sc = np.sort((Phi - Phi.min(0)) / (Phi.max(0) - Phi.min(0)), axis=0)
    out["sgd_ctd_scaling_diff"] = abs(det.sgd(Sc, S2) - det.sgd(S, S2))
    out["sgd_ctd_scaling_maxdiff_matrix"] = np.abs(Sc - S).max()
    # unequal N: exact W1 of the merged-breakpoint formula vs scipy, column by column
    g3 = nx.fast_gnp_random_graph(173, 0.08, seed=3)
    S3 = det.sgd_matrix(*det.lsym_eigh(det.adjacency(g3, det.lcc_nodes(g3))), np.float64)
    R = min(S.shape[1], S3.shape[1])
    ref = np.mean([min(wasserstein_distance(S[:, r], S3[:, r]), wasserstein_distance(S[:, r], 1 - S3[:, r])) for r in range(R)])
    out["sgd_unequal_vs_scipy"] = abs(det.sgd(S, S3) - ref)
    out["sgd_float32_vs_float64"] = abs(det.sgd(det.sgd_matrix(d, lam, psi), S2.astype(np.float32)) - det.sgd(S, S2))
    a, b = rng.standard_normal(500), rng.standard_normal(500) + 0.3
    out["w1_sorted"], out["w1_scipy"] = np.abs(np.sort(a) - np.sort(b)).mean(), wasserstein_distance(a, b)
    ks = []
    for c in (3.0, 5.0, 10.0, 20.0):
        c_in, c_out = c + np.sqrt(c), c - np.sqrt(c)
        ks.append(dict(c=c, lhs=(c_in - c_out) ** 2, rhs=2 * (c_in + c_out), eps=c_out / c_in,
                       formula=(c - np.sqrt(c)) / (c + np.sqrt(c))))
    out["ks"] = ks
    # per-graph cost of `summarise` (one eigh of L_sym + CTD + all detectors' per-graph objects)
    timing = []
    for n in (1000, 2000, 4000):
        gg, t = gen.make("sbm", n=n, c=10, eps=0.3, seed=1)
        t0 = time.time()
        det.summarise(gg, truth=t)
        timing.append(dict(n=n, seconds=time.time() - t0, threads=os.environ["OMP_NUM_THREADS"]))
    out["timing"] = timing
    return out


S1_FAMILIES = {
    "tree": (dict(n=1000), 3), "barbell": (dict(m1=50, m2=20), 1), "grid2d": (dict(side=32), 1),
    "ring": (dict(n=1000, k=10), 1), "regular": (dict(n=1000, d=10), 3), "er": (dict(n=1000, mean_degree=20), 3),
    "ba": (dict(n=1000, m=5), 3), "rgg2d": (dict(n=1000, dim=2, radius=1.2 * np.sqrt(np.log(1000) / (np.pi * 1000))), 3),
    "rgg5d": (dict(n=1000, dim=5), 3),
}


def s1_job(name, seed):
    kw, _ = S1_FAMILIES[name]
    family = "rgg" if name.startswith("rgg") else name
    if name == "rgg5d":                                  # mean degree matched to the 2D RGG of the same seed
        g2, _ = gen.make("rgg", **S1_FAMILIES["rgg2d"][0], seed=seed)
        kw = dict(kw, mean_degree=2 * g2.number_of_edges() / g2.number_of_nodes())
    g, _ = gen.make(family, **kw, seed=seed)
    st = det.summarise(g, controls=True)["stats"]
    return dict(st, family=name, seed=seed)


# ------------------------------------------------------------------ main
def run_parallel(tasks, n_jobs, label):
    bar = tqdm(total=len(tasks), desc=label, file=sys.stdout, mininterval=5)
    out = []
    for name, res in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(delayed(lambda n, f, a: (n, f(*a)))(*t) for t in tasks):
        bar.set_description(f"{label} | done {name}")
        bar.update()
        out.append(res)
    bar.close()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["s0", "s1", "s2", "s3", "s4", "s5", "s5b", "s6", "cp"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "s0":
        res = cached(CACHE / "s0" / f"s0_{key_of({'stage': 's0'})}.jbl", s0_job)
        print(json.dumps({k: v for k, v in res.items() if k not in ("ks", "timing")}, default=float, indent=1))
        print(res["ks"], res["timing"])
    elif a.stage == "cp":
        # recompute change points of every cached sweep from its stored distance matrices (no eigendecompositions)
        files = sorted(CACHE.glob("s[2-6]*/*/seed*.jbl"))
        for f in tqdm(files, desc="cp", file=sys.stdout):
            r = joblib.load(f)
            if r.get("cp_version") != det.CP_VERSION:
                r["cps"] = {k: det.change_points(M, r["x"]) for k, M in r["D"].items()}
                r["cp_version"] = det.CP_VERSION
                joblib.dump(r, str(f) + ".tmp", compress=3)
                os.replace(str(f) + ".tmp", f)
    elif a.stage == "s1":
        def one(name, seed):
            return cached(CACHE / "s1" / f"{name}_seed{seed}_{key_of(dict(S1_FAMILIES[name][0], family=name, seed=seed))}.jbl",
                          s1_job, name, seed)
        tasks = [(f"{f} {s}", one, (f, s)) for f, (_, ns) in S1_FAMILIES.items() for s in range(ns)]
        run_parallel(tasks, a.jobs, "s1")
    else:
        settings = STAGE_SETTINGS.get(a.stage) or TWIN_SETTINGS[a.stage]
        fn = twin_job if a.stage.startswith("s5") else sweep_job

        def one(stage, setting, seed):
            return cached(sweep_path(stage, setting, seed), fn, setting, seed)["seconds"]
        tasks = [(f"{st} seed {s}", one, (a.stage, st, s)) for st in settings for s in range(SETTINGS[st]["seeds"])
                 if not sweep_path(a.stage, st, s).exists()]
        run_parallel(tasks, a.jobs, a.stage)
    print(f"stage {a.stage}: {time.time() - t0:.0f} s wall")
    (CACHE / "runtimes.jsonl").parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE / "runtimes.jsonl", "a") as f:
        f.write(json.dumps(dict(stage=a.stage, wall_seconds=time.time() - t0, jobs=a.jobs, time=time.ctime())) + "\n")
