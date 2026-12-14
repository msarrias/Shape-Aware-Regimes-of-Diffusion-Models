# Simulated graphs: when does the commute-time distance carry structure beyond degree?

Code: `generators.py` (graph families), `detectors.py` (detectors, change points, recovery), `run.py` (driver: `python run.py {s0,s1,s3,s2,s5,s4,s5b,s6,cp}`), `analysis.py` (post-processing).

Notebook: `simulated_graphs.ipynb`, executed and loading cached results only. Figures: `figures/`.

All stages are complete (S0–S6). Nothing is unfinished.

## Verdict table

**Columns.**
- **SAGD ≈ DEG:** Spearman ρ of the upper triangles of $D_{SAGD}$ and $D_{DEG}$, mean ± s.d. over seeds. In S3, SAGD_lim replaces DEG.
- **structural (S5):** the spec's criterion, an amplitude ratio ≥ 2 or a θ̂ shift > 3 seed s.d. "–" means S5 was not run for that setting.
- **best detector:** largest amplitude A = max/median|novelty| among detectors with a reproducible rule-B3 change point (seed s.d. ≤ 2 grid steps).
- **recovery thresholds:** the largest ε with mean overlap > 0.1.

| setting | delta_lim range | SAGD ≈ DEG? (S3: SAGD_lim) | SAGD structural (S5) | SAGD_res structural (S5) | SGD structural (S5) | NetLSD structural (S5) | best detector (A, theta-hat) | recovery thr (BH / Lap / CTD-emb) vs KS |
|---|---|---|---|---|---|---|---|---|
| S2_k6 | 0.24–39.70 | no (rho 0.32±0.04) | – | – | – | – | SGD (56.5, 0.000384) | – |
| S2_k10 | 0.12–16.73 | no (rho 0.58±0.03) | no | yes | yes | yes | SGD (80.8, 0.000229) | – |
| S2_k20 | 0.05–4.70 | no (rho 0.86±0.01) | – | – | – | – | SAGD (8.2, 0.0522) | – |
| S3_c3 | 0.68–0.83 | no (rho 0.27±0.06) | – | – | – | – | none reproducible | 0.31 / 0.19 / 0.09 vs 0.27 |
| S3_c5 | 0.30–0.36 | no (rho 0.36±0.09) | no | no | no | no | none reproducible | 0.44 / 0.31 / 0.26 vs 0.38 |
| S3_c10 | 0.12–0.15 | no (rho 0.65±0.05) | – | – | – | – | none reproducible | 0.54 / 0.54 / 0.54 vs 0.52 |
| S3_c20 | 0.05–0.08 | no (rho 0.87±0.03) | no | no | yes | no | SAGD_res (10.7, 0.0633) | 0.64 / 0.64 / 0.62 vs 0.63 |
| S4_c3 | 0.29–0.55 | no (rho 0.08±0.05) | – | – | – | – | none reproducible | 0.49 / 0.26 / 0.09 vs 0.27 |
| S4_c5 | 0.23–0.30 | no (rho 0.08±0.03) | no | no | no | no | none reproducible | 0.54 / 0.16 / 0.11 vs 0.38 |
| S4_c10 | 0.10–0.14 | no (rho 0.11±0.14) | – | – | – | – | none reproducible | 0.67 / 0.42 / 0.29 vs 0.52 |
| S4_c20 | 0.05–0.08 | no (rho 0.12±0.15) | no | no | no | no | none reproducible | 0.75 / 0.57 / 0.52 vs 0.63 |


## The five answers

**1. Regime boundary.** Pooled over every graph in S1–S4 (2,221 graphs):
- **CTD ≈ degree ($\delta_{\lim}<0.1$):**
  - all graphs with $\lambda_2(L_{\mathrm{sym}})>0.5$, and 95 % of those with Prop. 5 factor $<0.5$;
  - in $0.3<\lambda_2<0.5$ only 33–45 % do, because there $\delta_{\lim}\approx1.1/\bar d$ (IQR 1.04–1.23).
- **CTD dominated by structure ($\delta_{\lim}>1$):** ≥ 92 % of graphs with $\lambda_2<0.01$, and 96 % with Prop. 5 factor $>100$.

*Rule of thumb:* the CTD is a degree statistic to within ~10 % once $\lambda_2\gtrsim0.5$ and $\bar d\gtrsim11$. It carries structure when $\lambda_2\lesssim10^{-2}$, i.e. when there are bottlenecks, lattices or near-disconnection. In between, $0.01<\lambda_2<0.3$, $\delta_{\lim}$ is 0.1–0.6.

**2. Is SAGD ever structural without SGD or NetLSD matching or beating it?** **None.** SAGD is never structural in S5, by the spec's criterion or by the ordering statistics. Wherever a structural signal exists (WS rewiring, and the near-disconnected SBM), SGD, SAGD$_{\mathrm{res}}$ or NetLSD carry it. In WS, SAGD's ordering partly survives rewiring (real–twin $\rho=0.51$), so its signal is partly degree.

**3. Is SAGD$_{\mathrm{res}}$ better than SAGD?** Yes, as a structural detector. It is structural in WS (amplitude 21 vs 6, $\hat p$ reproducible to about 2 grid steps, and it loses its ordering under rewiring). It is the only detector with a reproducible SBM change point ($c=20$). In S3 it orders ε while SAGD does not. It still does not reach KS: what it detects is near-disconnection.

**4. SBM: where do CTD methods stop seeing the blocks?**
- **Detectors:** as distance-based change-point detectors, they never locate KS. Their only reproducible signal is at $\varepsilon\approx0.02$–$0.06$ ($c_{\mathrm{out}}\lesssim1$), at or below $\varepsilon_{\mathrm{vL}}$, for $c\ge10$.
- **CTD embedding as a recovery method:**
  - $c=3$: 0.09, below $\varepsilon_{\mathrm{vL}}=0.20$;
  - $c=5$: 0.26, between $\varepsilon_{\mathrm{vL}}=0.11$ and $\varepsilon_{\mathrm{KS}}=0.38$;
  - $c\ge10$: matches Bethe-Hessian at KS (0.54 and 0.62 vs 0.52 and 0.63).
- **Degree heterogeneity widens the gap:** BH − CTD embedding is 0.23–0.43 in the DCSBM, against 0–0.23 in the homogeneous SBM.

**5. Did the S1 controls behave?** Yes:
- the tree identity is exact ($7.5\times10^{-13}$);
- $\delta_{\lim}$ is large on barbell, grid, ring and 2D RGG (2.2–18), and on the tree (28);
- it is small on ER (0.054).

BA and 10-regular give 0.11–0.12, small but not ≈ 0, because their mean degree is 10.


## Decisions (differences from the spec, and why)

1. **SAGD normalisation.** The repo has no `log(c/c̄)` option. What SAGD runs use (`scripts/run/run_gaussian_model.sh`) is `normalize(·, "log_scale_and_shift", clipping=True)`: 5/95 % clip, `log1p`, min–max. That is the default here, called through the repo's `lib.stats.normalize`. `c/c̄` (`norm_wrt_avg_ctd`), `log(c/c̄)` and min–max are computed for every graph and compared in S6.
2. **SAGD_res** uses the raw relative excess $c/c^{\lim}-1$. It can be negative, so log normalisations do not apply, and it is already scale-free.
3. **Wasserstein distances** for SAGD, SAGD_lim, SAGD_res and DEG are computed on a fixed grid of 2000 order statistics per distribution, as the spec allows. SGD uses exact W1.
4. **SGD on different LCCs.** The spec's rule (SGD on the subgraph induced by the intersection of the LCCs) is unusable for sparse independent sweeps. At c = 3 the intersection of 40 LCCs is about 8 % of the nodes, the induced subgraph is badly disconnected, and the random-walk eigenvectors are undefined (zero degrees). Shrinking it to a connected common set collapsed it to one node. SGD therefore uses each graph's own LCC, with exact W1 between columns of unequal length and r up to min(N, N′) − 1. This is the thesis definition (`fun.spectral_distance` / `cdf_dist` allow N ≠ N′). It reduces to the spec's formula when N = N′, and S0 checks it against scipy.
5. **SGD matrices are stored in float32** (memory). The effect on SGD is about 1e-9.
6. **Foote novelty on a distance matrix:** the score at a boundary is the cross-block weighted mean distance minus the mean of the two within-block means, with a Gaussian taper (σ = w/2) and truncated blocks. Each side needs at least 2 points: a 1-point block has no within-block distances, and the first version produced spurious maxima at both ends. So rule B cannot place a change in the first or last interval. Rule A can, and it is reported alongside.
7. **Amplitude** is max(novelty)/median(|novelty|). The spec's max/median is undefined because a distance-based novelty has median ≈ 0.
8. **Rule A on log grids** uses Δlog p, and its location is the geometric midpoint.
9. **S5 classification.** The seed s.d. in the shift criterion is floored at half a grid step. The twin sweep has 10 points (every 4th), and the real sweep is restricted to the same 10 points. Two criterion-free statistics are added: ρ(D, |Δθ|) for the real and twin sweeps, and ρ(D_real, D_twin). Without them the SBM verdicts would compare noise with noise.
10. **"best detector"** requires a reproducible change point (see above). Without that filter, SGD has the largest amplitude everywhere, because its novelty is spiky even where θ̂ is random.
11. **Prop. 5** was checked against arXiv:1003.1266v2, Prop. 5, eq. (2) (§4.2; proof §6.1). λ₂ is the second-largest eigenvalue of P, so 1 − λ₂(P) = λ₂(L_sym). The bound factor used is (1/d_min)(1/λ₂ + 2), since w_max = 1.
12. **Recovery overlap** is computed on each graph's LCC. The Bethe-Hessian uses r = √(mean degree of the LCC).
13. **Seeds:** graph seeds are crc32 hashes of (family, n, c or k, seed, grid index). The DCSBM θ seed depends on (n, c, seed) only, so θ is fixed along the sweep. Twin seeds are fixed per (setting, seed, grid point).
14. **Optional thesis WS figure:** not re-done here. It was reproduced earlier in `~/ctd-limit-analysis`.

## Runtime per stage

roos is shared (load ≈ 64 from other users), so 6–8 workers with 2 BLAS threads each were used.

| stage | wall time | workers |
|---|---|---|
| s0 | 0.2 min | 8 |
| s1 | 0.0 min | 8 |
| s3 | 5.3 min | 6 |
| s2 | 0.5 min | 6 |
| s5 | 1.0 min | 6 |
| s4 | 5.8 min | 6 |
| s5b | 1.1 min | 6 |
| s6 | 7.9 min | 6 |

`cp` re-derives all change points from the cached distance matrices in a few seconds. The per-graph cost of one dense eigh plus every per-graph object is 0.3 s, 1.4 s and 8 s at n = 1000, 2000 and 4000. No grid points were dropped.

## Unexpected findings

- **WS degrees are not fixed.** The degree CV reaches 0.29 (k = 6). DEG has its own change point at p ≈ 0.3, and NetLSD tracks DEG almost perfectly (ρ = 0.99). The S5 twins show this is a shared monotone trend in p, not causation: NetLSD loses its ordering under rewiring.
- **The earliest WS change point is at p ~ 2–4 × 10⁻⁴**, about one rewired edge in n k/2 = 5000. SGD and SAGD_res fire there: the first shortcut collapses the ring's long commute times, and for SGD it also breaks the degenerate lattice spectrum (eigenvector basis choice). SAGD's θ̂ in WS drifts like 1/n (S6).
- **No distance-based detector, CTD or not, has a reproducible change point at the Kesten–Stigum threshold.** Change-point detection on 40-point sweeps is much weaker than direct recovery: Bethe-Hessian reaches KS, and the CTD embedding does too at c ≥ 10.
- **The literal Foote rule has an edge artefact** (one-point blocks), fixed as described in Decisions 6.
