"""Verdict markdown for simulated_graphs.ipynb, written after reading the executed results."""
V = {}

V["S0"] = r"""
**Verdict (S0): all checks pass.**

| check | result |
|---|---|
| CTD via $L_{\mathrm{sym}}$ vs via $L^+$ | rel. error $1.8\times10^{-14}$ |
| mean CTD vs Kirchhoff formula | equal to 15 digits |
| SGD(G,G) | 0 |
| SGD symmetry | exact |
| SGD under node permutation | $2\times10^{-14}$ |
| CTD-scaled eigenvectors vs plain random-walk eigenvectors | identical SGD ($7\times10^{-18}$) |
| unequal-$N$ SGD vs scipy | exact |
| $W_1$ via sorted arrays vs scipy | exact |
| KS algebra | $\varepsilon_{\mathrm{KS}}=0.268, 0.382, 0.519, 0.635$ for $c=3,5,10,20$ |

**Precision note.** SGD matrices are stored in float32 in the sweeps. This changes SGD by about $10^{-9}$, against SGD values of order $10^{-2}$.

**Cost of one `summarise`** (2 threads): 0.3 s at $n=1000$, 1.4 s at $n=2000$, 8 s at $n=4000$. No grid reduction was needed.
"""

V["S1"] = r"""
**Verdict (S1): the controls behave as expected, with one nuance.**
- **Tree identity** $c_{ij}=2|E|\,\mathrm{SPD}_{ij}$ holds to $7.5\times10^{-13}$.
- **Large $\delta_{\lim}$** where $\lambda_2\le2.5\times10^{-3}$: tree (28), barbell (18), ring (17), 2D grid (2.3) and 2D RGG (2.2). There the CTD tracks shortest paths (Pearson 0.71–1.00).
- **Small $\delta_{\lim}$** where $\lambda_2\ge0.4$: ER (0.054), BA (0.11) and 10-regular (0.12). There $\mathrm{corr}(c,c^{\lim})\ge0.997$ wherever degrees vary.
- **The nuance:** only ER, with mean degree 20, is "near 0". BA and the regular graph sit at about $0.11$–$0.12$ because their mean degree is only 10 (see the pooled relation $\delta_{\lim}\approx1.1/\bar d$ below).
- **5-D RGG** at matched mean degree is closer to the limit than the 2-D one (0.36 vs 2.2), as predicted, but not in the limit regime.
"""

V["S3"] = r"""
**Verdict (S3, homogeneous SBM).**

*Recovery.* The empirical thresholds (largest ε with overlap > 0.1) for Bethe-Hessian, Laplacian and CTD embedding, against KS:

| c | BH | Laplacian | CTD embedding | $\varepsilon_{\mathrm{KS}}$ | $\varepsilon_{\mathrm{vL}}$ |
|---|---|---|---|---|---|
| 3 | 0.31 | 0.19 | 0.09 | 0.27 | 0.20 |
| 5 | 0.44 | 0.31 | 0.26 | 0.38 | 0.11 |
| 10 | 0.54 | 0.54 | 0.54 | 0.52 | 0.05 |
| 20 | 0.64 | 0.64 | 0.62 | 0.63 | 0.03 |

Bethe-Hessian reaches KS at every $c$. Values slightly above KS are the finite-$n$ tail of the 0.1-overlap rule. The CTD embedding reaches KS only for $c\ge10$. At $c=5$ it stops between $\varepsilon_{\mathrm{vL}}$ and $\varepsilon_{\mathrm{KS}}$, and at $c=3$ it stops below $\varepsilon_{\mathrm{vL}}$.

*Detectors.* No distance-based detector has a reproducible change point near KS: the rule-B3 seed s.d. is 8–16 grid steps for every detector at every $c$. The one exception is SAGD$_{\mathrm{res}}$ at $c=20$ ($\hat\varepsilon=0.063$, s.d. 0.8 steps). Rule A puts SAGD$_{\mathrm{res}}$ at the first interval ($\varepsilon\approx0.02$) for $c\ge10$. That is the near-disconnected regime $c_{\mathrm{out}}\lesssim1$, i.e. around or below $\varepsilon_{\mathrm{vL}}$, not KS.

SAGD resembles SAGD$_{\lim}$ more and more as $c$ grows: $\rho = 0.27, 0.36, 0.65, 0.87$ for $c=3,5,10,20$.
"""

V["S2"] = r"""
**Verdict (S2, Watts–Strogatz).** $\delta_{\lim}$ never falls below 0.1 for $k=6$ (minimum 0.24) or $k=10$ (minimum 0.12). For $k=20$ it does so from $p\approx0.31$.

**Degrees are not constant along the sweep.** The degree CV rises from 0 to 0.29 ($k=6$), 0.22 ($k=10$) and 0.16 ($k=20$). So this sweep does not test structure "at fixed degree".

**Change points (rule B3).** All detectors except DEG fire before the $\delta<0.1$ point:

| detector | $\hat p$ | seed s.d. (grid steps) | what it marks |
|---|---|---|---|
| SGD | $2$–$4\times10^{-4}$ | ≤ 2 | the first one or two shortcuts. At $p=10^{-4}$ the lattice's degenerate spectrum breaks |
| SAGD$_{\mathrm{res}}$ | $5\times10^{-4}$–$10^{-3}$ | 2.4–4 | the first shortcuts |
| SAGD$_{\lim}$ | $2$–$8\times10^{-3}$ | ≤ 0.6 | the onset of degree heterogeneity |
| SAGD | $7\times10^{-4}$, $7\times10^{-3}$, $5\times10^{-2}$ for $k=6,10,20$ | 1.3–6 | – |
| NetLSD | $0.12$–$0.15$ | – | – |
| DEG | $0.30$–$0.38$ | – | – |

**Correlation with DEG.** NetLSD correlates with DEG at $\rho=0.99$, SAGD at 0.32/0.58/0.86, and SGD and SAGD$_{\mathrm{res}}$ at ≤ 0.35. The S5 twins show that the NetLSD–DEG correlation is a shared monotone trend in $p$, not causation.
"""

V["S5"] = r"""
**Verdict (S5).** Using the spec's criterion (amplitude ratio ≥ 2 or a $\hat\theta$ shift > 3 seed s.d.):
- **WS $k=10$:** SAGD$_{\mathrm{res}}$, SGD and NetLSD are structural. SAGD is not: its twin sweep even has a larger amplitude, 18.8 vs 2.5.
- **SBM and DCSBM:** nothing qualifies except SGD at S3 $c=20$, which is borderline (shift 2.4 steps). There is no reproducible change point to lose there.

**The added ordering statistics.**
- **WS $k=10$:**
  - SAGD orders the real sweep ($\rho=0.89$), and still orders the twin sweep ($\rho=0.60$; real–twin $\rho=0.51$). So it is partly degree-driven.
  - SGD (0.76 → 0.24), SAGD$_{\mathrm{res}}$ (0.82 → 0.56) and NetLSD (0.68 → −0.03) lose much more of their ordering under rewiring.
- **S3:**
  - SAGD does not order ε at all ($\rho=-0.10$ and $0.01$ at $c=5,20$). Its real and twin matrices agree ($\rho=0.56$ and $0.94$), so SAGD there responds to degree-sequence noise.
  - SAGD$_{\mathrm{res}}$ (0.30 vs 0.03 for twins at $c=20$) and NetLSD (0.25 vs 0.03) have a weak, structural ordering.
- **S4 $c=20$:** SAGD's real and twin matrices agree ($\rho=0.91$): degree-driven.
"""

V["S4"] = r"""
**Verdict (S4, degree-corrected SBM).** **Degree heterogeneity clearly widens the gap.**

| c | BH | Laplacian | CTD embedding |
|---|---|---|---|
| 3 | 0.49 | 0.26 | 0.09 |
| 5 | 0.54 | 0.16 | 0.11 |
| 10 | 0.67 | 0.42 | 0.29 |
| 20 | 0.75 | 0.57 | 0.52 |

- **Gap to BH.** The gap between BH and the CTD embedding is 0.23–0.43 in ε, against 0–0.23 in S3. The gap to the Laplacian is 0.18–0.38, against 0–0.13. Bethe-Hessian even recovers beyond the homogeneous KS value.
- **Does SAGD track DEG?** No: $\rho(D_{\mathtt{SAGD}},D_{\mathtt{DEG}})=0.08$–$0.12$. Because $\theta$ is fixed along the sweep, the degree sequence barely changes with ε, so DEG carries only noise. Even so, SAGD's real and twin matrices agree ($\rho=0.91$ at $c=20$): SAGD responds to the degree sequence, not to the blocks.
- **Change points.** No detector has a reproducible change point under rule B3. Rule A places SAGD$_{\mathrm{res}}$ at the first interval for $c=20$.
"""

V["S6"] = r"""
**Verdict (S6): the verdicts of S2–S5 do not change.**

**SBM, $c=10$, varying $n$ (500–4000).**
- Recovery thresholds converge towards KS: BH 0.65 → 0.52 against KS 0.52; CTD embedding 0.59 → 0.49.
- No detector acquires a reproducible change point.
- $\rho(D_{\mathtt{SAGD}},D_{\mathtt{SAGD_{lim}}})$ falls with $n$ (0.81, 0.77, 0.65, 0.53).

**WS, $k=10$, varying $n$.**
- SGD and SAGD$_{\mathrm{res}}$ keep firing at $p\sim10^{-4}$–$10^{-3}$, the first shortcuts.
- SAGD's $\hat p$ drifts to smaller $p$ with $n$ ($0.05\to0.007\to0.001$), and its correlation with DEG falls (0.81 → 0.58 → 0.22). Its "change point" is the first-shortcut effect, whose $p$ scales like $1/n$.

**Normalisations.**
- In WS, min–max makes SAGD *more* degree-like ($\rho$ with DEG 0.73; $\hat p=0.25$, next to DEG's 0.30). $c/\bar c$ and $\log(c/\bar c)$ make it less degree-like (0.21, 0.19).
- In S3 at $c=20$, every normalisation gives $\rho\ge0.87$ with its SAGD$_{\lim}$; $c/\bar c$, $\log$ and min–max give 0.97–0.99.
- In S4, every normalisation gives $\rho\le0.35$ with DEG.
- No normalisation produces a reproducible change point in the SBM sweeps.
"""

V["ANSWERS"] = r"""
## Answers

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
"""
