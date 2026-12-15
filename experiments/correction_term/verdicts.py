"""Markdown verdict cells of correction_term.ipynb.  Every number here is printed by a code cell of the notebook."""

V = {}

V["SUMMARY"] = r"""
**Bottom line.** The Chapter 4 kNN graphs are not in the regime of §0:
- Iris: $N\lambda_2=6\times10^{-5}$ and $\bar D/\bar c=10^{-4}$;
- the 5-Gaussian mixture: $N\lambda_2\approx0.05$ and $\bar D/\bar c\approx0.02$.

On these two sets the commute-time distance is almost entirely the correction $R$. Within $R$, it is almost entirely the outlier modes ($\bar R^{\mathrm{out}}/\bar R\approx1.00$). Those modes are the class/cluster components, joined by 4–5 closest-pair bridging edges.

Only $\mathcal N(0,I_3)$, the repo's AdaptiveKNN graphs on N(0, I₃) and on the mixture, and the Watts–Strogatz reference have a sizeable degree term ($\bar D/\bar c\approx0.75$–$0.9$). AdaptiveKNN on Iris is again bridge-dominated ($\bar D/\bar c=0.06$).

The $1/k_{\mathrm{eff}}$ law (H1) holds cleanly only once the structure is destroyed. On degree-preserving rewired twins, $\mathrm{median}|r|=1.51\,k_{\mathrm{eff}}^{-1.13}$ ($R^2=0.999$), i.e. $\mathrm{median}|r|\cdot k_{\mathrm{eff}}=0.96$. That is the simulated-graph law.

H2 holds:
- the degree term and the bulk correction carry no class signal (AUC 0.46–0.53 and 0.44–0.62);
- the outlier part carries all of it (AUC 0.92–1.00);
- rewiring removes it (twin AUC 0.49–0.50).

H3 holds for the size: removing the bridging edges cuts median $|r|$ from 56 to 0.02 in the mixture. The outlier modes are nevertheless the class components, not modes localised on the bridges.

The verdict table follows (medians, with [min–max] over graphs; the per-sweep-value version is `figures/per_graph_table.csv`, shown in C4).
"""

V["ANSWERS"] = r"""
**1. H1: does the relative correction scale like $1/k_{\mathrm{eff}}$?** Only on graphs without bottlenecks.
- **Pooled thesis kNN graphs:** median $|r|$ runs from 0.25 to 91, and the pooled log–log slope against $1/k_{\mathrm{eff}}$ is **negative** ($-2.2$, $R^2=0.74$). The mixture has the largest $k_{\mathrm{eff}}$ (33–59) and also the largest $|r|$ (48–91), which grows with $k$ because $R^{\mathrm{out}}\propto$ vol / bridge weight.
- **Within a set:** the slope is 1.6 (Iris, $R^2=0.995$) and 1.4 (N(0, I₃), $R^2=0.996$). For the mixture it is $-1.0$.
- **Bulk part alone:** it scales more steeply than $1/k_{\mathrm{eff}}$ (slopes 1.6–2.4). Its constant varies eightfold between sets: $k_{\mathrm{eff}}\cdot\mathrm{median}|R^{\mathrm{bulk}}/D|=0.38$ in the mixture, whose ~100-node clusters are nearly complete at $k\approx50$, and 2.9 in N(0, I₃).
- **Rewired twins:** H1 holds, with slope 1.13, constant 1.51, $R^2=0.999$ and $\mathrm{median}|r|\cdot k_{\mathrm{eff}}=0.96$ [0.91–1.17]. This matches the simulated $1.1/\bar d$ law once $\bar d$ is read as $k_{\mathrm{eff}}$. With weighted $\bar d$ the constant is 0.58.
- **Watts–Strogatz with $p\ge0.5$:** $\mathrm{median}|r|\cdot\bar d=1.46$.
- **The mechanism is confirmed:**
  - every pair with $R<0$ is an edge (the $t=1$ term);
  - 90 % of the bulk correction is recovered within 2–15 random-walk steps, while the outlier part is not recovered within 50 steps (except WS, 10);
  - the bulk width is $s=0.99/\sqrt{k_{\mathrm{eff}}}$ [0.96–1.09].

**2. H2: outlier modes or bulk?** On the labelled sets it is the outlier modes.
- **Outlier share of the mean $R$ (by $N\lambda_2$):**
  - Iris and the mixture ($N\lambda_2<0.1$): 1.00, and 1.00 of the variance;
  - AdaptiveKNN: 0.69 (0.94 of the variance);
  - N(0, I₃) ($N\lambda_2\approx10$): 0.33 (0.10);
  - WS: 0.13 (0.25).
- **Class signal sits in the outlier part:** AUC 0.92–1.00, against 0.46–0.53 for $D$ and 0.44–0.62 (median 0.45–0.52) for $R^{\mathrm{bulk}}$. This does not depend on $m$: with $m=n_{\mathrm{classes}}-1$ or $m=10$ the AUCs are 0.92–1.00 and 0.45–0.53. The bulk behaves like degree-scale noise.
- **Rewiring removes the signal:** $R^{\mathrm{out}}$'s AUC drops to 0.50, the $r$ distribution moves by $W_1$ = 58 (mixture) and $1.4\times10^4$ (Iris), against a twin-to-twin spread of $\le0.007$, and median $|r|$ falls to the $1/k_{\mathrm{eff}}$ level.

**3. H3: how much does construction matter?** It sets the size; the data decide which pairs carry it.
- **Removing the bridging edges** (largest component only) raises $\lambda_2$ by a median factor $6\times10^3$. Median $|r|$ changes by:
  - ×0.0004 in the mixture (56 → 0.021, i.e. $0.71/k_{\mathrm{eff}}$);
  - ×0.41 in Iris;
  - ×1.0 in N(0, I₃), whose bridges attach singletons that few pairs involve.
- **Doubling the bridge weights** doubles $\lambda_2$ (×1.94) and halves median $|r|$ in the mixture (×0.51), where 80 % of pairs cross a bridge. It leaves median $|r|$ unchanged in Iris and N(0, I₃) (×1.00), where the median pair does not cross one.
- **Within sweeps,** median $|r|$ follows $N\lambda_2$ in N(0, I₃) and the mixture (Spearman −0.69 to −0.99), but not in Iris's $k$-sweep (+1.0), where median $|r|$ is a within-component statistic. It follows $k_{\mathrm{eff}}$ in Iris and N(0, I₃) (−0.84 to −1.0) but not in the mixture (+0.99 and +0.11). $d_{\min}$ is inconsistent (+0.26 to −1.0).
- **Dropping the Gaussian weights** multiplies median $|r|$ by 0.39 in the mixture and by 0.85–0.89 elsewhere (medians), and sets $k_{\mathrm{eff}}/\bar d$ from 1.3–1.6 to 1.
- **The repo's AdaptiveKNN construction on the same mixture data** gives median $|r|=0.28$ instead of 53.
- **The outlier modes are not localised on bridges:**
  - their IPR is only 2.9–4.5× the delocalised value;
  - bridge-incident nodes hold 0.3–0.8× their node share of the mass;
  - each graph has an outlier mode whose class $\eta^2$ is ≈1.00.

  So they are the class components. Their size, however, is set by single bridge weights: in Iris the setosa block hangs on one bridge of weight $6.7\times10^{-5}$.

**4. SAGD (C5).** For Iris and the mixture, the thesis's SAGD is driven by the bridge/outlier term, not by the degree term.
- **Repo normalisation, SAGD($c$) vs SAGD($D+R^{\mathrm{out}}$):** ρ = 0.99–1.00 for Iris and the mixture, so SAGD on $D+R^{\mathrm{out}}$ gives the same conclusions.
- **Repo normalisation, SAGD($c$) vs SAGD($D$):**
  - $k$-sweeps: 0.40 (Iris), 0.76–0.83 (mixture), 0.60–0.79 (N(0, I₃));
  - Iris $\sigma$-sweep: 0.71;
  - WS: 0.74–0.79;
  - **above 0.9 only in the $\sigma$-sweeps of N(0, I₃) (0.92–0.98) and the mixture (0.99–1.00).** In those sweeps every version also orders the sweep (ρ with $|\Delta\sigma|$ 0.82–1.00), and in the mixture the SAGD values are tiny (max 0.002). That agreement is shared ordering, not evidence that degrees drive SAGD.
- **Thesis normalisation ($c/\bar c$):** ρ(SAGD($c$), SAGD($D$)) exceeds 0.9 more often: mixture $k$ 0.95–0.97, WS 0.88–0.93, two of three N(0, I₃) $k$-sweeps.
- **SAGD on $r$:** it agrees with SAGD($c$) for Iris and the mixture (≥ 0.99) but not for N(0, I₃)'s $k$-sweeps (0.37–0.54) or WS (0.42–0.50). Those are the graphs where the bulk, i.e. the degree-scale noise, is a large part of $R$.

**5. What contradicts §0.**
- (i) The premise that our kNN graphs are "large, well-connected neighbourhood graphs" fails for Iris and the mixture. The CTD there is not close to its degree limit at all.
- (ii) On the real kNN graphs, the bulk correction scales more steeply than $1/k_{\mathrm{eff}}$ and has a set-dependent constant. The clean $1/k_{\mathrm{eff}}$ law with constant ≈1 holds only on rewired twins.
- (iii) In bridge-dominated graphs $|r|$ grows with $k$ (mixture: 48 to 91), the opposite of the $1/k$ intuition.
- (iv) "The bulk part is degree noise" is confirmed, as is the bulk width $s\approx1/\sqrt{k_{\mathrm{eff}}}$.
- (v) The degeneracy simulation and ResNet sets that §1 expects do not exist on this machine.
"""

V["INVENTORY"] = r"""
None of the kNN graphs themselves were cached by earlier runs; only results were. Every graph was therefore rebuilt from its data with the same construction code (`ctdlimit.isaac`, which reproduces the thesis's calibrated $k^*,\sigma^*$ for Iris exactly) and fixed seeds.

**Two of the three expected sets are absent:**
- the commute-time degeneracy simulation: no `ctd_degeneracy.py` exists anywhere in the home directory, in any repo's git history, or in any notebook;
- the ResNet-18/CIFAR-10 representations: there are no CIFAR data, checkpoints or activations.

**Excluded on purpose:** the kNN graphs of diffusion snapshots used in the earlier CTD-limit analysis (`~/ctd-limit-analysis/data/knn`, built from `Ws.jbl`), as instructed.

No graph exceeds $N=500$, so nothing was subsampled.
"""

V["C0"] = r"""
**C0 passes on every non-degenerate graph (466 of 475):**
- completeness identity: error $4\times10^{-15}$;
- $|D+R-c|/c\le1.5\times10^{-9}$;
- spectral identity: $3.6\times10^{-14}$;
- sparse-matvec expansion vs eigen-expansion: $6.9\times10^{-11}$ relative to $\max|R|$;
- 3-node path: $c_{13}=8$, $c_{12}=4$, $R_{12}=-2$, $R_{13}=0$ (to $4\times10^{-15}$);
- random tree: $c=2|E|\,\mathrm{SPD}$ to $7.7\times10^{-14}$.

**The repo CTD differs from ours by exactly its own regulariser.** `lib.distances.ctd_matrix` adds $10^{-10}$ to every eigenvalue, which biases $c$ by $\approx10^{-10}/\mu_2(L)$. The observed error divided by that bound has median 0.987. Only 167 of the 466 graphs meet $10^{-8}$; on near-disconnected N(0, I₃) graphs the bias reaches 19 %. Our $c$ agrees with the exact pseudoinverse wherever the latter is well conditioned. We report this and do not fix it.

**Nine Iris $\sigma$-sweep graphs ($\sigma\le0.31$) are numerically degenerate.** Their $\lambda_2<10^{-8}$ (bridge weights underflow), $D+R=c$ fails at $10^{-8}$ there, and the identity in check 1 fails at $2\times10^{-2}$. They are excluded from every fit and from C5, and listed above.
"""

V["C1"] = r"""
**C1: no single law fits the thesis kNN graphs; the $1/k_{\mathrm{eff}}$ law holds on their rewired twins.**
- **Pooled kNN fits** have negative slopes in all four predictors: $-2.2$ ($1/k_{\mathrm{eff}}$, $R^2=0.74$), $-2.3$ ($1/\bar d$), $-0.39$ ($1/d_{\min}$), $-4.7$ ($1/\sqrt{\bar d}$). They are driven by the mixture, where $|r|\approx50$–$90$ despite $k_{\mathrm{eff}}\approx35$–$59$.
- **Best predictor:** $1/k_{\mathrm{eff}}$ is best within Iris (slope 1.63, $R^2=0.995$) and N(0, I₃) (slope 1.38, $R^2=0.996$). $1/d_{\min}$ is worst everywhere ($R^2\le0.24$).
- **Rewired twins** (163 labelled graphs × 5): slope 1.13, $R^2=0.999$, $\mathrm{median}|r|\cdot k_{\mathrm{eff}}=0.96$. This is H1 with the simulated constant.
- **Bulk part alone:** slope 2.2 pooled ($R^2=0.92$), 1.6–2.4 within sets, i.e. steeper than $1/k_{\mathrm{eff}}$.
- **WS reference:** $k=6$ fixed, median $|r|$ = 0.24–11.6 along $p$, and $1.46/\bar d$ for $p\ge0.5$.
- **Degree share $\bar D/\bar c$:**
  - $10^{-4}$ (Iris);
  - 0.02 (mixture);
  - 0.06 (AdaptiveKNN on Iris);
  - 0.75–0.90 (AdaptiveKNN on N(0, I₃) and the mixture, N(0, I₃));
  - 0.79 (WS).
"""

V["C2"] = r"""
**C2: H2 is confirmed.**
- **Outlier share by $N\lambda_2$:**
  - $N\lambda_2\ll1$ (Iris $6\times10^{-5}$, mixture 0.05): $R$ is all outlier ($\bar R^{\mathrm{out}}/\bar R=1.00$, $\rho_m=0.98$–$1.0$);
  - $N\lambda_2\approx9$–$10$ (N(0, I₃), AdaptiveKNN): 0.33–0.69;
  - WS ($N\lambda_2\approx64$): 0.13.
- **Expansion (supports the H1 mechanism):**
  - $T=1$ recovers ~0 of $R$ overall: its term $-2w_{ij}/(d_id_j)$ only touches edges;
  - $T=2$ recovers 20–60 % where the bulk matters, and 36–95 % of the bulk part everywhere;
  - 90 % of the bulk is reached by $T=$ 2 (mixture), 6 (WS), 7 (Iris), 8 (AdaptiveKNN), 15 (N(0, I₃));
  - the outlier part is not reached within $T=50$ (WS: 10);
  - 26 N(0, I₃) graphs have $\lambda_{\max}>1.99$ (dangling dimers on tiny-weight bridges), so their expansion oscillates. The eigen values are used throughout, and the matvec sums agree with them.
- **Bulk width:** $s\sqrt{k_{\mathrm{eff}}}=0.99$ [0.96–1.09].
- **Signs:**
  - 0.7–7 % of pairs have $R<0$;
  - all of them are adjacent pairs (share 1.00 in every set, and no non-adjacent pair is negative);
  - 43–99 % of edges have $R<0$.
- **Sensitivity to $m$:** $m=1$ captures 0.05–0.35 of $\bar R$ except in Iris (1.0); $m=10$ captures 0.36–1.0.
"""

V["C3"] = r"""
**C3: the class signal is in $R^{\mathrm{out}}$, and it is structural.**
- **Degree term:** AUC($D$) = 0.46–0.53.
- **Bulk:** AUC($R^{\mathrm{bulk}}$) = 0.44–0.62, median 0.45–0.52.
- **Outlier part:** AUC($R^{\mathrm{out}}$) = 0.92–1.00, close to the Euclidean distance (0.94–1.00). It even beats $c$ in AdaptiveKNN on the mixture (1.00 vs 0.74), where the degree term dilutes $c$.
- **Rewired twins:** 84–91 % of attempted swaps accepted, weights permuted. All AUCs fall to 0.49–0.50. $W_1$ of the $r$ distributions, real against twin, is 0.22 (AdaptiveKNN mixture) up to $1.4\times10^4$ (Iris), against twin-to-twin spreads ≤ 0.007.
- **No component survives rewiring unchanged:** what the CTD adds beyond degrees is structural. The bulk is degree-scale noise ($1/k_{\mathrm{eff}}$-sized and class-blind).
"""

V["C4"] = r"""
**C4: construction sets the size of the correction.**
- **Sweeps.** Iris and the mixture stay bridge-dominated over the whole sweeps ($N\lambda_2<0.06$, $\bar R^{\mathrm{out}}/\bar R\ge0.997$), and their AUC($R^{\mathrm{out}}$) stays at 0.92–1.00.
- **The $\lambda_2$ jump that Prop. 5 predicts happens only in N(0, I₃).** In replicate 0, between $k=13$ and $14$ the tiny-weight bridges stop being the bottleneck. $N\lambda_2$ jumps from 1.9 to 15, and $\bar R^{\mathrm{out}}/\bar R$ falls from 0.99 to 0.30. Over the whole $k$-sweep, median $|r|$ falls from 0.94 to 0.25 in all three replicates, which have the same $|r|$ at $k=32$ (0.25–0.26).
- **In the mixture, $k$ never reaches the point where kNN edges cross clusters** (that would need $k\gtrsim100$, cluster size). The bridges stay, and $|r|$ grows with $k$.
- **Bridging:**
  - removing the bridging edges raises $\lambda_2$ by a median factor $6\times10^3$. Median $|r|$ changes by ×0.0004 in the mixture, ×0.41 in Iris and ×1.0 in N(0, I₃);
  - doubling them doubles $\lambda_2$ but moves median $|r|$ only where the median pair crosses a bridge (mixture ×0.51; Iris and N(0, I₃) ×1.00).
- **Localisation:** outlier modes have IPR ≈ 2.9–4.5/N (component-scale), and bridge-incident nodes carry 0.3–0.8× their node share of the mass.
- **Weighting:** unweighting multiplies median $|r|$ by 0.39 (mixture) and 0.85–0.89 (other sets), and sets $k_{\mathrm{eff}}/\bar d$ from 1.3–1.6 to 1.
"""

V["C5"] = r"""
**C5 (repo normalisation): SAGD($c$) ≈ SAGD($D$) holds only in the N(0, I₃) and mixture $\sigma$-sweeps (ρ = 0.92–1.00).** There every version orders the sweep identically. In the mixture the SAGD values are $\le0.002$, so the $\sigma$-sweep measures almost nothing.

| family | ρ(SAGD($c$), SAGD($D$)) | ρ(SAGD($c$), SAGD($D+R^{\mathrm{out}}$)) | ρ(SAGD($c$), SAGD($r$)) | SAGD ≈ SAGD($D$)? |
|---|---|---|---|---|
| Iris $k$ | 0.40 | 0.99 | 0.99 | **no**: carried by the bridge/outlier term |
| Iris $\sigma$ (17 non-degenerate) | 0.71 | 1.00 | 1.00 | **no**: same |
| mixture $k$ (3 datasets) | 0.76–0.83 | 1.00 | 1.00 | **no**: same |
| mixture $\sigma$ | 0.99–1.00 | 1.00 | 1.00 | **yes, but trivial** (shared ordering, SAGD ≤ 0.002) |
| N(0, I₃) $k$ | 0.60–0.79 | 0.34–0.81 | 0.37–0.54 | **no**: none of the three versions agrees with SAGD($c$) |
| N(0, I₃) $\sigma$ | 0.92–0.98 | 0.84–0.95 | 0.92–0.97 | **yes** |
| WS $p$ (reference) | 0.74–0.79 | 0.69–0.82 | 0.42–0.50 | **no** |

**Thesis normalisation $c/\bar c$:** ρ(SAGD($c$), SAGD($D$)) is higher in the mixture $k$-sweeps (0.95–0.97), WS (0.88–0.93) and two of three N(0, I₃) $k$-sweeps (0.95, 0.99). With that normalisation, SAGD on the mixture $k$-sweep would look degree-driven. Under the repo normalisation it does not.
"""

V["DECISIONS"] = r"""
1. **Repository.** This repo (`Shape-Aware-Regimes-of-Diffusion-Models`) is the only git repo with a kNN construction. The Chapter 4 construction used for the thesis experiments lives in `~/ctd-limit-analysis/scripts/lib/ctdlimit/isaac.py` (not under git). It is imported by path, not copied, and `correction.thesis_knn` asserts that its $W$ equals `isaac.build_graph`'s. Branch `exp/correction-term` starts from `main`; the unmerged `exp/simulated-graphs` is not a dependency.
2. **The repo's own construction differs from the spec.** `lib.adaptive_knn.AdaptiveKNNGraph` uses symmetric (not mutual) kNN, raises $k$ until connected, refines sub-islands recursively, takes $\sigma$ as the median $k$-th-neighbour distance, floors weights at $10^{-6}$, and does no bridging. The thesis sweeps were run with the mutual construction, so that is the main one. AdaptiveKNN is run on the same data as a construction variant (H3).
3. **Connectivity rule.** $k^*$ is the smallest $k\ge5$ with at most 5 mutual-kNN components, followed by closest-pair bridging. This is the rule that reproduces the thesis calibration; the literal "connected" rule does not (see `isaac_reproduction.ipynb`). $\sigma^*$ is the median mutual-kNN edge length.
4. **Reference values.** For N(0, I₃) and the mixture, $(k^*,\sigma^*)$ are the 500-dataset means of the reproduction, $(9, 0.426)$ and $(48, 140.5)$. The per-dataset $k^*$ (e.g. 11 for N(0, I₃) replicate 0) is recorded as `info_k_star_data`.
5. **Sweeps use fixed data.** Each sweep holds one dataset fixed (3 replicate datasets for N(0, I₃) and the mixture), instead of the thesis's fresh pair per sweep point. C5 needs SAGD matrices between graphs of one sweep. The $k$-sweep family includes the reference graph.
6. **Degenerate graphs.** A graph is numerically degenerate if $\lambda_2(L_{\mathrm{sym}})<10^{-8}$; below that, $D+R=c$ fails at $10^{-8}$. This affects 9 Iris graphs with $\sigma\le0.31$. They are kept in the inventory and excluded from fits, AUCs and C5.
7. **The C0 check against the repo CTD** allows for its $+10^{-10}$ eigenvalue regulariser. We report its error together with the bias bound $10^{-10}/\mu_2(L)$, and use the exact pseudoinverse as the second reference.
8. **Outlier modes.** $m^*$ is the largest gap in $\lambda_2..\lambda_{21}$. Sensitivity runs use $m\in\{1, n_{\mathrm{classes}}-1, 10\}$. For the variants and twins, $R^{\mathrm{out}}$ uses the original graph's $m^*$.
9. **Degree statistics.** $k_{\mathrm{eff}}$ is the mean of the per-node values, and $\bar d$ is the weighted mean degree. The simulated-graph law was derived on unweighted graphs, where the two coincide.
10. **Expansion summaries.** The recovered fraction is $\sum_{\mathrm{pairs}}R_T/\sum_{\mathrm{pairs}}R$ over the 2000-pair sample, separately for all/outlier/bulk. $T_{90}$ is the first $T$ at which this reaches 0.9.
11. **AUC orientation.** Between-class pairs are the positive class.
12. **Pair sample.** It is stratified 1000 within / 1000 between for labelled graphs, and uniform otherwise.
13. **Twins.** They are built for labelled graphs only (163 graphs), with `nx.connected_double_edge_swap(nswap = 10|E|)`, where nswap counts attempted swaps. The original weights are reassigned at random to the new edges. Each twin is evaluated at the same node pairs.
14. **SAGD in C5.**
    - It is $W_1$ between 2000-point quantile grids of the normalised condensed arrays.
    - Repo normalisation: 5/95 % clip, `log1p`, min–max. On $r$ this is $\log(c/D)$, defined because $r>-1$.
    - Thesis normalisation: $x/\bar x$, replaced by min–max on $r$, whose mean can be ≈0.
    - A constant array under min–max (D on a regular WS graph) is set to 0.
15. **Storage.** No full $N\times N$ arrays are stored: only summaries, 2000-point quantile grids and the 2000-pair sample. $R_T$ per pair is kept at $T\in\{1,2,3,5,10,20,50\}$, plus full aggregate curves.
16. **Hubness** is the skewness of the directed kNN in-degree at the $k$ used.
17. **Workers.** The machine is shared (load ≈ 60 on 64 cores, 50 users), so we used 6 workers.
"""

V["UNEXPECTED"] = r"""
- **The Iris graph is one near-zero bridge away from disconnected.** Before bridging it has components of 48 setosa, 99 versicolor + virginica and three singletons. The setosa block is attached by a single edge of weight $6.7\times10^{-5}$, so cross pairs have $|r|\approx3\times10^4$. Because 47 % of pairs cross it, the median $|r|$ (2.6) sits just inside the within-component pairs and is a fragile summary for Iris.
- **The repo's `ctd_matrix` is biased on near-disconnected weighted graphs.** The bias is $10^{-10}/\mu_2(L)$, up to 19 % relative error on N(0, I₃) graphs with small $\sigma$. That affects any SAGD computed from it on such graphs.
- **Small-$\sigma$ N(0, I₃) graphs have nodes of weighted degree down to $7\times10^{-9}$.** These are singletons bridged with underflowing weights. They also have $\lambda_{\max}>1.99$ (26 graphs), which makes the random-walk series oscillate.
- **The repo's AdaptiveKNN needs very large $k$ to connect** ($k=25$ on Iris, 83–114 on the mixture). Its graphs are far less bridge-dominated than the thesis construction: on the mixture, median $|r|$ is 0.28 against 53, and $N\lambda_2$ is 5 against 0.05.
- **In bridge-dominated graphs, median $|r|$ increases with $k$** (mixture: 48 → 91).
"""

V["UNFINISHED"] = r"""
**Unfinished or not applicable:**
- **Not run, data absent:** the commute-time degeneracy simulation (75 graphs) and the ResNet-18/CIFAR-10 representations.
- **Not applicable to unlabelled graphs** (N(0, I₃), WS): the C3 AUCs and twins.
- **Not applicable to WS:** the C4 bridging and weighting variants. WS graphs have no bridging and no weights.

Everything else in C0–C5 was run on all 475 graphs.
"""
