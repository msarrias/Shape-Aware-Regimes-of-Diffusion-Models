T = {}

T["DATASETS"] = r"""
There are six datasets and nine graphs, all built with seed 0 by `experiments/datasets/graph_datasets.py`.
- **ER:** $N=1000$, $p=20/999$.
- **ring:** Watts–Strogatz with $k=10$, $p=0$.
- **SBM:** two blocks of 500, mean degree 10, $c_{\mathrm{in}}/c_{\mathrm{out}}=20$, so $c_{\mathrm{in}}=19.05$ and $c_{\mathrm{out}}=0.95$.
- **gauss3d:** 500 points from $\mathcal N(0,I_3)$.
- **iris:** the 150 Iris points, standardised.
- **mixture:** the thesis's 5-Gaussian mixture ($d=10^4$, $n=500$).

Each point cloud gets two graphs:
- `thesis`: the Chapter 4 construction from `ctdlimit.isaac`;
- `knn10`: symmetric kNN with $k=10$, unweighted, largest component.

Every graph is restricted to its largest connected component. Only `mixture/knn10` loses nodes: $k=10$ never links the five clusters, so 117 of 500 points (one cluster) remain.
"""

T["RESULT"] = r"""
**Degree-dominated** (degree term ≥ 0.89 of the mean CTD, median $|R/D|\le0.13$):
- ER: $\bar D/\bar c=0.95$, median $|R/D|=0.054$;
- `mixture/knn10`: 0.96 and 0.052, but this is a single cluster;
- SBM: 0.89 and 0.13. Despite the 20:1 ratio, its $\lambda_2=0.079$ is not a bottleneck, and the outlier mode carries only 0.009 of $\bar c$.

**Correction-dominated, almost entirely through the outlier modes:**
- `iris/thesis`: $\bar D/\bar c=0.008$, $\bar R^{\mathrm{out}}/\bar c=0.99$, $\lambda_2=10^{-5}$;
- `mixture/thesis`: 0.023, 0.98 and median $|R/D|=52$;
- ring: 0.063 and 0.89, median $|R/D|=17$;
- `iris/knn10`: 0.31 and 0.70.

**Mixed: `gauss3d`.**
- `knn10`: degree share 0.75, outlier 0.10, bulk 0.15.
- `thesis`: the mean is degree-dominated (0.95), but median $|R/D|=1.4$. A few nodes attached by tiny-weight bridges (minimum degree $6\times10^{-5}$) have enormous $D_{ij}$ and dominate the mean, so the shares of the *mean* CTD hide a large typical correction.

The bulk share is small everywhere (≤ 0.15). In `iris/knn10` it is slightly negative (−0.007).
"""

T["DECISIONS"] = r"""
1. **Thesis construction.** It is imported from `~/ctd-limit-analysis/scripts/lib/ctdlimit/isaac.py` (the reproduction code, not under git) via `sys.path`, not copied.
   - Its connectivity rule is "at most 5 components", followed by closest-pair bridging.
   - $\sigma^*$ is the median mutual-kNN edge length before bridging.
   - Bridging edges are identified as edges with mutual rank $>k^*$, and are stored in each graph's metadata.
2. **Iris is standardised, as this task specifies.** The thesis used raw Iris, so $k^*=9$ and $\sigma^*=0.44$ here, not the thesis's 12 and 0.374. The setosa block is still attached by bridges.
3. **SBM parameters.** $p_{\mathrm{in}}=c_{\mathrm{in}}/N$ and $p_{\mathrm{out}}=c_{\mathrm{out}}/N$, with $(c_{\mathrm{in}}+c_{\mathrm{out}})/2=10$. It is the networkx SBM with seed 0, and it is connected.
4. **ER** is `fast_gnp_random_graph(1000, 20/999)`; it is connected.
5. **`knn10`** is symmetric ("or") kNN, unweighted, restricted to the largest component. `mixture/knn10` keeps 117 nodes.
6. **The mixture** uses the thesis generator with `default_rng(0)`; its labels are the component indices. Its $10^4$-D coordinates are not stored in the `.npz`, but `load_dataset` regenerates them.
7. **Outlier modes.** $m$ is the largest gap among $\lambda_2..\lambda_{21}$, i.e. $m=\arg\max_a(\lambda_{a+1}-\lambda_a)-1$ for $a=2..20$.
8. **Checks.** $c$ is computed as $\mathrm{vol}\sum_{\alpha\ge2}\Delta^2/\lambda$, independently of $D$ and $R$, and is also checked against the pseudoinverse of the unnormalised Laplacian.
9. **Pairs.** All graphs have $N\le2000$, so every pair $i<j$ is used. The 20,000-pair sampling (seed 0) is implemented but not triggered. The scatter plots show 20,000 randomly chosen pairs per graph.
10. **Mean shares are weighted by large distances.** They are shares of the mean CTD, as specified, so pairs with very large $c$ (low-degree or bridged nodes) dominate them. Median $|R/D|$ is the typical-pair view.
11. **Data plots.** The 4-D (Iris) and $10^4$-D (mixture) clouds are shown in their first two principal components. ER and SBM use a spring layout (seed 0), and the ring a circular layout.
"""
