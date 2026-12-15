T = {}

T["DATASETS"] = r"""
There are eight datasets and eleven graphs, all built with seed 0 by `experiments/datasets/graph_datasets.py`.

**Simulated graphs** (5):
- **ER:** $N=1000$, $p=20/999$.
- **ring:** Watts–Strogatz with $k=10$, $p=0$.
- **WS_p0.01, WS_p0.1:** the same ring with each edge rewired with probability $p=0.01$ or $0.1$ (connected Watts–Strogatz).
- **SBM:** two blocks of 500, mean degree 10, $c_{\mathrm{in}}/c_{\mathrm{out}}=20$, so $c_{\mathrm{in}}=19.05$ and $c_{\mathrm{out}}=0.95$.

**Graphs built from data** (6):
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

**The Watts–Strogatz graphs move from the ring towards ER as $p$ grows.** The degree share goes 0.06 (ring) → 0.33 ($p=0.01$) → 0.67 ($p=0.1$) → 0.95 (ER). Median $|R/D|$ goes 17 → 2.1 → 0.49 → 0.054.
- At $p=0.01$ the outlier modes ($m=18$) carry 0.49 of $\bar c$.
- At $p=0.1$ the eigengap rule finds no clear gap ($m=1$), so the long-wavelength lattice modes count as bulk. This gives the largest bulk share of all graphs, 0.32.

**Correction-dominated, almost entirely through the outlier modes:**
- `iris/thesis`: $\bar D/\bar c=0.008$, $\bar R^{\mathrm{out}}/\bar c=0.99$, $\lambda_2=10^{-5}$;
- `mixture/thesis`: 0.023, 0.98 and median $|R/D|=52$;
- ring: 0.063 and 0.89, median $|R/D|=17$;
- `iris/knn10`: 0.31 and 0.70.

**Mixed: `gauss3d`.**
- `knn10`: degree share 0.75, outlier 0.10, bulk 0.15.
- `thesis`: the mean is degree-dominated (0.95), but median $|R/D|=1.4$. A few nodes attached by tiny-weight bridges (minimum degree $6\times10^{-5}$) have enormous $D_{ij}$ and dominate the mean, so the shares of the *mean* CTD hide a large typical correction.

Apart from the Watts–Strogatz graphs (0.18 and 0.32), the bulk share is small (≤ 0.15). In `iris/knn10` it is slightly negative (−0.007).
"""

T["DECISIONS"] = r"""
1. **Thesis construction.** It is imported from `~/ctd-limit-analysis/scripts/lib/ctdlimit/isaac.py` (the reproduction code, not under git) via `sys.path`, not copied.
   - Its connectivity rule is "at most 5 components", followed by closest-pair bridging.
   - $\sigma^*$ is the median mutual-kNN edge length before bridging.
   - Bridging edges are identified as edges with mutual rank $>k^*$, and are stored in each graph's metadata.
2. **Iris is standardised, as this task specifies.** The thesis used raw Iris, so $k^*=9$ and $\sigma^*=0.44$ here, not the thesis's 12 and 0.374. The setosa block is still attached by bridges.
3. **SBM parameters.** $p_{\mathrm{in}}=c_{\mathrm{in}}/N$ and $p_{\mathrm{out}}=c_{\mathrm{out}}/N$, with $(c_{\mathrm{in}}+c_{\mathrm{out}})/2=10$. It is the networkx SBM with seed 0, and it is connected.
4. **ER** is `fast_gnp_random_graph(1000, 20/999)`; it is connected.
   - **Watts–Strogatz.** I added $p=0.01$ and $p=0.1$ (with $k=10$ and $N=1000$, like the ring) as two points between the lattice and the random graph. They use `connected_watts_strogatz_graph` with seed 0.
5. **`knn10`** is symmetric ("or") kNN, unweighted, restricted to the largest component. `mixture/knn10` keeps 117 nodes.
6. **The mixture** uses the thesis generator with `default_rng(0)`; its labels are the component indices. Its $10^4$-D coordinates are not stored in the `.npz`, but `load_dataset` regenerates them.
7. **Outlier modes.** $m$ is the largest gap among $\lambda_2..\lambda_{21}$, i.e. $m=\arg\max_a(\lambda_{a+1}-\lambda_a)-1$ for $a=2..20$.
8. **Checks.** $c$ is computed as $\mathrm{vol}\sum_{\alpha\ge2}\Delta^2/\lambda$, independently of $D$ and $R$, and is also checked against the pseudoinverse of the unnormalised Laplacian.
9. **Pairs.** All graphs have $N\le2000$, so every pair $i<j$ is used. The 20,000-pair sampling (seed 0) is implemented but not triggered. The scatter plots show 20,000 randomly chosen pairs per graph.
10. **Mean shares are weighted by large distances.** They are shares of the mean CTD, as specified, so pairs with very large $c$ (low-degree or bridged nodes) dominate them. Median $|R/D|$ is the typical-pair view.
11. **Example figures.** There are two slide figures: `examples_simulated` (ER, Watts–Strogatz, SBM) and `examples_data` (gauss3d, Iris, mixture, each with its `thesis` graph). Each has one column per example, and three rows: the comparison setting, the graph, and the adjacency matrix.
    - **Layouts:** ER and SBM use a spring layout (seed 0); Watts–Strogatz a circle.
    - **Point clouds:** Iris and the mixture are shown in their first two principal components, gauss3d in $(x_1, x_2)$.
    - **Adjacency matrices of data graphs:** nodes are sorted by class, then by the first coordinate.
12. **Comparison settings are described here, not run.** These are the settings the later analyses will vary; only one example graph per setting is built in this notebook.
    - **Watts–Strogatz:** $p\in\{0.1,0.3,0.5,0.9\}$ at fixed $k$ is the thesis's setting, plus the lattice $p=0$ and $p=0.01$ already in the dataset set.
    - **Point clouds:** the $k$- and $\sigma$-ranges are the thesis's Chapter 4 robustness grids.
    - **ER** ($\bar d\in\{5,10,20,40\}$) and **SBM** ($c_{\mathrm{in}}/c_{\mathrm{out}}\in\{1,2,5,10,20\}$ at $\bar d=10$, bracketing the Kesten–Stigum ratio ≈ 1.9) are proposals, chosen as the simplest grids spanning the degree regime to the structure regime.
"""
