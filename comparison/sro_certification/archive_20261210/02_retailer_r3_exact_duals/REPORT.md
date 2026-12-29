# Retailer R3 ($N_{\text{total}}=50, N_{\text{train}}=40$, Zero Fee): Exact Rational Dual Lower-Bound Upgrade (All 10 Seeds)

- **Date:** 9 December 2026
- **Script:** `certify_retailer_r3_10seeds_exact_dual.py` (reusing `exact_tree_dual.py` from `retailer_enrichment_10seed_20261206`)
- **Runtime:** `66.44 s` total wall on 1 single-threaded worker (`Threads=1`, `nice -n 19`, zero new training, zero new AP MILPs)
- **Verification:** `30 / 30` finite scenario-tree LPs (`strict_aug_v1`, `repaired_aug_v1`, and `repaired_common` × 10 seeds) solved to `OPTIMAL` and independently replayed in exact Python rational arithmetic (`fractions.Fraction`) with **`exact_dual_violation == 0`** and downward float64 rounding.

---

## 1. Key Findings

1. **Historical Nov 26 lower bounds are now rigorously upgraded from solver-tolerance primal diagnostics to exact rational dual certificates:**
   - Across all 10 seeds (`0..9`), the exact rational dual lower bound $L_{\mathrm{exact}}$ agrees with the historical Nov 26 Gurobi minimization primal `ObjVal` to within **`≤ 7.11e-15`** (`1–2` float64 ULPs), even when restricting exclusively to strictly zero-violation scenarios (`strict_aug_v1`, zero scenario repair needed!).
   - All archived Neural CCG upper bounds (`selected_nn_ub` and `best_nn_ub`) remain **numerical Gurobi maximization `ObjBound`s** (not exact-arithmetic uniform execution proofs).
2. **Certified global suboptimality gaps (Selected `GREEN` and Best Same-Class `BLACK`):**
   - **Selected Neural CCG (`GREEN`):** mean **`2.7444%`**, SD `3.3800%`, median **`1.3657%`**, range `0.3493%`–`10.5167%`; `2/10 ≤ 0.5%`, `3/10 ≤ 1%`, `7/10 ≤ 2%`, `8/10 ≤ 5%`, `9/10 ≤ 10%`.
   - **Best same-class Neural CCG (`BLACK`):** mean **`1.7356%`**, SD `2.8190%`, median **`0.5773%`**, range `0.0377%`–`9.1178%`; `6/10 ≤ 1%`, `8/10 ≤ 2%`, `9/10 ≤ 5%`.
3. **Exact same-radius `SRO-FA` comparison (`K=40` exact LP, `0` boundary intersections):**
   - Same-radius `SRO-FA` global gap relative to $L_{\mathrm{exact}}$: mean **`3.0476%`**, SD `3.5038%`, median `1.7250%`, range `3.3e-14%` (seed 5 at $r=0.03$) to `11.4743%` (seed 1 at $r=1.5$).
   - Certified `SRO-FA` policy approximation-error lower bound $\max(0, V^*_{\mathrm{FA}} - U_{\mathrm{NN}})$ is strictly positive ($> 10^{-4}$) on **`8 / 10`** seeds (both vs. selected `GREEN` and vs. best same-class `BLACK`): **`6/6` at $r \ge 0.2$** (`0.118` to `0.853` cost units) and **`2/4` at $r=0.03$** (seeds 4 and 6). On seeds **5 and 7** ($r=0.03$), exact same-radius `SRO-FA` achieves a lower SRO objective than both `GREEN` and `BLACK` (matching $L_{\mathrm{exact}}$ to `3.3e-14%` on seed 5).

---

## 2. Per-Seed Exact Rational Dual Certificate Table

| Seed | $r^*$ | Old Primal LB | Exact Dual $L_{\mathrm{exact}}$ | $L_{\mathrm{exact}} - L_{\mathrm{old}}$ | Selected NN UB | Selected Gap (%) | Best NN UB | Best NN Gap (%) | Same-$r$ `SRO-FA` $V^*_{\mathrm{FA}}$ | `SRO-FA` Gap (%) | `SRO-FA` Approx LB $\max(0, V^*_{\mathrm{FA}} - U_{\mathrm{best}})$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.4 | 20.4669159518 | 20.4669159518 | `-3.55e-15` | 20.735211 | 1.3109% | 20.502968 | 0.1761% | 20.999152 | 2.6005% | **0.496184** |
| 1 | 1.5 | 24.6082421038 | 24.6082421038 | `+0.00e+00` | 27.196209 | 10.5167% | 26.851979 | 9.1178% | 27.431855 | 11.4743% | **0.579876** |
| 2 | 0.4 | 16.7583262361 | 16.7583262361 | `+3.55e-15` | 17.228522 | 2.8057% | 17.059605 | 1.7978% | 17.720525 | 5.7416% | **0.660920** |
| 3 | 0.2 | 16.4868007289 | 16.4868007289 | `-7.11e-15` | 16.750445 | 1.5991% | 16.512047 | 0.1531% | 16.776428 | 1.7567% | **0.264381** |
| 4 | 0.03 | 20.7742656976 | 20.7742656976 | `-3.55e-15` | 20.871460 | 0.4679% | 20.856181 | 0.3943% | 21.089826 | 1.5190% | **0.233645** |
| 5 | 0.03 | 21.5795800718 | 21.5795800718 | `+0.00e+00` | 21.654965 | 0.3493% | 21.634385 | 0.2540% | 21.579580 | ~0.0000% | 0.000000 |
| 6 | 0.03 | 18.8621726829 | 18.8621726829 | `-3.55e-15` | 18.980122 | 0.6253% | 18.869290 | 0.0377% | 19.004669 | 0.7555% | **0.135379** |
| 7 | 0.03 | 19.1356405679 | 19.1356405679 | `+3.55e-15` | 20.505136 | 7.1568% | 19.836661 | 3.6634% | 19.159665 | 0.1255% | 0.000000 |
| 8 | 0.4 | 21.0575709819 | 21.0575709819 | `-3.55e-15` | 21.308528 | 1.1918% | 21.217653 | 0.7602% | 22.070443 | 4.8100% | **0.852790** |
| 9 | 0.2 | 17.0072401742 | 17.0072401742 | `-3.55e-15` | 17.248848 | 1.4206% | 17.177597 | 1.0017% | 17.295215 | 1.6932% | **0.117618** |
