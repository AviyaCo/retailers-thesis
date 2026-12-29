# Extended 10-Seed Retailer R3 Random-vs-Adversarial Enrichment Study

Updated: `2026-12-06T14:20:50.444009+00:00` | Protocol SHA256: `a19cf75e751bdd906171043b9bbfe1103d940cc562a44d5794d75813cd933b45`
Completed seeds: **10 / 10** (study_complete: `True`).
Original 3-seed pilot preserved unchanged in its own session directory.

## Experimental Design & Evidentiary Qualifications
- Setting: Zero-fee Retailer R=3, Protocol A (Ntrain=40, Nval=10), radius `0.2`, all 10 seeds (`0..9`).
- Matched per seed: archived pretraining initialization (`initial.pth`, net seed 0), archived validation-selected nominal LR, uncertainty boxes, objective aggregation (mean over 40 centers of max over pool), and optimizer updates per arm.
- Two matched optimization budgets: `budget_small` (2 MPs x 200 epochs = 400 updates, pool slots 2->3) and `budget_large` (6 MPs x 500 epochs = 3000 updates, pool slots 2->7).
- Global lower bounds use an **exact rational repaired dual** (`exact_dual_violation == 0`, downward float64 rounding) on the unrestricted non-anticipative finite scenario-tree LP (union of all 3 arms' pools + all 64 corners/box). Minimization primal `ObjVal` is NEVER used as a certified lower bound.
- SRO upper bounds use fresh all-40 fixed-policy canonical AP solves (10s/box, single-thread, no warmstart): independent evaluation with common canonical formulation, numerical `ObjBound`.
- Out-of-sample tests are separated into **exploratory reused** (`seed 9999`, 10,000 paths + 1k prefix) and **fresh independent** (`seed 20261206`, 10,000 paths, frozen before execution).

## budget_small: 2 MPs x 200 epochs (400 updates; pilot-matched)

| Arm | Done/10 | Emp. Train | Val (10) | SRO UB (r=0.2) | Gap (%) | Reused 10k OOS | Fresh 10k OOS | Unique Scen. | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nominal | 10/10 | 20.4703 | 19.6654 | 20.9731 | 7.7693 | 21.5769 | 21.6305 | 40.0000 | 5.4765 |
| random | 10/10 | 20.5016 | 19.6332 | 20.8925 | 7.3673 | 21.4637 | 21.5165 | 120.0000 | 5.2230 |
| adversarial | 10/10 | 20.8005 | 19.4786 | 20.8853 | 7.3388 | 21.4182 | 21.4744 | 112.3000 | 8.2336 |

### Paired Differences Across Seeds (negative favors first arm)

| Metric | Contrast | n/10 | Mean diff | SD | 95% t CI | W/T/L | t p | Wilcoxon p |
|---|---|---:|---:|---:|---|---|---|---|
| Fresh independent 10k OOS (seed 20261206) | adversarial_minus_random | 10/10 | -0.0421 | 0.2823 | [-0.2440, 0.1598] | 5/0/5 | 0.6486 | 0.7695 |
| Fresh independent 10k OOS (seed 20261206) | random_minus_nominal | 10/10 | -0.1139 | 0.1202 | [-0.1999, -0.0280] | 8/0/2 | 0.015 | 0.009766 |
| Fresh independent 10k OOS (seed 20261206) | adversarial_minus_nominal | 10/10 | -0.1560 | 0.2450 | [-0.3313, 0.0192] | 7/0/3 | 0.07486 | 0.1055 |
| Exploratory reused 10k OOS (seed 9999) | adversarial_minus_random | 10/10 | -0.0455 | 0.2953 | [-0.2568, 0.1657] | 5/0/5 | 0.6376 | 0.7695 |
| Exploratory reused 10k OOS (seed 9999) | random_minus_nominal | 10/10 | -0.1131 | 0.1247 | [-0.2024, -0.0239] | 8/0/2 | 0.01853 | 0.01367 |
| Exploratory reused 10k OOS (seed 9999) | adversarial_minus_nominal | 10/10 | -0.1587 | 0.2599 | [-0.3446, 0.0273] | 6/0/4 | 0.0856 | 0.1309 |
| Validation mean (10 rows) | adversarial_minus_random | 10/10 | -0.1546 | 0.2773 | [-0.3529, 0.0438] | 6/0/4 | 0.1118 | 0.1602 |
| Validation mean (10 rows) | random_minus_nominal | 10/10 | -0.0322 | 0.1545 | [-0.1427, 0.0783] | 6/0/4 | 0.5264 | 0.625 |
| Validation mean (10 rows) | adversarial_minus_nominal | 10/10 | -0.1867 | 0.2632 | [-0.3750, 0.0016] | 8/0/2 | 0.05155 | 0.06445 |
| Empirical pool training obj | adversarial_minus_random | 10/10 | 0.2989 | 0.3416 | [0.0546, 0.5433] | 1/0/9 | 0.02186 | 0.03711 |
| Empirical pool training obj | random_minus_nominal | 10/10 | 0.0313 | 0.1098 | [-0.0473, 0.1098] | 4/0/6 | 0.3915 | 0.4316 |
| Empirical pool training obj | adversarial_minus_nominal | 10/10 | 0.3302 | 0.2832 | [0.1276, 0.5328] | 1/0/9 | 0.005023 | 0.009766 |
| Independent canonical AP SRO UB (r=0.2) | adversarial_minus_random | 10/10 | -0.0072 | 0.3360 | [-0.2476, 0.2332] | 6/0/4 | 0.9476 | 0.9219 |
| Independent canonical AP SRO UB (r=0.2) | random_minus_nominal | 10/10 | -0.0806 | 0.1175 | [-0.1646, 0.0035] | 8/0/2 | 0.05824 | 0.04883 |
| Independent canonical AP SRO UB (r=0.2) | adversarial_minus_nominal | 10/10 | -0.0878 | 0.2723 | [-0.2825, 0.1070] | 7/0/3 | 0.3347 | 0.2754 |
| Global optimality gap (%) | adversarial_minus_random | 10/10 | -0.0284 | 1.9191 | [-1.4013, 1.3444] | 6/0/4 | 0.9636 | 0.9219 |
| Global optimality gap (%) | random_minus_nominal | 10/10 | -0.4020 | 0.6158 | [-0.8425, 0.0385] | 8/0/2 | 0.06896 | 0.04883 |
| Global optimality gap (%) | adversarial_minus_nominal | 10/10 | -0.4305 | 1.5077 | [-1.5090, 0.6481] | 7/0/3 | 0.3901 | 0.2754 |

## budget_large: 6 MPs x 500 epochs (3000 updates; larger matched budget)

| Arm | Done/10 | Emp. Train | Val (10) | SRO UB (r=0.2) | Gap (%) | Reused 10k OOS | Fresh 10k OOS | Unique Scen. | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nominal | 10/10 | 19.3060 | 19.0071 | 19.9668 | 2.6238 | 20.6037 | 20.6862 | 40.0000 | 33.9105 |
| random | 10/10 | 19.4891 | 18.8074 | 19.8768 | 2.1183 | 20.6009 | 20.6708 | 280.0000 | 45.2525 |
| adversarial | 10/10 | 19.7606 | 18.9484 | 19.7750 | 1.6515 | 20.5866 | 20.6718 | 167.0000 | 55.6845 |

### Paired Differences Across Seeds (negative favors first arm)

| Metric | Contrast | n/10 | Mean diff | SD | 95% t CI | W/T/L | t p | Wilcoxon p |
|---|---|---:|---:|---:|---|---|---|---|
| Fresh independent 10k OOS (seed 20261206) | adversarial_minus_random | 10/10 | 0.0010 | 0.2980 | [-0.2122, 0.2142] | 5/0/5 | 0.9916 | 1 |
| Fresh independent 10k OOS (seed 20261206) | random_minus_nominal | 10/10 | -0.0155 | 0.3055 | [-0.2340, 0.2031] | 5/0/5 | 0.8764 | 0.7695 |
| Fresh independent 10k OOS (seed 20261206) | adversarial_minus_nominal | 10/10 | -0.0144 | 0.2312 | [-0.1798, 0.1509] | 5/0/5 | 0.8478 | 0.7695 |
| Exploratory reused 10k OOS (seed 9999) | adversarial_minus_random | 10/10 | -0.0143 | 0.3130 | [-0.2383, 0.2096] | 6/0/4 | 0.8879 | 0.7695 |
| Exploratory reused 10k OOS (seed 9999) | random_minus_nominal | 10/10 | -0.0028 | 0.3221 | [-0.2332, 0.2277] | 5/0/5 | 0.979 | 0.6953 |
| Exploratory reused 10k OOS (seed 9999) | adversarial_minus_nominal | 10/10 | -0.0171 | 0.2460 | [-0.1931, 0.1589] | 5/0/5 | 0.8308 | 0.7695 |
| Validation mean (10 rows) | adversarial_minus_random | 10/10 | 0.1409 | 0.3195 | [-0.0876, 0.3695] | 3/0/7 | 0.1965 | 0.1602 |
| Validation mean (10 rows) | random_minus_nominal | 10/10 | -0.1996 | 0.0874 | [-0.2621, -0.1371] | 10/0/0 | 4.961e-05 | 0.001953 |
| Validation mean (10 rows) | adversarial_minus_nominal | 10/10 | -0.0587 | 0.3350 | [-0.2983, 0.1809] | 4/0/6 | 0.5931 | 0.8457 |
| Empirical pool training obj | adversarial_minus_random | 10/10 | 0.2715 | 0.1964 | [0.1311, 0.4120] | 1/0/9 | 0.00179 | 0.005859 |
| Empirical pool training obj | random_minus_nominal | 10/10 | 0.1831 | 0.2065 | [0.0354, 0.3308] | 2/0/8 | 0.02055 | 0.009766 |
| Empirical pool training obj | adversarial_minus_nominal | 10/10 | 0.4546 | 0.1489 | [0.3481, 0.5612] | 0/0/10 | 4.798e-06 | 0.001953 |
| Independent canonical AP SRO UB (r=0.2) | adversarial_minus_random | 10/10 | -0.1018 | 0.2183 | [-0.2579, 0.0544] | 7/0/3 | 0.1746 | 0.375 |
| Independent canonical AP SRO UB (r=0.2) | random_minus_nominal | 10/10 | -0.0900 | 0.2051 | [-0.2367, 0.0568] | 8/0/2 | 0.1989 | 0.1934 |
| Independent canonical AP SRO UB (r=0.2) | adversarial_minus_nominal | 10/10 | -0.1917 | 0.1851 | [-0.3242, -0.0593] | 9/0/1 | 0.009614 | 0.009766 |
| Global optimality gap (%) | adversarial_minus_random | 10/10 | -0.4667 | 1.1083 | [-1.2596, 0.3261] | 7/0/3 | 0.2157 | 0.3223 |
| Global optimality gap (%) | random_minus_nominal | 10/10 | -0.5055 | 1.1169 | [-1.3045, 0.2935] | 8/0/2 | 0.1862 | 0.1934 |
| Global optimality gap (%) | adversarial_minus_nominal | 10/10 | -0.9722 | 1.0214 | [-1.7029, -0.2416] | 9/0/1 | 0.01471 | 0.01367 |

