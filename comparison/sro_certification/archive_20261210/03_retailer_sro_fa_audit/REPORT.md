# Task 3 Audit: SRO-FA and SRO-LDR as Alternative SRO Solvers (Retailers & Hydro)

**Date:** 2026-12-09  
**Host / Environment:** `gold-srv2` (72 logical CPUs, 2×18-core Xeon, ~502 GiB RAM), `/data/home/aviyac/ap_env/bin/python -B` (Python 3.11.13, Gurobi 13.0.1, SciPy 1.17.1, PyTorch 2.10.0), strictly single-threaded (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, Gurobi `Threads=1`, `nice -n 19`), `HYDRO_DEMAND_SCALE=1.25`.  
**Terminology:** Presentation-facing names **"Base setting"** (formerly Authors' law) and **"Drier setting"** (formerly Drier law) are used throughout; internal directory names and frozen artifact identifiers are preserved verbatim where cited.

---

## Executive Summary

1. **Exact Formulation & Compatibility Audit (Objective 1):**
   - **Hydro (12-stage, $K=4$, $D=44$):** All 10 snapshots of `sro_ldr.py`, `sro_fa_ldr_extend.py`, and `sro_ldr_compare.py` across `workspace/01_code/float64*/` are **byte-for-byte identical** (`sha256` verified). All archived Base-setting $N=50$ runs (`SRO-LDR`, `SRO-FA static`, `Tree3-static`, `Tree3-LDR`) ran under **`HYDRO_DEMAND_SCALE=1.25`** on the **exact same 10 training draws** (`training_sha256` verified 10/10, 0 negative inflows), **identical physics** (`Vmin=0`, `policy_reserve <= 5.4e-323`, fixed January inflow), and **identical uncertainty boxes** $U_j = [\max(\hat\xi_j - \rho, 0),\, \hat\xi_j + \rho]$ for months 2–12 as Neural CCG (`HVRW-E`, `HWQ-E`, `HVRW-CA`). **Discrepancy flagged:** archived Hydro SRO-LDR/FA out-of-sample test evaluations used the older `test_seed=5000000` draw (19,999 non-negative paths excluding path 11342), whereas newer Hydro campaigns use `fresh_test_seed6000000_20261118` (Base) and `test_seed=8000000` (Drier). No archived SRO-LDR/FA runs existed for the Drier setting or $N=200$ prior to this audit's small controlled pilot.
   - **Retailers (3-stage, $R \in \{3, 10\}$, $f \in \{0, 0.1\}$):** Both **SRO-FA** (all 9 cases: R3/R10/shipping × $N \in \{50, 200, 800\}$) and **SRO-FA+LDR** (R3 zero-fee, $N \in \{50, 200, 800\}$, Protocol A & Protocol B) exist in `sro_nn_split_20261015/run.py` on the exact Neural CCG 80/20 splits (`Ntrain = 40, 160, 640`).
     - For **zero-fee SRO-FA**, we proved **zero zero-volume boundary intersections** (`0` across all 10 seeds at the target radii), establishing that the LP reformulation is **100% exact** (not conservative) for piecewise-constant recourse on the fixed partition $\{P_k\}_{k=1}^K$.
     - For **SRO-FA+LDR** ($q_2(\xi_1) = a_k + G_k \xi_1$), the LP bounds the sum of per-retailer worst-case costs **term-by-term**, so it solves a **conservative upper-bound relaxation** on $V^*_{\mathrm{FA+LDR}}$ (exact only when $G_k$ is diagonal, e.g., $G_k=0$).
     - For **fixed-shipping SRO-FA ($f=0.1$)**, Gurobi solves a MILP to **1% MIPGap** (`TimeLimit = 3000s` in historical Protocol B, `10800s` in Protocol A); within-class optimization error is up to 1% (not 0).

2. **Certified SRO Comparison & Error Decomposition (Objective 2):**
   - **Hydro Base setting ($N=50$, 60 matched `(seed 0..9 × r ∈ {0.025, 0.05, 0.1, 0.2, 0.3, 0.5})` + 10 instances at $r=1.0$), against exact rational dual global lower bounds $L_{\mathrm{global}}$:**
     - **Neural CCG beats globally optimal `SRO-LDR` on 60/60 (100%) instances** for `HVRW-E` (mean global gap **0.75%** vs `SRO-LDR` **21.52%**), **60/60 (100%)** for `HWQ-E` (best **0.65%**, plain **2.04%**), and **40/40 (100%)** for `HVRW-CA` where it separated ($r \le 0.2$, mean gap **0.47%**). `HVRW-E` and `HWQ-E` also beat `SRO-FA static` (**84.90%** mean gap) and `Tree3-static` (**188.37%** mean gap) on **60/60 (100%)** instances.
     - Even against **globally optimal `Tree3-LDR`** (8-cell depth-3 history tree + full-history LDR per cell; 221,586 LP variables; up to 957 s/LP; mean gap **4.97%**, rising to **11.38%** at $r=0.5$ and **~15.6%** at $r=1.0$), `HVRW-E` and `HWQ-E best` each win **56/60** at $r \le 0.5$ (and **9/9** / **10/10** at $r=1.0$). `Tree3-LDR` wins only on 4 tiny-radius cells (`s0, s4, s7` at $r=0.025$; `s4` at $r=0.05$) where it severely overfits out of sample.
     - **Important exception discovered by pilot (`Base N=50, seed 0, r=1.5`):** At the extreme CV-selected radius $r=1.5$ where `HWQ-E` suffered a 22.37% global gap (`18,780.52` vs exact dual LB `15,347.21`), globally optimal `SRO-LDR(r=1.5)` achieves **`18,374.61`** (19.73% gap, solved in 12.09 s), **beating CV-selected `HWQ-E` by 405.91 units (2.16%)** on the training SRO objective.
   - **Retailers R3 zero-fee ($N_{\mathrm{total}}=50 \Rightarrow N_{\mathrm{train}}=40$, seeds 0–9), against Nov 26 numerical solver-tolerance global LBs (primal `ObjVal` diagnostic, NOT exact rational duals):**
     - **Crucial methodological distinction:** The Nov 26 report evaluated `SRO-FA` *frozen at its own validation-selected radius* ($\rho_{\mathrm{FA}} \in [0.2, 1.0]$) on the neural target radius (yielding 9/10 certified Neural CCG wins, seed 7 unresolved). Comparing instead against **globally optimal same-radius `SRO-FA(r_target)`** (6/10 archived in `production_v1` at $r \in \{0.2, 0.4, 1.5\}$ + 4/10 completed in this audit's pilot at $r=0.03$):
       - **At $r \in \{0.2, 0.4, 1.5\}$ (seeds 0, 1, 2, 3, 8, 9):** BOTH `GREEN` and `BLACK` Neural CCG beat globally optimal same-radius `SRO-FA` on **6/6 (100%)** seeds (by 0.026–0.762 for GREEN and 0.118–0.853 for BLACK).
       - **At tiny $r = 0.03$ (seeds 4, 5, 6, 7 — where GREEN returned the nominal checkpoint):** `GREEN` and `BLACK` beat same-radius `SRO-FA` on **2/4** seeds (4, 6), while same-radius `SRO-FA` beats BOTH `GREEN` and `BLACK` on **2/4** seeds (seed 5: `FA = 21.5796 == L_global` to 9 decimals!; seed 7: `FA = 19.1597` vs `GREEN = 20.5051`, `BLACK = 19.8367`).
       - **Overall (all 10/10 seeds at matched target radius):** Both `GREEN` and `BLACK` beat globally optimal same-radius `SRO-FA` on **8/10** seeds and lose on **2/10** (seeds 5, 7). Against same-radius `SRO-FA+LDR` conservative LP upper bounds, `BLACK` beats `FA+LDR_UB` on **5/10** seeds (all at $r \ge 0.2$: 0, 1, 2, 3, 8) and loses on **5/10** (4, 5, 6, 7 at $r=0.03$, plus seed 9 at $r=0.2$); `GREEN` beats `FA+LDR_UB` on **1/10** (seed 8).

3. **Small Controlled Pilot Highlights (Objective 3; 164.92 s total wall, 1 worker, `nice -n 19`, peak RSS 1.90 GB):**
   - **Hydro Drier setting ($N=50$, 5 matched instances: `s0 r=0.2, 0.3, 0.5; s1 r=0.5; s2 r=0.2`):** `SRO-LDR`'s global gap shrinks from 21.5% (Base) to **2.26%–4.01%** (Drier), because shortage/thermal constraints bind nearly linearly in the dry regime. Nevertheless, `HVRW-E` still beats globally optimal `SRO-LDR` on **5/5 (100%)** Drier instances (gaps 0.10%–0.99% vs 2.26%–4.01%), `HVRW-CA` beats it on **2/2** separated cases (0.06%–0.37%), and `HWQ-E` beats it on **4/5** (losing on `s2 r=0.2`). Out of sample on the 20,000-path Drier test set (`test_seed=8000000`, 0 negative paths), `SRO-LDR` costs **15,345–15,950**, which is **+1,500–2,000 (+11%–14%) worse than `HVRW-E`/`HVRW-CA`** (13,821–13,856) and even worse than Greedy (14,816). A single Drier `Tree3-LDR` LP (`s0 r=0.5`, 221.6k vars) exceeded **200 s** on 1 `nice -n 19` worker and was aborted to respect the 3-minute pilot budget.
   - **Hydro Base setting $N=200$ scaling (`seed 0, r=0.1`):** `SRO-LDR` has **27,692 variables** (constant in $N$ by Theorem 4) and **124,504 constraints** (linear in $N$) and solves to `OPTIMAL` in **37.97 s**, but its global SRO gap **worsens to 54.09%** (`7,554.14` vs `L_PI = 4,902.48` and `HVRW-E = 4,912.10`, 0.20% gap!) because a fixed 4,416-parameter global linear rule must stay feasible across 4× more boxes simultaneously.

4. **Feasibility & Scaling Recommendation (Objective 4):**
   - Explicitly distinguish **$N=200$ trajectories per seed** vs **200 independent training-data seeds**.
   - **20 seeds at $N=50$** and **10–20 seeds at $N=200$** are **easily feasible** (minutes to <1.5 hours wall on 30 single-threaded workers) for `SRO-LDR` and `SRO-FA static` in Hydro and for `SRO-FA` / `SRO-FA+LDR` in Retailers at $N \in \{50, 200\}$.
   - **200 independent seeds** is feasible for Retailers $N \in \{50, 200\}$ (<25 min) and Hydro `SRO-LDR` ($N=50$: ~0.5–1.1 h; $N=200$: ~2.4–4.9 h on 30 workers), **NOT recommended** for Hydro `Tree3-LDR` (severe barrier/crossover tails up to 957 s/LP at $N=50$ and projected hours/LP at $N=200$) or Retailers $N=800$ (`R10` edge LP took 7.1 h; `FA+LDR` took up to 8.8 h Protocol A / 17.8 h full-$N$; shipping MILP took up to 2.27 h/LP).

---

## 1. Complete Code, Formulation & Archive Inventory (Objective 1)

### 1.1 Hydro Inventory

**Codebase verification:** All 10 copies across `hydro_experiment/workspace/01_code/float64*/` (`float64`, `float64_ap10000_20261122`, `float64_costhwq_20261121`, `float64_heursep_20261201`, `float64_heursep_inc_20261201`, `float64_heursep_v2_20261202`, `float64_incumbent_20261125`, `float64_mp_restart_20261126`, `float64_n200_20261124`, `float64_seeds_20261129`) have **identical SHA-256 hashes**:
- `sro_ldr.py`: `e8a61ceb61d56749a4f30654bb0cc58c0de0d4835d5ab46a2bc6d4d59e3efd70`
- `sro_fa_ldr_extend.py`: `d798e11b0fb0c63876a94f756e26e108773e99dddc27625b2c4c1c49ef801532`
- `sro_ldr_compare.py`: `b6c1665a277d744138c3932791c538c18b8b588a95859ec5d296976a53c2ac01`

**Mathematical formulations (`sro_ldr.py`, $T=12$, $K=4$ regions, $D=(T-1)K=44$ uncertain inflows $\zeta = \xi_{2:12}$):**
All four Hydro baselines solve Problem (2) of **Bertsimas, Shtern & Sturt (2023)** (*Management Science*, optimization-online 6907) over boxes $U_j = \{\xi : \xi_1 = \hat\xi_{j,1},\; \xi_{t,k} \in [\max(\hat\xi_{j,t,k}-\rho, 0),\, \hat\xi_{j,t,k}+\rho]\ \forall t\ge 2\}$ with free spill eliminated via $h_{t,k} + v_{t,k} \le v_{t-1,k} + \gamma_k \xi_{t,k}$, demand cover $h_{t,k} + w_{t,k} + r_{t,k} \ge d_{t,k} - (1-\gamma_k)\xi_{t,k}$, and box bounds $0 \le h \le H$, $V_{\min}=0 \le v \le V_{\max}$, $r \ge 0$, $0 \le w \le W$. At test time, all four apply the paper's Section 8.2 / Appendix K projection/dynamics rule (`apply_rule`): clip $h$ to $[0, \min(H, v_{\mathrm{prev}} + \gamma \xi - V_{\min})]$, clip $w$ to $[0, W]$, then set $v = \min(V_{\max}, v_{\mathrm{prev}} + \gamma\xi - h)$ and $r = \max(0, d - (1-\gamma)\xi - h - w)$.

| Method | Reference & Parameterization | Non-Anticipativity & Reformulation | Solver & Size Scaling ($T=12, K=4, D=44, F=432$) | Archived Coverage (`02_results/float64/`) |
|---|---|---|---|---|
| **SRO-LDR** (`ldr`) | Bertsimas-Shtern-Sturt (2023) Problem (4) / Theorem 4; Ben-Tal et al. (2004) / Kuhn et al. (2011) LDR. Every decision $(h,v,r,w)_{t,k}(\zeta) = a_0 + \sum_{d < tK} a_d \zeta_d$ is affine in observed inflows $\zeta_{2:t+1}$ (4,416 free params). | Causal lower-triangular $A$; exact box worst case via shared $\| \text{slope} \|$ variables `u` (Theorem 4). **Exact LP** for $\Pi_{\mathrm{LDR}}$. | Gurobi LP (Barrier + crossover `Method=2`, `Threads=1`). Vars: **27,692** (constant in $N$!); Constrs: $38{,}104 + 432 N$ (`59,704` at $N=50$; `124,504` at $N=200$). | **Base $N=50$:** 10 seeds (`0..9`), 5-fold CV + refits on $r \in \{0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5\}$ (`sro_ldr_20261105/N50_continuous`). Descriptive refits $r \in \{0.65, 0.7, 0.8, 1.0\}$ complete for seeds `0, 1, 3, 4` only (seeds `2, 5..9` stopped before `r=1.0`, no `result.json`). **Drier / $N=200$: NONE archived.** |
| **SRO-FA static** (`fa_static`) | Paper Sec. 5.2 Problem (5) / Sec. 7.2 / Alg. 1 (Appendix J.2) on month-2 inflows ($M=3$, $P=N$ cells covering $\mathbb{R}_+^4$). Month-1 static vector; months 2–12 constant per month-2 cell. | Region known at month 2. Constant decisions $\Rightarrow$ worst case in $U_j \cap P_k$ is coordinatewise smallest inflow. **Exact LP** for $\Pi_{\mathrm{FA\text{-}stat}}$. | Gurobi LP (`Method=2`, `Threads=1`). Vars: $16 + 176P + N$ (`8,866` at $N=50$; `35,416` at $N=200$); Constrs: $\approx 88P + \sum_j |K_j|$ (`~4.5k` at $N=50$; `18.1k` at $N=200$). | **Base $N=50$:** 10 seeds, 5-fold CV + refits on $r \in \{0..0.5\}$ (`sro_fa_static_20261106/N50_continuous`). **Drier / $N=200$: NONE archived.** |
| **Tree3-static** (`tree3_static`) | Paper Sec. 5.2 / Prop. 2 extension: depth-3 binary history tree (Alg. 1, $M=2$) on SE inflow in months 2–4 $\Rightarrow C=8$ cells; constant decision per cell. | Explicit prefix equality constraints across cells sharing month $2..\min(t,3)$ bits (checked max NA gap $=0$). **Exact LP** for $\Pi_{\mathrm{T3\text{-}stat}}$. | Gurobi LP (`Method=2`, `Threads=1`). Vars: $192C + N$ (`1,586` at $N=50$; `1,736` at $N=200$); Constrs: $O(F \cdot |\text{pairs}|)$ (`~26k` at $N=50$; `95.1k` at $N=200$). | **Base $N=50$:** 10 seeds, 5-fold CV + refits on $r \in \{0..0.5\}$ (`sro_fa_tree3_20261106/tree3_static_N50_continuous`). **Drier / $N=200$: NONE archived.** |
| **Tree3-LDR** (`tree3_ldr`) | Same depth-3 SE history tree ($C=8$ cells) with a full-history LDR $(a_{0,k}, A_k)$ inside each cell $k$. | Prefix equalities on both $a_{0,k}$ and $A_k$; per-cell shared $\| \text{slope} \|$ vars `u[k]` (since $U_j \cap P_k$ is a box). **Exact LP** for $\Pi_{\mathrm{T3\text{-}LDR}}$. | Gurobi LP (`Method=2`, `Threads=1`). Vars: $27{,}692 C + N$ (**221,586** at $N=50$); Constrs: $\approx 305\text{k} + 433 |\text{pairs}|$ (`339k–365k` at $N=50$). | **Base $N=50$:** 10 seeds, 5-fold CV + refits on $r \in \{0..0.5\}$ + extensions `0.65, 0.7` and `0.8, 1.0` (`sro_fa_tree3_20261106/tree3_ldr_*`). **Drier / $N=200$: NONE archived.** |

**Hydro Compatibility Check (Verified):**
- **Exact match on unrestricted training SRO problem:** `HYDRO_DEMAND_SCALE=1.25` confirmed (saved `.npz` solutions reproduce stored objectives to `< 1e-12` and constraint violations `<= 4.6e-12` under `HYDRO_DEMAND_SCALE=1.25`); `training_sha256` matches `synthetic_cv_demand125_physical_forgetting_N50_continuous_trainset_20261101` and `hwq_layer_20261115/robust_N50_continuous_authors_law` on **10/10 seeds**; 0 negative training inflows in all 10 Base seeds and all 10 Drier seeds; `Vmin=0` and `policy_reserve <= 5.4e-323` under `support_rule="physical"`; identical January fixing (`lo[0]=hi[0]`), identical box bounds `[\max(\hat\xi-\rho, 0), \hat\xi+\rho]`, identical costs and capacities, and identical information structure (month-$t$ inflow observed before month-$t$ decisions).
- **Discrepancies flagged explicitly:**
  1. **Out-of-sample test set mismatch (Base setting):** Archived Hydro SRO-LDR/FA runs evaluated on `test_seed=5000000` (19,999 non-negative paths after dropping path 11342), whereas newer Base Neural CCG comparisons use `fresh_test_seed6000000_20261118`. OOS comparisons are valid only within a matched test set (`comparison.json` compares all methods on `test_seed=5000000`).
  2. **Unclipped LP vs. clipped test-time rollout:** On $\bigcup_j U_j$, every LP solution satisfies all physical constraints without clipping, so the LP optimum equals the exact worst-case cost of the unclipped affine/piecewise-constant rule $(h,v,r,w)$ on $\bigcup_j U_j$ (valid feasible causal policy on $\bigcup_j U_j$). Outside $\bigcup_j U_j$ (at test time), `apply_rule()` clips $h, w$ and uses exact dynamics for $v, r$ (46% of Base test paths clipped for SRO-LDR, 20% for FA-static, 8% for Tree3-static, 65% for Tree3-LDR).
  3. **Partial descriptive refits:** `sro_ldr_20261105/N50_continuous_descriptive_refits_r0.65_1_20261112` has `result.json` and `r=1.0` only for seeds `0, 1, 3, 4` (seeds `2, 5..9` have `.npz`/`.npy` for `0.65, 0.7, 0.8` only).

---

### 1.2 Retailers Inventory

**Scripts & Archives Inspected:**
- Historical Protocol B (full-$N$): `retailers_experiment/sro_fa/R3/N{50,200,800}/sro_fa_sweep.py`, `sro_fa/R10/sro_fa_sweep.py`, `workspace/02_results/SRO_FA/shipping/N{50,200,800}/sro_fa_shipping_sweep.py`, `sro_fa_solver_status_audit_20260803/`.
- Validation / Protocol A (exact NN 80/20 split, $N_{\mathrm{train}} \in \{40, 160, 640\}$): `workspace/05_history/original_paths/retailers_problem/select_sro_fa_rho_by_validation.py`, `retailers_moreau_training_selected/sro_nn_split_20261015/run.py` + `run_full_n.py`, outputs in `runs/production_v1/`, `runs/edge_extension_20261125/`, `runs/full_n_v1/`, `runs/fullN_FA_r2_20261126/`.
- Certification: `comparison/sro_certification/run.py`, `all_seeds_20261126/`.

| Method | Reference & Parameterization | Reformulation & Exactness | Solver & Size Scaling ($R \in \{3, 10\}$) | Completed Coverage |
|---|---|---|---|---|
| **SRO-FA** (zero-fee, $f=0$) | Bertsimas-Shtern-Sturt (2023) Sec. 7.2 / Alg. 1 (port of authors' `inventory_pooling_new.jl`). First-stage $(Q_{10}, Q_{1r}) \ge 0$; stage-2 shipment $q_2(\xi_1) = q_2^{(k)}$ constant on axis-aligned partition cell $P_k$ ($K \le N_{\mathrm{train}}$). | $U_j \cap P_k$ is a Cartesian box across retailers; constant $q_2^{(k)}$ decouples per-retailer worst-case 3-piece max-affine cost exactly. **Verified 0 zero-volume boundary cells across all 10 R3 seeds $\Rightarrow$ 100% EXACT LP** for $\Pi_{\mathrm{FA}}$. | Gurobi LP (`Threads=1`). Vars: $1 + R + RK + N + R\sum_j |K_j|$; Constrs: $K + (3R+1)\sum_j |K_j|$. Scales sharply with $\sum_j |K_j|$ (grows rapidly with $\rho$, $N$, and $R=10$). | **Protocol A** (`production_v1` + `edge_extension_20261125`): 10 seeds × $N \in \{50, 200, 800\}$ for R3 (23/17/17 radii) & R10 (17 radii + ladder `2, 3, 4` on edge seeds); 0 failures. **Protocol B:** full-$N$ JSONs for R3 & R10. |
| **SRO-FA** (fixed shipping, $f=0.1$) | Same partition & piecewise-constant $q_2^{(k)}$ with binary $z_{r,k} \in \{0,1\}$, $q_{2,r}^{(k)} \le M z_{r,k}$ ($M=1000$), adding $f z_{r,k}$ to per-retailer cost. | Exact MILP for $\Pi_{\mathrm{FA}}$ (with $M=1000$ non-binding), solved to **1% MIPGap** (`TimeLimit = 10,800s` Protocol A; `3,000s` Protocol B audit). Within-class opt error up to 1%. | Gurobi MILP (`MIPGap=0.01`, `Method=3`, `Crossover=0`, `Threads=1` in Protocol A / `Threads=2` in Protocol B audit). $RK$ binary variables (`120 / 480 / 1,920` for $N_{\mathrm{train}}=40/160/640$). | **Protocol A** (`production_v1`): 10 seeds × 34 radii × $N \in \{50, 200, 800\}$ (1,020 jobs, 0 failures). **Protocol B:** N50 & N200 audited 340/340 `OPTIMAL` within 1% gap; historical N800 validation sweep incomplete. |
| **SRO-FA+LDR** (R3, $f=0$ only) | Same partition $\{P_k\}_{k=1}^K$; affine shipment $q_2(\xi_1) = a_k + G_k \xi_1$ ($G_k \in \mathbb{R}^{R \times R}$) inside cell $k$, robustly feasible ($q_2 \ge 0$, $\sum q_2 \le Q_{10}$) on every $U_j \cap P_k$. Test-time clipping/scaling outside boxes. | **CONSERVATIVE UPPER-BOUND LP:** bounds $\sup_{U_j \cap P_k} \sum_r \max(\dots) \le \sum_r \sup_{U_j \cap P_k} \max(\dots)$ term-by-term (exact only when $G_k$ is diagonal). **Cannot be used as a lower bound on $V^*_{\mathrm{FA+LDR}}$!** | Gurobi LP (`Threads=1`). Vars/Constrs grow with $R^2 K$ and $O(R^2 \sum_j |K_j|)$ epigraph vars. Severe large-$\rho$ $N=800$ tail (up to **8.8 h/LP** Protocol A, **17.8 h/LP** full-$N$). | **Protocol A** (`production_v1`): R3 $N \in \{50, 200, 800\}$, 10 seeds, 570/570 completed. **Protocol B** (`full_n_v1`): 570/570 completed. **R10 / shipping: NOT implemented.** |

**Retailers Compatibility & Discrepancy Flags:**
1. **No pure global SRO-LDR ($K=1$) exists in Retailers** — only `SRO-FA` and `SRO-FA+LDR` (piecewise-affine on the SRO-FA partition, R3 zero-fee only).
2. **Nov 26 certification (`all_seeds_20261126`) vs. same-radius SRO-FA:** Nov 26 evaluated SRO-FA *frozen at its own CV-selected radius* on the neural target radius (only common-pool LB, no exact UB) and used Gurobi primal `ObjVal` for `L_tree` / `L_PI` (solver-tolerance numerical diagnostic, NOT exact rational duals). Furthermore, `r=0.03` (neural target for seeds 4, 5, 6, 7 under the Nov 18 tie-breaking amendment) was absent from SRO-FA's archived radius grid (`0.02, 0.05` existed, not `0.03`); our Section 3 pilot fills those 4 exact-radius solves.
3. **Shipping fee threshold:** Protocol A (`sro_nn_split_20261015`) records both raw $q_2 > 0$ (matching Neural CCG) and historical $q_2 > 10^{-10}$; both give identical costs. Older Protocol B shipping summaries used $q_2 > 10^{-10}$.
4. **Test set reuse:** All Retailers test comparisons use the common 10,000-scenario `seed=9999` draw (reused across exploratory sweeps; descriptive, not fresh confirmatory evidence).

---

## 2. Exact Error Decomposition, Certified Comparisons & Policy-Class Relationships (Objective 2)

### 2.1 Rigorous Policy-Class Nesting & Expressiveness Analysis

Let $\Pi_{\mathrm{all}}$ denote all globally physically feasible causal policies, and let $V^* = \inf_{\pi \in \Pi_{\mathrm{all}}} F(\pi)$.

- **Retailers (3-stage, $R=3$, $f=0$):**
  - **Within LP classes (fixed partition $\{P_k\}$):** $\Pi_{\mathrm{FA}} \subsetneq \Pi_{\mathrm{FA+LDR}}$ (set $G_k = 0$), so $V^*_{\mathrm{FA+LDR}} \le V^*_{\mathrm{FA}}$. However, because `solve_sro_fa_ldr` solves a term-by-term conservative upper bound $U_{\mathrm{FA+LDR}}^{\mathrm{LP}}$, we have $V^*_{\mathrm{FA+LDR}} \le U_{\mathrm{FA+LDR}}^{\mathrm{LP}} \le V^*_{\mathrm{FA}}$ (verified on 10/10 seeds).
  - **Neural CCG ($\Pi_{\mathrm{NN}}$: 2-hidden-layer width-16 ReLU MLP + Euclidean projection onto $\Delta(Q_{10})$, softplus $Q_{10}, Q_{1r} > 0$) vs. $\Pi_{\mathrm{FA}}$ and $\Pi_{\mathrm{FA+LDR}}$:** **STRICTLY NON-NESTED.**
    - Every $\pi \in \Pi_{\mathrm{NN}}$ is **continuous** piecewise-affine on $\mathbb{R}_+^R$; any non-constant $\pi \in \Pi_{\mathrm{FA}}$ or $\Pi_{\mathrm{FA+LDR}}$ has **jump discontinuities** across cell boundaries $\partial P_k$, so $\Pi_{\mathrm{FA}} \not\subset \Pi_{\mathrm{NN}}$ and $\Pi_{\mathrm{FA+LDR}} \not\subset \Pi_{\mathrm{NN}}$.
    - Conversely, $\Pi_{\mathrm{NN}}$ varies continuously/piecewise-affinely along arbitrary ReLU and simplex-projection hyperplanes not aligned with $\{P_k\}$, so $\Pi_{\mathrm{NN}} \not\subset \Pi_{\mathrm{FA}}$ and $\Pi_{\mathrm{NN}} \not\subset \Pi_{\mathrm{FA+LDR}}$.
    - *Note on pure global LDR ($K=1$):* For $R=3$, a width-16 ReLU MLP can represent any affine map $a + G\xi_1$ on $\bigcup_j U_j$ ($2R=6 \le 16$), where Euclidean projection is the identity whenever $a + G\xi_1 \in \Delta(Q_{10})$ (up to softplus strict positivity $Q_{10}, Q_{1r} > 0$). For $R=10$ with width 16, $2R = 20 > 16$, so even a generic full-rank affine map is not trivially representable in a single layer.

- **Hydro (12-stage, $K=4$, $D=44$):**
  - **Within LP classes (fixed training set & depth-3 tree):** $\Pi_{\mathrm{LDR}} \subsetneq \Pi_{\mathrm{T3\text{-}LDR}}$ and $\Pi_{\mathrm{T3\text{-}stat}} \subsetneq \Pi_{\mathrm{T3\text{-}LDR}}$, giving $V^* \le V^*_{\mathrm{T3\text{-}LDR}} \le \min(V^*_{\mathrm{LDR}}, V^*_{\mathrm{T3\text{-}stat}})$ (verified on 60/60 instances). $\Pi_{\mathrm{FA\text{-}stat}}$ (50 month-2 cells on all 4 regions) is non-nested with $\Pi_{\mathrm{LDR}}$ and $\Pi_{\mathrm{T3\text{-}*}}$.
  - **Hydro Neural CCG (`HVRW-E`, `HWQ-E`, `HVRW-CA`: linear forgetting RNN with hidden dimension $16$ + per-stage strongly convex QP projection / dynamics) vs. ALL 4 LP classes:** **STRICTLY NON-NESTED.**
    - **Not $\Pi_{\mathrm{LDR}} \subset \Pi_{\mathrm{NN}}$:** Full-history `SRO-LDR` linearly combines $D=44$ distinct inflow scalars at month 12, whereas the forgetting RNN compresses history into a 16-dimensional exponentially decaying hidden state ($h_t = 0.95 h_{t-1} + W_{ih}[v_{t-1}, \xi_t] + b$). Nor can continuous $\Pi_{\mathrm{NN}}$ represent discontinuous `FA-static` / `Tree3-*` policies.
    - **Not $\Pi_{\mathrm{NN}} \subset \Pi_{\mathrm{LDR}}$ or $\Pi_{\mathrm{T3\text{-}LDR}}$:** The Hydro projection/dynamics layer computes exact nonlinear state-dependent piecewise-affine recourse ($r_t = \max(0, \dots)$, $v_t = \min(V_{\max}, \dots)$, release/thermal kinks) reacting to realized storage $v_{t-1}$. In contrast, `SRO-LDR` and `Tree3-LDR` restrict **even recourse variables $r_t$ and $v_t$** to be affine in $\zeta_{2:t}$, forcing severe conservatism whenever shortage or reservoir-capacity kinks bind!

### 2.2 Hydro Base Setting ($N=50$): Certified SRO Comparison on All 60 Matched Instances + $r=1.0$

All 60 instances (`seeds 0..9 × r ∈ {0.025, 0.05, 0.1, 0.2, 0.3, 0.5}`) use **exact rational dual lower bounds** $L_{\mathrm{global}}$ (`exact_rational_PI_dual`, strengthened by Study 5/6 exact-dual finite-tree LBs where higher; all verified to zero dual violation). Every LP baseline is solved to Gurobi `OPTIMAL` (within-class opt gap $\approx 0$ to LP tolerance $\sim 10^{-12}$, `max_worst_case_violation <= 1e-11`), so $L_{\mathrm{class}} \approx U_{\mathrm{class}} = V^*_{\mathrm{class}}$. For each class, its approximation-error interval is $[\max(0, V^*_{\mathrm{class}} - U_{\mathrm{global}}),\; V^*_{\mathrm{class}} - L_{\mathrm{global}}]$, where $U_{\mathrm{global}}$ is tightened by the best feasible Neural CCG / LP policy on that instance.

**Table 1: Hydro Base setting ($N=50$), mean global SRO suboptimality gap (%) relative to exact rational dual $L_{\mathrm{global}}$ across 10 seeds per radius (60 total instances):**

| Radius $\rho$ | HVRW-E (Neural) | HWQ-E best (Neural) | HVRW-CA (Neural) | Tree3-LDR (Exact LP) | SRO-LDR (Exact LP) | SRO-FA static (Exact LP) | Tree3-static (Exact LP) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.025` | 0.42% | **0.28%** | 0.49% | 0.71% | 11.76% | 24.42% | 203.25% |
| `0.05` | 0.35% | **0.30%** | 0.43% | 1.41% | 15.48% | 41.96% | 200.68% |
| `0.1` | 0.44% | **0.33%** | 0.46% | 2.90% | 20.48% | 68.81% | 197.86% |
| `0.2` | 0.77% | 0.59% | **0.51%** | 5.55% | 25.17% | 107.25% | 186.65% |
| `0.3` | 0.98% | **0.75%** | *AP timeout* | 7.84% | 27.42% | 125.67% | 177.18% |
| `0.5` | **1.56%** | 1.64% | *AP timeout* | 11.38% | 28.80% | 141.31% | 164.59% |
| **60-inst. Mean** | **0.75%** | **0.65%** *(plain 2.04%)* | **0.47%** *(40 inst., $r\le 0.2$)* | **4.97%** | **21.52%** | **84.90%** | **188.37%** |

**Certified Neural CCG Wins (`U_NN < V*_class - 1e-4`) across the 60 Base $N=50$ instances:**
- **vs. globally optimal `SRO-LDR`:** `HVRW-E` **60/60**, `HWQ-E best` **60/60**, `HWQ-E plain` **60/60**, `HVRW-CA` **40/40** ($r \le 0.2$).
- **vs. globally optimal `SRO-FA static` and `Tree3-static`:** **60/60** for `HVRW-E`, `HWQ-E`, and **40/40** for `HVRW-CA`.
- **vs. globally optimal `Tree3-LDR`:** `HVRW-E` **56/60**, `HWQ-E best` **56/60**, `Best NN` **56/60**, `HVRW-CA` **35/40** ($r \le 0.2$). The **only 4/60** instances where `Tree3-LDR` beats every Neural CCG policy are tiny radii: `s0 r=0.025` (`5686.30` vs `5688.20`, margin 1.90), `s4 r=0.025` (`4688.09` vs `4718.80`, margin 30.71), `s4 r=0.05` (`4848.59` vs `4850.97`, margin 2.38), and `s7 r=0.025` (`5396.23` vs `5409.02`, margin 12.79). For **all 40/40 instances with $r \ge 0.1$**, Neural CCG beats even `Tree3-LDR` by widening margins (up to **748 units** at $r=0.5$ and **1,730 units** at $r=1.0$!).
- **Extra Base $N=50$ matches at $r=1.0$:** `HVRW-E` beats `Tree3-LDR` on **9/9** completed seeds (seed 4 missing) and `SRO-LDR` on **3/3** overlapping seeds (`s0, s1, s3`, by 1,749–2,638 units); `HWQ-E best` beats `Tree3-LDR` on **10/10** seeds and `SRO-LDR` on **4/4** overlapping seeds (`s0, s1, s3, s4`, by 1,750–2,338 units).
- **Tightest approximation-error proof example (`Base N=50, seed 1, r=0.1`):** Exact dual $L_{\mathrm{global}} = 4810.0078$ and `HWQ-E` achieves $U_{\mathrm{NN}} = 4810.0078$ (numerically globally optimal, $U-L = 2.15\times 10^{-10}$), **pinning the exact approximation errors** of the 4 restricted LP classes to: `Tree3-LDR` **$+112.91$ (+2.35%)**, `SRO-LDR` **$+1178.09$ (+24.49%)**, `SRO-FA static` **$+3879.99$ (+80.66%)**, and `Tree3-static` **$+9715.34$ (+201.98%)**!

Full 60-instance + $r=1.0$ per-seed tables: `hydro_base_n50_matched_sro_comparison.csv` & `.json`.

---

### 2.3 Retailers R3 Zero-Fee ($N_{\mathrm{total}}=50 \Rightarrow N_{\mathrm{train}}=40$): Certified Comparison on All 10 Seeds

**Evidentiary note:** $L_{\mathrm{num}}$ is the Nov 26 Gurobi primal `ObjVal` finite-tree LP diagnostic (solver-tolerance numerical LB, NOT an exact rational dual LB). Same-radius `SRO-FA` is an **exact LP** (0 zero-volume boundary cells, Gurobi `OPTIMAL`, within-class opt gap $\approx 0$). Same-radius `SRO-FA+LDR` is a **conservative upper-bound LP** ($U_{\mathrm{FA+LDR}}^{\mathrm{LP}} \ge V^*_{\mathrm{FA+LDR}}$). Seeds `0, 1, 2, 3, 8, 9` are archived in `production_v1`; seeds `4, 5, 6, 7` ($r=0.03$, missing from archived grid) were solved in Section 3's pilot (`0.002–0.022 s/LP`).

**Table 2: Retailers R3 ($f=0$, $N_{\mathrm{train}}=40$), matched target-radius SRO comparison across all 10 seeds:**

| Seed | Target $r$ | Source | $L_{\mathrm{num}}$ (Primal Tree) | GREEN UB | BLACK UB | Frozen CV FA LB ($\rho_{\mathrm{FA}}$) | Same-$r$ FA LP (Exact) | Same-$r$ FA Approx. Error $[L, U]$ | Same-$r$ FA+LDR LP (Cons. UB) | GREEN vs Same-$r$ FA | BLACK vs Same-$r$ FA |
|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|
| 0 | 0.4 | Arch. | 20.4669 | 20.7352 | **20.5030** | 21.0041 (0.45) | 20.9992 | `[0.4962, 0.5322]` | 20.6219 | **NN wins (-0.264)** | **NN wins (-0.496)** |
| 1 | 1.5 | Arch. | 24.6082 | 27.1962 | **26.8520** | 29.2143 (0.70) | 27.4319 | `[0.5799, 2.8236]` | 26.8848 | **NN wins (-0.236)** | **NN wins (-0.580)** |
| 2 | 0.4 | Arch. | 16.7583 | 17.2285 | **17.0596** | 18.5295 (0.75) | 17.7205 | `[0.6609, 0.9622]` | 17.1995 | **NN wins (-0.492)** | **NN wins (-0.661)** |
| 3 | 0.2 | Arch. | 16.4868 | 16.7504 | **16.5120** | 17.1682 (0.60) | 16.7764 | `[0.2644, 0.2896]` | 16.5187 | **NN wins (-0.026)** | **NN wins (-0.264)** |
| 4 | 0.03 | Pilot | 20.7743 | 20.8715 | 20.8562 | 21.1843 (0.20) | 21.0898 | `[0.3067, 0.3156]` | **20.7831** | **NN wins (-0.218)** | **NN wins (-0.234)** |
| 5 | 0.03 | Pilot | 21.5796 | 21.6550 | 21.6431 | 23.3474 (0.75) | **21.5796** | `[0.0000, 0.0000]` | **21.5796** | **FA wins (+0.075)** | **FA wins (+0.064)** |
| 6 | 0.03 | Pilot | 18.8622 | 18.9801 | 18.8693 | 20.1001 (0.55) | 19.0047 | `[0.1378, 0.1425]` | **18.8668** | **NN wins (-0.025)** | **NN wins (-0.135)** |
| 7 | 0.03 | Pilot | 19.1356 | 20.5051 | 19.8367 | 20.1250 (0.70) | 19.1597 | `[0.0216, 0.0240]` | **19.1381** | **FA wins (+1.345)** | **FA wins (+0.677)** |
| 8 | 0.4 | Arch. | 21.0576 | 21.3085 | **21.2177** | 22.7444 (1.00) | 22.0704 | `[0.8528, 1.0129]` | 21.3726 | **NN wins (-0.762)** | **NN wins (-0.853)** |
| 9 | 0.2 | Arch. | 17.0072 | 17.2488 | 17.1776 | 18.5922 (0.65) | 17.2952 | `[0.2321, 0.2880]` | **17.0631** | **NN wins (-0.046)** | **NN wins (-0.118)** |

**Key Takeaways for Retailers:**
- **Archived exact-radius matches (6/6 at $r \ge 0.2$):** Both `GREEN` and `BLACK` beat globally optimal same-radius `SRO-FA` on **6/6 (100%)** seeds, proving strictly positive `SRO-FA` approximation error (`0.23–0.85+`) on every non-trivial radius.
- **Complete 10/10 exact-radius matches (adding 4 pilot solves at $r=0.03$):** `GREEN` and `BLACK` beat same-radius `SRO-FA` on **8/10** seeds and lose on **2/10** (seeds 5 & 7, where at $r=0.03$ most balls sit inside isolated cells so `SRO-FA` achieves 0.0000% and 0.126% global gap while `GREEN` returned the unoptimized nominal checkpoint!). This corrects any over-interpretation of the Nov 26 frozen-radius comparison (9/10 wins, which penalized `SRO-FA` for being evaluated far from its own CV radius).
- **SRO-FA+LDR (`R3, f=0`):** Even using its conservative upper-bound LP, `FA+LDR` beats `GREEN` on **9/10** seeds on training SRO objective and splits **5/10 vs 5/10** with `BLACK` (`BLACK` wins all 5 at $r \ge 0.4$ and seed 3 at $r=0.2$; `FA+LDR` wins all 4 at $r=0.03$ plus seed 9 at $r=0.2$). Yet **out of sample (Protocol A, Section 2.4)**, `FA+LDR` barely improves over `FA` (`21.301` vs `21.360` at $N=50$) and still loses substantially to `GREEN` (`20.545`)!

---

### 2.4 Out-of-Sample (OOS) & Validation Performance (Strictly Separating Fixed-Radius vs. CV-Selected)

- **Retailers Protocol A (validation-selected radius on identical 80/20 split, reused 10,000-scenario `seed=9999` test set, 10 seeds):**
  - **R3 ($f=0$):** Neural CCG (`GREEN`) **20.545 / 19.866 / 19.682** ($N=50/200/800$) vs. `SRO-FA` **21.360 / 20.552 / 19.987** (Neural wins **9/10, 9/10, 10/10**; $-3.8\%, -3.3\%, -1.5\%$; Wilcoxon $p = 0.006, 0.004, 0.002$) vs. `SRO-FA+LDR` **21.301 / 20.545 / 19.965** (only $-0.058, -0.007, -0.022$ vs `SRO-FA`, wins 6/10, 5/10, 7/10; clipping 6.3/3.6/1.3%, capacity-scaling 4.9/4.2/1.4%).
  - **R10 ($f=0$):** Neural CCG **73.006 / 69.291 / 68.247** vs. `SRO-FA` **73.892 / 72.590 / 72.289** (after Nov 25 edge extension; Neural wins **9/10, 10/10, 10/10**; $-1.2\%, -4.5\%, -5.6\%$; Wilcoxon $p = 0.084, 0.002, 0.002$).
  - **R3 ($f=0.1$, shipping):** Neural CCG **20.817 / 20.342 / 19.967** vs. `SRO-FA` **21.553 / 20.865 / 20.239** (Neural wins **10/10** at all three $N$; $-3.4\%, -2.5\%, -1.3\%$; Wilcoxon $p = 0.002$).
  - **Retailers Protocol B (fixed-radius full-$N$):** Neural CCG is cheaper at every matched radius except $\rho=1.5$ in R3 ($N=800$, SRO-FA cheaper 9/10 by 0.107, Holm Wilcoxon $p=0.02$). Full-$N$ `FA+LDR` best hindsight test means on R3: `21.147 @ 0.75`, `20.381 @ 0.6`, `19.923 @ 0.5` ($N=50/200/800$; 30–53% test points clipped/scaled across grid).

- **Hydro Base setting ($N=50$, 5-fold CV-selected radius, matched `test_seed=5000000`, 19,999 non-negative paths, 10 seeds):**
  - Perfect information: **4,411.5** | Data-driven SDDP: **4,438.8 (SE 3.0)** | Cost-aware nominal: **4,502.7 (9.6)** | Euclidean robust (`HVRW-E` CV): **4,618.6 (69.0)** | Euclidean nominal: **4,918.9 (112.9)** | **`SRO-LDR` (CV): 6,820.5 (162.9)** (46% paths clipped) | **`Tree3-LDR` (CV, extended grid $\le 1.0$): 8,111.2** (`8,133.5` on grid $\le 0.5$; 65% clipped) | **`Tree3-static` (CV): 14,876.3 (209.3)** (8% clipped) | **`SRO-FA static` (CV): 16,248.7 (248.6)** (20% clipped) | `SAA-LDR (r=0)`: **32,687.8 (1557.1)**.
  - Paired by seed, every Neural CCG variant beats all 4 SRO-FA/LDR variants on **10/10 seeds** by **1,900–11,700 cost units** (+48% to +252% worse OOS for SRO-LDR/FA!).

---

## 3. Small Controlled Pilot Results (Objective 3)

**Execution receipt:** `run_controlled_pilot.py`, 1 single-threaded worker (`OMP/MKL/OPENBLAS=1`, Gurobi `Threads=1`, `nice -n 19`, `HYDRO_DEMAND_SCALE=1.25`). Total elapsed wall time: **164.92 s (2.75 min)**, peak RSS **1,898.7 MB**. One earlier attempt included a single Drier `Tree3-LDR` solve (`s0 r=0.5`, 221,586 vars) which exceeded **>200 s** under `nice -n 19` and was stopped cleanly without substituting any fallback. All completed pilot LPs passed `OPTIMAL` status and independent worst-case checks (`max_worst_case_violation <= 1e-11`).

**Table 3: Hydro Controlled Pilot — Drier setting ($N=50$), Base $r=1.5$ ($N=50$), and Base $N=200$ ($r=0.1$):**

| Setting / Instance | Exact Dual $L_{\mathrm{global}}$ | Neural CCG UB (`HVRW-E` / `HWQ-E` / `HVRW-CA`) | Method | LP Obj (Exact) | Gap vs $L_{\mathrm{global}}$ | NN Beats LP? | OOS Mean (20k nonneg) | No-Clip Share | Total Wall (s) | Vars / Constrs |
|---|---:|---|---|---:|---:|---|---:|---:|---:|---|
| **Drier N=50, s0, r=0.2** | 16,459.83 | `16,519.2` / `16,713.8` / `16,469.2` | `SRO-LDR` | 17,033.02 | 3.48% | **All 3 win** | 15,949.7 | 41.4% | 18.92 | 27.7k / 59.7k |
| | | *(OOS: HVRW-E 13,938, CA 13,864)* | `FA-static` | 22,295.10 | 35.45% | **All 3 win** | 29,867.1 | 66.3% | 2.17 | 8.9k / 4.5k |
| | | | `Tree3-stat` | 26,262.64 | 59.56% | **All 3 win** | 26,484.7 | 98.3% | 0.26 | 1.6k / 27.6k |
| **Drier N=50, s0, r=0.3** | 17,234.82 | `17,316.8` / `17,416.1` / *timeout* | `SRO-LDR` | 17,900.12 | 3.86% | **Both win** | 15,533.7 | 53.1% | 22.17 | 27.7k / 59.7k |
| | | *(OOS: HVRW-E 14,157, HWQ 14,080)* | `FA-static` | 25,161.64 | 45.99% | **Both win** | 27,430.9 | 89.3% | 1.59 | 8.9k / 4.5k |
| | | | `Tree3-stat` | 27,347.41 | 58.68% | **Both win** | 27,365.7 | 99.1% | 0.54 | 1.6k / 28.9k |
| **Drier N=50, s0, r=0.5** | 18,805.94 | `18,992.5` / `18,874.6` / *timeout* | `SRO-LDR` | 19,559.14 | 4.01% | **Both win** | 15,476.0 | 73.8% | 13.76 | 27.7k / 59.7k |
| | | *(OOS: HVRW-E 13,890, HWQ 14,331)* | `FA-static` | 28,575.18 | 51.95% | **Both win** | 28,477.5 | 98.0% | 1.39 | 8.9k / 4.6k |
| | | | `Tree3-stat` | 29,665.73 | 57.75% | **Both win** | 29,477.1 | 99.7% | 0.37 | 1.6k / 31.1k |
| **Drier N=50, s1, r=0.5** | 17,708.73 | `17,727.3` / `17,794.7` / *timeout* | `SRO-LDR` | 18,326.30 | 3.49% | **Both win** | 15,420.5 | 78.9% | 12.55 | 27.7k / 59.7k |
| | | *(OOS: HVRW-E 13,855, HWQ 14,085)* | `FA-static` | 29,200.81 | 64.89% | **Both win** | 28,844.0 | 98.3% | 2.46 | 8.9k / 4.6k |
| | | | `Tree3-stat` | 28,680.67 | 61.96% | **Both win** | 28,650.7 | 99.4% | 0.54 | 1.6k / 31.1k |
| **Drier N=50, s2, r=0.2** | 15,300.11 | `15,327.9` / `15,845.0` / `15,356.2` | `SRO-LDR` | 15,646.12 | 2.26% | **HVRW-E/CA win; HWQ loses** | 15,345.1 | 35.5% | 13.99 | 27.7k / 59.7k |
| | | *(OOS: HVRW-E 13,831, CA 13,826)* | `FA-static` | 21,737.20 | 42.07% | **All 3 win** | 27,099.8 | 74.3% | 1.25 | 8.9k / 4.5k |
| | | | `Tree3-stat` | 25,322.16 | 65.50% | **All 3 win** | 25,727.6 | 98.2% | 0.49 | 1.6k / 27.6k |
| **Base N=50, s0, r=1.5** | 15,347.21 | `—` / `18,780.5` / `—` | `SRO-LDR` | **18,374.61** | **19.73%** | **LDR beats HWQ (-405.9)** | *n/a* | *n/a* | 12.09 | 27.7k / 59.7k |
| **Base N=200, s0, r=0.1** | 4,902.48 | `4,912.1` *(0.20% gap)* | `SRO-LDR` | 7,554.14 | **54.09%** | **HVRW-E wins (-2,642)** | *n/a* | *n/a* | 37.97 | 27.7k / 124.5k |
| | | | `FA-static` | 9,535.06 | 94.49% | **HVRW-E wins (-4,623)** | *n/a* | *n/a* | 6.27 | 35.4k / 18.1k |
| | | | `Tree3-stat` | 19,376.30 | 295.23% | **HVRW-E wins (-14,464)** | *n/a* | *n/a* | 0.43 | 1.7k / 95.1k |

*(Drier test references on the identical 20,000-path `test_seed=8000000` draw, 0 negative paths: PI = 13,755.0; HVRW-CA CV = 13,820.9; HVRW-E CV = 13,855.7; SDDP = 13,875.3; TS-DDR = 13,882.8; HWQ-E CV = 14,371.6; Greedy = 14,815.6.)*

---

## 4. Measured Runtime Accounting & Feasibility Scaling Estimates (Objective 4)

### 4.1 Archived Measured Per-Job Runtime Summary (All Single-Threaded Workers, `gold-srv2`)

| Domain & Method | $N$ (Train) | Completed Runs | Mean (s) | Median (s) | Min (s) | Max (s) | Size / Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Hydro Base `SRO-LDR` (refits, $r \le 0.5$) | 50 | 70 | 7.82 | 8.02 | 4.53 | 9.73 | 27.7k vars, 59.7k constrs (Gurobi barrier) |
| Hydro Base `SRO-LDR` (refits, $r \in [0.65,1]$) | 50 | 16 *(4 seeds)* | 7.63 | 7.46 | 6.55 | 9.30 | Same LP size; seeds 2, 5–9 incomplete |
| Hydro Base `SRO-FA static` (refits) | 50 | 70 | 1.14 | 1.14 | 0.99 | 1.36 | 8.9k vars, 4.5k constrs |
| Hydro Base `Tree3-static` (refits) | 50 | 70 | 0.17 | 0.15 | 0.10 | 0.29 | 1.6k vars, 26.4k constrs |
| Hydro Base `Tree3-LDR` (refits, $r \le 0.5$) | 50 | 70 | 44.37 | 42.62 | 10.17 | 81.87 | 221.6k vars, 343k constrs |
| Hydro Base `Tree3-LDR` (refits, $r=0.65, 0.7$) | 50 | 20 | 125.70 | 80.41 | 52.38 | **956.94** | Severe barrier/crossover tail |
| Hydro Base `Tree3-LDR` (refits, $r=0.8, 1.0$) | 50 | 20 | 207.80 | 169.14 | 102.77 | 346.17 | 361k constrs |
| Hydro Base Neural CCG `HWQ-E` / `HVRW-E` / `HVRW-CA` | 50 | 60 / 60 / 57 | 211.7 / 475.7 / 10,365 | 212.4 / 378.4 / 3,882 | 179.8 / 323.2 / 1,120 | 254.2 / 1,625 / **50,851** | `HVRW-CA` failed AP timeout at $r=0.3, 0.5$ |
| Retailers Proto A `SRO-FA` R3 ($f=0$) | 50 / 200 / 800 (40/160/640) | 230 / 170 / 170 | 0.05 / 0.38 / 5.99 | 0.05 / 0.23 / 1.73 | 0.03 / 0.07 / 0.24 | 0.18 / 2.16 / 77.47 | Exact LP (partition + solve + val) |
| Retailers Proto A `SRO-FA` R10 ($f=0$) | 50 / 200 / 800 | 170 / 170 / 170 | 0.17 / 2.37 / 237.61 | 0.13 / 0.52 / 3.60 | 0.06 / 0.17 / 0.88 | 0.75 / 33.48 / **3,852.7** | Edge $r=2$ at N800 took **25,563 s (7.1 h)**! |
| Retailers Proto A `SRO-FA` R3 ($f=0.1$) | 50 / 200 / 800 | 340 / 340 / 340 | 0.15 / 5.19 / 782.22 | 0.09 / 1.02 / 11.07 | 0.03 / 0.09 / 0.40 | 1.34 / 43.46 / **8,154.2** | MILP 1% gap; 120 / 480 / 1,920 binaries |
| Retailers Proto A `SRO-FA+LDR` R3 ($f=0$) | 50 / 200 / 800 | 230 / 170 / 170 | 0.22 / 6.93 / 1,116.1 | 0.17 / 1.18 / 42.30 | 0.06 / 0.21 / 1.10 | 1.02 / 166.6 / **31,773** | Full-$N$ N800 max: **63,989 s (17.8 h)**! |
| Retailers Proto A Neural CCG (`GREEN` R3 $f=0$, selected) | 50 / 200 / 800 | 10 / 10 / 10 | 189.8 / 294.4 / 370.8 | — | — | — | Plus nominal 37.6 / 149.8 / 170.1 s (excludes discarded radii) |

### 4.2 Empirically-Calibrated Feasibility Estimates Across Target Campaign Scales

**Crucial distinction:** **$N=200$ trajectories per seed** (larger LP size per training set) vs. **200 independent training-data seeds** (200× embarrassingly parallel replicates of a fixed-$N$ workflow). Estimates below assume **30 concurrent single-threaded workers** on `gold-srv2` (with longest jobs scheduled first, Hydro = 42 LPs/seed for 5-fold CV + 7 refits over $\{0..0.5\}$, Retailers = Protocol A full radius grid per seed). Complete 52-row table in `feasibility_estimates.csv` & `.json`.

| Campaign Scale | Problem & Method | Total LPs | Est. Total CPU-h | Est. Wall-h (30 workers) | Max Single LP | Est. Peak RAM | Feasibility Assessment |
|---|---|---:|---:|---:|---:|---:|---|
| **1. 20 seeds, $N=50$** | Hydro Base `SRO-LDR` (10 new + 10 done) | 840 | 1.58 h | **0.05 h (~3 min)** | ~10 s | 24 GB | **TRIVIAL** |
| | Hydro Drier `SRO-LDR` (20 new) | 840 | 3.22 h | **0.11 h (~7 min)** | ~22 s | 24 GB | **EASY** |
| | Hydro Base/Drier `SRO-FA static` | 840 | 0.23 h | **<1 min** | ~2.5 s | 12 GB | **TRIVIAL** |
| | Hydro Base/Drier `Tree3-LDR` | 840 | 8.89 h | **~0.3–1.0 h** | **957 s** | 75 GB | **MODERATE / TAIL-RISKY** |
| | Retailers R3 / R10 / Ship `SRO-FA` & R3 `FA+LDR` | 340–680 | 0.01–0.03 h | **<1 min** | 1.3 s | 6–9 GB | **TRIVIAL** |
| **2. 10 seeds, $N=200$** | Hydro Base `SRO-LDR` | 420 | 3.67 h | **0.12 h (~7 min)** | ~60 s | 45 GB | **EASY** *(38s at $r=0.1$)* |
| *(existing cohorts)* | Hydro Drier `SRO-LDR` | 420 | 7.33 h | **0.24 h (~15 min)** | ~120 s | 45 GB | **EASY** |
| | Hydro Base/Drier `SRO-FA static` | 420 | 0.61 h | **~1.2 min** | ~10 s | 24 GB | **TRIVIAL** |
| | Hydro Base/Drier `Tree3-LDR` | 420 | ~175 h | **~9+ h (20 w)** | **>3,600 s** | ~100 GB | **HIGH RISK / NOT RECOMMENDED** |
| | Retailers R3 / R10 / Ship `SRO-FA` & R3 `FA+LDR` | 170–340 | 0.02–0.49 h | **<2 min** | 167 s | 9–24 GB | **TRIVIAL / EASY** *(already done!)* |
| **3. 20 seeds, $N=200$** | Hydro Base `SRO-LDR` | 840 | 7.33 h | **0.24 h (~15 min)** | ~60 s | 45 GB | **EASY** |
| | Hydro Drier `SRO-LDR` | 840 | 14.67 h | **0.49 h (~30 min)** | ~120 s | 45 GB | **EASY** |
| | Retailers R3 / R10 / Ship `SRO-FA` & R3 `FA+LDR` | 340–680 | 0.04–0.98 h | **<3 min** | 167 s | 9–24 GB | **TRIVIAL / EASY** |
| **4. 200 seeds, $N=50$** | Hydro Base `SRO-LDR` | 8,400 | 15.83 h | **0.53 h (~32 min)** | ~10 s | 24 GB | **EASY** |
| | Hydro Drier `SRO-LDR` | 8,400 | 32.22 h | **1.07 h** | ~22 s | 24 GB | **EASY** |
| | Retailers R3 / R10 / Ship `SRO-FA` & R3 `FA+LDR` | 3.4k–6.8k | 0.06–0.28 h | **<1 min** | 1.3 s | 6–9 GB | **TRIVIAL** |
| **4b. 200 seeds, $N=200$** | Hydro Base `SRO-LDR` | 8,400 | 73.33 h | **2.44 h** | ~60 s | 45 GB | **FEASIBLE** |
| | Hydro Drier `SRO-LDR` | 8,400 | 146.67 h | **4.89 h** | ~120 s | 45 GB | **MODERATE** |
| | Retailers R3 / R10 / Ship `SRO-FA` & R3 `FA+LDR` | 3.4k–6.8k | 0.36–9.81 h | **1–20 min** | 167 s | 9–24 GB | **EASY** |
| *Reference: $N=800$* | Retailers R10 `SRO-FA` / Ship MILP / `FA+LDR` (20 vs 200 seeds) | 340–6,800 | 22–1,478 h | **1–49+ h** | **7.1–17.8 h** | 90–120 GB | **EXPENSIVE / INTRACTABLE** at 200 seeds! |

---

## 5. Decisions Requiring Supervisor / User Approval Before Any Larger Campaign

1. **Wait for idle server capacity:** `gold-srv2` currently has load ~54/72 (active Cost-aware runs). Any multi-worker sweep must wait until ongoing campaigns free capacity or use a capped worker count.
2. **Scope of Hydro expansion (`SRO-LDR` & `SRO-FA static`):**
   - **Recommended high-ROI run:** 20 seeds at $N=50$ (complete Base seeds 10–19 + Drier seeds 0–19) and 10 seeds at $N=200$ (Base + Drier) for **`SRO-LDR` only** (~1 hour total wall on 30 workers!), scored on the **current canonical test sets** (`fresh_test_seed6000000` for Base, `test_seed=8000000` for Drier) so every OOS comparison matches the 20-seed Neural CCG cohort!
   - **Recommend DROPPING `Tree3-LDR` from $N=200$ and 200-seed sweeps:** It is structurally fragile (huge barrier tails up to 957 s/LP at $N=50$), overfits out of sample (`8,111` vs `6,820` for plain `SRO-LDR` and `4,619` for `HVRW-E`), and loses to Neural CCG on 56/60 instances at $r \le 0.5$ and 10/10 at $r=1.0$.
3. **Retailers exact-dual LB upgrade & same-radius certification:**
   - Decide whether to upgrade the 10-seed Retailers R3 $N=50$ finite-tree global LBs from primal `ObjVal` diagnostics to **exact rational dual certificates** (matching Hydro Studies 3–6) and formally adopt the **same-radius `SRO-FA(r_target)`** comparison (8/10 wins for GREEN/BLACK, transparently reporting the 2/10 losses at $r=0.03$ on seeds 5 and 7) alongside the frozen-CV comparison.
   - Decide whether `SRO-FA+LDR` (R3) or a 20-seed / 200-seed Retailers expansion at $N \in \{50, 200\}$ (excluding intractable $N=800$ `FA+LDR` / shipping MILPs) is wanted for the revised manuscript.
4. **Clarify "200" scope:** Confirm whether the supervisor wants **$N=200$ trajectories** (matching existing 10-seed / 20-seed Hydro & Retailers cohorts) or **200 independent seeds** (only practical for $N \in \{50, 200\}$ SRO-FA/LDR; completely impractical for Neural CCG without massive compute).

---

## 6. Artifact Index (`/data/home/aviyac/.copilot/session-state/40c993a5-37b7-4d59-a8c9-124ec57b96f4/files/sro_fa_ldr_audit_20261209/`)

- `REPORT.md` — This full audit report.
- `build_archived_audit.py` — Read-only consolidation + exact rational dual PI bound script (`79.64 s` elapsed).
- `run_controlled_pilot.py` — Single-threaded bounded pilot script (`164.92 s` elapsed, peak RSS `1,898.7 MB`).
- `archived_audit_summary.json` — High-level verified win counts and mean gaps.
- `hydro_base_n50_matched_sro_comparison.csv` & `.json` — Complete 60-instance Base $N=50$ grid + 10 $r=1.0$ rows with exact rational dual LBs, Neural CCG UBs, all 4 LP classes, approximation-error intervals, and certified win flags.
- `retailers_matched_sro_comparison.csv` & `.json` — Archived-only 10-seed Retailers R3 $N=50$ ($N_{\mathrm{train}}=40$) table.
- `retailers_10seed_complete_sro_comparison.csv` & `.json` — Complete 10/10 Retailers table combining 6 archived exact-radius seeds + 4 pilot $r=0.03$ seeds.
- `controlled_pilot_results.json` & `hydro_pilot_sro_comparison.csv` — Full pilot measurements (Drier $N=50$, Base $r=1.5$, Base $N=200$ scaling, Retailers $r=0.03$).
- `archived_runtime_distributions.json` — Complete archived per-job wall-clock runtime distributions across Hydro and Retailers.
- `feasibility_estimates.csv` & `.json` — 52-row empirically-calibrated scaling & feasibility table across all 4 target scales.
