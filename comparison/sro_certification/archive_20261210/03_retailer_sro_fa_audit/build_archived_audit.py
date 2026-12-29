"""Archived SRO-FA & SRO-LDR audit across Retailers and Hydro (2026-12-09).

Read-only consolidation of archived code, formulations, compatibility checks,
matched SRO comparisons, certified error decompositions, OOS/CV summaries, and
wall-clock runtime distributions. Computes exact rational dual PI lower bounds
for the 60 Base-setting Hydro N=50 (seed, radius) cells (reusing Study 5 & 6
exact-dual finite-tree LBs where available).

Strictly single-threaded (OMP/MKL/OPENBLAS=1), HYDRO_DEMAND_SCALE=1.25.
"""

import os
os.environ.update({k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})

import csv
import hashlib
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT = Path("/data/home/aviyac/.copilot/session-state/40c993a5-37b7-4d59-a8c9-124ec57b96f4/files/sro_fa_ldr_audit_20261209")
OUT.mkdir(parents=True, exist_ok=True)

HBASE = Path("/data/home/aviyac/hydro_experiment/workspace/02_results/float64")
HCODE = Path("/data/home/aviyac/hydro_experiment/workspace/01_code/float64")
RBASE = Path("/data/home/aviyac/retailers_experiment")
SRO_SPLIT = RBASE / "workspace/05_history/original_paths/retailers_moreau_training_selected/sro_nn_split_20261015/runs"
STUDY5 = Path("/data/home/aviyac/.copilot/session-state/a5adcacc-0c4f-469a-a7f7-d643134fee4d/files/hydro_finite_tree_certificates")
STUDY6 = Path("/data/home/aviyac/.copilot/session-state/a5adcacc-0c4f-469a-a7f7-d643134fee4d/files/hydro_nearzero_finite_tree_certificates")

sys.path.insert(0, str(HCODE))
import runtime as h_runtime
import sro_ldr
import synthetic_cv as cv
from synthetic_data import array_digest


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats_summary(values):
    arr = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return dict(count=0, mean=None, median=None, min=None, max=None)
    return dict(
        count=int(len(arr)),
        mean=float(arr.mean()),
        median=float(np.median(arr)),
        min=float(arr.min()),
        max=float(arr.max()),
    )


def exact_pi_dual_lb_single_box(lo_box, phy):
    """Exact rational dual lower bound for one 12-stage 4-region Hydro PI LP at lower corner lo_box.

    Decouples across the 4 regions k=0..3. For each region k:
    min sum_t (thermal[k]*w_t + shortage[k]*r_t)
    s.t. h_t + v_t - v_{t-1} + s_t = gamma[k]*xi_t (+ v0[k] if t=0)  [water balance, dual lam_t]
         h_t + w_t + r_t - e_t = demand[t,k] - (1-gamma[k])*xi_t      [demand cover, dual mu_t]
         0 <= h_t <= H[k], 0 <= v_t <= Vmax[k], 0 <= w_t <= W[k], r_t >= 0, s_t >= 0, e_t >= 0.

    Dual feasibility for any (lam, mu) with lam_t <= 0 (from s_t >= 0), mu_t >= 0 (from e_t >= 0):
      h_t: red_h = -lam_t - mu_t -> upper bound penalty H[k] * min(0, -lam_t - mu_t)
      v_t: red_v = -lam_t + (lam_{t+1} if t<11 else 0) -> upper bound penalty Vmax[k] * min(0, red_v)
      w_t: red_w = thermal[k] - mu_t -> upper bound penalty W[k] * min(0, thermal[k] - mu_t)
      r_t: red_r = shortage[k] - mu_t >= 0 -> enforce mu_t <= shortage[k]!
    With exact rational arithmetic on binary64 constants, clipping lam_t <= 0 and 0 <= mu_t <= shortage[k]
    produces a 100% EXACT dual feasible certificate with zero dual violation!
    """
    T, K = 12, 4
    total_frac = Fraction(0)
    for k in range(K):
        # Variables: h[0..11], v[0..11], w[0..11], r[0..11], s[0..11], e[0..11] -> 60 vars
        c = np.zeros(6 * T)
        c[2 * T:3 * T] = phy["thermal"][k]
        c[3 * T:4 * T] = phy["shortage"][k]
        A_eq = np.zeros((2 * T, 6 * T))
        b_eq = np.zeros(2 * T)
        for t in range(T):
            # water: h_t + v_t - v_{t-1} + s_t = gamma*xi_t (+ v0 if t=0)
            A_eq[t, t] = 1.0
            A_eq[t, T + t] = 1.0
            if t > 0:
                A_eq[t, T + t - 1] = -1.0
            A_eq[t, 4 * T + t] = 1.0
            b_eq[t] = phy["gamma"][k] * lo_box[t, k] + (phy["v0"][k] if t == 0 else 0.0)
            # demand: h_t + w_t + r_t - e_t = demand - (1-gamma)*xi_t
            A_eq[T + t, t] = 1.0
            A_eq[T + t, 2 * T + t] = 1.0
            A_eq[T + t, 3 * T + t] = 1.0
            A_eq[T + t, 5 * T + t] = -1.0
            b_eq[T + t] = phy["demand"][t, k] - (1.0 - phy["gamma"][k]) * lo_box[t, k]
        bounds = (
            [(0.0, float(phy["H"][k]))] * T
            + [(0.0, float(phy["Vmax"][k]))] * T
            + [(0.0, float(phy["W"][k]))] * T
            + [(0.0, None)] * (3 * T)
        )
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            raise RuntimeError(f"HiGHS PI LP failed: {res.message}")
        # Extract duals (scipy sign convention: eqlin.marginals are d(obj)/d(b_eq), i.e., dual multipliers y
        # such that y^T b + sum_i u_i * min(0, c_i - (A^T y)_i) <= opt)
        y = res.eqlin.marginals
        lam = [min(Fraction(0), Fraction(float(y[t]))) for t in range(T)]
        f_short = Fraction(float(phy["shortage"][k]))
        f_therm = Fraction(float(phy["thermal"][k]))
        f_H = Fraction(float(phy["H"][k]))
        f_Vmax = Fraction(float(phy["Vmax"][k]))
        f_W = Fraction(float(phy["W"][k]))
        f_gamma = Fraction(float(phy["gamma"][k]))
        f_1mg = Fraction(1) - f_gamma
        f_v0 = Fraction(float(phy["v0"][k]))
        mu = [min(f_short, max(Fraction(0), Fraction(float(y[T + t])))) for t in range(T)]
        dual_k = Fraction(0)
        for t in range(T):
            f_xi = Fraction(float(lo_box[t, k]))
            f_dem = Fraction(float(phy["demand"][t, k]))
            bw = f_gamma * f_xi + (f_v0 if t == 0 else Fraction(0))
            bd = f_dem - f_1mg * f_xi
            dual_k += lam[t] * bw + mu[t] * bd
            red_h = -lam[t] - mu[t]
            if red_h < 0:
                dual_k += f_H * red_h
            red_v = -lam[t] + (lam[t + 1] if t < T - 1 else Fraction(0))
            if red_v < 0:
                dual_k += f_Vmax * red_v
            red_w = f_therm - mu[t]
            if red_w < 0:
                dual_k += f_W * red_w
        # Sanity check against primal obj
        if float(dual_k) > res.fun + 1e-7 * max(1.0, abs(res.fun)):
            raise RuntimeError(f"Dual bound exceeds primal: {float(dual_k)} > {res.fun}")
        total_frac += dual_k
    return total_frac


def exact_pi_dual_lb_dataset(paths, radius, phy):
    """Exact rational dual PI lower bound for N boxes (month 1 fixed, months 2..12 max(xi-r, 0))."""
    N = len(paths)
    lo = paths.copy()
    lo[:, 1:] = np.maximum(paths[:, 1:] - radius, 0.0)
    total = Fraction(0)
    for i in range(N):
        total += exact_pi_dual_lb_single_box(lo[i], phy)
    avg = total / N
    # Round downward to float64 safely
    val = float(avg)
    while Fraction(val) > avg:
        val = math.nextafter(val, -math.inf)
    return val


def read_hydro_ccg_ap_bounds(summary_path: Path):
    """Read final AP sweep ObjVal mean and ObjBound mean from a SEPARATED Hydro CCG summary.json."""
    if not summary_path.exists():
        return None
    d = json.loads(summary_path.read_text())
    st = d.get("terminal_status")
    if st != "SEPARATED":
        return dict(
            status=st or d.get("status", "FAILED"),
            n_iter=len(d.get("iterations", [])),
            runtime_s=d.get("runtime_seconds"),
            ap_runtime_s=d.get("ap_runtime_seconds"),
            mp_runtime_s=d.get("mp_runtime_seconds"),
            ap_objval_mean=None,
            ap_objbound_mean=None,
            max_mip_gap=None,
            error=d.get("error"),
        )
    cases = d["iterations"][-1]["ap"]["cases"]
    objvals, objbounds, gaps = [], [], []
    all_opt = True
    for c in cases:
        cd = json.loads(Path(c["case_path"]).read_text())
        sol = cd["ap"]["solver"]
        if sol["Status"] != 2:
            all_opt = False
        objvals.append(float(sol["ObjVal"]))
        objbounds.append(float(sol["ObjBound"]))
        gaps.append(float(sol.get("MIPGap", 0.0)))
    return dict(
        status="SEPARATED",
        all_ap_optimal=all_opt,
        n_boxes=len(cases),
        n_iter=len(d["iterations"]),
        runtime_s=d.get("runtime_seconds"),
        ap_runtime_s=d.get("ap_runtime_seconds"),
        mp_runtime_s=d.get("mp_runtime_seconds"),
        ap_objval_mean=float(np.mean(objvals)),
        ap_objbound_mean=float(np.mean(objbounds)),
        max_mip_gap=float(np.max(gaps)),
    )


def build_retailers_comparison():
    cert = json.loads((RBASE / "comparison/sro_certification/all_seeds_20261126/results.json").read_text())
    fa_prod = SRO_SPLIT / "production_v1"
    seal = json.loads((fa_prod / "selection_seal.json").read_text())
    fa_sel_map = {
        (x["method"], x["case"], x["n"], x["seed"]): x
        for x in seal["selections"]
    }
    fa_test = json.loads((fa_prod / "test_results.json").read_text())["results"]
    fa_test_map = {
        (x["method"], x["case"], x["n"], x["seed"]): x
        for x in fa_test
    }
    # Also load GREEN Protocol A OOS test means
    green_val = json.loads((RBASE / "workspace/05_history/original_paths/retailers_moreau_training_selected/green_validation_R3_R10_20261015/production_v1/results.json").read_text())

    rows = []
    for item in cert:
        s = int(item["seed"])
        r = float(item["radius"])
        L_num = float(item["global_lower"])
        L_pi = float(item["pi"]["lower"]) if "pi" in item and isinstance(item["pi"], dict) and "lower" in item["pi"] else None
        pols = {p["id"]: p for p in item["policies"]}
        sel_id = item["selected_policy"]["id"] if isinstance(item["selected_policy"], dict) else item["selected_policy"]
        green_lb = float(pols[sel_id]["lower"])
        green_ub = float(pols[sel_id]["upper"])
        b_keys = [k for k in pols if k.startswith("black_")]
        black_lb = float(pols[b_keys[0]]["lower"]) if b_keys else None
        black_ub = float(pols[b_keys[0]]["upper"]) if b_keys else None
        nn_ubs = [float(p["upper"]) for p in item["policies"] if p.get("upper") is not None]
        nn_best_ub = min(nn_ubs)
        fa_frozen_lb = float(item["fa"]["lower"])
        fa_cv_rho = float(fa_sel_map[("FA", "R3", 50, s)]["rho"])
        fa_cv_test = float(fa_test_map[("FA", "R3", 50, s)]["test"]["mean"])
        ldr_cv_rho = float(fa_sel_map[("FA+LDR", "R3", 50, s)]["rho"])
        ldr_cv_test = float(fa_test_map[("FA+LDR", "R3", 50, s)]["test"]["mean"])

        # Same-radius archived FA and FA+LDR jobs
        fa_job_p = fa_prod / "jobs" / f"FA_R3_N50_s{s}_r{r:g}.json"
        ldr_job_p = fa_prod / "jobs" / f"FA_LDR_R3_N50_s{s}_r{r:g}.json"
        fa_same_obj = fa_same_status = fa_same_time = fa_same_K = None
        if fa_job_p.exists():
            jd = json.loads(fa_job_p.read_text())
            fa_same_obj = float(jd["solve"]["objective"])
            fa_same_status = jd["solve"]["status_name"]
            fa_same_time = float(jd["wall_time_s"])
            fa_same_K = int(jd["partition_count"])
        ldr_same_obj = ldr_same_status = ldr_same_time = ldr_same_vars = ldr_same_constrs = None
        if ldr_job_p.exists():
            jd = json.loads(ldr_job_p.read_text())
            ldr_same_obj = float(jd["solve"]["objective"])
            ldr_same_status = jd["solve"]["status_name"]
            ldr_same_time = float(jd["wall_time_s"])
            ldr_same_vars = int(jd["solve"]["variables"])
            ldr_same_constrs = int(jd["solve"]["constraints"])

        # Tightest known global upper bound U_global over all feasible policies
        u_cands = [nn_best_ub]
        if fa_same_obj is not None:
            u_cands.append(fa_same_obj)
        if ldr_same_obj is not None:
            u_cands.append(ldr_same_obj)
        u_global = min(u_cands)

        # Exact error decomposition for same-radius SRO-FA (when archived)
        fa_approx_lb = None
        fa_approx_ub = None
        green_beats_fa_same = None
        black_beats_fa_same = None
        nn_best_beats_fa_same = None
        if fa_same_obj is not None:
            # Note: FA LP is exact (0 zero-volume cells), solved to Gurobi OPTIMAL (gap 0)
            fa_approx_lb = max(0.0, fa_same_obj - u_global)
            fa_approx_ub = fa_same_obj - L_num
            green_beats_fa_same = bool(green_ub < fa_same_obj - 1e-4)
            black_beats_fa_same = bool(black_ub is not None and black_ub < fa_same_obj - 1e-4)
            nn_best_beats_fa_same = bool(nn_best_ub < fa_same_obj - 1e-4)

        green_beats_fa_frozen = bool(green_ub < fa_frozen_lb - 1e-4)

        rows.append(dict(
            seed=s,
            n_total=50,
            n_train=40,
            target_radius=r,
            global_lb_numerical=L_num,
            global_lb_type="Gurobi primal ObjVal (finite tree, solver-tolerance diagnostic; NOT exact rational dual)",
            pi_lb_numerical=L_pi,
            green_policy_id=sel_id,
            green_lb=green_lb,
            green_ub=green_ub,
            green_rel_gap_pct=100.0 * (green_ub - L_num) / L_num,
            black_lb=black_lb,
            black_ub=black_ub,
            black_rel_gap_pct=None if black_ub is None else 100.0 * (black_ub - L_num) / L_num,
            nn_best_ub=nn_best_ub,
            u_global=u_global,
            fa_frozen_cv_rho=fa_cv_rho,
            fa_frozen_pool_lb_at_target_r=fa_frozen_lb,
            green_beats_fa_frozen=green_beats_fa_frozen,
            fa_same_r_archived=fa_same_obj is not None,
            fa_same_r_obj=fa_same_obj,
            fa_same_r_status=fa_same_status,
            fa_same_r_K=fa_same_K,
            fa_same_r_wall_s=fa_same_time,
            fa_same_r_rel_gap_pct=None if fa_same_obj is None else 100.0 * (fa_same_obj - L_num) / L_num,
            fa_approx_err_lb=fa_approx_lb,
            fa_approx_err_ub=fa_approx_ub,
            green_beats_fa_same_r=green_beats_fa_same,
            black_beats_fa_same_r=black_beats_fa_same,
            nn_best_beats_fa_same_r=nn_best_beats_fa_same,
            green_minus_fa_same_r=None if fa_same_obj is None else green_ub - fa_same_obj,
            black_minus_fa_same_r=None if (fa_same_obj is None or black_ub is None) else black_ub - fa_same_obj,
            ldr_same_r_archived=ldr_same_obj is not None,
            ldr_same_r_conservative_ub=ldr_same_obj,
            ldr_same_r_status=ldr_same_status,
            ldr_same_r_wall_s=ldr_same_time,
            ldr_same_r_vars=ldr_same_vars,
            ldr_same_r_constrs=ldr_same_constrs,
            black_minus_ldr_ub=None if (ldr_same_obj is None or black_ub is None) else black_ub - ldr_same_obj,
            fa_cv_oos_mean=fa_cv_test,
            ldr_cv_oos_rho=ldr_cv_rho,
            ldr_cv_oos_mean=ldr_cv_test,
        ))
    return rows


def build_hydro_base_n50_comparison():
    t0 = time.perf_counter()
    phy = sro_ldr.physics()

    # Load Study 5 and Study 6 exact rational dual finite-tree LBs
    study5 = json.loads((STUDY5 / "complete_escape_results.json").read_text())
    s5_lb = {}
    for row in study5["rows"]:
        if row["law"] == "authors" and row["n"] == 50 and row["subset"] == "D" and row["track"] == "repaired":
            key = (int(row["seed"]), float(row["radius"]))
            # keep strongest exact dual LB if both HWQ & HVRW exist at same (seed, r)
            if key not in s5_lb or float(row["dual_lower"]) > s5_lb[key][0]:
                s5_lb[key] = (float(row["dual_lower"]), f"Study5_treeD_{row['architecture']}")

    study6 = json.loads((STUDY6 / "summary_12_configs.json").read_text())
    s6_rows = study6 if isinstance(study6, list) else study6.get("configs", study6.get("rows", []))
    s6_lb = {}
    for row in s6_rows:
        if row.get("law") == "authors":
            key = (int(row["seed"]), float(row["radius"]))
            val = float(row["D_lb"])
            if key not in s6_lb or val > s6_lb[key][0]:
                s6_lb[key] = (val, "Study6_treeD")

    # Load Escape 77 decomposition (40 Base HWQ-E configs)
    decomp = json.loads((HBASE / "escape_error_decomposition_20261127/decomposition.json").read_text())
    esc_hwq = {}
    for inst in decomp["instances"]:
        if inst["law"] == "authors" and inst["layer"] == "euclidean":
            esc_hwq[(int(inst["seed"]), float(inst["radius"]))] = inst

    # Helper to load archived SRO-LDR / FA / Tree3 refit records
    def load_lp_refit(folder, seed, r):
        p = HBASE / folder / f"seed{seed}/result.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return d.get("refits", {}).get(f"{r:g}")

    hvrw_e_root = HBASE / "synthetic_cv_demand125_physical_forgetting_N50_continuous_trainset_20261101"
    hwq_e_root = HBASE / "hwq_layer_20261115/robust_N50_continuous_authors_law"
    hvrw_ca_root = HBASE / "cost_aware_projection_20261104/robust_forgetting_N50_continuous_rho1000"

    radii_60 = [0.025, 0.05, 0.1, 0.2, 0.3, 0.5]
    rows = []
    pi_time = 0.0
    for s in range(10):
        c = cv.Context(sro_ldr.SOURCE, s)
        paths = c.paths.numpy()
        for r in radii_60:
            tp = time.perf_counter()
            pi_dual_lb = exact_pi_dual_lb_dataset(paths, r, phy)
            pi_time += time.perf_counter() - tp

            # Strongest exact rational dual global LB
            lb_cands = [(pi_dual_lb, "exact_rational_PI_dual")]
            if (s, r) in s5_lb:
                lb_cands.append(s5_lb[(s, r)])
            if (s, r) in s6_lb:
                lb_cands.append(s6_lb[(s, r)])
            L_global, L_src = max(lb_cands, key=lambda kv: kv[0])

            # LP baselines (exact OPTIMAL LPs on identical 50 boxes)
            ldr = load_lp_refit("sro_ldr_20261105/N50_continuous", s, r)
            fa = load_lp_refit("sro_fa_static_20261106/N50_continuous", s, r)
            t3s = load_lp_refit("sro_fa_tree3_20261106/tree3_static_N50_continuous", s, r)
            t3l = load_lp_refit("sro_fa_tree3_20261106/tree3_ldr_N50_continuous", s, r)

            # Neural CCG archived AP upper bounds
            hvrw_e = read_hydro_ccg_ap_bounds(hvrw_e_root / f"seed{s}/refit/robust_radius_{r:g}/summary.json")
            hwq_e = read_hydro_ccg_ap_bounds(hwq_e_root / f"seed{s}/refit/robust_radius_{r:g}/summary.json")
            hvrw_ca = read_hydro_ccg_ap_bounds(hvrw_ca_root / f"seed{s}/refit/robust_radius_{r:g}/summary.json")

            hwq_best_ub = hwq_e["ap_objbound_mean"] if hwq_e else None
            hwq_best_src = "plain_HWQ_E"
            if (s, r) in esc_hwq:
                eu = float(esc_hwq[(s, r)]["best"]["upper"])
                if hwq_best_ub is None or eu < hwq_best_ub:
                    hwq_best_ub = eu
                    hwq_best_src = f"escape_{esc_hwq[(s, r)]['best']['source']}"

            u_hvrw_e = hvrw_e["ap_objbound_mean"] if (hvrw_e and hvrw_e["status"] == "SEPARATED") else None
            u_hwq_orig = hwq_e["ap_objbound_mean"] if (hwq_e and hwq_e["status"] == "SEPARATED") else None
            u_hvrw_ca = hvrw_ca["ap_objbound_mean"] if (hvrw_ca and hvrw_ca["status"] == "SEPARATED") else None

            nn_ubs = [x for x in (u_hvrw_e, u_hwq_orig, hwq_best_ub, u_hvrw_ca) if x is not None]
            best_nn_ub = min(nn_ubs) if nn_ubs else None
            all_ubs = nn_ubs + [x["objective"] for x in (ldr, fa, t3s, t3l) if x is not None]
            u_global = min(all_ubs)

            def class_metrics(rec):
                if rec is None:
                    return None, None, None, None
                obj = float(rec["objective"])
                return obj, max(0.0, obj - u_global), obj - L_global, 100.0 * (obj - L_global) / L_global

            ldr_obj, ldr_apx_lb, ldr_apx_ub, ldr_gap = class_metrics(ldr)
            fa_obj, fa_apx_lb, fa_apx_ub, fa_gap = class_metrics(fa)
            t3s_obj, t3s_apx_lb, t3s_apx_ub, t3s_gap = class_metrics(t3s)
            t3l_obj, t3l_apx_lb, t3l_apx_ub, t3l_gap = class_metrics(t3l)

            rows.append(dict(
                setting="Base",
                n_train=50,
                seed=s,
                radius=r,
                L_global=L_global,
                L_global_source=L_src,
                L_pi_exact_dual=pi_dual_lb,
                u_global=u_global,
                hvrw_e_ub=u_hvrw_e,
                hvrw_e_gap_pct=None if u_hvrw_e is None else 100.0 * (u_hvrw_e - L_global) / L_global,
                hwq_e_orig_ub=u_hwq_orig,
                hwq_e_orig_gap_pct=None if u_hwq_orig is None else 100.0 * (u_hwq_orig - L_global) / L_global,
                hwq_e_best_ub=hwq_best_ub,
                hwq_e_best_source=hwq_best_src,
                hwq_e_best_gap_pct=None if hwq_best_ub is None else 100.0 * (hwq_best_ub - L_global) / L_global,
                hvrw_ca_status=None if hvrw_ca is None else hvrw_ca["status"],
                hvrw_ca_ub=u_hvrw_ca,
                hvrw_ca_gap_pct=None if u_hvrw_ca is None else 100.0 * (u_hvrw_ca - L_global) / L_global,
                best_nn_ub=best_nn_ub,
                ldr_obj=ldr_obj,
                ldr_gap_pct=ldr_gap,
                ldr_approx_err_lb=ldr_apx_lb,
                ldr_approx_err_ub=ldr_apx_ub,
                ldr_solve_s=None if ldr is None else float(ldr["solve_seconds"]),
                ldr_total_s=None if ldr is None else float(ldr["total_seconds"]),
                fa_static_obj=fa_obj,
                fa_static_gap_pct=fa_gap,
                fa_static_approx_err_lb=fa_apx_lb,
                fa_static_approx_err_ub=fa_apx_ub,
                fa_static_total_s=None if fa is None else float(fa["total_seconds"]),
                tree3_static_obj=t3s_obj,
                tree3_static_gap_pct=t3s_gap,
                tree3_static_approx_err_lb=t3s_apx_lb,
                tree3_static_approx_err_ub=t3s_apx_ub,
                tree3_static_total_s=None if t3s is None else float(t3s["total_seconds"]),
                tree3_ldr_obj=t3l_obj,
                tree3_ldr_gap_pct=t3l_gap,
                tree3_ldr_approx_err_lb=t3l_apx_lb,
                tree3_ldr_approx_err_ub=t3l_apx_ub,
                tree3_ldr_total_s=None if t3l is None else float(t3l["total_seconds"]),
                hvrw_e_beats_ldr=bool(u_hvrw_e is not None and ldr_obj is not None and u_hvrw_e < ldr_obj - 1e-4),
                hvrw_e_beats_fa_static=bool(u_hvrw_e is not None and fa_obj is not None and u_hvrw_e < fa_obj - 1e-4),
                hvrw_e_beats_tree3_static=bool(u_hvrw_e is not None and t3s_obj is not None and u_hvrw_e < t3s_obj - 1e-4),
                hvrw_e_beats_tree3_ldr=bool(u_hvrw_e is not None and t3l_obj is not None and u_hvrw_e < t3l_obj - 1e-4),
                hwq_best_beats_ldr=bool(hwq_best_ub is not None and ldr_obj is not None and hwq_best_ub < ldr_obj - 1e-4),
                hwq_best_beats_tree3_ldr=bool(hwq_best_ub is not None and t3l_obj is not None and hwq_best_ub < t3l_obj - 1e-4),
                best_nn_beats_ldr=bool(best_nn_ub is not None and ldr_obj is not None and best_nn_ub < ldr_obj - 1e-4),
                best_nn_beats_tree3_ldr=bool(best_nn_ub is not None and t3l_obj is not None and best_nn_ub < t3l_obj - 1e-4),
                hvrw_e_runtime_s=None if hvrw_e is None else hvrw_e["runtime_s"],
                hwq_e_runtime_s=None if hwq_e is None else hwq_e["runtime_s"],
                hvrw_ca_runtime_s=None if hvrw_ca is None else hvrw_ca["runtime_s"],
            ))

    # Also collect archived matched r=1.0 instances (HVRW-E ext r=1, HWQ-E ext r=1, sro_ldr desc, tree3_ldr ext2)
    extra_r1 = []
    hvrw_r1_root = HBASE / "synthetic_cv_demand125_physical_forgetting_N50_continuous_trainset_20261101_ext_r1_timed_20261121"
    hwq_r1_root = HBASE / "hwq_layer_20261115/radius_extension_euclidean_r0.75_1_20261118"
    for s in range(10):
        c = cv.Context(sro_ldr.SOURCE, s)
        paths = c.paths.numpy()
        pi_dual_lb = exact_pi_dual_lb_dataset(paths, 1.0, phy)
        L_global, L_src = (s5_lb[(s, 1.0)] if (s, 1.0) in s5_lb and s5_lb[(s, 1.0)][0] > pi_dual_lb
                           else (pi_dual_lb, "exact_rational_PI_dual"))
        ldr = load_lp_refit("sro_ldr_20261105/N50_continuous_descriptive_refits_r0.65_1_20261112", s, 1.0)
        t3l = load_lp_refit("sro_fa_tree3_20261106/tree3_ldr_N50_continuous_extension_r0.8_1", s, 1.0)
        hvrw_e = read_hydro_ccg_ap_bounds(hvrw_r1_root / f"seed{s}/refit/robust_radius_1/summary.json")
        hwq_e = read_hydro_ccg_ap_bounds(hwq_r1_root / f"seed{s}/refit/robust_radius_1/summary.json")
        u_hvrw = hvrw_e["ap_objbound_mean"] if (hvrw_e and hvrw_e["status"] == "SEPARATED") else None
        u_hwq = hwq_e["ap_objbound_mean"] if (hwq_e and hwq_e["status"] == "SEPARATED") else None
        if (s, 1.0) in esc_hwq:
            eu = float(esc_hwq[(s, 1.0)]["best"]["upper"])
            if u_hwq is None or eu < u_hwq:
                u_hwq = eu
        extra_r1.append(dict(
            setting="Base", n_train=50, seed=s, radius=1.0,
            L_global=L_global, L_global_source=L_src,
            hvrw_e_ub=u_hvrw, hwq_e_best_ub=u_hwq,
            ldr_obj=None if ldr is None else float(ldr["objective"]),
            ldr_total_s=None if ldr is None else float(ldr["total_seconds"]),
            tree3_ldr_obj=None if t3l is None else float(t3l["objective"]),
            tree3_ldr_total_s=None if t3l is None else float(t3l["total_seconds"]),
        ))

    return rows, extra_r1, dict(total_seconds=time.perf_counter() - t0, pi_dual_seconds=pi_time)


def collect_runtime_distributions():
    """Collect archived wall-clock runtime distributions for all Retailers and Hydro SRO-FA/LDR methods."""
    runtimes = {}
    # 1. Hydro SRO-LDR, FA-static, Tree3-static, Tree3-LDR (refits & CV folds)
    hydro_runs = [
        ("hydro_base_N50_sro_ldr_refits_r0_0.5", "sro_ldr_20261105/N50_continuous"),
        ("hydro_base_N50_sro_ldr_refits_r0.65_1", "sro_ldr_20261105/N50_continuous_descriptive_refits_r0.65_1_20261112"),
        ("hydro_base_N50_sro_fa_static_refits_r0_0.5", "sro_fa_static_20261106/N50_continuous"),
        ("hydro_base_N50_tree3_static_refits_r0_0.5", "sro_fa_tree3_20261106/tree3_static_N50_continuous"),
        ("hydro_base_N50_tree3_ldr_refits_r0_0.5", "sro_fa_tree3_20261106/tree3_ldr_N50_continuous"),
        ("hydro_base_N50_tree3_ldr_refits_r0.65_0.7", "sro_fa_tree3_20261106/tree3_ldr_N50_continuous_extension_r0.65_0.7"),
        ("hydro_base_N50_tree3_ldr_refits_r0.8_1", "sro_fa_tree3_20261106/tree3_ldr_N50_continuous_extension_r0.8_1"),
    ]
    for label, sub in hydro_runs:
        ref_totals, ref_solves, fold_totals, vars_list, constrs_list = [], [], [], [], []
        seeds_done = 0
        for s in range(10):
            p = HBASE / sub / f"seed{s}/result.json"
            if not p.exists():
                continue
            seeds_done += 1
            d = json.loads(p.read_text())
            for rk, rv in d.get("refits", {}).items():
                ref_totals.append(rv.get("total_seconds"))
                ref_solves.append(rv.get("solve_seconds"))
                vars_list.append(rv.get("variables"))
                constrs_list.append(rv.get("constraints"))
            for fv in d.get("folds", []):
                fold_totals.append(fv.get("total_seconds"))
        runtimes[label] = dict(
            seeds_with_result_json=seeds_done,
            refit_total_s=stats_summary(ref_totals),
            refit_solve_s=stats_summary(ref_solves),
            cv_fold_total_s=stats_summary(fold_totals),
            variables=stats_summary(vars_list),
            constraints=stats_summary(constrs_list),
        )

    # 2. Retailers Protocol A (sro_nn_split_20261015/runs/production_v1)
    fa_prod = SRO_SPLIT / "production_v1/jobs"
    by_key = {}
    for jf in sorted(fa_prod.glob("*.json")):
        d = json.loads(jf.read_text())
        if d.get("status") != "completed":
            continue
        k = f"retailers_protoA_{d['method']}_{d['case']}_N{d['n']}"
        by_key.setdefault(k, dict(wall=[], solve=[], part=[], val=[], vars=[], constrs=[], K=[])).get("wall").append(d["wall_time_s"])
        by_key[k]["solve"].append(d["solve"].get("measured_solve_time_s", d["solve"].get("gurobi_runtime_s")))
        by_key[k]["part"].append(d.get("partition_time_s"))
        by_key[k]["val"].append(d.get("validation", {}).get("wall_time_s"))
        by_key[k]["K"].append(d.get("partition_count"))
        if "variables" in d["solve"]:
            by_key[k]["vars"].append(d["solve"]["variables"])
            by_key[k]["constrs"].append(d["solve"]["constraints"])
    for k, v in sorted(by_key.items()):
        runtimes[k] = dict(
            wall_s=stats_summary(v["wall"]),
            solve_s=stats_summary(v["solve"]),
            partition_s=stats_summary(v["part"]),
            validation_s=stats_summary(v["val"]),
            partition_count=stats_summary(v["K"]),
            variables=stats_summary(v["vars"]) if v["vars"] else None,
            constraints=stats_summary(v["constrs"]) if v["constrs"] else None,
        )

    # 3. Retailers Protocol B full-N FA+LDR (full_n_v1)
    fn_jobs = SRO_SPLIT / "full_n_v1/jobs"
    if fn_jobs.exists():
        fn_by = {}
        for jf in sorted(fn_jobs.glob("*.json")):
            d = json.loads(jf.read_text())
            if d.get("status") != "completed":
                continue
            k = f"retailers_fullN_FA_LDR_R3_N{d['n']}"
            fn_by.setdefault(k, []).append(d["wall_time_s"])
        for k, vals in sorted(fn_by.items()):
            runtimes[k] = dict(wall_s=stats_summary(vals))

    return runtimes


def write_csv(path: Path, rows: list):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.perf_counter()
    ret_rows = build_retailers_comparison()
    write_csv(OUT / "retailers_matched_sro_comparison.csv", ret_rows)
    (OUT / "retailers_matched_sro_comparison.json").write_text(json.dumps(ret_rows, indent=2) + "\n")

    hydro_rows, hydro_r1, hydro_meta = build_hydro_base_n50_comparison()
    write_csv(OUT / "hydro_base_n50_matched_sro_comparison.csv", hydro_rows)
    (OUT / "hydro_base_n50_matched_sro_comparison.json").write_text(
        json.dumps(dict(grid_60=hydro_rows, extra_r1=hydro_r1, meta=hydro_meta), indent=2) + "\n"
    )

    runtimes = collect_runtime_distributions()
    (OUT / "archived_runtime_distributions.json").write_text(json.dumps(runtimes, indent=2) + "\n")

    # Compute high-level aggregate tallies for fast sanity check
    ret_arch6 = [r for r in ret_rows if r["fa_same_r_archived"]]
    summary = dict(
        elapsed_seconds=time.perf_counter() - t0,
        retailers_n50_r3=dict(
            total_seeds=len(ret_rows),
            archived_same_r_seeds=len(ret_arch6),
            green_beats_fa_frozen_count=sum(1 for r in ret_rows if r["green_beats_fa_frozen"]),
            green_beats_fa_same_r_count=sum(1 for r in ret_arch6 if r["green_beats_fa_same_r"]),
            black_beats_fa_same_r_count=sum(1 for r in ret_arch6 if r["black_beats_fa_same_r"]),
            black_beats_ldr_ub_count=sum(1 for r in ret_arch6 if r["black_minus_ldr_ub"] is not None and r["black_minus_ldr_ub"] < -1e-4),
            green_beats_ldr_ub_count=sum(1 for r in ret_arch6 if r["ldr_same_r_conservative_ub"] is not None and r["green_ub"] < r["ldr_same_r_conservative_ub"] - 1e-4),
        ),
        hydro_base_n50_grid60=dict(
            total_instances=len(hydro_rows),
            hvrw_e_beats_ldr=sum(1 for r in hydro_rows if r["hvrw_e_beats_ldr"]),
            hvrw_e_beats_fa_static=sum(1 for r in hydro_rows if r["hvrw_e_beats_fa_static"]),
            hvrw_e_beats_tree3_static=sum(1 for r in hydro_rows if r["hvrw_e_beats_tree3_static"]),
            hvrw_e_beats_tree3_ldr=sum(1 for r in hydro_rows if r["hvrw_e_beats_tree3_ldr"]),
            hwq_best_beats_ldr=sum(1 for r in hydro_rows if r["hwq_best_beats_ldr"]),
            hwq_best_beats_tree3_ldr=sum(1 for r in hydro_rows if r["hwq_best_beats_tree3_ldr"]),
            best_nn_beats_ldr=sum(1 for r in hydro_rows if r["best_nn_beats_ldr"]),
            best_nn_beats_tree3_ldr=sum(1 for r in hydro_rows if r["best_nn_beats_tree3_ldr"]),
            hvrw_ca_separated=sum(1 for r in hydro_rows if r["hvrw_ca_status"] == "SEPARATED"),
            hvrw_ca_beats_ldr=sum(1 for r in hydro_rows if r["hvrw_ca_ub"] is not None and r["hvrw_ca_ub"] < r["ldr_obj"] - 1e-4),
            hvrw_ca_beats_tree3_ldr=sum(1 for r in hydro_rows if r["hvrw_ca_ub"] is not None and r["hvrw_ca_ub"] < r["tree3_ldr_obj"] - 1e-4),
            mean_gap_pct_by_method=dict(
                hvrw_e=float(np.mean([r["hvrw_e_gap_pct"] for r in hydro_rows])),
                hwq_e_orig=float(np.mean([r["hwq_e_orig_gap_pct"] for r in hydro_rows])),
                hwq_e_best=float(np.mean([r["hwq_e_best_gap_pct"] for r in hydro_rows])),
                hvrw_ca_r_le_02=float(np.mean([r["hvrw_ca_gap_pct"] for r in hydro_rows if r["hvrw_ca_gap_pct"] is not None])),
                sro_ldr=float(np.mean([r["ldr_gap_pct"] for r in hydro_rows])),
                sro_fa_static=float(np.mean([r["fa_static_gap_pct"] for r in hydro_rows])),
                tree3_static=float(np.mean([r["tree3_static_gap_pct"] for r in hydro_rows])),
                tree3_ldr=float(np.mean([r["tree3_ldr_gap_pct"] for r in hydro_rows])),
            ),
            mean_gap_pct_by_radius={
                f"{rad:g}": dict(
                    hvrw_e=float(np.mean([r["hvrw_e_gap_pct"] for r in hydro_rows if r["radius"] == rad])),
                    hwq_e_best=float(np.mean([r["hwq_e_best_gap_pct"] for r in hydro_rows if r["radius"] == rad])),
                    hvrw_ca=None if rad > 0.2 else float(np.mean([r["hvrw_ca_gap_pct"] for r in hydro_rows if r["radius"] == rad and r["hvrw_ca_gap_pct"] is not None])),
                    sro_ldr=float(np.mean([r["ldr_gap_pct"] for r in hydro_rows if r["radius"] == rad])),
                    sro_fa_static=float(np.mean([r["fa_static_gap_pct"] for r in hydro_rows if r["radius"] == rad])),
                    tree3_static=float(np.mean([r["tree3_static_gap_pct"] for r in hydro_rows if r["radius"] == rad])),
                    tree3_ldr=float(np.mean([r["tree3_ldr_gap_pct"] for r in hydro_rows if r["radius"] == rad])),
                )
                for rad in [0.025, 0.05, 0.1, 0.2, 0.3, 0.5]
            },
        ),
        hydro_base_n50_r1_extra=hydro_r1,
    )
    (OUT / "archived_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
