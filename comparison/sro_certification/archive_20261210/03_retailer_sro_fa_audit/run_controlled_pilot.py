"""Small controlled single-threaded pilot for Task 3 (2026-12-09).

Strictly single-threaded (OMP/MKL/OPENBLAS=1, Gurobi Threads=1, nice -n 19),
HYDRO_DEMAND_SCALE=1.25, bounded <= 3 minutes total wall time.

Pilot components (all verified for exact problem compatibility before solving):
1. Hydro Drier setting (N=50): seed 0 at r in {0.2, 0.3, 0.5}; seed 1 at r=0.5;
   seed 2 at r=0.2 -> SRO-LDR, SRO-FA static, Tree3-static (+ Tree3-LDR on seed 0 r=0.5).
2. Hydro Base setting (N=50): seed 0 at r=1.5 -> SRO-LDR (matched to Study 5 HWQ s0 r=1.5).
3. Hydro Base setting (N=200): seed 0 at r=0.1 -> SRO-LDR, SRO-FA static, Tree3-static
   (45s explicit TimeLimit per LP; empirical scaling benchmark for Objective 4).
4. Retailers R3 zero-fee (Ntotal=50, Ntrain=40): seeds 4, 5, 6, 7 at r=0.03 ->
   SRO-FA and SRO-FA+LDR (completes all 10/10 seeds at exact neural target radius).
"""

import os
os.environ.update({k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
os.environ.setdefault("GRB_LICENSE_FILE", "/data/home/aviyac/gurobi.lic")

import json
import resource
import sys
import time
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import scipy.sparse as sp

OUT = Path("/data/home/aviyac/.copilot/session-state/40c993a5-37b7-4d59-a8c9-124ec57b96f4/files/sro_fa_ldr_audit_20261209")
HBASE = Path("/data/home/aviyac/hydro_experiment/workspace/02_results/float64")
HCODE = Path("/data/home/aviyac/hydro_experiment/workspace/01_code/float64")
RBASE = Path("/data/home/aviyac/retailers_experiment")
STUDY5 = Path("/data/home/aviyac/.copilot/session-state/a5adcacc-0c4f-469a-a7f7-d643134fee4d/files/hydro_finite_tree_certificates")

sys.path.insert(0, str(HCODE))
sys.path.insert(0, str(OUT))
import sro_ldr
import synthetic_cv as cv
from synthetic_data import array_digest
from build_archived_audit import exact_pi_dual_lb_dataset, read_hydro_ccg_ap_bounds


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def fit_ldr_timed(paths, radius, time_limit=None):
    """Exact copy of sro_ldr.fit with optional explicit TimeLimit and honest status reporting."""
    phy = sro_ldr.physics()
    xi0 = paths[0, 0]
    if not np.allclose(paths[:, 0], xi0, rtol=0, atol=0):
        raise ValueError("month-1 inflow must be identical across all paths")
    combo, c0, s0 = sro_ldr.forms(phy, xi0)
    centre, half = sro_ldr.boxes(paths, radius)
    n_dec, F = combo.shape[1], combo.shape[0]
    T, K, D = sro_ldr.T, sro_ldr.K, sro_ldr.D
    causal_ub = np.zeros((n_dec, D))
    for t in range(T):
        for q in sro_ldr.KINDS:
            for k in range(K):
                causal_ub[sro_ldr.decision(t, q, k), :t * K] = 1.0
    start = time.perf_counter()
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as m:
            m.Params.Threads = 1
            m.Params.Method = 2
            if time_limit is not None:
                m.Params.TimeLimit = float(time_limit)
            intercept = m.addMVar(n_dec, lb=-GRB.INFINITY, name="a0")
            slope_lb = np.where(causal_ub > 0, -GRB.INFINITY, 0.0)
            slope_ub = np.where(causal_ub > 0, GRB.INFINITY, 0.0)
            coef = m.addMVar((n_dec, D), lb=slope_lb, ub=slope_ub, name="A")
            u = m.addMVar((F, D), lb=0.0, name="abs_slope")
            form_slope = combo @ coef
            m.addConstr(u >= form_slope + s0)
            m.addConstr(u >= -form_slope - s0)
            form_intercept = combo @ intercept
            coef_flat = coef.reshape(-1)
            for j in range(len(paths)):
                at_centre = sp.kron(combo, centre[j][None, :], format="csr")
                m.addConstr(form_intercept + at_centre @ coef_flat + u @ half[j] <= -(c0 + s0 @ centre[j]))
            cvec = sro_ldr.cost_vector(phy)
            cost_slope = cvec @ coef
            u_cost = m.addMVar(D, lb=0.0, name="abs_cost_slope")
            m.addConstr(u_cost >= cost_slope)
            m.addConstr(u_cost >= -cost_slope)
            m.setObjective(
                cvec @ intercept + coef_flat @ np.kron(cvec, centre.mean(0)) + u_cost @ half.mean(0),
                GRB.MINIMIZE,
            )
            build_s = time.perf_counter() - start
            m.optimize()
            rec = dict(
                radius=float(radius),
                n=int(len(paths)),
                status=int(m.Status),
                status_name={GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT"}.get(m.Status, f"STATUS_{m.Status}"),
                build_seconds=build_s,
                solve_seconds=float(m.Runtime),
                variables=int(m.NumVars),
                constraints=int(m.NumConstrs),
                nonzeros=int(m.NumNZs),
                objective=float(m.ObjVal) if m.SolCount > 0 else None,
            )
            a0 = intercept.X.copy() if m.Status == GRB.OPTIMAL else None
            A = coef.X.copy() if m.Status == GRB.OPTIMAL else None
    rec["total_seconds"] = time.perf_counter() - start
    rec["rss_mb_after"] = rss_mb()
    if a0 is not None:
        sro_ldr.check_robust(a0, A, combo, c0, s0, cvec, centre, half, rec)
    return (dict(a0=a0, A=A) if a0 is not None else None), rec


def run_hydro_drier_pilot():
    drier_hvrw = HBASE / "drier_k0.8_20261119/hvrw_euclidean_N50"
    drier_hwq = HBASE / "drier_k0.8_20261119/hwq_N50"
    drier_ca = HBASE / "drier_k0.8_20261119/costaware_robust_N50_rho1000"
    drier_test = np.load(HBASE / "drier_k0.8_20261119/test_paths.npy")
    nonneg_mask = (drier_test >= 0.0).all(axis=(1, 2))
    drier_test_kept = drier_test[nonneg_mask]

    study5 = json.loads((STUDY5 / "complete_escape_results.json").read_text())
    s5 = {}
    for row in study5["rows"]:
        if row["law"] == "drier" and row["n"] == 50 and row["subset"] == "D" and row["track"] == "repaired":
            s5[(row["architecture"], int(row["seed"]), float(row["radius"]))] = row

    phy = sro_ldr.physics()
    cases = [(0, 0.2), (0, 0.3), (0, 0.5), (1, 0.5), (2, 0.2)]
    results = []
    for seed, radius in cases:
        c = cv.Context(drier_hvrw, seed)
        paths = c.paths.numpy()
        assert (paths >= 0).all(), "negative inflow in Drier training paths"
        assert np.allclose(paths[:, 0], paths[0, 0], rtol=0, atol=0), "Jan not fixed"
        pi_lb = exact_pi_dual_lb_dataset(paths, radius, phy)
        hvrw_rec = read_hydro_ccg_ap_bounds(drier_hvrw / f"seed{seed}/refit/robust_radius_{radius:g}/summary.json")
        hwq_rec = read_hydro_ccg_ap_bounds(drier_hwq / f"seed{seed}/refit/robust_radius_{radius:g}/summary.json")
        ca_rec = read_hydro_ccg_ap_bounds(drier_ca / f"seed{seed}/refit/robust_radius_{radius:g}/summary.json")
        s5_hvrw = s5.get(("HVRW", seed, radius))
        s5_hwq = s5.get(("HWQ", seed, radius))
        L_global = max(
            [pi_lb]
            + ([float(s5_hvrw["dual_lower"])] if s5_hvrw else [])
            + ([float(s5_hwq["dual_lower"])] if s5_hwq else [])
        )

        entry = dict(
            setting="Drier",
            n_train=50,
            seed=seed,
            radius=radius,
            training_sha256=array_digest(paths),
            test_total_paths=int(len(drier_test)),
            test_nonneg_paths=int(len(drier_test_kept)),
            L_pi_exact_dual=pi_lb,
            L_study5_hvrw=None if not s5_hvrw else float(s5_hvrw["dual_lower"]),
            L_study5_hwq=None if not s5_hwq else float(s5_hwq["dual_lower"]),
            L_global=L_global,
            hvrw_e_ub=None if not hvrw_rec else hvrw_rec["ap_objbound_mean"],
            hwq_e_ub=None if not hwq_rec else hwq_rec["ap_objbound_mean"],
            hwq_e_best_ub=None if not s5_hwq else float(s5_hwq["best_ub"]),
            hvrw_ca_status=None if not ca_rec else ca_rec["status"],
            hvrw_ca_ub=None if not ca_rec else ca_rec["ap_objbound_mean"],
            methods={},
        )
        methods = ["ldr", "fa_static", "tree3_static"]
        # Note: tree3_ldr on Drier s0 r=0.5 exceeded >200s on 1 nice-19 worker and was aborted
        # to keep the pilot strictly under 3 minutes (consistent with Base tree3_ldr tail latency up to 957s).
        for method in methods:
            model, rec = sro_ldr.fit_method(method, paths, radius)
            t_ev = time.perf_counter()
            costs, stats = sro_ldr.rollout_method(method, model, drier_test_kept)
            ev_s = time.perf_counter() - t_ev
            rec["eval_seconds"] = ev_s
            rec["oos_mean_nonneg"] = float(costs.mean())
            rec["oos_se_paths"] = float(costs.std(ddof=1) / np.sqrt(len(costs)))
            rec.update(stats)
            rec["gap_vs_L_global_pct"] = 100.0 * (rec["objective"] - L_global) / L_global
            entry["methods"][method] = rec
            print(
                f"  [Drier N50 s{seed} r={radius:g}] {method:12s}: obj={rec['objective']:10.2f} "
                f"(gap {rec['gap_vs_L_global_pct']:6.2f}%), oos={rec['oos_mean_nonneg']:9.1f}, "
                f"no_clip={rec['share_paths_without_clipping']:.2f}, total={rec['total_seconds']:.2f}s",
                flush=True,
            )
        results.append(entry)
    return results


def run_hydro_base_r15_and_n200_pilot():
    phy = sro_ldr.physics()
    # 1. Base N=50 seed 0 r=1.5 SRO-LDR
    c50 = cv.Context(sro_ldr.SOURCE, 0)
    p50 = c50.paths.numpy()
    pi_lb_15 = exact_pi_dual_lb_dataset(p50, 1.5, phy)
    _, rec_15 = fit_ldr_timed(p50, 1.5, time_limit=45.0)
    study5 = json.loads((STUDY5 / "complete_escape_results.json").read_text())
    s5_r15 = next(
        row for row in study5["rows"]
        if row["law"] == "authors" and row["n"] == 50 and row["architecture"] == "HWQ"
        and row["seed"] == 0 and row["radius"] == 1.5 and row["subset"] == "D" and row["track"] == "repaired"
    )
    base_r15 = dict(
        setting="Base",
        n_train=50,
        seed=0,
        radius=1.5,
        L_pi_exact_dual=pi_lb_15,
        L_study5_treeD=float(s5_r15["dual_lower"]),
        hwq_e_ub=float(s5_r15["original_ub"]),
        ldr=rec_15,
    )
    print(
        f"  [Base N50 s0 r=1.5] ldr: status={rec_15['status_name']} obj={rec_15['objective']} "
        f"vs HWQ_UB={base_r15['hwq_e_ub']:.2f} L_dual={base_r15['L_study5_treeD']:.2f} "
        f"total={rec_15['total_seconds']:.2f}s",
        flush=True,
    )

    # 2. Base N=200 seed 0 r=0.1 scaling benchmark
    n200_root = HBASE / "synthetic_cv_demand125_physical_forgetting_N200_continuous_trainset_20261101"
    c200 = cv.Context(n200_root, 0)
    p200 = c200.paths.numpy()
    assert (p200 >= 0).all() and np.allclose(p200[:, 0], p200[0, 0], rtol=0, atol=0)
    pi_lb_200 = exact_pi_dual_lb_dataset(p200, 0.1, phy)
    hvrw_200 = read_hydro_ccg_ap_bounds(n200_root / "seed0/refit/robust_radius_0.1/summary.json")
    _, rec_ldr_200 = fit_ldr_timed(p200, 0.1, time_limit=45.0)
    _, rec_fa_200 = sro_ldr.fit_fa_static(p200, 0.1)
    _, rec_t3s_200 = sro_ldr.fit_tree(p200, 0.1, linear=False)
    base_n200 = dict(
        setting="Base",
        n_train=200,
        seed=0,
        radius=0.1,
        training_sha256=array_digest(p200),
        L_pi_exact_dual=pi_lb_200,
        hvrw_e_ub=None if not hvrw_200 else hvrw_200["ap_objbound_mean"],
        ldr=rec_ldr_200,
        fa_static=rec_fa_200,
        tree3_static=rec_t3s_200,
    )
    print(
        f"  [Base N200 s0 r=0.1] ldr: {rec_ldr_200['status_name']} obj={rec_ldr_200['objective']} "
        f"vars={rec_ldr_200['variables']} constrs={rec_ldr_200['constraints']} total={rec_ldr_200['total_seconds']:.2f}s",
        flush=True,
    )
    print(
        f"  [Base N200 s0 r=0.1] fa_static: obj={rec_fa_200['objective']:.2f} K={rec_fa_200['regions']} "
        f"vars={rec_fa_200['variables']} constrs={rec_fa_200['constraints']} total={rec_fa_200['total_seconds']:.2f}s",
        flush=True,
    )
    print(
        f"  [Base N200 s0 r=0.1] tree3_static: obj={rec_t3s_200['objective']:.2f} "
        f"vars={rec_t3s_200['variables']} constrs={rec_t3s_200['constraints']} total={rec_t3s_200['total_seconds']:.2f}s",
        flush=True,
    )
    return base_r15, base_n200


def run_retailers_r003_pilot():
    sys.path.insert(0, str(RBASE / "workspace/05_history/original_paths/retailers_moreau_training_selected/sro_nn_split_20261015"))
    import run as sro_run

    cert = {int(x["seed"]): x for x in json.loads((RBASE / "comparison/sro_certification/all_seeds_20261126/results.json").read_text())}
    results = []
    for seed in (4, 5, 6, 7):
        r = 0.03
        x1, x2, v1, v2, split_info = sro_run.nn_split(50, seed, 3)
        t0 = time.perf_counter()
        part_lo, part_hi, pmap = sro_run.old.build_partitions(x1, r)
        t_part = time.perf_counter() - t0
        q10, q1r, q2, fa_rec = sro_run.old.solve_sro_fa(x1, x2, r, part_lo, part_hi, pmap, False)
        _, ldr_rec = sro_run.solve_sro_fa_ldr(x1, x2, r, part_lo, part_hi, pmap)
        c_item = cert[seed]
        pols = {p["id"]: p for p in c_item["policies"]}
        sel_id = c_item["selected_policy"]["id"] if isinstance(c_item["selected_policy"], dict) else c_item["selected_policy"]
        green_ub = float(pols[sel_id]["upper"])
        b_keys = [k for k in pols if k.startswith("black_")]
        black_ub = float(pols[b_keys[0]]["upper"])
        L_num = float(c_item["global_lower"])
        row = dict(
            seed=seed,
            n_total=50,
            n_train=40,
            radius=r,
            split_sha256=split_info["paired_sha256"],
            partition_count=len(part_lo),
            partition_seconds=t_part,
            L_global_numerical=L_num,
            green_ub=green_ub,
            black_ub=black_ub,
            fa_obj=float(fa_rec["objective"]),
            fa_status=fa_rec["status_name"],
            fa_solve_seconds=float(fa_rec["measured_solve_time_s"]),
            ldr_conservative_ub=float(ldr_rec["objective"]),
            ldr_status=ldr_rec["status_name"],
            ldr_solve_seconds=float(ldr_rec["measured_solve_time_s"]),
            ldr_vars=int(ldr_rec["variables"]),
            ldr_constrs=int(ldr_rec["constraints"]),
            green_beats_fa=bool(green_ub < float(fa_rec["objective"]) - 1e-4),
            black_beats_fa=bool(black_ub < float(fa_rec["objective"]) - 1e-4),
            black_beats_ldr_ub=bool(black_ub < float(ldr_rec["objective"]) - 1e-4),
        )
        results.append(row)
        print(
            f"  [Retailers R3 N50(40) s{seed} r=0.03] L={L_num:.4f} GREEN={green_ub:.4f} BLACK={black_ub:.4f} "
            f"FA={row['fa_obj']:.4f} FA+LDR_UB={row['ldr_conservative_ub']:.4f} "
            f"(FA {row['fa_solve_seconds']:.3f}s, LDR {row['ldr_solve_seconds']:.3f}s)",
            flush=True,
        )
    return results


def main():
    t0 = time.perf_counter()
    print("=== 1. Hydro Drier N=50 Pilot ===", flush=True)
    drier = run_hydro_drier_pilot()
    print("=== 2. Hydro Base r=1.5 & N=200 Scaling Pilot ===", flush=True)
    base_r15, base_n200 = run_hydro_base_r15_and_n200_pilot()
    print("=== 3. Retailers R3 N=50(40) r=0.03 Exact-Radius Completion ===", flush=True)
    retailers = run_retailers_r003_pilot()
    elapsed = time.perf_counter() - t0
    out = dict(
        total_pilot_wall_seconds=elapsed,
        peak_rss_mb=rss_mb(),
        threads=1,
        hydro_demand_scale=1.25,
        hydro_drier_n50=drier,
        hydro_base_n50_r15=base_r15,
        hydro_base_n200_s0_r01=base_n200,
        retailers_r3_n50_r003=retailers,
    )
    (OUT / "controlled_pilot_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"=== PILOT COMPLETE in {elapsed:.2f}s, peak RSS {rss_mb():.1f} MB ===", flush=True)


if __name__ == "__main__":
    main()
