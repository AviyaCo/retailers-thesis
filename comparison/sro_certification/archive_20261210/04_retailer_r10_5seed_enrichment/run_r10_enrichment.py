"""5-seed Retailer R=10 random-vs-adversarial enrichment pilot (N_total=50, N_train=40, N_val=10, 6x500).

Protocol (frozen strictly from existing R=10 green N=50 validation curves before any test evaluation):
  - Common radius r = 0.4: minimizes 5-seed (s0..4) R=10 validation mean (75.5474 vs nominal 78.9647,
    -3.4173, 5/5 wins) and is modal 5-seed selection (3/5; tied modal 4/10 on s0..9), strictly interior
    on [0, 1.5]. No equivalence to R=3 r=0.2 is assumed.
  - Arms: nominal, random, adversarial. All 3 start from each seed's identical archived validation-selected
    nominal checkpoint (from green R10 N50 lr_selection) and use the seed's validation-selected LR
    (s0: 0.01, s1: 0.05, s2: 0.005, s3: 0.05, s4: 0.005).
  - Matched training budget: 6 rounds x 500 Adam updates (patience 501; 3,000 updates/arm);
    pool slots [1,1,1,1,1,1] (nominal) vs [2,3,4,5,6,7] (random & adversarial).
  - Exact rational dual global lower bound (R=10 finite-tree LP on union of centers + adversarial
    witnesses of all 3 arms, zero dual violation in fractions.Fraction).
  - Independent final AP sweep (r10_adversary.solve_ap, 30s/box cap, Threads=1) on every final policy.
  - OOS evaluation on BOTH fresh independent test draw (seed=20261215, 10,000 paths) and reused
    benchmark test draw (seed=9999, 10,000 paths).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _k in THREADS:
    os.environ[_k] = "1"
os.environ.setdefault("GRB_LICENSE_FILE", "/data/home/aviyac/gurobi.lic")

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/home/aviyac/retailers_experiment")
CAMPAIGN_HIST = ROOT / "workspace/05_history/original_paths/retailers_moreau_training_selected/green_R10_N50_N200_N800_20260924"
CAMPAIGN_PHYS = ROOT / "green/runs/R10_N50_N200_N800"
R10_RES_N50 = CAMPAIGN_PHYS / "results/20260924T131056.490113+0000/N50"
PYTHON = "/data/home/aviyac/ap_env/bin/python"

SEEDS = (0, 1, 2, 3, 4)
ARMS = ("nominal", "random", "adversarial")
RADIUS = 0.4
ROUNDS = 6
EPOCHS = 500
PATIENCE = 501
REUSED_TEST_SEED = 9999
FRESH_TEST_SEED = 20261215
N_TEST = 10000


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(p: Path, obj: object) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(p)


def collect_r10_validation_curves() -> dict:
    """Summarize archived R=10 green N=50 validation curves (seeds 0..9 and 0..4) justifying r=0.4."""
    by_r = {}
    picks = {}
    for s in range(10):
        d = json.loads((R10_RES_N50 / f"radius_selection/seed_{s}/result.json").read_text())
        picks[str(s)] = d.get("selection", {}).get("selected_radius", d.get("winner", {}).get("radius"))
        for ev in d["evaluations"]:
            by_r.setdefault(float(ev["radius"]), []).append(float(ev["mean"]))
    curve = []
    v0_10 = np.array(by_r[0.0])
    v0_5 = v0_10[:5]
    for r, vals in sorted(by_r.items()):
        v10 = np.array(vals)
        v5 = v10[:5]
        curve.append(dict(
            radius=r,
            mean_10seed=float(v10.mean()), sd_10seed=float(v10.std(ddof=1)),
            delta_vs_0_10seed=float(np.mean(v10 - v0_10)), wins_vs_0_10seed=int((v10 < v0_10).sum()),
            mean_5seed=float(v5.mean()), sd_5seed=float(v5.std(ddof=1)),
            delta_vs_0_5seed=float(np.mean(v5 - v0_5)), wins_vs_0_5seed=int((v5 < v0_5).sum()),
        ))
    return dict(
        selected_radius_for_pilot=RADIUS,
        rationale=(
            "Selected strictly from archived R=10 green N=50 validation curves (zero test access): "
            "r=0.4 achieves the lowest 5-seed validation mean (75.5474 vs nominal 78.9647, -3.4173, 5/5 wins) "
            "and is the modal 5-seed selection (3/5; tied modal 4/10 across s0..9), while remaining strictly "
            "interior on [0, 1.5]. No equivalence with R=3 r=0.2 is assumed."
        ),
        archived_selected_radii_s0_9=picks,
        validation_curves=curve,
    )


def map_historical_path(p_str: str) -> Path:
    p = Path(p_str)
    if p.exists():
        return p
    prefix = "/data/home/aviyac/retailers_moreau_training_selected/green_R10_N50_N200_N800_20260924/"
    if p_str.startswith(prefix):
        return CAMPAIGN_PHYS / p_str[len(prefix):]
    raise FileNotFoundError(p_str)


def random_points(centers: np.ndarray, radius: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo = np.maximum(0.0, centers - radius)
    hi = centers + radius
    pts = rng.uniform(lo, hi)
    return np.clip(pts, lo, hi)


def ap_sweep_r10(model, centers: np.ndarray, radius: float, folder: Path, r10_core, r10_adv, r10_pool, time_limit_s: float = 30.0):
    import gurobipy as gp
    from unittest.mock import patch

    folder.mkdir(parents=True, exist_ok=True)
    rows, points = [], []
    orig_opt = gp.Model.optimize

    def patched_opt(solver, *args, **kwargs):
        if solver.ModelName == "fixed_policy_AP":
            solver.Params.TimeLimit = time_limit_s
            solver.Params.Threads = 1
            solver.Params.LogToConsole = 0
            solver.Params.OutputFlag = 0
        return orig_opt(solver, *args, **kwargs)

    t0 = time.perf_counter()
    with patch.object(gp.Model, "optimize", patched_opt):
        for i, center in enumerate(centers):
            row = dict(sample_id=i)
            x1, x2, _ = r10_adv.solve_ap(model, center[:10], center[10:], radius, row)
            raw = np.r_[x1, x2]
            lo = np.maximum(0.0, center - radius)
            hi = center + radius
            repaired = np.clip(raw, lo, hi)
            corr = float(np.max(np.abs(raw - repaired)))
            if corr > 1e-6:
                raise ValueError(f"AP witness box violation {corr} > 1e-6 at box {i}")
            row["raw_point"] = raw.tolist()
            row["inserted_point"] = repaired.tolist()
            row["membership_correction_linf"] = corr
            rows.append(row)
            points.append(repaired)

    wall_s = time.perf_counter() - t0
    ap_inc = [float(r["incumbent"]["cost"]) if isinstance(r.get("incumbent"), dict) else float(r.get("ap_cost", r.get("cost"))) for r in rows]
    ap_ub = [float(r["bound"]) if r.get("bound") is not None else inc for r, inc in zip(rows, ap_inc)]
    n_opt = sum(1 for r in rows if int(r.get("solver_status", r.get("status", 2))) == 2)
    sweep_rec = dict(
        wall_time_s=wall_s,
        n_boxes=len(rows),
        n_optimal=n_opt,
        ap_inc_mean=float(np.mean(ap_inc)),
        ap_ub_mean=float(np.mean(ap_ub)),
        max_membership_correction=float(max(r["membership_correction_linf"] for r in rows)),
        checkpoint_state_sha256=r10_pool.state_hash(model),
    )
    write_json(folder / "sweep.json", sweep_rec)
    return np.asarray(points, dtype=np.float64), sweep_rec, rows


def run_seed_worker(seed: int, smoke: bool = False) -> int:
    """Executed INSIDE the legacy compatibility namespace so r10_* imports work verbatim."""
    sys.path.insert(0, str(CAMPAIGN_PHYS))
    sys.path.insert(0, str(HERE))
    import torch
    torch.set_num_threads(1)
    import r10_core as core
    import r10_adversary as adv
    import r10_pool as pool_mod
    import green_training as training
    import exact_tree_dual_r10 as dual10

    out_seed = HERE / ("smoke_seed0" if smoke else f"seeds/seed_{seed}")
    done_path = out_seed / "seed_result.json"
    if not smoke and done_path.exists():
        prev = json.loads(done_path.read_text())
        if prev.get("status") == "completed":
            print(f"[R10 seed {seed}] cached complete, skipping.", flush=True)
            return 0

    t_seed0 = time.perf_counter()
    started = utc()
    out_seed.mkdir(parents=True, exist_ok=True)

    # Load exact archived R=10 N=50 training centers and validation-selected nominal checkpoint & LR
    td = json.loads((R10_RES_N50 / f"initialization/seed_{seed}/training_data.json").read_text())
    centers = np.asarray(td["centers"], dtype=np.float64)
    assert centers.shape == (40, 20)
    lr_rec = json.loads((R10_RES_N50 / f"lr_selection/seed_{seed}/result.json").read_text())
    win = lr_rec["winner"]
    lr_net = float(win["lr_net"])
    nom_ckpt_path = map_historical_path(win["checkpoint"])
    assert digest_file(nom_ckpt_path) == win["checkpoint_sha256"]
    init_state = torch.load(nom_ckpt_path, map_location="cpu", weights_only=True)

    # Generate reused (seed=9999) and fresh (seed=20261215) 10,000-path R=10 test arrays using frozen generator
    def gen_test(tseed: int) -> tuple[np.ndarray, np.ndarray]:
        np.random.seed(tseed)
        x1, x2 = core.baseline.generate_data(N_TEST)
        return np.asarray(x1, dtype=np.float64), np.asarray(x2, dtype=np.float64)

    reused_x1, reused_x2 = gen_test(REUSED_TEST_SEED)
    fresh_x1, fresh_x2 = gen_test(FRESH_TEST_SEED)

    n_rounds = 1 if smoke else ROUNDS
    n_epochs = 5 if smoke else EPOCHS
    n_pat = 6 if smoke else PATIENCE

    def eval_oos(model, x1: np.ndarray, x2: np.ndarray) -> dict:
        t0 = time.perf_counter()
        with torch.no_grad():
            t1 = torch.as_tensor(x1, dtype=torch.float32)
            t2 = torch.as_tensor(x2, dtype=torch.float32)
            costs = core.evaluate_samples(model, t1, t2) if hasattr(core, "evaluate_samples") else None
            if costs is None:
                # Use baseline.Model forward/loss on 10k paths directly via restricted_objective
                pts = np.hstack([x1, x2])
                c_list = []
                for k in range(0, len(pts), 2000):
                    sub = pts[k:k+2000]
                    # Evaluate each path via model.cost / loss
                    p_obj = pool_mod.restricted_objective([sub[j:j+1] for j in range(len(sub))])(model)
                    c_list.append(p_obj.detach().cpu().numpy())
                arr = np.concatenate(c_list)
            else:
                arr = np.asarray(costs, dtype=np.float64)
        return dict(
            mean=float(arr.mean()),
            sd=float(arr.std(ddof=1)),
            se=float(arr.std(ddof=1) / math.sqrt(len(arr))),
            n=int(len(arr)),
            seconds=time.perf_counter() - t0,
        )

    arm_results = {}
    all_final_witnesses = []  # collect strictly admissible witnesses from all 3 arms for shared exact-dual LB

    for arm in ARMS:
        arm_dir = out_seed / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_t0 = time.perf_counter()
        model = core.model_from_state(init_state)
        pools = [c[None].copy() for c in centers]
        sel_s_total, mp_s_total = 0.0, 0.0
        round_logs = []

        for r_idx in range(n_rounds):
            rf = arm_dir / f"round{r_idx}"
            rf.mkdir(exist_ok=True)
            with torch.no_grad():
                pre_pool = float(pool_mod.restricted_objective(pools)(model).mean().item())
            t_sel = time.perf_counter()
            if arm == "random":
                pts = random_points(centers, RADIUS, 2026121700 + seed * 100 + r_idx)
                pools = [np.vstack([p, x]) for p, x in zip(pools, pts, strict=True)]
            elif arm == "adversarial":
                pts, sw, _ = ap_sweep_r10(model, centers, RADIUS, rf / "sel_ap", core, adv, pool_mod)
                pools = [np.vstack([p, x]) for p, x in zip(pools, pts, strict=True)]
            sel_s = time.perf_counter() - t_sel
            sel_s_total += sel_s

            obj_fn = pool_mod.restricted_objective(pools)
            mp_rec = {"Ntrain": 40}
            t_mp = time.perf_counter()
            model = training.train_model(
                model, lambda m: obj_fn(m).mean(), lr_net, rf / "mp", mp_rec,
                epochs=n_epochs, patience=n_pat,
            )
            mp_s = time.perf_counter() - t_mp
            mp_s_total += mp_s
            with torch.no_grad():
                post_pool = float(pool_mod.restricted_objective(pools)(model).mean().item())
            round_logs.append(dict(
                round=r_idx, pool_slots=int(sum(len(p) for p in pools)),
                pre_pool_obj=pre_pool, post_pool_obj=post_pool,
                sel_seconds=sel_s, mp_seconds=mp_s,
            ))

        # Save final checkpoint
        final_ck = arm_dir / "final_model.pth"
        torch.save(model.state_dict(), final_ck)
        with torch.no_grad():
            final_pool_obj = float(pool_mod.restricted_objective(pools)(model).mean().item())

        # Independent final adversarial sweep on frozen final policy
        fin_pts, fin_sw, _ = ap_sweep_r10(model, centers, RADIUS, arm_dir / "final_ap", core, adv, pool_mod)
        all_final_witnesses.append(fin_pts)

        sep_gap_pct = 100.0 * (fin_sw["ap_ub_mean"] - final_pool_obj) / max(1e-9, abs(final_pool_obj))
        oos_reused = eval_oos(model, reused_x1, reused_x2)
        oos_fresh = eval_oos(model, fresh_x1, fresh_x2)

        arm_results[arm] = dict(
            arm=arm, seed=seed, lr_net=lr_net, radius=RADIUS,
            rounds=n_rounds, epochs_per_round=n_epochs,
            checkpoint=str(final_ck), checkpoint_sha256=digest_file(final_ck),
            final_pool_obj=final_pool_obj,
            ap_inc_mean=fin_sw["ap_inc_mean"],
            ap_ub_mean=fin_sw["ap_ub_mean"],
            ap_n_optimal=fin_sw["n_optimal"],
            separation_gap_pct=sep_gap_pct,
            oos_reused=oos_reused,
            oos_fresh=oos_fresh,
            training_mp_seconds=mp_s_total,
            selection_ap_seconds=sel_s_total,
            final_ap_seconds=fin_sw["wall_time_s"],
            arm_total_seconds=time.perf_counter() - arm_t0,
            round_logs=round_logs,
        )

    # Exact rational dual finite-tree global lower bound on shared union pool (centers + all 3 arms' final AP witnesses)
    union_pools = []
    for i in range(len(centers)):
        pts_i = [centers[i].tolist()]
        seen_i = {tuple(centers[i].tolist())}
        for w_arr in all_final_witnesses:
            pt = w_arr[i].tolist()
            tpt = tuple(pt)
            if tpt not in seen_i:
                seen_i.add(tpt)
                pts_i.append(pt)
        union_pools.append(pts_i)

    cert = dual10.solve_r10_tree_exact_lower(union_pools, centers, RADIUS, out_seed / "exact_dual_lp")
    lb = float(cert["exact_dual_lower_f64"])
    for arm in ARMS:
        ub = float(arm_results[arm]["ap_ub_mean"])
        arm_results[arm]["exact_dual_lb"] = lb
        arm_results[arm]["global_gap_pct"] = 100.0 * (ub - lb) / lb

    rec = dict(
        status="completed", seed=seed, R=10, N_total=50, N_train=40, N_val=10,
        radius=RADIUS, lr_net=lr_net, rounds=n_rounds, epochs_per_round=n_epochs,
        training_data_sha256=td["data_sha256"],
        init_nominal_checkpoint=str(nom_ckpt_path),
        init_nominal_sha256=win["checkpoint_sha256"],
        started_utc=started, ended_utc=utc(),
        wall_seconds=time.perf_counter() - t_seed0,
        exact_dual_cert=cert,
        arms=arm_results,
    )
    write_json(done_path, rec)
    print(
        f"[R10 s{seed} {'SMOKE' if smoke else 'DONE'} in {rec['wall_seconds']:.1f}s] "
        f"L_exact={lb:.4f} (viol=0) | "
        + " | ".join(
            f"{a}: UB={arm_results[a]['ap_ub_mean']:.3f} (gap={arm_results[a]['global_gap_pct']:.2f}%, sep={arm_results[a]['separation_gap_pct']:.2f}%, fresh={arm_results[a]['oos_fresh']['mean']:.3f})"
            for a in ARMS
        ),
        flush=True,
    )
    return 0


def launch_seed_in_namespace(seed: int, smoke: bool = False) -> int:
    spec = importlib.util.spec_from_file_location("run_legacy", ROOT / ".consolidation_20261005/run_legacy.py")
    compat = importlib.util.module_from_spec(spec); spec.loader.exec_module(compat)
    mapping = json.loads((ROOT / ".consolidation_20261005/paths.json").read_text())
    home = Path(mapping["historical_home"])
    roots = {n: home / p for n, p in mapping["physical_roots"].items()}
    cmd = [PYTHON, "-B", str(Path(__file__)), "worker", "--seed", str(seed)] + (["--smoke"] if smoke else [])
    wrapped = compat.namespace_command(home, roots, CAMPAIGN_HIST, cmd)
    res = subprocess.run(wrapped, env={**os.environ, **dict.fromkeys(THREADS, "1")}, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"R10 seed {seed} worker failed with rc={res.returncode}")
    return 0


def paired_stats(a: list[float], b: list[float]) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_res = stats.ttest_rel(a, b) if n > 1 else None
    ci_half = float(stats.t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    return dict(
        n=n, mean_diff=float(d.mean()), sd_diff=sd, se_diff=se,
        ci95=[float(d.mean() - ci_half), float(d.mean() + ci_half)],
        wins_a_lt_b=int((d < -1e-12).sum()), ties=int((np.abs(d) <= 1e-12).sum()), losses=int((d > 1e-12).sum()),
        paired_t_p=float(t_res.pvalue) if t_res is not None and np.isfinite(t_res.pvalue) else None,
    )


def aggregate_all(sweep_wall_s: float, workers: int) -> None:
    val_info = collect_r10_validation_curves()
    seed_recs = [json.loads((HERE / f"seeds/seed_{s}/seed_result.json").read_text()) for s in SEEDS]
    by_arm = {}
    for arm in ARMS:
        by_arm[arm] = dict(
            n_seeds=len(SEEDS),
            ap_ub_mean=float(np.mean([r["arms"][arm]["ap_ub_mean"] for r in seed_recs])),
            ap_ub_sd=float(np.std([r["arms"][arm]["ap_ub_mean"] for r in seed_recs], ddof=1)),
            separation_gap_pct_mean=float(np.mean([r["arms"][arm]["separation_gap_pct"] for r in seed_recs])),
            global_gap_pct_mean=float(np.mean([r["arms"][arm]["global_gap_pct"] for r in seed_recs])),
            global_gap_pct_sd=float(np.std([r["arms"][arm]["global_gap_pct"] for r in seed_recs], ddof=1)),
            oos_fresh_mean=float(np.mean([r["arms"][arm]["oos_fresh"]["mean"] for r in seed_recs])),
            oos_fresh_sd=float(np.std([r["arms"][arm]["oos_fresh"]["mean"] for r in seed_recs], ddof=1)),
            oos_reused_mean=float(np.mean([r["arms"][arm]["oos_reused"]["mean"] for r in seed_recs])),
            oos_reused_sd=float(np.std([r["arms"][arm]["oos_reused"]["mean"] for r in seed_recs], ddof=1)),
            mp_seconds_mean=float(np.mean([r["arms"][arm]["training_mp_seconds"] for r in seed_recs])),
            sel_ap_seconds_mean=float(np.mean([r["arms"][arm]["selection_ap_seconds"] for r in seed_recs])),
            final_ap_seconds_mean=float(np.mean([r["arms"][arm]["final_ap_seconds"] for r in seed_recs])),
            arm_total_seconds_mean=float(np.mean([r["arms"][arm]["arm_total_seconds"] for r in seed_recs])),
        )
    paired = {}
    for metric, getter in [
        ("ap_ub", lambda r, a: r["arms"][a]["ap_ub_mean"]),
        ("global_gap_pct", lambda r, a: r["arms"][a]["global_gap_pct"]),
        ("oos_fresh", lambda r, a: r["arms"][a]["oos_fresh"]["mean"]),
        ("oos_reused", lambda r, a: r["arms"][a]["oos_reused"]["mean"]),
    ]:
        paired[metric] = dict(
            adv_minus_rand=paired_stats([getter(r, "adversarial") for r in seed_recs], [getter(r, "random") for r in seed_recs]),
            adv_minus_nom=paired_stats([getter(r, "adversarial") for r in seed_recs], [getter(r, "nominal") for r in seed_recs]),
            rand_minus_nom=paired_stats([getter(r, "random") for r in seed_recs], [getter(r, "nominal") for r in seed_recs]),
        )
    summary = dict(
        utc=utc(), R=10, N_total=50, N_train=40, N_val=10, seeds=list(SEEDS),
        radius=RADIUS, rounds=ROUNDS, epochs_per_round=EPOCHS,
        workers=workers, threads_per_worker=1, sweep_wall_seconds=sweep_wall_s,
        validation_radius_selection=val_info,
        by_arm=by_arm,
        paired=paired,
        per_seed=seed_recs,
    )
    write_json(HERE / "r10_enrichment_summary.json", summary)
    print("\n=== R=10 5-SEED ENRICHMENT SUMMARY (r=0.4, 6x500) ===", flush=True)
    for a in ARMS:
        b = by_arm[a]
        print(f"  {a:12s}: UB={b['ap_ub_mean']:.4f}±{b['ap_ub_sd']:.4f} | sep={b['separation_gap_pct_mean']:.3f}% | gap={b['global_gap_pct_mean']:.3f}%±{b['global_gap_pct_sd']:.3f}% | fresh10k={b['oos_fresh_mean']:.4f}±{b['oos_fresh_sd']:.4f} | reused10k={b['oos_reused_mean']:.4f}±{b['oos_reused_sd']:.4f} | wall={b['arm_total_seconds_mean']:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--workers", type=int, required=True)
    p_w = sub.add_parser("worker")
    p_w.add_argument("--seed", type=int, required=True)
    p_w.add_argument("--smoke", action="store_true")
    p_sm = sub.add_parser("smoke")
    args = parser.parse_args()

    if args.cmd == "worker":
        return run_seed_worker(args.seed, smoke=args.smoke)
    if args.cmd == "smoke":
        return launch_seed_in_namespace(0, smoke=True)
    if args.cmd == "run":
        if os.environ.get("RESEARCH_WORKERS") != str(args.workers):
            raise ValueError("Must run through shared queue (RESEARCH_WORKERS)")
        write_json(HERE / "protocol.json", dict(
            utc=utc(), R=10, N_total=50, N_train=40, N_val=10, seeds=list(SEEDS),
            radius=RADIUS, rounds=ROUNDS, epochs_per_round=EPOCHS, patience=PATIENCE,
            reused_test_seed=REUSED_TEST_SEED, fresh_test_seed=FRESH_TEST_SEED, n_test=N_TEST,
            validation_selection=collect_r10_validation_curves(),
        ))
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(launch_seed_in_namespace, s, False) for s in SEEDS]
            for fut in as_completed(futs):
                fut.result()
        aggregate_all(time.perf_counter() - t0, args.workers)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
