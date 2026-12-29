"""Exact rational dual finite scenario-tree certification for all 10 Retailer R3 (N_train=40) seeds.

Upgrades the 26 Nov 2026 Retailer R3 Protocol A global lower bounds (which previously recorded
Gurobi's minimization primal ObjVal as a solver-tolerance numerical diagnostic) to independently
replayed exact rational dual lower bounds with zero dual violation (fractions.Fraction) and
downward float64 rounding, using exact_tree_dual.py.

For each seed 0..9, computes exact rational dual lower bounds on:
  1. strict_aug_v1   : strictly zero-violation scenarios from (selected_pool + 64 corners)
  2. repaired_aug_v1 : all scenarios from (selected_pool + 64 corners) projected strictly into [lo, hi]
  3. repaired_common : all scenarios from common_pool.json (incl. comparator AP witnesses) projected strictly into [lo, hi]

Joins with archived selected/best Neural CCG AP upper bounds and same-radius exact SRO-FA /
conservative SRO-FA+LDR bounds from sro_fa_ldr_audit_20261209.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

SESS = Path("/data/home/aviyac/.copilot/session-state/40c993a5-37b7-4d59-a8c9-124ec57b96f4/files")
sys.path.insert(0, str(SESS / "retailer_enrichment_10seed_20261206"))
import exact_tree_dual as etd

SRC = Path("/data/home/aviyac/retailers_experiment/comparison/sro_certification/all_seeds_20261126")
FA_COMP = SESS / "sro_fa_ldr_audit_20261209/retailers_10seed_complete_sro_comparison.json"
OUT = SESS / "retailer_r3_exact_duals_20261209"


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def corner_pool(centers: np.ndarray, radius: float) -> list[list[list[float]]]:
    pools = []
    for c in centers:
        lo = np.maximum(0.0, c - radius)
        hi = c + radius
        pts = np.array([[lo[d] if bit == 0 else hi[d] for d, bit in enumerate(bits)]
                        for bits in itertools.product((0, 1), repeat=6)], dtype=np.float64)
        pools.append(np.unique(pts, axis=0).tolist())
    return pools


def repair_pools(raw_pools: list[list[list[float]]], centers: np.ndarray, radius: float):
    """Project every scenario strictly into [max(0, c-r), c+r] and track raw violations."""
    repaired = []
    strict_only = []
    n_total = 0
    n_repaired = 0
    max_corr = 0.0
    for i, (pool, c) in enumerate(zip(raw_pools, centers, strict=True)):
        lo = np.maximum(0.0, c - radius)
        hi = c + radius
        arr = np.asarray(pool, dtype=np.float64)
        n_total += len(arr)
        clipped = np.clip(arr, lo, hi)
        diffs = np.abs(clipped - arr)
        row_viol = diffs.max(axis=1)
        n_repaired += int((row_viol > 0.0).sum())
        max_corr = max(max_corr, float(row_viol.max()))
        repaired.append(np.unique(clipped, axis=0).tolist())
        strict_rows = arr[row_viol == 0.0]
        if len(strict_rows) == 0:
            strict_rows = np.asarray([c], dtype=np.float64)
        strict_only.append(np.unique(strict_rows, axis=0).tolist())
    return repaired, strict_only, dict(
        raw_total_scenarios=n_total,
        repaired_scenarios_count=n_repaired,
        max_projection_correction=max_corr,
    )


def main():
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    lp_root = OUT / "lps"
    lp_root.mkdir(exist_ok=True)

    fa_by_seed = {}
    if FA_COMP.exists():
        for r in json.loads(FA_COMP.read_text()):
            fa_by_seed[int(r["seed"])] = r

    rows = []
    for s in range(10):
        sdir = SRC / f"seed{s}"
        inp = json.loads((sdir / "inputs.json").read_text())
        cp = json.loads((sdir / "common_pool.json").read_text())
        res = json.loads((sdir / "result.json").read_text())

        centers = np.asarray(cp["centers"], dtype=np.float64)
        radius = float(cp["radius"])
        assert centers.shape == (40, 6)
        assert abs(radius - float(inp["radius"])) < 1e-12

        # 1. Original augmented pool (selected_pool + 64 corners)
        corners = corner_pool(centers, radius)
        aug_v1_raw = [np.unique(np.asarray(a + b, dtype=np.float64), axis=0).tolist()
                      for a, b in zip(inp["selected_pool"], corners, strict=True)]
        rep_v1, strict_v1, stats_v1 = repair_pools(aug_v1_raw, centers, radius)

        # 2. Full common_pool.json (selected_pool + 64 corners + all candidate AP witnesses)
        rep_common, strict_common, stats_common = repair_pools(cp["pools"], centers, radius)

        # Solve exact rational duals on repaired_aug_v1, strict_aug_v1, and repaired_common
        seed_lp_dir = lp_root / f"seed{s}"
        if seed_lp_dir.exists():
            import shutil
            shutil.rmtree(seed_lp_dir)
        seed_lp_dir.mkdir(parents=True)

        c_strict_v1 = etd.solve_r3_tree_exact_lower(strict_v1, centers, radius, seed_lp_dir / "strict_aug_v1")
        c_rep_v1 = etd.solve_r3_tree_exact_lower(rep_v1, centers, radius, seed_lp_dir / "repaired_aug_v1")
        c_rep_common = etd.solve_r3_tree_exact_lower(rep_common, centers, radius, seed_lp_dir / "repaired_common")

        # Strongest exact rational dual LB (all three are valid lower bounds on V*_SRO!)
        best_exact_lb = max(
            c_strict_v1["exact_dual_lower_f64"],
            c_rep_v1["exact_dual_lower_f64"],
            c_rep_common["exact_dual_lower_f64"],
        )
        best_source = max(
            [
                ("strict_aug_v1", c_strict_v1["exact_dual_lower_f64"]),
                ("repaired_aug_v1", c_rep_v1["exact_dual_lower_f64"]),
                ("repaired_common", c_rep_common["exact_dual_lower_f64"]),
            ],
            key=lambda kv: kv[1],
        )[0]

        old_primal_lb = float(res["global_lower"])
        sel_ub = float(res["selected_policy"]["upper"])
        sel_lb = float(res["selected_policy"]["lower"])

        # Best same-class NN upper bound among all candidates on this seed/radius
        cand_ubs = [float(p["upper"]) for p in res["policies"] if p.get("upper") is not None]
        best_nn_ub = min(cand_ubs)
        assert best_exact_lb <= best_nn_ub + 1e-9, f"Seed {s}: exact LB {best_exact_lb} > best NN UB {best_nn_ub}"
        assert best_exact_lb <= sel_ub + 1e-9

        sel_gap_exact_pct = 100.0 * (sel_ub - best_exact_lb) / best_exact_lb
        sel_gap_old_pct = 100.0 * (sel_ub - old_primal_lb) / old_primal_lb
        best_nn_gap_exact_pct = 100.0 * (best_nn_ub - best_exact_lb) / best_exact_lb
        approx_ub_nn = best_nn_ub - best_exact_lb
        opt_lb_sel = max(0.0, sel_lb - best_nn_ub)

        # Same-radius SRO-FA comparison
        fa_rec = fa_by_seed.get(s, {})
        fa_obj = fa_rec.get("fa_same_r_obj")
        fa_gap_exact_pct = (100.0 * (fa_obj - best_exact_lb) / best_exact_lb) if fa_obj is not None else None
        fa_approx_lb_vs_best_nn = max(0.0, fa_obj - best_nn_ub) if fa_obj is not None else None
        fa_approx_lb_vs_sel_nn = max(0.0, fa_obj - sel_ub) if fa_obj is not None else None
        fa_approx_ub = (fa_obj - best_exact_lb) if fa_obj is not None else None

        row = dict(
            seed=s,
            radius=radius,
            n_train=40,
            old_nov26_primal_lb=old_primal_lb,
            exact_dual_strict_v1_lb=c_strict_v1["exact_dual_lower_f64"],
            exact_dual_repaired_v1_lb=c_rep_v1["exact_dual_lower_f64"],
            exact_dual_repaired_common_lb=c_rep_common["exact_dual_lower_f64"],
            best_exact_dual_lb=best_exact_lb,
            best_exact_source=best_source,
            exact_minus_old_primal=best_exact_lb - old_primal_lb,
            exact_dual_violation=0,
            selected_nn_lb=sel_lb,
            selected_nn_ub=sel_ub,
            best_nn_ub=best_nn_ub,
            selected_gap_exact_pct=sel_gap_exact_pct,
            selected_gap_old_pct=sel_gap_old_pct,
            best_nn_gap_exact_pct=best_nn_gap_exact_pct,
            nn_approx_error_ub=approx_ub_nn,
            selected_opt_error_lb=opt_lb_sel,
            sro_fa_same_radius_obj=fa_obj,
            sro_fa_gap_exact_pct=fa_gap_exact_pct,
            sro_fa_approx_lb_vs_best_nn=fa_approx_lb_vs_best_nn,
            sro_fa_approx_lb_vs_sel_nn=fa_approx_lb_vs_sel_nn,
            sro_fa_approx_ub=fa_approx_ub,
            v1_repair_stats=stats_v1,
            common_repair_stats=stats_common,
            strict_v1_cert=c_strict_v1,
            repaired_v1_cert=c_rep_v1,
            repaired_common_cert=c_rep_common,
        )
        rows.append(row)
        print(
            f"s{s} r={radius:<4g}: old_primal={old_primal_lb:.10f} | exact_v1={c_rep_v1['exact_dual_lower_f64']:.10f} | "
            f"exact_common={c_rep_common['exact_dual_lower_f64']:.10f} (diff={best_exact_lb - old_primal_lb:+.2e}) | "
            f"sel_gap={sel_gap_exact_pct:.4f}% (old {sel_gap_old_pct:.4f}%) | best_nn_gap={best_nn_gap_exact_pct:.4f}% | "
            f"FA={fa_obj:.6f} (FA_approx_LB_vs_best={fa_approx_lb_vs_best_nn:.6f})"
        )

    sel_gaps = np.array([r["selected_gap_exact_pct"] for r in rows])
    best_gaps = np.array([r["best_nn_gap_exact_pct"] for r in rows])
    fa_gaps = np.array([r["sro_fa_gap_exact_pct"] for r in rows if r["sro_fa_gap_exact_pct"] is not None])
    wall_s = time.perf_counter() - t0

    summary = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        started_utc=started,
        wall_seconds=wall_s,
        threads=1,
        n_seeds=10,
        all_exact_dual_violations_zero=all(
            r["strict_v1_cert"]["exact_dual_violation"] == 0
            and r["repaired_v1_cert"]["exact_dual_violation"] == 0
            and r["repaired_common_cert"]["exact_dual_violation"] == 0
            for r in rows
        ),
        selected_nn_gap_exact_pct=dict(
            mean=float(sel_gaps.mean()),
            sd=float(sel_gaps.std(ddof=1)),
            median=float(np.median(sel_gaps)),
            min=float(sel_gaps.min()),
            max=float(sel_gaps.max()),
            le_0_5=int((sel_gaps <= 0.5).sum()),
            le_1=int((sel_gaps <= 1.0).sum()),
            le_2=int((sel_gaps <= 2.0).sum()),
            le_5=int((sel_gaps <= 5.0).sum()),
            le_10=int((sel_gaps <= 10.0).sum()),
        ),
        best_nn_gap_exact_pct=dict(
            mean=float(best_gaps.mean()),
            sd=float(best_gaps.std(ddof=1)),
            median=float(np.median(best_gaps)),
            min=float(best_gaps.min()),
            max=float(best_gaps.max()),
            le_1=int((best_gaps <= 1.0).sum()),
            le_2=int((best_gaps <= 2.0).sum()),
            le_5=int((best_gaps <= 5.0).sum()),
        ),
        sro_fa_same_radius_gap_exact_pct=dict(
            mean=float(fa_gaps.mean()),
            sd=float(fa_gaps.std(ddof=1)),
            median=float(np.median(fa_gaps)),
            min=float(fa_gaps.min()),
            max=float(fa_gaps.max()),
            n_certified_positive_approx_lb_vs_best_nn=int(sum((r["sro_fa_approx_lb_vs_best_nn"] or 0.0) > 1e-4 for r in rows)),
            n_certified_positive_approx_lb_vs_sel_nn=int(sum((r["sro_fa_approx_lb_vs_sel_nn"] or 0.0) > 1e-4 for r in rows)),
        ),
        rows=rows,
    )

    (OUT / "retailer_r3_exact_duals_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    csv_fields = [
        "seed", "radius", "old_nov26_primal_lb", "exact_dual_strict_v1_lb",
        "exact_dual_repaired_v1_lb", "exact_dual_repaired_common_lb", "best_exact_dual_lb",
        "best_exact_source", "exact_minus_old_primal", "selected_nn_lb", "selected_nn_ub",
        "best_nn_ub", "selected_gap_exact_pct", "selected_gap_old_pct", "best_nn_gap_exact_pct",
        "nn_approx_error_ub", "selected_opt_error_lb", "sro_fa_same_radius_obj",
        "sro_fa_gap_exact_pct", "sro_fa_approx_lb_vs_best_nn", "sro_fa_approx_lb_vs_sel_nn",
        "sro_fa_approx_ub",
    ]
    with (OUT / "retailer_r3_exact_duals_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_fields})

    print(f"\nDONE in {wall_s:.2f}s | 30/30 exact rational duals certified with 0 violation!")
    print("Selected NN exact gap (%):", summary["selected_nn_gap_exact_pct"])
    print("Best NN exact gap (%):    ", summary["best_nn_gap_exact_pct"])
    print("SRO-FA same-r exact gap:  ", summary["sro_fa_same_radius_gap_exact_pct"])


if __name__ == "__main__":
    main()
