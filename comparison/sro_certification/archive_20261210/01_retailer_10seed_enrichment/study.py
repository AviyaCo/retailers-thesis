"""Extended 10-seed, two-budget Retailer R3 random-vs-adversarial enrichment study.

Preserves the original 3-seed pilot untouched in its own session directory.
Extends to all 10 existing Protocol A data seeds (0..9) at radius 0.2 under two
matched optimization budgets (budget_small: 2x200=400 updates matching the pilot;
budget_large: 6x500=3000 updates testing sensitivity to the 2-MP limitation).
Computes empirical training objective, validation cost, fresh all-40 canonical AP
SRO upper bound, exact rational dual non-anticipative finite-tree global lower
bound, global optimality gap, exploratory reused seed-9999 10k OOS, and fresh
independent seed-20261206 10k OOS. Runs strictly behind the shared capacity gate.
"""
from __future__ import annotations

import argparse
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
import traceback

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/home/aviyac/retailers_experiment")
HISTORY = ROOT / "workspace/05_history/original_paths"
CAMPAIGN = HISTORY / "retailers_moreau_training_selected/N50_R3_train40_val10"
OLD = HISTORY / "retailers_moreau/retailers_base/N50_R3/net16_v2_train40_val10"
NOMINAL = CAMPAIGN / "results/20260916T080636.766867Z/nominal"
PYTHON = "/data/home/aviyac/ap_env/bin/python"
ARMS = ("nominal", "random", "adversarial")
SEEDS = tuple(range(10))
RADIUS = 0.2
REUSED_TEST_SEED = 9999
FRESH_TEST_SEED = 20261206
N_TEST = 10000
BUDGETS = {
    "budget_small": {
        "label": "2 MPs x 200 epochs (400 updates; pilot-matched)",
        "rounds": 2,
        "epochs_per_round": 200,
        "patience": 201,
        "optimizer_steps_per_arm": 400,
        "pool_slots_nominal": [1, 1],
        "pool_slots_enriched": [2, 3],
    },
    "budget_large": {
        "label": "6 MPs x 500 epochs (3000 updates; larger matched budget)",
        "rounds": 6,
        "epochs_per_round": 500,
        "patience": 501,
        "optimizer_steps_per_arm": 3000,
        "pool_slots_nominal": [1, 1, 1, 1, 1, 1],
        "pool_slots_enriched": [2, 3, 4, 5, 6, 7],
    },
}
THREADS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
TOL = 1e-8


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha256(a):
    arr = np.ascontiguousarray(a)
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()


def write(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x") as stream:
            stream.write(text)
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def physical(path):
    path = Path(path)
    if path.is_relative_to(ROOT):
        return path.resolve(strict=True)
    relative = path.relative_to("/data/home/aviyac")
    mappings = read(ROOT / ".consolidation_20261005/paths.json")["physical_roots"]
    if relative.parts[0] not in mappings:
        raise ValueError(f"Unmapped historical path: {path}")
    return (Path("/data/home/aviyac") / mappings[relative.parts[0]] / Path(*relative.parts[1:])).resolve(strict=True)


def verify(entries):
    for path, expected in entries.items():
        if digest(path) != expected:
            raise ValueError(f"Frozen identity changed: {path}")


def random_seed(data_seed: int, round_index: int) -> int:
    if type(data_seed) is not int or data_seed not in SEEDS:
        raise ValueError("Unregistered data seed")
    if type(round_index) is not int or not (0 <= round_index < 6):
        raise ValueError("Unregistered enrichment round")
    return 730000 + 100 * data_seed + round_index


def random_points(centers, radius: float, seed: int) -> np.ndarray:
    centers = np.asarray(centers, dtype=np.float64)
    if (
        centers.ndim != 2
        or centers.shape[1] != 6
        or not len(centers)
        or not np.isfinite(centers).all()
        or (centers < 0).any()
        or not math.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Invalid uncertainty boxes")
    lower, upper = np.maximum(0.0, centers - radius), centers + radius
    points = lower + (upper - lower) * np.random.default_rng(seed).random(centers.shape)
    if not ((points >= lower).all() and (points <= upper).all()):
        raise ValueError("Random draw escaped its uncertainty box")
    return points


def generate_r3_test_arrays(seed: int, n_test: int = N_TEST):
    from scipy.stats import truncnorm

    state = np.random.get_state()
    try:
        np.random.seed(seed)
        x1 = truncnorm.rvs(-6.0 / 2.5, np.inf, loc=6.0, scale=2.5, size=(n_test, 3))
        mu2 = 2.0 * (6.0 - x1) ** 2
        x2 = truncnorm.rvs(-mu2 / 2.5, np.inf, loc=mu2, scale=2.5)
    finally:
        np.random.set_state(state)
    return np.asarray(x1, dtype=np.float64), np.asarray(x2, dtype=np.float64)


def prepare():
    sources = [
        Path(__file__),
        HERE / "exact_tree_dual.py",
        HERE / "test_study.py",
        CAMPAIGN / "common.py",
        CAMPAIGN / "training.py",
        OLD / "core.py",
        OLD / "ccg.py",
        OLD / "adversary.py",
        ROOT / "src/config.py",
        ROOT / "src/evaluate.py",
        ROOT / "src/artifacts.py",
        ROOT / ".consolidation_20261005/run_legacy.py",
        ROOT / ".consolidation_20261005/paths.json",
        ROOT / "comparison/sro_certification/run.py",
    ]
    historical = read(OLD / "ccg_results/provenance.json")
    sources += [physical(p) for p in historical["source_sha256"]]

    instances = []
    for seed in SEEDS:
        folder = NOMINAL / f"seed_{seed}"
        summary = read(folder / "summary.json")
        if not summary["complete"] or summary["status"] != "completed":
            raise ValueError(f"Incomplete archived nominal metadata: {seed}")
        winner = summary["winner"]
        files = [folder / n for n in ("summary.json", "split.json", "initial.pth", "training_data.json")]
        hashes = {str(p): digest(p) for p in files}
        if hashes[str(folder / "initial.pth")] != summary["initial_sha256"]:
            raise ValueError(f"Archived pretraining initialization mismatch: seed {seed}")
        training = read(folder / "training_data.json")
        split = read(folder / "split.json")
        centers = np.asarray(training["centers"], dtype=np.float64)
        xi1_all = np.asarray(split["arrays"]["xi1"], dtype=np.float64)
        xi2_all = np.asarray(split["arrays"]["xi2"], dtype=np.float64)
        t_idx = split["arrays"]["train_indices"]
        v_idx = split["arrays"]["val_indices"]
        sp_centers = np.hstack([xi1_all[t_idx], xi2_all[t_idx]])
        if len(centers) != 40 or len(set(training["original_sample_ids"])) != 40:
            raise ValueError(f"Invalid train40 metadata: seed {seed}")
        if not np.array_equal(centers, sp_centers):
            raise ValueError(f"split.json float64 train arrays differ from training_data.json: seed {seed}")
        if len(v_idx) != 10 or len(set(v_idx)) != 10 or set(t_idx) & set(v_idx):
            raise ValueError(f"Invalid val10 split indices: seed {seed}")
        instances.append(
            dict(
                seed=seed,
                lr_net=winner["lr_net"],
                initial=str(folder / "initial.pth"),
                training=str(folder / "training_data.json"),
                split=str(folder / "split.json"),
                original_data_sha256=training["data_sha256"],
                split_seed=100000 + seed,
                inputs_sha256=hashes,
            )
        )

    test_benchmarks = {}
    for role, seed in (
        ("exploratory_reused_seed9999_10k", REUSED_TEST_SEED),
        ("fresh_independent_seed20261206_10k", FRESH_TEST_SEED),
    ):
        x1, x2 = generate_r3_test_arrays(seed, N_TEST)
        test_benchmarks[role] = dict(
            seed=seed,
            n_test=N_TEST,
            xi1_sha256=array_sha256(x1),
            xi2_sha256=array_sha256(x2),
            reused=(seed == REUSED_TEST_SEED),
            note=(
                "Canonical reused seed-9999 10,000-row benchmark (exploratory; 1k prefix also recorded for pilot continuity)"
                if seed == REUSED_TEST_SEED
                else "Fresh independent 10,000-row sample from identical R3 truncated-normal distribution, seed 20261206, never previously used"
            ),
        )

    protocol = dict(
        study="Extended 10-seed Retailer R3 random-vs-adversarial enrichment ablation (two matched budgets)",
        registered_at_utc=utc(),
        registration_data_access="training and validation metadata only; zero test-driven configuration choices",
        pilot_preserved="/data/home/aviyac/.copilot/session-state/d43175f1-8d69-4c8d-a257-b3ee1990b584/files",
        selection_rule=dict(
            setting="Zero-fee Retailer R=3 Protocol A: Ntotal=50 (Ntrain=40, Nval=10)",
            seeds="All 10 existing data seeds 0..9; no failures excluded or replaced",
            radius="Fixed at 0.2 (matching the 3-seed pilot and upper median of historical positive grid)",
            lr="Each seed's archived Protocol A nominal validation-selected LR (winner.lr_net); identical across arms and budgets",
            network="Each seed's archived pretraining initialization (initial.pth, network seed 0); identical across arms and budgets",
            budgets=(
                "budget_small (2x200=400 updates) replicates the 3-seed pilot across all 10 seeds; "
                "budget_large (6x500=3000 updates) matches the historical 3000-epoch per-MP cap and doubles "
                "the historical maximum of 3 MPs observed at r=0.2, testing sensitivity to the 2-MP limitation"
            ),
        ),
        R=3,
        fixed_fee=0,
        Ntotal=50,
        Ntrain=40,
        Nval=10,
        radius=RADIUS,
        seeds=list(SEEDS),
        arms=list(ARMS),
        budgets=BUDGETS,
        instances=instances,
        training=dict(
            optimizer="existing training.train_model; fresh Adam each round",
            lr_inventory=0.01,
            gradient_clip=1.0,
            batch="full pool; original center order; no shuffle",
            objective="mean over 40 centers of maximum scenario cost within each center pool",
            scheduler="existing ReduceLROnPlateau(training loss), factor=0.7, patience=150, threshold=1e-3",
            checkpoint="existing thresholded training-best preupdate per round (incoming eligible)",
            selection="terminal round only; no validation/test checkpoint choice",
            early_stopping="disabled via patience = epochs_per_round + 1 so all arms execute equal optimizer updates; diagnostic 1% relative AP-pool separation logged per round for adversarial without stopping",
        ),
        pool=dict(
            nominal_radius=0.0,
            enrichment_radius=RADIUS,
            duplicates="retain exact duplicates as slots in BOTH enriched arms; persist unique scenario counts and duplicate counts",
            random_rule="independent numpy default_rng(730000 + 100*data_seed + round); iid uniform on clipped boxes [max(0,c-r), c+r]",
            adversarial_rule="existing canonical AP; OPTIMAL and native replay required; 10s per box",
            witness_repair="explicit coordinatewise box clipping only within 1e-9; persist raw/repaired points and max correction; fail arm if >1e-9",
        ),
        evaluation=dict(
            radius=RADIUS,
            training_ap_seconds_per_box=10.0,
            canonical_final_ap_seconds_per_box=10.0,
            independent_ap="fresh all-40 fixed-policy canonical AP solves per endpoint (no warmstart, no training incumbent reuse); independent solve/evaluation using common canonical formulation, NOT independent formulation verification",
            global_lower_bound="unrestricted non-anticipative 2-stage finite scenario-tree LP on union of all 3 arms' strictly admissible training pools + all 64 corners per box; exact rational repaired dual verified with zero violation in fractions.Fraction and rounded downward to float64 (NO primal ObjVal substituted)",
            validation="strict Gurobi projection replay on each seed's archived 10-scenario Protocol A validation split",
            test_benchmarks=test_benchmarks,
        ),
        resources=dict(
            workers_per_chunk=1,
            threads_per_worker=1,
            gpu=False,
            priority="behind Hydro campaigns in parent sole capacity-gated queue",
        ),
        sources_sha256={str(p): digest(p) for p in sorted(set(sources))},
    )
    write(HERE / "protocol.json", protocol, exclusive=True)
    (HERE / "protocol.json").chmod(0o444)
    write(
        HERE / "protocol_seal.json",
        dict(protocol_sha256=digest(HERE / "protocol.json"), sealed_at_utc=utc(), test_driven_choices=False),
        exclusive=True,
    )
    print("PREPARED protocol.json SHA256:", digest(HERE / "protocol.json"))


def check_protocol():
    protocol = read(HERE / "protocol.json")
    seal = read(HERE / "protocol_seal.json")
    if digest(HERE / "protocol.json") != seal["protocol_sha256"]:
        raise ValueError("Protocol changed after registration")
    verify(protocol["sources_sha256"])
    for item in protocol["instances"]:
        verify(item["inputs_sha256"])
    return protocol


def launch(seed: int, smoke: bool = False) -> int:
    check_protocol()
    compatibility = load_module("retailer_path_compatibility", ROOT / ".consolidation_20261005/run_legacy.py")
    mapping = read(ROOT / ".consolidation_20261005/paths.json")
    home = Path(mapping["historical_home"])
    roots = {n: home / p for n, p in mapping["physical_roots"].items()}
    command = [PYTHON, "-B", str(Path(__file__)), "smoke" if smoke else "worker", "--seed", str(seed)]
    wrapped = compatibility.namespace_command(home, roots, CAMPAIGN, command)
    return subprocess.run(wrapped, env={**os.environ, **dict.fromkeys(THREADS, "1")}, check=False).returncode


def campaign_modules():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(CAMPAIGN))
    sys.path.insert(0, str(HERE))
    import common
    import training
    common.configure_worker()
    from src import evaluate
    certification = load_module("retailer_certificate", ROOT / "comparison/sro_certification/run.py")
    import exact_tree_dual
    return common, training, evaluate, certification, exact_tree_dual


def ap_sweep(model, centers, radius, folder, common):
    import gurobipy as gp
    from unittest.mock import patch

    folder.mkdir(parents=True, exist_ok=False)
    rows, points = [], []
    original = gp.Model.optimize

    def optimize(solver, *args, **kwargs):
        if solver.ModelName == "fixed_policy_AP":
            solver.Params.TimeLimit = 10
            solver.Params.LogToConsole = 0
            solver.Params.OutputFlag = 1
            solver.Params.LogFile = str(folder / f"box_{len(rows):02d}.log")
        return original(solver, *args, **kwargs)

    start = time.perf_counter()
    try:
        with patch.object(gp.Model, "optimize", optimize):
            for i, center in enumerate(centers):
                row = dict(sample_id=i)
                try:
                    x1, x2, _ = common.adversary.solve_ap(model, center[:3], center[3:], radius, row)
                    raw = np.r_[x1, x2]
                    lower, upper = np.maximum(0.0, center - radius), center + radius
                    repaired = np.clip(raw, lower, upper)
                    correction = float(np.max(np.abs(raw - repaired)))
                    row.update(
                        raw_point=raw.tolist(),
                        inserted_point=repaired.tolist(),
                        membership_correction_linf=correction,
                    )
                    if correction > 1e-9:
                        raise ValueError("AP witness exceeds preregistered 1e-9 membership tolerance")
                    points.append(repaired)
                finally:
                    rows.append(row)
                    common.core.write_json(folder / f"box_{i:02d}.json", row)
    finally:
        ap_costs = [r.get("ap_cost", r.get("cost")) for r in rows if r.get("ap_cost", r.get("cost")) is not None]
        common.core.write_json(
            folder / "sweep.json",
            dict(
                rows=rows,
                wall_time_s=time.perf_counter() - start,
                complete=len(points) == len(centers),
                ap_cost_mean=float(np.mean(ap_costs)) if len(ap_costs) == len(centers) else None,
                checkpoint_state_sha256=common.legacy_ccg.state_hash(model),
            ),
        )
    return np.asarray(points, dtype=np.float64), rows


def run_budget_for_seed(seed: int, budget_name: str, bcfg: dict, item: dict, centers: np.ndarray,
                        val_x1: np.ndarray, val_x2: np.ndarray, state: dict,
                        reused_test: tuple[np.ndarray, np.ndarray],
                        fresh_test: tuple[np.ndarray, np.ndarray],
                        folder: Path, mods) -> dict:
    common, training, evaluation, certification, exact_tree_dual = mods
    torch, core = common.torch, common.core

    folder.mkdir(parents=True, exist_ok=False)
    initial_path = folder / "initial.pth"
    torch.save(state, initial_path)

    record = dict(
        seed=seed,
        budget=budget_name,
        budget_config=bcfg,
        lr_net=item["lr_net"],
        protocol_sha256=digest(HERE / "protocol.json"),
        initial_sha256=digest(initial_path),
        started_at_utc=utc(),
        status="running",
        errors=[],
        arms=[],
    )
    t_start = time.perf_counter()
    rounds = bcfg["rounds"]
    epochs = bcfg["epochs_per_round"]
    patience = bcfg["patience"]

    try:
        trained_entries = []
        for arm in ARMS:
            arm_folder = folder / arm
            arm_folder.mkdir()
            row = dict(
                arm=arm,
                budget=budget_name,
                seed=seed,
                status="running",
                rounds=[],
                initial_sha256=digest(initial_path),
                training_data_sha256=item["inputs_sha256"][item["training"]],
                budget_rounds=rounds,
                budget_epochs_per_round=epochs,
                budget_total_optimizer_steps=rounds * epochs,
                stopping_reason=None,
            )
            record["arms"].append(row)
            arm_t0 = time.perf_counter()
            try:
                model = core.model_from_state(state)
                pools = [c[None].copy() for c in centers]
                total_mp_s = 0.0
                total_sel_s = 0.0
                for r in range(rounds):
                    phase = dict(round=r, status="running")
                    row["rounds"].append(phase)
                    pf = arm_folder / f"round{r}"
                    pf.mkdir()

                    with torch.no_grad():
                        pre_pool_obj = float(common.legacy_ccg.restricted_objective(pools)(model).mean().item())
                    phase["pre_selection_pool_objective"] = pre_pool_obj

                    sel_t0 = time.perf_counter()
                    if arm == "random":
                        rs = random_seed(seed, r)
                        points = random_points(centers, RADIUS, rs)
                        phase["random_seed"] = rs
                    elif arm == "adversarial":
                        points, ap_rows = ap_sweep(model, centers, RADIUS, pf / "selection_ap", common)
                        inc_vals = [x.get("ap_cost", x.get("cost")) for x in ap_rows if x.get("ap_cost", x.get("cost")) is not None]
                        if len(inc_vals) == len(centers):
                            ap_inc_mean = float(np.mean(inc_vals))
                            rel_gap = (ap_inc_mean - pre_pool_obj) / max(1.0, abs(pre_pool_obj))
                            phase["diagnostic_ap_incumbent_mean"] = ap_inc_mean
                            phase["diagnostic_rel_ap_pool_gap"] = rel_gap
                            phase["diagnostic_would_meet_1pct_stop"] = bool(rel_gap < 0.01)
                    if arm != "nominal":
                        pools = [np.vstack([p, x]) for p, x in zip(pools, points, strict=True)]
                    sel_s = time.perf_counter() - sel_t0
                    total_sel_s += sel_s
                    phase["selection_wall_time_s"] = sel_s

                    pool_file = pf / "pool.json"
                    core.write_json(pool_file, dict(pools=pools, centers=centers, radius=0.0 if arm == "nominal" else RADIUS))
                    sizes = [len(p) for p in pools]
                    uniq = [len(np.unique(p, axis=0)) for p in pools]
                    phase.update(
                        pool_sha256=common.legacy_ccg.pool_hash(pools),
                        pool_file_sha256=digest(pool_file),
                        sizes=sizes,
                        unique_sizes=uniq,
                        total_slots=int(sum(sizes)),
                        total_unique_scenarios=int(sum(uniq)),
                        total_duplicates=int(sum(sizes) - sum(uniq)),
                        incoming_state_sha256=common.legacy_ccg.state_hash(model),
                    )
                    objective = common.legacy_ccg.restricted_objective(pools)
                    mp = phase["mp"] = {}
                    mp_t0 = time.perf_counter()
                    model = training.train_model(
                        model,
                        lambda m: objective(m).mean(),
                        item["lr_net"],
                        pf / "mp",
                        mp,
                        epochs=epochs,
                        patience=patience,
                    )
                    mp_s = time.perf_counter() - mp_t0
                    total_mp_s += mp_s
                    phase["mp_wall_time_s"] = mp_s
                    if mp["optimizer_steps"] != epochs or mp["epochs_evaluated"] != epochs:
                        raise RuntimeError(f"Equal neural-update budget violated: {mp['optimizer_steps']} vs {epochs}")
                    phase.update(
                        status="completed",
                        returned_state_sha256=common.legacy_ccg.state_hash(model),
                        best_train_objective=mp.get("best_train"),
                    )
                    core.write_json(pf / "result.json", phase)

                ckpt = arm_folder / "selected.pth"
                torch.save(core.weights(model), ckpt)
                with torch.no_grad():
                    emp_pool_obj = float(common.legacy_ccg.restricted_objective(pools)(model).mean().item())
                    emp_center_obj = float(
                        common.legacy_ccg.restricted_objective([c[None] for c in centers])(model).mean().item()
                    )
                final_sizes = [len(p) for p in pools]
                final_uniq = [len(np.unique(p, axis=0)) for p in pools]
                row.update(
                    checkpoint=str(ckpt),
                    checkpoint_sha256=digest(ckpt),
                    state_sha256=common.legacy_ccg.state_hash(model),
                    empirical_pool_training_objective=emp_pool_obj,
                    empirical_centers_training_objective=emp_center_obj,
                    final_pool_total_slots=int(sum(final_sizes)),
                    final_pool_unique_scenarios=int(sum(final_uniq)),
                    final_pool_duplicates=int(sum(final_sizes) - sum(final_uniq)),
                    final_pool_slots_per_center=final_sizes,
                    final_pool_unique_per_center=final_uniq,
                    mp_total_time_s=total_mp_s,
                    selection_total_time_s=total_sel_s,
                    stopping_reason=f"fixed_budget_completed ({rounds} rounds x {epochs} epochs = {rounds * epochs} optimizer steps)",
                    status="trained",
                )
                trained_entries.append((row, pools))
            except Exception as error:
                row.update(
                    status="failed",
                    stopping_reason=f"failed: {type(error).__name__}",
                    error=dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()),
                )
                record["errors"].append(dict(arm=arm, stage="training", error=row["error"]))
            finally:
                row["training_and_selection_wall_time_s"] = time.perf_counter() - arm_t0
                core.write_json(arm_folder / "result.json", row)

        core.write_json(
            folder / "endpoint_seal.json",
            dict(
                fixed_at_utc=utc(),
                checkpoints=[
                    {k: row[k] for k in ("arm", "checkpoint", "checkpoint_sha256", "state_sha256")}
                    for row, _ in trained_entries
                ],
                protocol_sha256=digest(HERE / "protocol.json"),
            ),
        )

        union = certification.corner_pool(centers, RADIUS)
        for _, pools in trained_entries:
            union = [
                np.unique(np.vstack([np.asarray(a, dtype=np.float64), np.asarray(p, dtype=np.float64)]), axis=0).tolist()
                for a, p in zip(union, pools, strict=True)
            ]
        certification.membership(union, centers, RADIUS)
        core.write_json(folder / "common_pool.json", dict(pools=union, centers=centers, radius=RADIUS))

        try:
            tree_cert = exact_tree_dual.solve_r3_tree_exact_lower(
                union, centers, RADIUS, folder / "exact_global_tree_lb", time_limit_s=300.0
            )
            record["global_tree_certificate"] = tree_cert
            core.write_json(folder / "exact_global_tree_lb" / "certificate.json", tree_cert)
        except Exception as error:
            record["global_tree_certificate"] = dict(
                status="failed",
                error=dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()),
            )
            record["errors"].append(dict(stage="global_tree_lb", error=record["global_tree_certificate"]["error"]))

        flat = np.concatenate([np.asarray(p, dtype=np.float64) for p in union])
        sizes = [len(p) for p in union]
        gl_lb = record["global_tree_certificate"].get("exact_dual_lower_f64")

        for row, _ in trained_entries:
            arm_folder = folder / row["arm"]
            ev_t0 = time.perf_counter()
            try:
                cases = []
                for i, center in enumerate(centers):
                    try:
                        case = certification.ap_job(
                            (row, center.tolist(), RADIUS, arm_folder / f"final_ap/box{i}", 10.0)
                        )
                        cases.append(case)
                    except Exception as error:
                        record["errors"].append(
                            dict(arm=row["arm"], stage=f"final_ap_box{i}",
                                 error=dict(type=type(error).__name__, message=str(error)))
                        )
                valid_ub = len(cases) == 40 and all(
                    isinstance(c.get("bound"), (float, int)) and math.isfinite(c["bound"]) for c in cases
                )
                ap_ub = float(np.mean([c["bound"] for c in cases])) if valid_ub else None
                inc_mean = (
                    float(np.mean([c["incumbent"]["cost"] for c in cases]))
                    if len(cases) == 40 and all(c.get("incumbent") for c in cases)
                    else None
                )
                row["canonical_ap"] = dict(
                    complete=len(cases) == 40,
                    upper=ap_ub,
                    incumbent_mean=inc_mean,
                    status_counts={str(s): sum(c["solver_status"] == s for c in cases) for s in {c["solver_status"] for c in cases}},
                    sum_box_wall_s=sum(c["wall_time_s"] for c in cases),
                    qualification="fresh independent solves of common canonical AP formulation; numerical ObjBound",
                )
                if ap_ub is not None and gl_lb is not None:
                    row["global_lower_exact_dual"] = gl_lb
                    row["global_gap_abs"] = ap_ub - gl_lb
                    row["global_gap_pct"] = 100.0 * (ap_ub - gl_lb) / gl_lb
                    row["global_gap_qualification"] = "exact frozen-binary64 rational dual LB + numerical Gurobi AP ObjBound UB"

                frozen = evaluation.load_model(row["checkpoint"], 3)

                replay = {}
                evaluation.evaluate_policy(frozen, flat[:, :3], flat[:, 3:], arm_folder / "common_pool_replay", replay, sizes=sizes)
                row["finite_pool_policy_lower"] = replay["finite_pool_mean"]
                row["finite_pool_replay_wall_s"] = replay["wall_time_s"]

                val_rec = {}
                evaluation.evaluate_policy(frozen, val_x1, val_x2, arm_folder / "validation", val_rec)
                row["validation_mean"] = val_rec["mean"]
                row["validation_wall_s"] = val_rec["wall_time_s"]

                rx1, rx2 = reused_test
                r_seal = dict(
                    checkpoint=row["checkpoint"],
                    checkpoint_sha256=row["checkpoint_sha256"],
                    state_sha256=row["state_sha256"],
                    test=dict(
                        seed=REUSED_TEST_SEED,
                        n_test=N_TEST,
                        arrays={
                            k: dict(array_sha256=array_sha256(a), shape=list(a.shape), dtype=str(a.dtype))
                            for k, a in (("xi1", rx1), ("xi2", rx2))
                        },
                    ),
                )
                r_seal_path = arm_folder / "oos_reused_seed9999_seal.json"
                core.write_json(r_seal_path, r_seal)
                r_rec = dict(role="oos", input_seal=dict(path=str(r_seal_path), sha256=digest(r_seal_path)))
                evaluation.evaluate_policy(frozen, rx1, rx2, arm_folder / "oos_reused_seed9999", r_rec)
                r_costs = np.load(arm_folder / "oos_reused_seed9999" / "costs.npy")
                row["oos_reused_seed9999_10k_mean"] = float(r_costs.mean())
                row["oos_reused_seed9999_1k_prefix_mean"] = float(r_costs[:1000].mean())
                row["oos_reused_wall_s"] = r_rec["wall_time_s"]

                fx1, fx2 = fresh_test
                f_seal = dict(
                    checkpoint=row["checkpoint"],
                    checkpoint_sha256=row["checkpoint_sha256"],
                    state_sha256=row["state_sha256"],
                    test=dict(
                        seed=FRESH_TEST_SEED,
                        n_test=N_TEST,
                        arrays={
                            k: dict(array_sha256=array_sha256(a), shape=list(a.shape), dtype=str(a.dtype))
                            for k, a in (("xi1", fx1), ("xi2", fx2))
                        },
                    ),
                )
                f_seal_path = arm_folder / "oos_fresh_seed20261206_seal.json"
                core.write_json(f_seal_path, f_seal)
                f_rec = dict(role="oos", input_seal=dict(path=str(f_seal_path), sha256=digest(f_seal_path)))
                evaluation.evaluate_policy(frozen, fx1, fx2, arm_folder / "oos_fresh_seed20261206", f_rec)
                f_costs = np.load(arm_folder / "oos_fresh_seed20261206" / "costs.npy")
                row["oos_fresh_seed20261206_10k_mean"] = float(f_costs.mean())
                row["oos_fresh_wall_s"] = f_rec["wall_time_s"]

                row["status"] = "completed" if (valid_ub and gl_lb is not None) else "incomplete_certificate"
            except Exception as error:
                row.update(
                    status="failed",
                    error=dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()),
                )
                record["errors"].append(dict(arm=row["arm"], stage="evaluation", error=row["error"]))
            finally:
                row["evaluation_wall_time_s"] = time.perf_counter() - ev_t0
                core.write_json(arm_folder / "result.json", row)
    finally:
        record.update(
            ended_at_utc=utc(),
            wall_time_s=time.perf_counter() - t_start,
            status="completed" if not record["errors"] else "failed",
        )
        core.write_json(folder / "result.json", record)
    return record


def run_worker(seed: int) -> int:
    protocol = check_protocol()
    if seed not in protocol["seeds"]:
        raise ValueError(f"Unregistered seed: {seed}")
    mods = campaign_modules()
    common = mods[0]
    torch, core = common.torch, common.core

    folder = HERE / "results" / f"seed_{seed}"
    if folder.exists():
        old = read(folder / "result.json")
        if old.get("status") != "completed" or old.get("protocol_sha256") != digest(HERE / "protocol.json"):
            raise RuntimeError(f"Existing incomplete/failed chunk for seed {seed} is not silently rerun")
        verify(old["output_sha256"])
        return 0
    folder.mkdir(parents=True, exist_ok=False)

    item = next(i for i in protocol["instances"] if i["seed"] == seed)
    centers = np.asarray(read(item["training"])["centers"], dtype=np.float64)
    split = read(item["split"])
    v_idx = split["arrays"]["val_indices"]
    val_x1 = np.asarray(split["arrays"]["xi1"], dtype=np.float64)[v_idx]
    val_x2 = np.asarray(split["arrays"]["xi2"], dtype=np.float64)[v_idx]
    state = torch.load(item["initial"], map_location="cpu", weights_only=True)

    reused_test = generate_r3_test_arrays(REUSED_TEST_SEED, N_TEST)
    fresh_test = generate_r3_test_arrays(FRESH_TEST_SEED, N_TEST)
    for role, (x1, x2) in (
        ("exploratory_reused_seed9999_10k", reused_test),
        ("fresh_independent_seed20261206_10k", fresh_test),
    ):
        tb = protocol["evaluation"]["test_benchmarks"][role]
        if array_sha256(x1) != tb["xi1_sha256"] or array_sha256(x2) != tb["xi2_sha256"]:
            raise RuntimeError(f"Test benchmark hash mismatch for {role}")

    t0 = time.perf_counter()
    seed_record = dict(
        seed=seed,
        lr_net=item["lr_net"],
        protocol_sha256=digest(HERE / "protocol.json"),
        started_at_utc=utc(),
        budgets={},
        status="running",
        errors=[],
    )
    try:
        for bname, bcfg in protocol["budgets"].items():
            brec = run_budget_for_seed(
                seed, bname, bcfg, item, centers, val_x1, val_x2, state,
                reused_test, fresh_test, folder / bname, mods,
            )
            seed_record["budgets"][bname] = brec
            if brec["status"] != "completed":
                seed_record["errors"].append(dict(budget=bname, errors=brec["errors"]))
    finally:
        seed_record.update(
            ended_at_utc=utc(),
            wall_time_s=time.perf_counter() - t0,
            status="completed" if not seed_record["errors"] else "failed",
        )
        seed_record["output_sha256"] = {
            str(p): digest(p) for p in folder.rglob("*") if p.is_file() and p != folder / "result.json"
        }
        core.write_json(folder / "result.json", seed_record)
        render_report()
    return 0 if seed_record["status"] == "completed" else 1


def signed_rank_exact(d):
    rounded = np.rint(np.asarray(d, dtype=float) / TOL) * TOL
    rounded[np.abs(d) <= TOL] = 0.0
    nz = rounded[rounded != 0.0]
    if len(nz) == 0:
        return 0.0, 1.0, 0
    ranks2 = np.rint(2 * stats.rankdata(np.abs(nz), method="average")).astype(int)
    observed = int(ranks2[nz > 0].sum())
    total = int(ranks2.sum())
    counts = [0] * (total + 1)
    counts[0] = 1
    top = 0
    for rk in ranks2:
        for k in range(top, -1, -1):
            counts[k + rk] += counts[k]
        top += rk
    low = sum(counts[: observed + 1])
    high = sum(counts[observed:])
    p = min(1.0, 2.0 * min(low, high) / (2 ** len(nz)))
    return min(observed, total - observed) / 2.0, p, len(nz)


def paired_summary(diffs: list[float]) -> dict:
    a = np.asarray(diffs, dtype=float)
    n = len(a)
    if n == 0:
        return dict(n=0, mean=None, sd=None, sem=None, ci95=None, wins=0, ties=0, losses=0, t_p=None, wilcoxon_p=None)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else None
    sem = sd / math.sqrt(n) if sd is not None else None
    q = float(stats.t.ppf(0.975, n - 1)) * sem if sem is not None else None
    t_p = None
    w_p = None
    if n >= 2:
        if np.all(a == a[0]):
            t_p = 1.0 if a[0] == 0 else 0.0
        else:
            t_p = float(stats.ttest_1samp(a, 0.0).pvalue)
        _, w_p, _ = signed_rank_exact(a)
    return dict(
        n=n,
        mean=mean,
        sd=sd,
        sem=sem,
        ci95=[mean - q, mean + q] if q is not None else None,
        wins=int((a < -TOL).sum()),
        ties=int((np.abs(a) <= TOL).sum()),
        losses=int((a > TOL).sum()),
        t_p=t_p,
        wilcoxon_p=w_p,
    )


def render_report():
    protocol = read(HERE / "protocol.json")
    seed_files = sorted((HERE / "results").glob("seed_*/result.json"))
    chunks = [read(p) for p in seed_files]
    by_seed = {c["seed"]: c for c in chunks}

    metrics = [
        ("oos_fresh_seed20261206_10k_mean", "Fresh independent 10k OOS (seed 20261206)"),
        ("oos_reused_seed9999_10k_mean", "Exploratory reused 10k OOS (seed 9999)"),
        ("validation_mean", "Validation mean (10 rows)"),
        ("empirical_pool_training_objective", "Empirical pool training obj"),
        ("sro_upper", "Independent canonical AP SRO UB (r=0.2)"),
        ("global_gap_pct", "Global optimality gap (%)"),
    ]

    rows = []
    for bname in protocol["budgets"]:
        for s in protocol["seeds"]:
            ch = by_seed.get(s)
            brec = ch["budgets"].get(bname) if ch else None
            arm_map = {a["arm"]: a for a in brec.get("arms", [])} if brec else {}
            gl = brec.get("global_tree_certificate", {}) if brec else {}
            for arm in ARMS:
                a = arm_map.get(arm)
                if a is None:
                    rows.append(dict(budget=bname, seed=s, arm=arm, status="pending"))
                else:
                    ap = a.get("canonical_ap", {})
                    rows.append(
                        dict(
                            budget=bname,
                            seed=s,
                            arm=arm,
                            status=a.get("status"),
                            lr_net=ch["lr_net"],
                            empirical_pool_training_objective=a.get("empirical_pool_training_objective"),
                            empirical_centers_training_objective=a.get("empirical_centers_training_objective"),
                            sro_upper=ap.get("upper"),
                            ap_incumbent_mean=ap.get("incumbent_mean"),
                            ap_status_counts=ap.get("status_counts"),
                            finite_pool_policy_lower=a.get("finite_pool_policy_lower"),
                            global_lower_exact_dual=a.get("global_lower_exact_dual", gl.get("exact_dual_lower_f64")),
                            global_gap_abs=a.get("global_gap_abs"),
                            global_gap_pct=a.get("global_gap_pct"),
                            validation_mean=a.get("validation_mean"),
                            oos_reused_seed9999_10k_mean=a.get("oos_reused_seed9999_10k_mean"),
                            oos_reused_seed9999_1k_prefix_mean=a.get("oos_reused_seed9999_1k_prefix_mean"),
                            oos_fresh_seed20261206_10k_mean=a.get("oos_fresh_seed20261206_10k_mean"),
                            mp_total_time_s=a.get("mp_total_time_s"),
                            selection_total_time_s=a.get("selection_total_time_s"),
                            training_and_selection_wall_time_s=a.get("training_and_selection_wall_time_s"),
                            evaluation_wall_time_s=a.get("evaluation_wall_time_s"),
                            final_pool_total_slots=a.get("final_pool_total_slots"),
                            final_pool_unique_scenarios=a.get("final_pool_unique_scenarios"),
                            final_pool_duplicates=a.get("final_pool_duplicates"),
                            budget_total_optimizer_steps=a.get("budget_total_optimizer_steps"),
                            stopping_reason=a.get("stopping_reason"),
                        )
                    )

    paired_out = {}
    arm_summaries = {}
    for bname in protocol["budgets"]:
        paired_out[bname] = {}
        arm_summaries[bname] = {}
        b_rows = [r for r in rows if r["budget"] == bname]
        for arm in ARMS:
            ok = [r for r in b_rows if r["arm"] == arm and r["status"] == "completed"]
            arm_summaries[bname][arm] = {
                "completed_seeds": len(ok),
                "denominator": len(protocol["seeds"]),
                "metrics": {
                    k: paired_summary([r[k] for r in ok if r.get(k) is not None])
                    for k, _ in metrics
                },
                "mean_train_s": float(np.mean([r["training_and_selection_wall_time_s"] for r in ok])) if ok else None,
                "mean_unique_scenarios": float(np.mean([r["final_pool_unique_scenarios"] for r in ok])) if ok else None,
            }
        for mkey, _ in metrics:
            paired_out[bname][mkey] = {}
            for a_name, b_name in (("adversarial", "random"), ("random", "nominal"), ("adversarial", "nominal")):
                diffs = []
                for s in protocol["seeds"]:
                    ra = next((r for r in b_rows if r["seed"] == s and r["arm"] == a_name), None)
                    rb = next((r for r in b_rows if r["seed"] == s and r["arm"] == b_name), None)
                    if ra and rb and ra["status"] == "completed" and rb["status"] == "completed":
                        va, vb = ra.get(mkey), rb.get(mkey)
                        if va is not None and vb is not None:
                            diffs.append(va - vb)
                paired_out[bname][mkey][f"{a_name}_minus_{b_name}"] = paired_summary(diffs)

    complete_seeds = sum(c["status"] == "completed" for c in chunks)
    result = dict(
        protocol_sha256=digest(HERE / "protocol.json"),
        updated_at_utc=utc(),
        registered_seeds=len(protocol["seeds"]),
        launched_seeds=len(chunks),
        completed_seeds=complete_seeds,
        study_complete=(complete_seeds == len(protocol["seeds"])),
        active_wall_sum_s=sum(c.get("wall_time_s", 0.0) for c in chunks),
        arm_summaries=arm_summaries,
        paired_analysis=paired_out,
        rows=rows,
    )
    write(HERE / "final_results.json", result)

    def f4(x):
        return "--" if x is None else f"{x:.4f}"

    lines = [
        "# Extended 10-Seed Retailer R3 Random-vs-Adversarial Enrichment Study",
        "",
        f"Updated: `{result['updated_at_utc']}` | Protocol SHA256: `{result['protocol_sha256']}`",
        f"Completed seeds: **{complete_seeds} / {len(protocol['seeds'])}** (study_complete: `{result['study_complete']}`).",
        "Original 3-seed pilot preserved unchanged in its own session directory.",
        "",
        "## Experimental Design & Evidentiary Qualifications",
        "- Setting: Zero-fee Retailer R=3, Protocol A (Ntrain=40, Nval=10), radius `0.2`, all 10 seeds (`0..9`).",
        "- Matched per seed: archived pretraining initialization (`initial.pth`, net seed 0), archived validation-selected nominal LR, uncertainty boxes, objective aggregation (mean over 40 centers of max over pool), and optimizer updates per arm.",
        "- Two matched optimization budgets: `budget_small` (2 MPs x 200 epochs = 400 updates, pool slots 2->3) and `budget_large` (6 MPs x 500 epochs = 3000 updates, pool slots 2->7).",
        "- Global lower bounds use an **exact rational repaired dual** (`exact_dual_violation == 0`, downward float64 rounding) on the unrestricted non-anticipative finite scenario-tree LP (union of all 3 arms' pools + all 64 corners/box). Minimization primal `ObjVal` is NEVER used as a certified lower bound.",
        "- SRO upper bounds use fresh all-40 fixed-policy canonical AP solves (10s/box, single-thread, no warmstart): independent evaluation with common canonical formulation, numerical `ObjBound`.",
        "- Out-of-sample tests are separated into **exploratory reused** (`seed 9999`, 10,000 paths + 1k prefix) and **fresh independent** (`seed 20261206`, 10,000 paths, frozen before execution).",
        "",
    ]

    for bname, bcfg in protocol["budgets"].items():
        lines += [f"## {bname}: {bcfg['label']}", ""]
        lines += [
            "| Arm | Done/10 | Emp. Train | Val (10) | SRO UB (r=0.2) | Gap (%) | Reused 10k OOS | Fresh 10k OOS | Unique Scen. | Train s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            s = arm_summaries[bname][arm]
            m = s["metrics"]
            lines.append(
                f"| {arm} | {s['completed_seeds']}/10 | "
                f"{f4(m['empirical_pool_training_objective']['mean'])} | "
                f"{f4(m['validation_mean']['mean'])} | "
                f"{f4(m['sro_upper']['mean'])} | "
                f"{f4(m['global_gap_pct']['mean'])} | "
                f"{f4(m['oos_reused_seed9999_10k_mean']['mean'])} | "
                f"{f4(m['oos_fresh_seed20261206_10k_mean']['mean'])} | "
                f"{f4(s['mean_unique_scenarios'])} | "
                f"{f4(s['mean_train_s'])} |"
            )
        lines += [
            "",
            "### Paired Differences Across Seeds (negative favors first arm)",
            "",
            "| Metric | Contrast | n/10 | Mean diff | SD | 95% t CI | W/T/L | t p | Wilcoxon p |",
            "|---|---|---:|---:|---:|---|---|---|---|",
        ]
        for mkey, mlabel in metrics:
            for cname in ("adversarial_minus_random", "random_minus_nominal", "adversarial_minus_nominal"):
                p = paired_out[bname][mkey][cname]
                ci = f"[{p['ci95'][0]:.4f}, {p['ci95'][1]:.4f}]" if p["ci95"] else "--"
                tp = f"{p['t_p']:.4g}" if p["t_p"] is not None else "--"
                wp = f"{p['wilcoxon_p']:.4g}" if p["wilcoxon_p"] is not None else "--"
                lines.append(
                    f"| {mlabel} | {cname} | {p['n']}/10 | {f4(p['mean'])} | {f4(p['sd'])} | {ci} | "
                    f"{p['wins']}/{p['ties']}/{p['losses']} | {tp} | {wp} |"
                )
        lines.append("")

    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "launch", "worker", "smoke", "report"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "launch":
        sys.exit(launch(args.seed, args.smoke))
    elif args.mode == "smoke":
        common, training, evaluation, certification, exact_tree_dual = campaign_modules()
        import inspect
        print(
            json.dumps(
                dict(
                    trainer=str(inspect.signature(training.train_model)),
                    pool_objective=str(inspect.signature(common.legacy_ccg.restricted_objective)),
                    final_ap=str(inspect.signature(certification.ap_job)),
                    evaluation=str(inspect.signature(evaluation.evaluate_policy)),
                    exact_tree_lb=str(inspect.signature(exact_tree_dual.solve_r3_tree_exact_lower)),
                    torch_threads=common.torch.get_num_threads(),
                )
            )
        )
    elif args.mode == "worker":
        sys.exit(run_worker(args.seed))
    else:
        render_report()


if __name__ == "__main__":
    main()
