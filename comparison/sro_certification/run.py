"""Training-only certificates for frozen zero-fee R3 stopping policies.

The canonical AP definitions are reused without importing historical trainers.
Bounds concern real-arithmetic inference with the frozen inventory constants;
float32 deployment is independently replayed, not certified over the full box.
"""
import os
os.environ.update({k: "1" for k in
                   ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import itertools
import json
import math
import multiprocessing
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = ROOT.parent
sys.path.insert(0, str(ROOT))
from src import artifacts, evaluate
from src.config import Config, split_data

HISTORY = ROOT / "workspace/05_history/original_paths"
AP_SOURCE = HISTORY / "retailers_moreau/retailers_base/N50_R3/net16_v2_train40_val10/adversary.py"
STOP = ROOT / "comparison/stopping_checkpoint_20260928/preflight_v1/selection_manifest.json"
SELECTION = ROOT / "comparison/paper_figures/radius_selection_20261118/selections_new_rule.json"
FA_ROOT = HISTORY / "retailers_moreau_training_selected/sro_nn_split_20261015/runs/production_v1"
CLASS = "R3:ReLU-7-16-16-3:Euclidean-nonnegative-sum<=Q10:fixed-softplus-inventories"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    artifacts.write_json(path, value)


def bound_errors(lower, policies):
    """Derive partial errors only within explicitly identical policy classes."""
    result = []
    for identity in sorted({p["policy_class"] for p in policies}):
        group = [p for p in policies if p["policy_class"] == identity]
        available = [p["upper"] for p in group if p["upper"] is not None]
        upper_best = min(available) if available else None
        if upper_best is not None and upper_best < lower - 1e-6:
            raise ValueError("Policy upper bound contradicts global lower bound")
        for p in group:
            result.append(dict(policy=p["id"], policy_class=identity, upper_best=upper_best,
                               approximation_upper=None if upper_best is None else upper_best - lower,
                               optimization_lower=0. if upper_best is None else max(0., p["lower"] - upper_best),
                               optimization_upper=None if p["upper"] is None else p["upper"] - lower,
                               total_error_upper=None if p["upper"] is None else p["upper"] - lower))
    return result


def membership(pools, centers, radius):
    """Reject inadmissible paths; never clip witnesses into their boxes."""
    centers = np.asarray(centers, dtype=np.float64)
    if (centers.ndim != 2 or centers.shape[1] != 6 or not np.isfinite(centers).all()
            or (centers < 0).any() or not math.isfinite(radius) or radius < 0
            or len(pools) != len(centers)):
        raise ValueError("Invalid R3 uncertainty instance")
    worst = 0.
    for pool, center in zip(pools, centers, strict=True):
        values = np.asarray(pool, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 6 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Invalid finite scenario pool")
        error = max(0., float((np.maximum(0., center-radius)-values).max()),
                    float((values-center-radius).max()))
        if error > 1e-9:
            raise ValueError(f"Scenario outside assigned uncertainty box: {error}")
        worst = max(worst, error)
    return worst


def corner_pool(centers, radius):
    return [np.unique(np.array(list(itertools.product(
        *zip(np.maximum(0., c-radius), c+radius, strict=True)))), axis=0).tolist()
            for c in centers]


def cost_expression(q10, q1, q2, scenario, solver, name):
    values = solver.addVars(3, lb=-GRB.INFINITY, name=name)
    for r in range(3):
        x1, x2 = scenario[r], scenario[3+r]
        solver.addConstr(values[r] >= .5*(x1+x2-q1[r]-q2[r])-.05*q2[r])
        solver.addConstr(values[r] >= .05*(q1[r]-x1-x2))
        solver.addConstr(values[r] >= .5*(x1-q1[r])-.05*x2)
    return .25*(q10+gp.quicksum(q1[r] for r in range(3)))+.05*q10+values.sum()


def tree_bound(pools, folder, seconds):
    """Unrestricted finite-scenario LP: root shared, xi1 actions shared globally."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(method="finite-scenario nonanticipative LP", threads=1,
                  scenarios=sum(map(len, pools)), uncertainty_sets=len(pools))
    with artifacts.timed(record):
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model("global_history_tree", env=env) as solver:
                solver.Params.Threads = 1
                solver.Params.FeasibilityTol = 1e-9
                solver.Params.OptimalityTol = 1e-9
                solver.Params.TimeLimit = seconds
                solver.Params.OutputFlag = 1
                solver.Params.LogToConsole = 0
                solver.Params.LogFile = str(folder / "solver.log")
                q10 = solver.addVar(lb=0., name="root_Q10")
                q1 = solver.addVars(3, lb=0., name="root_Q1r")
                eta = solver.addVars(len(pools), lb=-GRB.INFINITY, name="eta")
                nodes, refs = {}, []
                for i, pool in enumerate(pools):
                    for j, scenario in enumerate(pool):
                        prefix = tuple(float(x) for x in scenario[:3])
                        if prefix not in nodes:
                            q = solver.addVars(3, lb=0., name=f"shipment_{len(nodes)}")
                            solver.addConstr(q.sum() <= q10)
                            nodes[prefix] = q
                        q = nodes[prefix]
                        expr = cost_expression(q10, q1, q, scenario, solver, f"v_{i}_{j}")
                        solver.addConstr(eta[i] >= expr)
                        refs.append((i, j, prefix))
                solver.setObjective(eta.sum()/len(pools), GRB.MINIMIZE)
                solver.write(str(folder / "model.mps"))
                solver.optimize()
                record.update(solver_status=int(solver.Status), iterations=float(solver.IterCount),
                              solver_seconds=float(solver.Runtime), history_nodes=len(nodes),
                              objective=None, lower=None)
                if solver.Status == GRB.OPTIMAL:
                    record.update(objective=float(solver.ObjVal), lower=float(solver.ObjVal))
                    shipments = {k: np.array([q[r].X for r in range(3)]) for k, q in nodes.items()}
                    inventories = np.array([q1[r].X for r in range(3)])
                    checks = []
                    for i, j, prefix in refs:
                        scenario = np.asarray(pools[i][j])
                        q = shipments[prefix]
                        value = evaluate.scenario_costs(float(q10.X), inventories, q[None],
                                                        scenario[None, :3], scenario[None, 3:])[0]
                        checks.append(max(0., value-eta[i].X, -q.min(), q.sum()-q10.X))
                    if max(checks) > 1e-6:
                        raise RuntimeError("LP solution fails independent cost/feasibility replay")
                    record.update(max_replay_violation=max(checks), root_Q10=float(q10.X),
                                  root_Q1r=inventories, eta=[eta[i].X for i in range(len(pools))],
                                  history_actions=[dict(prefix=k, shipment=q) for k, q in shipments.items()],
                                  history_references=refs)
                    solver.write(str(folder / "solution.sol"))
                else:
                    raise RuntimeError(f"LP did not finish globally: {solver.Status}; no incumbent substituted")
    write(folder / "result.json", record)
    return record


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def pi_job(spec):
    scenario, folder, seconds = spec
    return tree_bound([[scenario]], folder, seconds)


def canonical_ap():
    """Reuse all four canonical AP functions, with shared artifact primitives."""
    text = AP_SOURCE.read_text()
    tree = ast.parse(text)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    lines = text.splitlines(keepends=True)
    fragment = "\n\n".join("".join(lines[n.lineno-1:n.end_lineno]) for n in nodes)
    parameters = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "PARAMETERS" for t in n.targets))
    core = SimpleNamespace(timed=artifacts.timed, _json_value=artifacts._json_value,
                           utc_now=artifacts.utc_now, baseline=SimpleNamespace(
                               cfg=SimpleNamespace(c=.25, h=.05, b=.5)))
    namespace = dict(core=core, gp=gp, GRB=GRB, np=np, torch=torch, time=time,
                     REPLAY_TOLERANCE=1e-4)
    exec(compile(ast.Module(body=[parameters], type_ignores=[]), str(AP_SOURCE), "exec"), namespace)
    exec(compile(fragment, str(AP_SOURCE), "exec"), namespace)
    return SimpleNamespace(**namespace)


class ReplayPolicy:
    """Canonical float32 target evaluation followed by the existing strict QP."""
    def __init__(self, model):
        self.model = model
        self.Q10, self.Q1r, self.fc_layers = model.Q10, model.Q1r, model.fc_layers
        self.proj_layer = self
        self.solves = []

    def drain_summary(self):
        result, self.solves = self.solves, []
        return result

    def per_sample_cost(self, x1, x2):
        z, q10, q1 = evaluate.targets(self.model, x1.numpy())
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            q = []
            for target in z:
                diagnostic = {}
                q.append(evaluate.strict_project(target, q10, env, diagnostic))
                self.solves.append(diagnostic)
        return torch.from_numpy(evaluate.scenario_costs(q10, q1, np.asarray(q),
                                                       x1.numpy().astype(np.float64),
                                                       x2.numpy().astype(np.float64)))


def real_replay(model, scenarios, ap):
    """Replay the AP's exact coefficient map with a separately solved primal QP."""
    weights = ap._load_weights(model)
    x = np.asarray(scenarios, dtype=np.float64)
    h1 = np.maximum(0., x[:, :3] @ weights["W1"].T + weights["b1"])
    h2 = np.maximum(0., h1 @ weights["W2"].T + weights["b2"])
    z = h2 @ weights["W3"].T + weights["b3"]
    solves, shipments = [], []
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for target in z:
            diagnostic = {}
            shipments.append(evaluate.strict_project(target, weights["Q10"], env, diagnostic))
            solves.append(diagnostic)
    q = np.asarray(shipments)
    costs = evaluate.scenario_costs(weights["Q10"], weights["Q1r"], q, x[:, :3], x[:, 3:])
    return costs, dict(targets=z, shipments=q, costs=costs, solves=solves)


def ap_job(spec):
    job, center, radius, folder, seconds = spec
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(checkpoint=job["checkpoint"], checkpoint_sha256=job["checkpoint_sha256"],
                  policy_class=CLASS, center=center, radius=radius, workers=1,
                  bound_interpretation="numerical maximization bound for real-arithmetic AP")
    try:
        if artifacts.digest(job["checkpoint"]) != job["checkpoint_sha256"]:
            raise ValueError("Checkpoint identity changed")
        model = evaluate.load_model(job["checkpoint"], 3)
        ap = canonical_ap()
        original = gp.Model.optimize

        def optimize(solver, *args, **kwargs):
            if solver.ModelName == "fixed_policy_AP":
                solver.Params.TimeLimit = seconds
                solver.Params.OutputFlag = 1
                solver.Params.LogToConsole = 0
                solver.Params.LogFile = str(folder / "solver.log")
                solver.write(str(folder / "model.mps"))
            return original(solver, *args, **kwargs)

        with artifacts.timed(record):
            with patch.object(gp.Model, "optimize", optimize):
                try:
                    ap.solve_ap(ReplayPolicy(model), np.asarray(center[:3]),
                                np.asarray(center[3:]), radius, record)
                except RuntimeError:
                    if record.get("solver_status") != GRB.TIME_LIMIT:
                        raise
                    record["ap_completion"] = "TIME_LIMIT; numerical bound retained, not exact optimum"
            if record.get("incumbent") is not None:
                witness = record["incumbent"]["worst1"] + record["incumbent"]["worst2"]
                record["witness_membership_error"] = membership([[witness]], [center], radius)
                costs, replay = real_replay(model, [witness], ap)
                record["independent_real_replay"] = replay
                error = abs(costs[0]-record["incumbent"]["cost"])/max(1., abs(costs[0]))
                record["real_ap_replay_relative_error"] = float(error)
                if error > 1e-4:
                    raise RuntimeError("AP witness fails independent primal replay")
            if artifacts.digest(job["checkpoint"]) != job["checkpoint_sha256"]:
                raise ValueError("Checkpoint changed during AP")
    finally:
        write(folder / "result.json", record)
    return record


def fa_shipments(policy, x1):
    matches = ((x1[:, None] >= policy["part_lo"][None]) &
               (x1[:, None] <= policy["part_hi"][None])).all(axis=2)
    if not matches.any(axis=1).all():
        raise RuntimeError("SRO-FA partition does not cover a supplied scenario")
    # Original historical evaluator chooses the first closed cell at boundaries.
    indices = matches.argmax(axis=1)
    q = policy["q2"][:, indices].T
    if max(0., -q.min(), float((q.sum(axis=1)-policy["q10"]).max())) > 1e-6:
        raise RuntimeError("SRO-FA shipment infeasible")
    return q


def prepare(output, seeds):
    output.mkdir(parents=True, exist_ok=False)
    stop, selections = read(STOP), read(SELECTION)
    fa_seal = read(FA_ROOT / "selection_seal.json")
    instances = []
    for seed in seeds:
        choice = next(s for s in selections["selections"] if
                      s["source"] == "neural_ccg" and s["setting"] == "R3"
                      and s["N"] == 50 and s["seed"] == seed)
        radius = choice["new_radius"]
        jobs = [j for j in stop["jobs"] if j["R"] == 3 and j["Ntotal"] == 50 and j["seed"] == seed
                and (j["method"] == "green" or (j["method"] == "black" and j["radius"] == radius))]
        selected = next(j for j in jobs if j["method"] == "green" and j["radius"] == radius)
        training = read(selected["training_data_path"])
        centers = np.asarray(training["centers"], dtype=np.float64)
        regenerated = split_data(Config(3, 50, seed))
        order = regenerated["train_indices"]
        expected = np.concatenate([regenerated["xi1"][order], regenerated["xi2"][order]], axis=1)
        if (not np.array_equal(expected, centers) or training["data_sha256"] != regenerated["data_sha256"]
                or not np.array_equal(order, training["original_sample_ids"])):
            raise ValueError("Original training data or sample IDs do not reproduce")
        unique = {}
        for j in jobs:
            for key, hash_key in (("checkpoint", "checkpoint_sha256"),
                                  ("training_data_path", "training_data_sha256"),
                                  ("pool_path", "pool_file_sha256")):
                if artifacts.digest(j[key]) != j[hash_key]:
                    raise ValueError(f"Frozen input identity differs: {j[key]}")
            if not np.array_equal(read(j["training_data_path"])["centers"], centers):
                raise ValueError("Candidate belongs to a different SRO instance")
            membership(read(j["pool_path"])["pools"], centers, j["radius"])
            identity = j["checkpoint_sha256"]
            unique.setdefault(identity, dict(job=j, aliases=[]))["aliases"].append(j["id"])
        # Include earlier states from the selected run, without selecting by new scores.
        for p in sorted(Path(selected["checkpoint"]).parent.parent.glob("candidate_*/candidate.pth")):
            candidate_id = int(p.parent.name.split("_")[1])
            if candidate_id > selected["selected_candidate_id"]:
                continue
            sha = artifacts.digest(p)
            pool_path = p.parent / "pool.json"
            membership(read(pool_path)["pools"], centers, radius)
            j = dict(selected, checkpoint=str(p), checkpoint_sha256=sha, id=p.parent.name,
                     selected_candidate_id=candidate_id, pool_path=str(pool_path),
                     pool_file_sha256=artifacts.digest(pool_path), training_runtime=None)
            unique.setdefault(sha, dict(job=j, aliases=[]))["aliases"].append(p.parent.name)
        fa = next(s for s in fa_seal["selections"] if
                  s["method"] == "FA" and s["case"] == "R3" and s["n"] == 50 and s["seed"] == seed)
        if artifacts.digest(fa["policy_path"]) != fa["policy_sha256"]:
            raise ValueError("SRO-FA checkpoint hash mismatch")
        instance = dict(seed=seed, radius=radius, Ntotal=50, Ntrain=40, selected=selected,
                        centers=centers, candidates=list(unique.values()), fa=fa,
                        selected_pool=read(selected["pool_path"])["pools"],
                        original_radius=choice["old_radius"], authoritative_selection="2026-11-18 recorded amendment")
        write(output / f"seed{seed}/inputs.json", instance)
        instances.append(instance)
    manifest = dict(status="prepared", instances=instances, data_access="training only; no final/test arrays",
                    sources={str(p): artifacts.digest(p) for p in
                             (Path(__file__), AP_SOURCE, Path(evaluate.__file__),
                              Path(artifacts.__file__), ROOT / "src/config.py")},
                    selection_sha256=artifacts.digest(SELECTION), stop_manifest_sha256=artifacts.digest(STOP),
                    fa_selection_sha256=artifacts.digest(FA_ROOT / "selection_seal.json"),
                    fixed_fee=0, no_retraining=True, policy_class=CLASS,
                    arithmetic="real coefficient-map bounds; independent float32 replay, no global rounding certificate")
    write(output / "manifest.json", manifest)
    return manifest


def run_instance(instance, folder, executor, seconds, lp_seconds):
    folder = Path(folder)
    record = dict(seed=instance["seed"], radius=instance["radius"], Ntrain=40,
                  Ntotal=50, policies=[], status="running", failures=[],
                  expected_cost_estimate="unavailable: no independent evaluation data accessed")
    with artifacts.timed(record):
        centers = np.asarray(instance["centers"])
        radius = instance["radius"]
        initial = instance["selected_pool"]
        membership(initial, centers, radius)
        record["initial_tree"] = tree_bound(initial, folder / "initial_tree", lp_seconds)
        corners = corner_pool(centers, radius)
        augmented = [np.unique(np.asarray(a+b), axis=0).tolist()
                     for a, b in zip(initial, corners, strict=True)]
        record["augmented_tree"] = tree_bound(augmented, folder / "augmented_tree", lp_seconds)
        # The convex PI value attains its box maximum at a vertex. Each vertex
        # solve must finish globally before this exact-enumeration claim is made.
        pi_start = time.perf_counter()
        specs = [(scenario, folder / f"pi/box{i}/corner{j}", lp_seconds)
                 for i, pool in enumerate(corners) for j, scenario in enumerate(pool)]
        solutions = list(executor.map(pi_job, specs))
        pi, offset = [], 0
        for pool in corners:
            pi.append(max(s["lower"] for s in solutions[offset:offset+len(pool)]))
            offset += len(pool)
        record["pi"] = dict(lower=float(np.mean(pi)), per_box=pi,
                            wall_time_s=time.perf_counter()-pi_start, method="all box corners; convex PI LP value",
                            threads=1, vertex_count=sum(map(len, corners)))
        record["global_lower"] = max(record["initial_tree"]["lower"], record["augmented_tree"]["lower"],
                                     record["pi"]["lower"])
        for index, candidate in enumerate(instance["candidates"]):
            job = candidate["job"]
            started = time.perf_counter()
            futures = [executor.submit(ap_job, (job, c.tolist(), radius,
                       folder / f"policy{index}/ap/box{i}", seconds)) for i, c in enumerate(centers)]
            cases = []
            for future in as_completed(futures):
                cases.append(future.result())
            write(folder / f"policy{index}/cases.json", cases)
            # Pool evaluation below uses one common augmented pool for every policy.
            for case in cases:
                if case.get("incumbent"):
                    witness = case["incumbent"]["worst1"]+case["incumbent"]["worst2"]
                    for i, c in enumerate(centers):
                        if np.all(np.asarray(witness) >= np.maximum(0., c-radius)) and np.all(
                                np.asarray(witness) <= c+radius):
                            augmented[i].append(witness)
            bounds = [c["bound"] for c in cases]
            valid = all(isinstance(b, (float, int)) and math.isfinite(b) for b in bounds)
            record["policies"].append(dict(id=job["id"], aliases=candidate["aliases"],
                checkpoint=job["checkpoint"], checkpoint_sha256=job["checkpoint_sha256"],
                policy_class=CLASS, lower=None, upper=float(np.mean(bounds)) if valid else None,
                ap_sweep_elapsed_s=time.perf_counter()-started,
                ap_sum_per_box_wall_s=sum(c["wall_time_s"] for c in cases),
                ap_solver_time_s=sum(c["solver_seconds"] for c in cases),
                ap_status_counts={str(s): sum(c["solver_status"] == s for c in cases)
                                  for s in {c["solver_status"] for c in cases}},
                training_runtime=job.get("training_runtime"), cached_training=True))
        membership(augmented, centers, radius)
        write(folder / "common_pool.json", dict(pools=augmented, centers=centers, radius=radius))
        flat = np.concatenate([np.asarray(p) for p in augmented])
        sizes = [len(p) for p in augmented]
        for index, policy in enumerate(record["policies"]):
            started = time.perf_counter()
            model = evaluate.load_model(policy["checkpoint"], 3)
            costs, replay = real_replay(model, flat, canonical_ap())
            policy["lower"], _ = evaluate.finite_pool_cost(costs, sizes)
            policy["pool_replay_wall_s"] = time.perf_counter()-started
            write(folder / f"policy{index}/common_pool_replay.json", replay)
            if policy["upper"] is not None and policy["lower"] > policy["upper"]+1e-4:
                raise ValueError("Common-pool lower bound exceeds AP upper bound")
        fa = instance["fa"]
        with np.load(fa["policy_path"], allow_pickle=False) as saved:
            fa_policy = {k: saved[k] for k in saved.files}
        fa_start = time.perf_counter()
        q = fa_shipments(fa_policy, flat[:, :3])
        costs = evaluate.scenario_costs(float(fa_policy["q10"]), fa_policy["q1r"], q, flat[:, :3], flat[:, 3:])
        fa_lower, _ = evaluate.finite_pool_cost(costs, sizes)
        record["fa"] = dict(lower=fa_lower, upper=None, training_radius=fa["rho"],
                            evaluation_radius=radius, checkpoint=fa["policy_path"],
                            checkpoint_sha256=fa["policy_sha256"], wall_time_s=time.perf_counter()-fa_start)
        write(folder / "fa_replay.json", dict(costs=costs, shipments=q))
        record["errors"] = bound_errors(record["global_lower"], record["policies"])
        selected = next(p for p in record["policies"] if instance["selected"]["id"] in p["aliases"])
        record["selected_policy"] = selected
        record["certified_gap"] = (selected["upper"]-record["global_lower"])/record["global_lower"] if (
            selected["upper"] is not None and record["global_lower"] > 0) else None
        record["comparisons"] = []
        for policy in record["policies"]+[dict(id="SRO-FA", **record["fa"])]:
            if policy.get("id") == selected["id"]:
                continue
            advantage = policy["lower"]-selected["upper"] if selected["upper"] is not None else None
            reverse = selected["lower"]-policy["upper"] if policy["upper"] is not None else None
            record["comparisons"].append(dict(comparator=policy["id"], minimum_improvement=advantage,
                conclusion="neural numerically certified better" if advantage is not None and advantage > 1e-4
                else "comparator numerically certified better" if reverse is not None and reverse > 1e-4
                else "unresolved"))
    write(folder / "result.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ap-seconds", type=float, default=30.)
    parser.add_argument("--lp-seconds", type=float, default=30.)
    args = parser.parse_args()
    if args.workers <= 0 or min(args.ap_seconds, args.lp_seconds) <= 0:
        raise ValueError("Positive computational budgets required")
    if args.mode == "prepare":
        prepare(args.output, args.seeds)
        return
    manifest = read(args.output / "manifest.json")
    for p, sha in manifest["sources"].items():
        if artifacts.digest(p) != sha:
            raise ValueError(f"Execution source changed since freeze: {p}")
    setup()
    receipt = dict(workers=args.workers, threads=1, ap_limit_s=args.ap_seconds, lp_limit_s=args.lp_seconds,
                   hardware=platform.node(), cpu_affinity=len(os.sched_getaffinity(0)),
                   environment=platform.platform(), status="running", seeds=args.seeds)
    write(args.output / "receipt.json", receipt)
    try:
        with artifacts.timed(receipt):
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=setup) as executor:
                results = []
                for instance in manifest["instances"]:
                    if instance["seed"] in args.seeds:
                        folder = args.output / f"seed{instance['seed']}"
                        results.append(run_instance(instance, folder, executor, args.ap_seconds, args.lp_seconds))
                        write(args.output / "results.json", results)
    finally:
        write(args.output / "receipt.json", receipt)


if __name__ == "__main__":
    main()
