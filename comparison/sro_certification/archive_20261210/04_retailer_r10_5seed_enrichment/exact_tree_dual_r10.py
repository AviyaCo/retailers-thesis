"""Exact rational dual lower bound for the zero-fee Retailer R=10 finite scenario-tree LP.

Generalizes the audited R=3 exact rational dual verifier directly to R=10 (20 demand coords):
solves the unrestricted non-anticipative 2-stage finite scenario-tree LP, repairs dual
multipliers to exact rational feasibility in fractions.Fraction on frozen binary64 coefficients,
independently replays every dual constraint with zero tolerance, and rounds downward to float64.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import math
from pathlib import Path
import time

import numpy as np

R_DIM = 10
C_F64 = Fraction(0.25)
H_F64 = Fraction(0.05)
B_F64 = Fraction(0.5)


def downward_float(val: Fraction) -> float:
    f = float(val)
    if Fraction(f) > val:
        f = math.nextafter(f, -math.inf)
    assert Fraction(f) <= val
    return f


def verify_exact_r10_dual(
    pools: list[list[list[float]]],
    mu: dict[tuple[float, ...], Fraction],
    lam: list[list[Fraction]],
    a1: list[list[list[Fraction]]],
    a2: list[list[list[Fraction]]],
    a3: list[list[list[Fraction]]],
) -> tuple[Fraction, float]:
    n_sets = len(pools)
    if n_sets <= 0 or len(lam) != n_sets:
        raise ValueError("Invalid pool/multiplier dimensions")
    inv_n = Fraction(1, n_sets)
    zero = Fraction(0)

    for k, v in mu.items():
        if v < zero:
            raise ValueError(f"Negative mu at node {k}: {v}")

    node_a1 = defaultdict(lambda: [zero] * R_DIM)
    q1_lhs = [zero] * R_DIM
    dual_obj = zero

    for i, pool in enumerate(pools):
        if len(lam[i]) != len(pool):
            raise ValueError(f"Box {i} lambda length mismatch")
        if sum(lam[i], zero) != inv_n:
            raise ValueError(f"Box {i} eta equality violated: {sum(lam[i], zero)} != {inv_n}")
        for j, scen in enumerate(pool):
            lij = lam[i][j]
            if lij < zero:
                raise ValueError(f"Negative lambda[{i}][{j}]")
            prefix = tuple(float(scen[k]) for k in range(R_DIM))
            for r in range(R_DIM):
                v1, v2, v3 = a1[i][j][r], a2[i][j][r], a3[i][j][r]
                if v1 < zero or v2 < zero or v3 < zero:
                    raise ValueError(f"Negative alpha at ({i},{j},{r})")
                if v1 + v2 + v3 != lij:
                    raise ValueError(f"v stationarity violated at ({i},{j},{r})")
                node_a1[prefix][r] += v1
                q1_lhs[r] += B_F64 * v1 - H_F64 * v2 + B_F64 * v3
                x1 = Fraction(float(scen[r]))
                x2 = Fraction(float(scen[R_DIM + r]))
                dual_obj += (
                    v1 * (B_F64 * (x1 + x2))
                    + v2 * (-H_F64 * (x1 + x2))
                    + v3 * (B_F64 * x1 - H_F64 * x2)
                )

    bh = B_F64 + H_F64
    for prefix, sums in node_a1.items():
        mk = mu.get(prefix, zero)
        for r in range(R_DIM):
            if bh * sums[r] > mk:
                raise ValueError(f"q stationarity violated at {prefix}, r={r}")

    if sum(mu.values(), zero) > C_F64 + H_F64:
        raise ValueError(f"Q10 stationarity violated: {sum(mu.values(), zero)} > {C_F64 + H_F64}")

    for r in range(R_DIM):
        if q1_lhs[r] > C_F64:
            raise ValueError(f"Q1_{r} stationarity violated: {q1_lhs[r]} > {C_F64}")

    return dual_obj, downward_float(dual_obj)


def repair_r10_dual(
    pools: list[list[list[float]]],
    raw_lam: list[list[float]],
    raw_a1: list[list[list[float]]],
    raw_a2: list[list[list[float]]],
    raw_a3: list[list[list[float]]],
) -> dict:
    n_sets = len(pools)
    inv_n = Fraction(1, n_sets)
    zero = Fraction(0)
    bh = B_F64 + H_F64
    ch = C_F64 + H_F64

    lam, a1, a2, a3 = [], [], [], []
    for i, pool in enumerate(pools):
        l_row = [Fraction(max(0.0, float(x))) for x in raw_lam[i]]
        s_l = sum(l_row, zero)
        if s_l > zero:
            l_row = [v * inv_n / s_l for v in l_row]
        else:
            l_row = [inv_n] + [zero] * (len(pool) - 1)
        lam.append(l_row)

        r1, r2, r3 = [], [], []
        for j in range(len(pool)):
            lij = l_row[j]
            c1, c2, c3 = [], [], []
            for r in range(R_DIM):
                if lij == zero:
                    c1.append(zero); c2.append(zero); c3.append(zero)
                else:
                    v1 = Fraction(max(0.0, float(raw_a1[i][j][r])))
                    v2 = Fraction(max(0.0, float(raw_a2[i][j][r])))
                    v3 = Fraction(max(0.0, float(raw_a3[i][j][r])))
                    sv = v1 + v2 + v3
                    if sv > zero:
                        c1.append(v1 * lij / sv)
                        c2.append(v2 * lij / sv)
                        c3.append(v3 * lij / sv)
                    else:
                        c1.append(zero); c2.append(lij); c3.append(zero)
            r1.append(c1); r2.append(c2); r3.append(c3)
        a1.append(r1); a2.append(r2); a3.append(r3)

    node_a1 = defaultdict(lambda: [zero] * R_DIM)
    a13_sum = [zero] * R_DIM
    for i, pool in enumerate(pools):
        for j, scen in enumerate(pool):
            prefix = tuple(float(scen[k]) for k in range(R_DIM))
            for r in range(R_DIM):
                node_a1[prefix][r] += a1[i][j][r]
                a13_sum[r] += a1[i][j][r] + a3[i][j][r]

    mu_sum = sum((bh * max(sums) for sums in node_a1.values()), zero)
    gamma = Fraction(1)
    if mu_sum > ch:
        gamma = min(gamma, ch / mu_sum)
    for r in range(R_DIM):
        denom = bh * a13_sum[r]
        if denom > ch:
            gamma = min(gamma, ch / denom)

    if gamma < Fraction(1):
        for i, pool in enumerate(pools):
            for j in range(len(pool)):
                lij = lam[i][j]
                for r in range(R_DIM):
                    a1[i][j][r] *= gamma
                    a3[i][j][r] *= gamma
                    a2[i][j][r] = lij - a1[i][j][r] - a3[i][j][r]

    node_a1_final = defaultdict(lambda: [zero] * R_DIM)
    for i, pool in enumerate(pools):
        for j, scen in enumerate(pool):
            prefix = tuple(float(scen[k]) for k in range(R_DIM))
            for r in range(R_DIM):
                node_a1_final[prefix][r] += a1[i][j][r]
    mu = {prefix: bh * max(sums) for prefix, sums in node_a1_final.items()}

    exact_obj, lower_f64 = verify_exact_r10_dual(pools, mu, lam, a1, a2, a3)
    return dict(
        exact_dual_lower_f64=lower_f64,
        exact_dual_numerator=str(exact_obj.numerator),
        exact_dual_denominator=str(exact_obj.denominator),
        exact_dual_violation=0,
        repair_scale_gamma_float=float(gamma),
        history_nodes=len(mu),
    )


def solve_r10_tree_exact_lower(
    pools: list[list[list[float]]],
    centers: np.ndarray,
    radius: float,
    folder: Path,
    time_limit_s: float = 300.0,
) -> dict:
    import gurobipy as gp
    from gurobipy import GRB

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 2 * R_DIM or len(pools) != len(centers):
        raise ValueError("Invalid centers/pools shape")
    for i, (pool, c) in enumerate(zip(pools, centers, strict=True)):
        arr = np.asarray(pool, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 * R_DIM or len(arr) == 0 or not np.isfinite(arr).all():
            raise ValueError(f"Empty or invalid pool for center {i}")
        lo = np.maximum(0.0, c - radius)
        hi = c + radius
        if (arr < lo).any() or (arr > hi).any():
            viol = float(max(0.0, (lo - arr).max(), (arr - hi).max()))
            raise ValueError(f"Strict box admissibility failed at center {i}: max_viol={viol}")

    t0 = time.perf_counter()
    n_sets = len(pools)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("r10_exact_finite_tree", env=env) as solver:
            solver.Params.Threads = 1
            solver.Params.FeasibilityTol = 1e-9
            solver.Params.OptimalityTol = 1e-9
            solver.Params.TimeLimit = time_limit_s
            solver.Params.OutputFlag = 1
            solver.Params.LogToConsole = 0
            solver.Params.LogFile = str(folder / "solver.log")

            q10 = solver.addVar(lb=0.0, name="Q10")
            q1 = solver.addVars(R_DIM, lb=0.0, name="Q1")
            eta = solver.addVars(n_sets, lb=-GRB.INFINITY, name="eta")

            nodes = {}
            epi_constrs, pw_constrs = [], []
            for i, pool in enumerate(pools):
                epi_row, pw_row = [], []
                for j, scen in enumerate(pool):
                    prefix = tuple(float(scen[k]) for k in range(R_DIM))
                    if prefix not in nodes:
                        q = solver.addVars(R_DIM, lb=0.0, name=f"q_{len(nodes)}")
                        solver.addConstr(q10 - gp.quicksum(q[r] for r in range(R_DIM)) >= 0.0, name=f"cap_{len(nodes)}")
                        nodes[prefix] = q
                    q = nodes[prefix]
                    v = solver.addVars(R_DIM, lb=-GRB.INFINITY, name=f"v_{i}_{j}")
                    c_epi = solver.addConstr(
                        eta[i] - (0.25 + 0.05) * q10 - 0.25 * gp.quicksum(q1[r] for r in range(R_DIM))
                        - gp.quicksum(v[r] for r in range(R_DIM)) >= 0.0,
                        name=f"epi_{i}_{j}",
                    )
                    epi_row.append(c_epi)
                    pw_ij = []
                    for r in range(R_DIM):
                        x1, x2 = float(scen[r]), float(scen[R_DIM + r])
                        c1 = solver.addConstr(v[r] + 0.5 * q1[r] + 0.55 * q[r] >= 0.5 * (x1 + x2), name=f"pw1_{i}_{j}_{r}")
                        c2 = solver.addConstr(v[r] - 0.05 * q1[r] >= -0.05 * (x1 + x2), name=f"pw2_{i}_{j}_{r}")
                        c3 = solver.addConstr(v[r] + 0.5 * q1[r] >= 0.5 * x1 - 0.05 * x2, name=f"pw3_{i}_{j}_{r}")
                        pw_ij.append((c1, c2, c3))
                    pw_row.append(pw_ij)
                epi_constrs.append(epi_row)
                pw_constrs.append(pw_row)

            solver.setObjective(eta.sum() / n_sets, GRB.MINIMIZE)
            solver.optimize()
            if solver.Status != GRB.OPTIMAL:
                raise RuntimeError(f"R10 finite-tree LP not OPTIMAL: status={solver.Status}")
            primal_obj = float(solver.ObjVal)
            raw_lam = [[float(c.Pi) for c in row] for row in epi_constrs]
            raw_a1 = [[[float(t[0].Pi) for t in row] for row in box] for box in pw_constrs]
            raw_a2 = [[[float(t[1].Pi) for t in row] for row in box] for box in pw_constrs]
            raw_a3 = [[[float(t[2].Pi) for t in row] for row in box] for box in pw_constrs]

    lp_s = time.perf_counter() - t0
    t_rep = time.perf_counter()
    cert = repair_r10_dual(pools, raw_lam, raw_a1, raw_a2, raw_a3)
    cert["primal_obj_f64"] = primal_obj
    cert["primal_minus_exact_dual"] = primal_obj - cert["exact_dual_lower_f64"]
    cert["lp_seconds"] = lp_s
    cert["repair_verify_seconds"] = time.perf_counter() - t_rep
    cert["total_seconds"] = time.perf_counter() - t0
    cert["n_boxes"] = n_sets
    cert["total_scenarios"] = sum(len(p) for p in pools)
    return cert
