"""Full-N SRO-FA+LDR radius sweep for the comparison plot (R3) — 15 October 2026.

Companion to run.py (same folder), reusing its LDR solver and evaluator unchanged.
Like the historical full-N SRO-FA curve, each policy is fitted on ALL N = 50/200/800
rows of data seed s (the canonical paired draw) for every radius of SRO's historical R3
grid, and scored on the shared seed-9999 10,000-row test set. This is a descriptive
test curve over radius (the test set is already seen; no radius is selected here).
Pre-launch check: the same code reproduces the historical full-N SRO-FA test costs exactly.

Usage (inside tmux):  python -B -u run_full_n.py --output runs/full_n_v1 --workers 24
Re-running resumes; finished job files are never overwritten.

Plain SRO-FA radius extension (user, 2026-11-26): --method FA --cases R3 R10 shipping_R3 --radii 2 fits the
unchanged SRO-FA LP/MIP (run.old.solve_sro_fa; OPTIMAL required, shipping with its 1% MIP gap and time limit) on all
N rows at the given radii, so the full-N figures can show radius 2. Before any new radius, --check-radius 1.5 refits
that existing radius for N = 50 and 200 and requires the historical full-N test costs to be reproduced (shipping:
fee for q2 > 1e-10, the historical full-N convention). Shipping reuses the historical full-N shipping sweep's own
definitions (retailers_with_shipping/N{n}/sro_fa/sro_fa_shipping_sweep.py, code above its main sweep: 3,000 s limit,
1% MIP gap, 2 Gurobi threads, a time-limited incumbent is kept and its status recorded), because the shared run.py
solver did not reproduce that curve (17 of 20 N=50/200 seeds differed by 0.002-0.1; 1%-gap MIP solutions).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import platform
import time
import traceback

import numpy as np

import run as S

CASE, R = 'R3', 3
HISTORY = S.HISTORY
HISTORICAL = {'R3': lambda n: HISTORY / f'retailers_problem/R3/N{n}/sro_fa/sro_fa_results_N{n}_R3.json',
              'R10': lambda n: HISTORY / f'retailers_problem/R10/sro_fa/sro_fa_results_N{n}_R10.json',
              'shipping_R3': lambda n: HISTORY / f'retailers_with_shipping/N{n}/sro_fa/sro_fa_shipping_results_N{n}_R3.json'}


_SHIPPING = {}


def shipping_module(n):
    """Definitions of the historical full-N shipping sweep for N (everything above its unguarded main sweep)."""
    if n not in _SHIPPING:
        path = HISTORY / f'retailers_with_shipping/N{n}/sro_fa/sro_fa_shipping_sweep.py'
        text = path.read_text()
        head = text[:text.index('# \u2500\u2500 main sweep')]
        namespace = dict(__file__=str(path), __name__='historical_shipping_sweep')
        exec(compile(head, str(path), 'exec'), namespace)
        if namespace['N_TRAIN'] != n:
            raise RuntimeError('Historical shipping script has a different N')
        namespace['_sha256'] = S.sha256(path.read_bytes())
        _SHIPPING[n] = namespace
    return _SHIPPING[n]


def shipping_job(spec, record):
    m = shipping_module(spec['n'])
    x1, x2 = m['gen'](spec['n'], spec['seed'])
    t = time.perf_counter()
    _, _, partitions, k_map, k = m['build_partitions'](x1, spec['rho'])
    record['partition_time_s'], record['partition_count'] = time.perf_counter() - t, int(k)
    q10, q1r, q2, _, obj, solve_time, status, sol_count, gap, bound, *_ = m['solve_sro_fa'](
        x1, x2, spec['rho'], partitions, k_map, k)
    record['solve'] = dict(objective=float(obj), solve_time_s=float(solve_time), status=int(status),
                           sol_count=int(sol_count), mip_gap=gap, obj_bound=bound, threads=2, time_limit_s=3000,
                           source=str(HISTORY / f"retailers_with_shipping/N{spec['n']}/sro_fa/sro_fa_shipping_sweep.py"),
                           source_sha256=m['_sha256'])
    t = time.perf_counter()
    xt1, xt2 = m['gen'](m['N_TEST'], m['SEED_TEST'])
    if not S.sha256(np.asarray(xt1, '<f8').tobytes()).startswith(S.TEST_XI1_SHA[3]):
        raise RuntimeError('Historical shipping test set differs from the green test set')
    mean = m['evaluate'](xt1, xt2, q10, q1r, q2, partitions)
    record['test'] = dict(figure_mean=float(mean), fee='0.1 per q2 > 1e-10 (historical full-N shipping evaluator)',
                          wall_time_s=time.perf_counter() - t)


def no_shipping_job(spec, record, output, tests):
    r = S.CASES[spec['case']]['R']
    x1, x2 = S.old.generate_data(spec['n'], spec['seed'], r)
    t = time.perf_counter()
    part_lo, part_hi, partition_map = S.old.build_partitions(x1, spec['rho'])
    record['partition_time_s'], record['partition_count'] = time.perf_counter() - t, len(part_lo)
    q10, q1r, q2, record['solve'] = S.old.solve_sro_fa(x1, x2, spec['rho'], part_lo, part_hi, partition_map, False)
    policy = dict(q10=q10, q1r=q1r, q2=q2)
    t = time.perf_counter()
    q2t, diagnostics = S.shipments('FA', policy, tests[r][0], part_lo, part_hi)
    test = dict(S.cost(policy, q2t, *tests[r], False), **diagnostics, wall_time_s=time.perf_counter() - t)
    test['figure_mean'] = test['mean']
    record['test'] = test
    np.savez_compressed(output / 'policies' / f"{spec['id']}.npz", part_lo=part_lo, part_hi=part_hi, **policy)


def fa_job(spec, output, tests):
    """Plain SRO-FA on all N rows (2026-11-26): run.py's solver for R3/R10, the historical sweep's for shipping."""
    record = dict(spec, method='FA', protocol='full_N', started_at_utc=S.utc(), status='running')
    started = time.perf_counter()
    try:
        if S.CASES[spec['case']]['shipping']:
            shipping_job(spec, record)
        else:
            no_shipping_job(spec, record, output, tests)
        record['status'] = 'completed'
    except Exception as error:
        record.update(status='failed', error=dict(type=type(error).__name__, message=str(error),
                                                  traceback=traceback.format_exc()))
    record.update(ended_at_utc=S.utc(), wall_time_s=time.perf_counter() - started)
    S.write_json(output / 'jobs' / f"{spec['id']}.json", record)
    return record


def main_fa(args):
    output = (S.HERE / args.output).resolve()
    for sub in ('jobs', 'policies'):
        (output / sub).mkdir(parents=True, exist_ok=True)
    tests = {}
    for r in sorted({S.CASES[c]['R'] for c in args.cases}):
        x1, x2 = S.old.generate_data(S.TEST_SIZE, S.TEST_SEED, r)
        if not S.sha256(np.asarray(x1, '<f8').tobytes()).startswith(S.TEST_XI1_SHA[r]):
            raise RuntimeError('Test set differs from the green test set')
        tests[r] = (x1, x2)
    started = time.perf_counter()
    ident = lambda c, n, seed, rho: f'fullN_FA_{c}_N{n}_s{seed}_r{rho:g}'
    check = [dict(id=ident(c, n, s, args.check_radius), case=c, n=n, seed=s, rho=args.check_radius)
             for c in args.cases for n in (50, 200) for s in S.SEEDS]
    new = sorted((dict(id=ident(c, n, s, rho), case=c, n=n, seed=s, rho=rho)
                  for c in args.cases for n in S.SIZES for s in S.SEEDS for rho in args.radii),
                 key=lambda x: (-S.CASES[x['case']]['shipping'], -x['n'], -S.CASES[x['case']]['R']))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for phase, specs in (('check', check), ('new', new)):
            pending = [s for s in specs if not (output / 'jobs' / f"{s['id']}.json").exists()]
            print(S.utc(), f'{phase}: {len(specs)} jobs, {len(pending)} to run, {args.workers} workers', flush=True)
            for future in as_completed([pool.submit(fa_job, s, output, tests) for s in pending]):
                r = future.result()
                print(S.utc(), r['id'], r['status'], f"{r['wall_time_s']:.1f}s", flush=True)
            if phase == 'check':
                mismatches = []
                for s in specs:
                    r = json.loads((output / 'jobs' / f"{s['id']}.json").read_text())
                    old = json.loads(HISTORICAL[s['case']](s['n']).read_text())[f"{s['rho']:g}"][str(s['seed'])]['oos']
                    if r['status'] != 'completed' or abs(r['test']['figure_mean'] - old) > 1e-9:
                        mismatches.append((s['id'], r.get('test', {}).get('figure_mean'), old))
                S.write_json(output / 'reproduction_check.json', dict(radius=args.check_radius, jobs=len(specs),
                                                                     mismatches=mismatches, tolerance=1e-9))
                if mismatches:
                    print(S.utc(), 'REPRODUCTION FAILED; no new radius is fitted', mismatches[:5], flush=True)
                    return 1
                print(S.utc(), f'reproduced {len(specs)} historical full-N test costs', flush=True)
    records = [json.loads((output / 'jobs' / f"{s['id']}.json").read_text()) for s in new]
    failed = [r['id'] for r in records if r['status'] != 'completed']
    S.write_json(output / 'summary.json', dict(
        method='FA', cases=args.cases, radii=args.radii, jobs=len(records), failed=failed, workers=args.workers,
        host=platform.node(), elapsed_s=time.perf_counter() - started, ended_at_utc=S.utc(),
        this_file_sha256=S.sha256(Path(__file__).read_bytes()), run_py_sha256=S.sha256((S.HERE / 'run.py').read_bytes())))
    print(S.utc(), f'done; {len(failed)} failed', flush=True)
    return 1 if failed else 0


def full_n_job(spec, output, test):
    n, seed, rho = spec['n'], spec['seed'], spec['rho']
    record = dict(spec, method='FA+LDR', case=CASE, protocol='full_N', started_at_utc=S.utc(), status='running')
    started = time.perf_counter()
    try:
        x1, x2 = S.old.generate_data(n, seed, R)
        t = time.perf_counter()
        part_lo, part_hi, partition_map = S.old.build_partitions(x1, rho)
        record['partition_time_s'], record['partition_count'] = time.perf_counter() - t, len(part_lo)
        policy, record['solve'] = S.solve_sro_fa_ldr(x1, x2, rho, part_lo, part_hi, partition_map)
        t = time.perf_counter()
        q2, diagnostics = S.shipments('FA+LDR', policy, test[0], part_lo, part_hi)
        record['test'] = dict(S.cost(policy, q2, *test, False), **diagnostics, wall_time_s=time.perf_counter() - t)
        record['status'] = 'completed'
    except Exception as error:
        record.update(status='failed', error=dict(type=type(error).__name__, message=str(error),
                                                  traceback=traceback.format_exc()))
    record.update(ended_at_utc=S.utc(), wall_time_s=time.perf_counter() - started)
    S.write_json(output / 'jobs' / f"{spec['id']}.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--method', choices=('FA+LDR', 'FA'), default='FA+LDR')
    parser.add_argument('--cases', nargs='+', choices=tuple(S.CASES), default=['R3'])
    parser.add_argument('--radii', type=float, nargs='+', default=[2.])
    parser.add_argument('--check-radius', type=float, default=1.5)
    args = parser.parse_args()
    if args.method == 'FA':
        return main_fa(args)
    output = (S.HERE / args.output).resolve()
    (output / 'jobs').mkdir(parents=True, exist_ok=True)
    x1, x2 = S.old.generate_data(S.TEST_SIZE, S.TEST_SEED, R)
    if not S.sha256(np.asarray(x1, '<f8').tobytes()).startswith(S.TEST_XI1_SHA[R]):
        raise RuntimeError('Test set differs from the green test set')
    specs = sorted((dict(id=f'fullN_FA_LDR_{CASE}_N{n}_s{seed}_r{rho:g}', n=n, seed=seed, rho=rho)
                    for n in S.SIZES for seed in S.SEEDS for rho in S.radius_grid(CASE, n)),
                   key=lambda s: (-s['n'], -s['rho']))  # largest N and radius are slowest
    pending = [s for s in specs if not (output / 'jobs' / f"{s['id']}.json").exists()]
    started = time.perf_counter()
    print(S.utc(), f'{len(specs)} jobs, {len(pending)} to run, {args.workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(full_n_job, s, output, (x1, x2)) for s in pending]):
            r = future.result()
            print(S.utc(), r['id'], r['status'], f"{r['wall_time_s']:.1f}s", flush=True)
    records = [json.loads((output / 'jobs' / f"{s['id']}.json").read_text()) for s in specs]
    failed = [r['id'] for r in records if r['status'] != 'completed']
    S.write_json(output / 'summary.json', dict(
        jobs=len(records), failed=failed, workers=args.workers, host=platform.node(),
        elapsed_s=time.perf_counter() - started, ended_at_utc=S.utc(),
        this_file_sha256=S.sha256(Path(__file__).read_bytes()), run_py_sha256=S.sha256((S.HERE / 'run.py').read_bytes())))
    print(S.utc(), f'done; {len(failed)} failed', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
