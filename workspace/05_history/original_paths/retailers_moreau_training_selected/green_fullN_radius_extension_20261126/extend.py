"""Protocol B (full-N) radius extension: Neural CCG at radii 1.0 and 2 (user, 2026-11-26).

The paper figures show the full-N sweep of green_fullN_cv_20261011 (radii 0-1.5). After the Protocol A edge extension
selected 1.0 (Neural CCG) and 2 (SRO-FA) for some seeds, the user asked for the figures to cover these radii. This
driver adds radii 1.0 and 2 to the full-N sweep for all three experiments, N = 50/200/800 and seeds 0-9 (180 CCG
configurations), reusing everything frozen in green_fullN_cv_20261011 unchanged:
  * the same full-N nominal policy per (kind, N, seed) (cached, as in the original sweep; not retrained),
  * backend.load_backend (frozen data, trainer, AP and GREEN CCG controller with its stopping rule, 40-MP cap and
    shipping advisory flags); the only change is that radii 1.0 and 2 are appended to the protocol's radius list in
    this process, and the extended protocol is written to this driver's own per-kind manifest,
  * reporting._runtime / reporting._own_pool and src.evaluate.evaluate_policy for the test replay (historical seed-9999
    10,000-scenario test, physical tolerance 1e-6), with the same OOS and own-pool fields as the original sweep.
Evaluation starts only after all 180 configurations completed and converged; any failure blocks it (no fallback).

Preflight (--preflight) checks reproduction first: it reruns original configurations through this driver's training
path and requires identical selected learned states, and replays original policies through its evaluation path and
requires identical OOS and own-pool means.

Run through the path-compatibility runner, from /data/home/aviyac/retailers_experiment, inside tmux:
  ap_env/bin/python -B .consolidation_20261005/run_legacy.py --cwd <this folder> --write <this folder>/runs -- \\
      ap_env/bin/python -B -u extend.py --output runs/<name> --workers 20 [--preflight]
Re-running resumes: completed configurations and evaluations are reused; a partial CCG folder stops the run.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
FROZEN = Path('/data/home/aviyac/retailers_moreau_training_selected/green_fullN_cv_20261011')
ORIGINAL = FROZEN / 'runs/production_v1'
KINDS = ('R3', 'R10', 'shipping_R3')
SIZES = (50, 200, 800)
SEEDS = tuple(range(10))
NEW_RADII = (1.0, 2.0)
PREFLIGHT = (('R3', 50, 0, .2), ('shipping_R3', 50, 0, .2), ('R10', 50, 0, .2))


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    os.replace(tmp, path)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def backend(kind):
    """Frozen backend exactly as runner.backend_for, with NEW_RADII admitted in this process only."""
    sys.path.insert(0, str(FROZEN))
    import runner
    b = runner.backend_for(kind)
    b.protocol['radii'].extend(r for r in NEW_RADII if r not in b.protocol['radii'])
    return b


def prepare(kind, out, workers):
    b = backend(kind)
    path = out / kind / 'manifest.json'
    if path.exists():
        b.verify_sources(read(path))
        check(read(path)['protocol'] == b.protocol, 'Existing manifest protocol differs')
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    original = read(ORIGINAL / kind / 'manifest.json')
    record = dict(kind=kind, protocol=b.protocol, workers=dict(nominal=original['workers']['nominal'], ccg=workers),
                  source_sha256={**b.sources(), str(HERE / 'extend.py'): sha(HERE / 'extend.py')},
                  original_manifest=dict(path=str(ORIGINAL / kind / 'manifest.json'),
                                         sha256=sha(ORIGINAL / kind / 'manifest.json')),
                  extension=dict(new_radii=NEW_RADII, purpose=__doc__.split('\n\n')[0]), created_at_utc=utc(),
                  environment=dict(host=platform.node(), python=platform.python_version(),
                                   affinity_cpus=len(os.sched_getaffinity(0))))
    b.verify_sources(record)
    write(path, record)
    return str(path)


def nominal_lookup():
    rows = read(ORIGINAL / 'summary.json')['phases']['nominal']['results']
    check(len(rows) == 90 and all(r['status'] == 'completed' for r in rows), 'Original nominal stage incomplete')
    return {(r['kind'], r['Ntotal'], r['seed']): r['nominal'] for r in rows}


def ccg_job(spec):
    b = backend(spec['kind'])
    nominal = spec['nominal']
    check(sha(nominal['checkpoint']) == nominal['checkpoint_sha256'], 'Cached nominal checkpoint changed')
    result = b.run_configuration(spec['n'], spec['seed'], spec['radius'], Path(spec['folder']), nominal,
                                 spec['manifest'])
    result['kind'] = spec['kind']
    return result


def evaluate(spec):
    """reporting.evaluate_configuration without its 810-grid gate: same runtime, own-pool checks and replay."""
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(FROZEN))
    import reporting as rep
    kind, compact, folder = spec['kind'], spec['compact'], Path(spec['folder'])
    start, started = time.perf_counter(), utc()
    check(sha(compact['summary_path']) == compact['summary_sha256'], 'Changed training summary')
    summary = read(compact['summary_path'])
    check(all(summary[k] == compact[k] for k in rep.IDENTITY if k != 'summary_sha256'), 'Compact/summary mismatch')
    check(summary['status'] == 'completed' and summary['converged'] is True and summary['complete'] is True
          and summary['Ntrain'] == summary['Ntotal'] and summary['Nval'] == 0, 'Not a completed full-N policy')
    check(sha(compact['selected_checkpoint']) == compact['selected_checkpoint_sha256'], 'Changed checkpoint')
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(kind=kind, **{k: compact[k] for k in rep.IDENTITY}, status='running', started_at_utc=started,
                  phases={}, source_bindings=rep.source_bindings(), test_notice=rep.NOTICE, physical_tolerance=1e-6,
                  solver_threads=1, worker_count=spec['workers'], timing_clock='time.perf_counter',
                  timing_unit='seconds', environment=dict(platform=platform.platform(), hostname=platform.node()))
    try:
        shared, ns, load, shipping_evaluate = rep._runtime(kind)
        np, phase, R = ns['np'], ns['phase'], 10 if kind == 'R10' else 3
        with phase(record['phases'], 'input_loading'):
            model = load(compact['selected_checkpoint'], 'green')
            check(shared.state_hash(model) == compact['selected_state_sha256'], 'Changed learned state')
            pools, record['own_pool_binding'] = rep._own_pool(summary, ns, R)
        with phase(record['phases'], 'historical_test_regeneration'):
            state = np.random.get_state()
            try:
                x1, x2 = ns['gen'](10000, 9999)
            finally:
                np.random.set_state(state)
            test = dict(n_test=10000, seed=9999, already_seen=True, arrays={})
            for name, array in (('xi1', x1), ('xi2', x2)):
                path = folder / f'{name}.npy'
                np.save(path, array, allow_pickle=False)
                test['arrays'][name] = dict(file=str(path), file_sha256=sha(path), shape=list(array.shape),
                                            array_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                                            dtype=str(array.dtype))
            check(test['arrays']['xi1']['array_sha256'] == spec['test_xi1_sha256'], 'Test set differs from original')
            record['test'] = test
            write(folder / 'input_seal.json', dict(checkpoint=compact['selected_checkpoint'],
                  checkpoint_sha256=compact['selected_checkpoint_sha256'],
                  state_sha256=compact['selected_state_sha256'], test=test))
            seal = dict(path=str(folder / 'input_seal.json'), sha256=sha(folder / 'input_seal.json'))
        points = np.concatenate(pools)
        sizes = [len(p) for p in pools]
        for role, a, c, grouping in (('oos', x1, x2, None), ('own_pool', points[:, :R], points[:, R:], sizes)):
            if shipping_evaluate is not None:
                raw = dict(phases={}, status_counts={}, solves_attempted=0, solves_accepted=0,
                           saved_native_finite_pool_mean=summary['selected_restricted_mean'])
                record[role] = raw
                shipping_evaluate(model, a, c, role, raw, folder, grouping)
                mean = raw['mean_oos' if grouping is None else 'finite_pool_mean']
            else:
                raw = dict(role=role, input_seal=seal, kind=kind, Ntotal=compact['Ntotal'], seed=compact['seed'],
                           radius=compact['radius'], worker_count=spec['workers'])
                record[role] = raw
                shared.evaluate_policy(model, a, c, folder / role, raw, grouping)
                check(raw['status'] == 'completed', 'Incomplete replay')
                mean = raw['mean']
            check(raw['solves_attempted'] == raw['solves_accepted'] == len(a)
                  and raw['status_counts'] == {'2': len(a)}, 'Not every QP solved to OPTIMAL')
            record['mean_oos' if grouping is None else 'finite_pool_mean'] = mean
        check(shared.state_hash(model) == compact['selected_state_sha256'], 'Replay changed policy')
        record.update(status='completed', complete=True)
    except BaseException as error:
        record.update(status='failed', complete=False, mean_oos=None, finite_pool_mean=None,
                      error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        record.update(ended_at_utc=utc(), wall_time_s=time.perf_counter() - start)
        write(folder / 'result.json', record)
    return dict(record, result_path=str(folder / 'result.json'), result_sha256=sha(folder / 'result.json'))


def run_pool(fn, specs, workers, done_path, label):
    """One fresh spawn process per job (one backend kind per process); failures are recorded, never retried."""
    results = {}
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        futures = {pool.submit(fn, s): s for s in specs}
        for future in as_completed(futures):
            s = futures[future]
            try:
                r = future.result()
            except Exception as error:
                r = dict(status='failed', error=f'{type(error).__name__}: {error}')
            results[s['id']] = r
            write(done_path / f"{s['id']}.json", r)
            print(utc(), label, s['id'], r['status'], f"{r.get('wall_time_s', 0):.0f}s", flush=True)
    return results


def original_test_sha(kind):
    return read(ORIGINAL / 'jobs' / f'eval_{kind}_N50_s0_r0.2.result.json')['test']['arrays']['xi1']['array_sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=20)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    out = (HERE / args.output).resolve()
    check(out.parent == HERE / 'runs', 'Output must be runs/<name>')
    out.mkdir(exist_ok=True)
    for sub in ('jobs', 'evaluation_jobs'):
        (out / sub).mkdir(exist_ok=True)
    started, start_utc = time.perf_counter(), utc()
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(3, mp_context=ctx, max_tasks_per_child=1) as pool:
        manifests = dict(zip(KINDS, pool.map(prepare, KINDS, [out] * 3, [args.workers] * 3)))
    nominals = nominal_lookup()
    tests = {k: original_test_sha(k) for k in KINDS}

    if args.preflight:
        specs = [dict(id=f'ccg_{k}_N{n}_s{s}_r{r:g}', kind=k, n=n, seed=s, radius=r, nominal=nominals[k, n, s],
                      manifest=manifests[k], folder=str(out / k / f'N{n}/ccg')) for k, n, s, r in PREFLIGHT]
        trained = run_pool(ccg_job, specs, args.workers, out / 'jobs', 'preflight-ccg')
        report = {}
        for spec in specs:
            new, old = trained[spec['id']], read(ORIGINAL / 'jobs' / f"{spec['id']}.result.json")
            report[spec['id'] + ' training'] = dict(
                same_state=new.get('selected_state_sha256') == old['selected_state_sha256'],
                same_stop=new.get('stopping_candidate_id') == old['stopping_candidate_id'], status=new['status'])
        evals = [dict(id=f'eval_{k}_N{n}_s{s}_r{r:g}', kind=k, workers=args.workers, test_xi1_sha256=tests[k],
                      compact=read(ORIGINAL / 'jobs' / f'ccg_{k}_N{n}_s{s}_r{r:g}.result.json'),
                      folder=str(out / 'preflight_eval' / f'{k}_N{n}_s{s}_r{r:g}')) for k, n, s, r in PREFLIGHT]
        replayed = run_pool(evaluate, evals, args.workers, out / 'evaluation_jobs', 'preflight-eval')
        for spec in evals:
            new, old = replayed[spec['id']], read(ORIGINAL / 'jobs' / f"{spec['id']}.result.json")
            report[spec['id'] + ' evaluation'] = dict(
                same_oos=new.get('mean_oos') == old['mean_oos'],
                same_pool=new.get('finite_pool_mean') == old['finite_pool_mean'], status=new['status'])
        write(out / 'preflight.json', dict(checks=report, elapsed_s=time.perf_counter() - started, ended_at_utc=utc()))
        print(json.dumps(report, indent=1), flush=True)
        return 0 if all(all(v for k, v in r.items() if k != 'status') and r['status'] == 'completed'
                        for r in report.values()) else 1

    # Longest first: R10 before shipping/R3, N800 first, radius 2 first.
    specs = sorted((dict(id=f'ccg_{k}_N{n}_s{s}_r{r:g}', kind=k, n=n, seed=s, radius=r, nominal=nominals[k, n, s],
                         manifest=manifests[k], folder=str(out / k / f'N{n}/ccg'))
                    for k in KINDS for n in SIZES for s in SEEDS for r in NEW_RADII),
                   key=lambda x: (x['kind'] != 'R10', -x['n'], -x['radius']))
    done = {}
    todo = []
    for spec in specs:
        path = out / 'jobs' / f"{spec['id']}.json"
        folder = Path(spec['folder']) / f"seed_{spec['seed']}" / f"radius_{spec['radius']:g}"
        if path.exists() and read(path)['status'] == 'completed':
            done[spec['id']] = read(path)
        else:
            check(not folder.exists(), f'Partial or failed CCG folder (inspect, do not overwrite): {folder}')
            todo.append(spec)
    print(utc(), f'{len(specs)} configurations, {len(done)} reused, {len(todo)} to run, {args.workers} workers',
          flush=True)
    done.update(run_pool(ccg_job, todo, args.workers, out / 'jobs', 'ccg'))
    bad = sorted(i for i, r in done.items() if r['status'] != 'completed' or r.get('converged') is not True)
    ccg_elapsed = time.perf_counter() - started
    if bad:
        write(out / 'summary.json', dict(status='blocked', failed_or_nonconverged=bad, ccg_elapsed_s=ccg_elapsed))
        print(utc(), 'BLOCKED: no evaluation', bad, flush=True)
        return 1
    write(out / 'training_seal.json', dict(status='sealed', sealed_at_utc=utc(), test_accessed=False,
                                           configurations=[done[s['id']] for s in specs]))
    evals = []
    for spec in specs:
        if not (out / 'evaluation_jobs' / f"{spec['id']}.json").exists() or \
                read(out / 'evaluation_jobs' / f"{spec['id']}.json")['status'] != 'completed':
            evals.append(dict(id=spec['id'], kind=spec['kind'], workers=args.workers, compact=done[spec['id']],
                              test_xi1_sha256=tests[spec['kind']],
                              folder=str(out / spec['kind'] / f"N{spec['n']}/evaluation/seed_{spec['seed']}"
                                         f"_radius_{spec['radius']:g}")))
    run_pool(evaluate, evals, args.workers, out / 'evaluation_jobs', 'eval')
    rows = [read(out / 'evaluation_jobs' / f"{s['id']}.json") for s in specs]
    status = 'completed' if all(r['status'] == 'completed' for r in rows) else 'evaluation_failed'
    write(out / 'summary.json', dict(
        status=status, started_at_utc=start_utc, ended_at_utc=utc(), elapsed_s=time.perf_counter() - started,
        ccg_elapsed_s=ccg_elapsed, workers=args.workers, new_radii=NEW_RADII,
        results=[dict(kind=s['kind'], Ntotal=s['n'], seed=s['seed'], radius=s['radius'],
                      mean_oos=r.get('mean_oos'), finite_pool_mean=r.get('finite_pool_mean'),
                      ccg_wall_time_s=done[s['id']]['wall_time_s'], mp_count=done[s['id']]['mp_count'],
                      ap_total_time_s=done[s['id']]['ap_total_time_s'],
                      mp_total_time_s=done[s['id']]['mp_total_time_s'],
                      evaluation_wall_time_s=r.get('wall_time_s'), result_path=r.get('result_path'))
                 for s, r in zip(specs, rows)],
        timing_note='per-job wall times are concurrent and never summed as elapsed; cached nominal excluded'))
    print(utc(), status, flush=True)
    return 0 if status == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
