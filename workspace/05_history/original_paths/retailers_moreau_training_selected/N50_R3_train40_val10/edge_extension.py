"""Protocol A edge extension of the GREEN R=3, N=50 radius selection (user, 2026-11-25).

R3 N=50 seed 1 selected the largest original radius (1.5) on validation. This campaign's frozen controller
(ccg_training.run_configuration: saved nominal LR winner, 40-MP cap, all AP/MP gates unchanged) trains new radii on the
same 40 training rows. The only change is the admitted radius list, extended in each worker's memory with EXTRA_RADII
(sources are never edited). As in comparison/stopping_checkpoint_20260928/selection.py, the GREEN STOP policy is the
first assessed candidate with |AP incumbent - pool| / |pool| < 1%; it is scored on the same 10 validation rows with
src.evaluate.evaluate_policy. Radii: 1.0 (grid fill-in) and 2, then 3 and 4 while validation selects the largest radius
tried. The original 1.5 STOP policy must first reproduce its stored validation score. A job without a GREEN pass blocks
the seed (no fallback). Selections are sealed before the seed-9999 test arrays are read; only a new selection is
test-scored, and the previous one is re-scored on test as a reproduction check. Justification: validation selected the
grid edge; test results play no role.

Run through the path-compatibility runner from the repository root, inside tmux:
  ap_env/bin/python -B .consolidation_20261005/run_legacy.py --cwd <this folder> --write <this folder>/<OUT> --
      ap_env/bin/python -B -u edge_extension.py --output <OUT> --workers 2
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/home/aviyac/retailers_experiment')
SOURCE = HERE / 'results/20260916T080636.766867Z'
SELECTIONS = ROOT / 'comparison/paper_figures/radius_selection_20261118/selections_new_rule.json'
STOP_MANIFEST = ROOT / 'comparison/stopping_checkpoint_20260928/preflight_v1/selection_manifest.json'
R, N = 3, 50
EXTRA_RADII = (1.0, 2.0, 3.0, 4.0)
FIRST = (1.0, 2.0)
LADDER = (2.0, 3.0, 4.0)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    os.replace(tmp, path)


def seal(path, value):
    write(path, value)
    Path(str(path) + '.sha256').write_text(sha(path) + '\n')
    return sha(path)


def worker_init():
    """Single-thread worker; admit EXTRA_RADII in this process's copy of the frozen protocol only."""
    sys.path.insert(0, str(HERE))
    import common
    common.configure_worker()
    common.PROTOCOL['radii'].extend(r for r in EXTRA_RADII if r not in common.PROTOCOL['radii'])


def ccg_job(seed, radius, output_root, winner, provenance):
    import ccg_training
    return ccg_training.run_configuration(seed, radius, output_root, winner, provenance)


def _through_stop(iterations, stop):
    """AP (candidates 0..stop) plus MP (0..stop-1) seconds; None if any timing is missing (never invented)."""
    parts = [x.get('ap_total_time_s') for x in iterations[:stop + 1]] + [x.get('mp_total_time_s')
                                                                        for x in iterations[:stop]]
    return None if any(v is None for v in parts) else float(sum(parts))


def green_stop(summary_path):
    """First assessed candidate with GREEN gap < 1% (selection.py rule), or the reason there is none."""
    s = json.loads(Path(summary_path).read_text())
    for i, c in enumerate(s['iterations']):
        if c['candidate_id'] != i or c.get('assessed') is not True:
            break
        pool = c['restricted_mean']
        if abs(c['ap_incumbent_mean'] - pool) / max(abs(pool), 1e-9) < .01:
            check(sha(c['checkpoint']) == c['checkpoint_sha256'], 'Stopping checkpoint changed')
            return dict(checkpoint=c['checkpoint'], checkpoint_sha256=c['checkpoint_sha256'],
                        state_sha256=c['state_sha256'], stopping_candidate_id=i, run_status=s['status'],
                        run_terminal_status=s['terminal_status'], run_mp_count=s['mp_count'],
                        ccg_wall_time_s=s.get('wall_time_s'),
                        through_stop_ap_mp_time_s=_through_stop(s['iterations'], i),
                        lr_net=s['lr_net']), None
    return None, dict(status=s['status'], terminal_status=s['terminal_status'], mp_count=s['mp_count'],
                      error=s.get('error'))


def score(e, policy, x1, x2, folder, role, seal_path=None):
    result = folder / 'result.json'
    if result.exists():
        raw = json.loads(result.read_text())
        check(raw['status'] == 'completed' and raw['state_sha256'] == policy['state_sha256'], f'Stale {folder}')
        return dict(mean=raw['mean'], wall_time_s=raw['wall_time_s'], reused=True)
    check(sha(policy['checkpoint']) == policy['checkpoint_sha256'], 'Checkpoint changed')
    model = e.load_model(policy['checkpoint'], R)
    check(e.state_hash(model) == policy['state_sha256'], 'Learned state differs from its record')
    record = dict(role=role, worker_count=1)
    if seal_path is not None:
        record['input_seal'] = dict(path=str(seal_path), sha256=sha(seal_path))
    raw = e.evaluate_policy(model, x1, x2, folder, record)
    check(raw['status'] == 'completed' and raw['solves_accepted'] == len(x1), f'Evaluation failed: {folder}')
    return dict(mean=raw['mean'], wall_time_s=raw['wall_time_s'], reused=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--check-only', action='store_true', help='reproduce the base validation score, then stop')
    args = parser.parse_args()
    out = (HERE / args.output).resolve()
    check(out.parent == HERE and out.is_dir(), 'Output must be an existing direct subfolder')
    check(not (out / 'selections.json').exists(), 'Selections already sealed')
    started, start_utc = time.perf_counter(), utc()
    sys.path.insert(0, str(ROOT))
    import importlib
    import numpy as np
    e, config = importlib.import_module('src.evaluate'), importlib.import_module('src.config')
    e.torch.set_num_threads(1)
    e.torch.set_num_interop_threads(1)
    for sub in ('ccg', 'validation', 'test'):
        (out / sub).mkdir(exist_ok=True)

    rows = [x for x in json.loads(SELECTIONS.read_text())['selections'] if x['source'] == 'neural_ccg'
            and x['setting'] == 'R3' and x['N'] == N and x['reported']
            and x['new_radius'] == max(float(r) for r in x['validation_scores'])]
    check([x['seed'] for x in rows] == [1], f'Expected only seed 1 at the edge, got {[x["seed"] for x in rows]}')
    base_row = rows[0]
    seed, base_radius = base_row['seed'], base_row['new_radius']
    summary = json.loads((SOURCE / 'summary.json').read_text())
    winner = next(j['winner'] for j in summary['nominal']['jobs'] if j['winner']['seed'] == seed)
    check(sha(winner['checkpoint']) == winner['checkpoint_sha256']
          and sha(winner['training_data_path']) == winner['training_data_sha256'], 'Nominal winner changed')
    s = config.split_data(config.Config(R, N, seed))
    ti, vi = s['train_indices'], s['val_indices']
    td = json.loads(Path(winner['training_data_path']).read_text())
    check(s['data_sha256'] == td['data_sha256'] and [int(i) for i in ti] == td['original_sample_ids']
          and np.array_equal(np.concatenate((s['xi1'][ti], s['xi2'][ti]), axis=1), np.asarray(td['centers']))
          and len(vi) == N // 5, 'Split differs from the saved training data')
    x1, x2 = s['xi1'][vi], s['xi2'][vi]
    stop = json.loads(STOP_MANIFEST.read_text())
    jobs = [j for j in stop['jobs'] if j['method'] == 'green' and (j['R'], j['Ntotal'], j['seed'], j['radius'])
            == (R, N, seed, base_radius)]
    check(len(jobs) == 1, 'No unique sealed base STOP policy')
    base = {k: jobs[0][k] for k in ('checkpoint', 'checkpoint_sha256', 'state_sha256')}
    scores = {float(r): v for r, v in base_row['validation_scores'].items()}
    base_check = score(e, base, x1, x2, out / 'validation' / f's{seed}_r{base_radius:g}_reproduce', 'validation')
    check(base_check['mean'] == scores[base_radius], f'Base validation score not reproduced: {base_check["mean"]!r}')
    print(utc(), f'seed {seed}: base validation {base_check["mean"]!r} reproduced', flush=True)

    provenance = SOURCE / 'provenance.json'
    manifest_path = out / 'manifest.json'
    if not manifest_path.exists():
        bound = json.loads(provenance.read_text())['source_sha256']
        seal(manifest_path, dict(created_at_utc=utc(), purpose=__doc__, provenance=str(provenance),
                                 provenance_sha256=sha(provenance), extra_radii=EXTRA_RADII,
                                 source_sha256=dict(bound, **{str(HERE / 'edge_extension.py'):
                                                              sha(HERE / 'edge_extension.py')}),
                                 workers=args.workers))
    for path, expected in json.loads(manifest_path.read_text())['source_sha256'].items():
        check(sha(path) == expected, f'Source changed: {path}')
    if args.check_only:
        print(utc(), 'check-only: stopping before training', flush=True)
        return 0

    new, blocked = {}, None
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=worker_init) as pool:
        futures = {}

        def submit(radius):
            folder = out / 'ccg' / f'seed_{seed}' / f'radius_{radius:g}'
            if (folder / 'summary.json').exists() and json.loads((folder / 'summary.json').read_text())['status'] \
                    != 'running':
                futures[('done', radius)] = str(folder / 'summary.json')
                return
            check(not folder.exists(), f'Partial CCG folder (inspect, do not overwrite): {folder}')
            futures[pool.submit(ccg_job, seed, radius, str(out / 'ccg'), winner, str(provenance))] = radius

        for radius in FIRST:
            submit(radius)
        while futures:
            ready = [(k[1], futures.pop(k)) for k in [k for k in futures if isinstance(k, tuple)]]
            running = list(futures)
            for future in (wait(running, return_when=FIRST_COMPLETED)[0] if running else ()):
                radius = futures.pop(future)
                try:
                    ready.append((radius, future.result()['summary_path']))
                except Exception as error:
                    blocked = dict(radius=radius, error=f'{type(error).__name__}: {error}')
            for radius, path in ready:
                policy, problem = green_stop(path)
                if policy is None:
                    blocked = dict(radius=radius, **problem)
                    print(utc(), f'BLOCKED r{radius:g}: {problem}', flush=True)
                    continue
                policy['validation'] = score(e, policy, x1, x2, out / 'validation' / f's{seed}_r{radius:g}',
                                             'validation')
                scores[radius], new[radius] = policy['validation']['mean'], policy
                print(utc(), f'r{radius:g}: validation {scores[radius]:.6f} (stop candidate '
                      f'{policy["stopping_candidate_id"]}, run {policy["run_terminal_status"]})', flush=True)
            if not futures and blocked is None and all(r in scores for r in FIRST):
                nxt = [r for r in LADDER if r > max(scores)]
                if config.select_radius(scores) == max(scores) and nxt:
                    submit(nxt[0])

    row = dict(R=R, Ntotal=N, seed=seed, base_radius=base_radius, base_test_mean=base_row['new_test_mean'],
               validation_ids=[int(i) for i in vi], scores={f'{r:g}': v for r, v in sorted(scores.items())},
               base_validation_reproduced=base_check, blocked=blocked,
               new_policies={f'{r:g}': p for r, p in sorted(new.items())})
    if blocked is None:
        chosen = config.select_radius(scores)
        row.update(selected_radius=chosen, still_edge=chosen == max(scores), selected_policy=new.get(chosen) or base)
    digest = seal(out / 'selections.json', dict(sealed_at_utc=utc(), rule=config.RADIUS_SELECTION_RULE,
                                                first=FIRST, ladder=LADDER, rows=[row], test_accessed=False))
    if blocked is None and row['selected_radius'] != base_radius:
        tests = stop['tests'][str(R)]
        arrays = []
        for name in ('xi1', 'xi2'):
            info = tests['arrays'][name]
            check(sha(info['file']) == info['file_sha256'], 'Test file changed')
            a = np.load(info['file'], allow_pickle=False)
            check(hashlib.sha256(a.tobytes(order='C')).hexdigest() == info['array_sha256'], 'Test array changed')
            arrays.append(a)
        row['test'] = {}
        for label, policy in (('selected', row['selected_policy']), ('base_reproduce', base)):
            seal_path = out / 'test' / f's{seed}_{label}.seal.json'
            if not seal_path.exists():
                write(seal_path, dict(policy, test=dict(tests, seed=9999), selections_sha256=digest))
            row['test'][label] = score(e, policy, *arrays, out / 'test' / f's{seed}_{label}', 'oos', seal_path)
        check(abs(row['test']['base_reproduce']['mean'] - row['base_test_mean']) <= 1e-9, 'Base test not reproduced')
    elapsed = time.perf_counter() - started
    write(out / 'results.json', dict(selections_sha256=digest, rows=[row], started_at_utc=start_utc,
                                     ended_at_utc=utc(), elapsed_s=elapsed, workers=args.workers))
    print(utc(), f'done in {elapsed:.0f}s: {json.dumps({k: row.get(k) for k in ("selected_radius", "blocked")})}',
          flush=True)
    return 0 if blocked is None else 1


if __name__ == '__main__':
    raise SystemExit(main())
