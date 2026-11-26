"""Protocol A edge extension of the GREEN R=10 radius selection (user, 2026-11-25).

For every R=10 seed/size whose validation-selected radius is the largest of the original grid (1.5), new radii are
trained on the same training rows with the frozen R10 GREEN controller (backend.green_job: saved nominal LR winner,
GREEN stopping rule, 40-MP cap and all AP/MP gates unchanged). The GREEN stopping checkpoint is scored on the same
validation rows with src.evaluate.evaluate_policy, exactly as green_validation_R3_R10_20261015. Radii: 1.0 (grid
fill-in) and 2 first, then 3 and 4 while validation still selects the largest radius tried (shared rule
src/config.py). Before any new radius is used, the original 1.5 stopping checkpoint is re-scored and must reproduce
its stored validation score. A job that fails or stops without a GREEN pass blocks its seed (no fallback). Selections
are sealed before the seed-9999 test arrays are read; only new selections are test-scored, and the previous
selection is re-scored on test as a reproduction check. Justification: validation selected the grid edge; test results play no role.

Run through the path-compatibility runner (absolute historical paths), from the repository root, inside tmux:
  ap_env/bin/python -B .consolidation_20261005/run_legacy.py --cwd <this folder> --write <this folder>/<OUT> --
      ap_env/bin/python -B -u edge_extension.py --output <OUT> --workers 10
Re-running resumes: completed CCG jobs and evaluations are reused; a partial CCG folder stops the run.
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
sys.path.insert(0, str(HERE))
import backend  # noqa: E402  (no numerical imports at module level)

ROOT = Path('/data/home/aviyac/retailers_experiment')
SELECTIONS = ROOT / 'comparison/paper_figures/radius_selection_20261118/selections_new_rule.json'
STOP_MANIFEST = ROOT / 'comparison/stopping_checkpoint_20260928/preflight_v1/selection_manifest.json'
R = 10
FIRST = (1.0, 2.0)
LADDER = (2.0, 3.0, 4.0)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return backend.sha(path)


def write(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    os.replace(tmp, path)


def seal(path, value):
    write(path, value)
    Path(str(path) + '.sha256').write_text(sha(path) + '\n')
    return sha(path)


def numerical():
    sys.path.insert(0, str(ROOT))
    import importlib
    e = importlib.import_module('src.evaluate')
    backend.check(Path(e.__file__).resolve() == ROOT / 'src/evaluate.py', 'Wrong evaluator')
    e.torch.set_num_threads(1)
    e.torch.set_num_interop_threads(1)
    return e, importlib.import_module('src.config')


def edge_cases():
    """(Ntotal, seed) -> stored validation scores, for reported GREEN R10 selections at the grid edge."""
    out = {}
    for x in json.loads(SELECTIONS.read_text())['selections']:
        if x['source'] == 'neural_ccg' and x['setting'] == 'R10' and x['reported']:
            scores = {float(r): v for r, v in x['validation_scores'].items()}
            if x['new_radius'] == max(scores):
                out[(x['N'], x['seed'])] = dict(scores=scores, base_radius=x['new_radius'],
                                                base_test_mean=x['new_test_mean'])
    return out


def base_policy(stop, n, seed, radius):
    jobs = [j for j in stop['jobs'] if j['method'] == 'green' and (j['R'], j['Ntotal'], j['seed'], j['radius'])
            == (R, n, seed, radius)]
    backend.check(len(jobs) == 1, f'No unique sealed GREEN STOP policy for N{n} s{seed} r{radius:g}')
    j = jobs[0]
    backend.check(sha(j['checkpoint']) == j['checkpoint_sha256'], 'Base checkpoint changed')
    return dict(checkpoint=j['checkpoint'], checkpoint_sha256=j['checkpoint_sha256'], state_sha256=j['state_sha256'])


def validation_rows(config, winner, n, seed):
    """Canonical split (src.config.split_data); training rows must equal the saved nominal training data."""
    import numpy as np
    s = config.split_data(config.Config(R, n, seed))
    ti, vi = s['train_indices'], s['val_indices']
    td = json.loads(Path(winner['training_data_path']).read_text())
    backend.check(s['data_sha256'] == td['data_sha256'] and [int(i) for i in ti] == td['original_sample_ids']
                  and np.array_equal(np.concatenate((s['xi1'][ti], s['xi2'][ti]), axis=1),
                                     np.asarray(td['centers'], dtype=np.float64))
                  and len(vi) == n // 5, f'Split differs from the saved training data: N{n} s{seed}')
    return s['xi1'][vi], s['xi2'][vi], [int(i) for i in vi]


def score(e, policy, x1, x2, folder, role, seal_path=None):
    """Evaluate a checkpoint (reusing a completed evaluation folder); returns mean and evaluation wall time."""
    result = folder / 'result.json'
    if result.exists():
        raw = json.loads(result.read_text())
        backend.check(raw['status'] == 'completed' and raw['state_sha256'] == policy['state_sha256'],
                      f'Stale evaluation in {folder}')
        return dict(mean=raw['mean'], wall_time_s=raw['wall_time_s'], reused=True)
    backend.check(sha(policy['checkpoint']) == policy['checkpoint_sha256'], 'Checkpoint changed')
    model = e.load_model(policy['checkpoint'], R)
    backend.check(e.state_hash(model) == policy['state_sha256'], 'Learned state differs from its record')
    record = dict(role=role, worker_count=1)
    if seal_path is not None:
        record['input_seal'] = dict(path=str(seal_path), sha256=sha(seal_path))
    raw = e.evaluate_policy(model, x1, x2, folder, record)
    backend.check(raw['status'] == 'completed' and raw['solves_accepted'] == len(x1), f'Evaluation failed: {folder}')
    return dict(mean=raw['mean'], wall_time_s=raw['wall_time_s'], reused=False)


def stopping_policy(summary_path):
    """GREEN STOP checkpoint of a finished CCG job, or the reason it cannot be used."""
    s = json.loads(Path(summary_path).read_text())
    if s['status'] != 'completed' or s['terminal_status'] != 'green_gap_satisfied':
        return None, dict(status=s['status'], terminal_status=s['terminal_status'], mp_count=s['mp_count'],
                          error=s.get('error'))
    it = s['iterations'][s['stopping_candidate_id']]
    backend.check(it['candidate_id'] == s['stopping_candidate_id'] and it['green_pass'], 'Inconsistent stop record')
    backend.check(sha(it['checkpoint']) == it['checkpoint_sha256'], 'Stopping checkpoint changed')
    return dict(checkpoint=it['checkpoint'], checkpoint_sha256=it['checkpoint_sha256'],
                state_sha256=it['state_sha256'], stopping_candidate_id=s['stopping_candidate_id'],
                selected_candidate_id=s['selected_candidate_id'], mp_count=s['mp_count'],
                green_gap=s['stopping_green_gap'], ccg_wall_time_s=s['wall_time_s'],
                backend_invocation_time_s=s.get('backend_invocation_time_s'), lr_net=s['lr_net']), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--check-only', action='store_true',
                        help='preflight: reproduce base validation scores, seal the manifest, then stop')
    args = parser.parse_args()
    out = (HERE / args.output).resolve()
    backend.check(out.parent == HERE and out.is_dir(), 'Output must be an existing direct subfolder')
    if (out / 'selections.json').exists():
        raise RuntimeError('Selections already sealed')
    started, start_utc = time.perf_counter(), utc()
    e, config = numerical()
    for sub in ('ccg', 'validation', 'test'):
        (out / sub).mkdir(exist_ok=True)

    cases = edge_cases()
    backend.check(len({n for n, _ in cases}) == 1, 'CCG folders are keyed by seed: one sample size only')
    stop = json.loads(STOP_MANIFEST.read_text())
    lr_jobs = json.loads(backend.ORIGINAL_SUMMARY.read_text())['phases']['lr_validation']['jobs']
    state = {}
    for (n, seed), case in sorted(cases.items()):
        winner = next(j['winner'] for j in lr_jobs if j['Ntotal'] == n and j['seed'] == seed)
        x1, x2, ids = validation_rows(config, winner, n, seed)
        base = base_policy(stop, n, seed, case['base_radius'])
        check = score(e, base, x1, x2, out / 'validation' / f'N{n}_s{seed}_r{case["base_radius"]:g}_reproduce',
                      'validation')
        backend.check(check['mean'] == case['scores'][case['base_radius']],
                      f'Base validation score not reproduced: N{n} s{seed} {check["mean"]!r}')
        state[(n, seed)] = dict(winner=winner, x1=x1, x2=x2, validation_ids=ids, base=base, base_check=check,
                                scores=dict(case['scores']), new={}, blocked=None, **{
                                    k: case[k] for k in ('base_radius', 'base_test_mean')})
    print(utc(), f'{len(state)} edge cases {sorted(state)}; base validation reproduced', flush=True)

    manifest_path = out / 'manifest.json'
    if not manifest_path.exists():
        local = [str(HERE / n) for n in ('backend.py', 'test_backend.py', 'edge_extension.py')]
        hashes = backend.source_hashes()
        hashes.update({p: sha(p) for p in local})
        seal(manifest_path, dict(created_at_utc=utc(), purpose=__doc__, source_sha256=hashes,
                                 local_source_paths=local, protocol=backend.binding_protocol(),
                                 workers=dict(ccg=args.workers, sro=1, evaluation=1)))
    backend.verify_sources(json.loads(manifest_path.read_text()))
    if args.check_only:
        print(utc(), 'check-only: manifest verified; stopping before training', flush=True)
        return 0

    def submit(pool, futures, key, radius):
        n, seed = key
        folder = out / 'ccg' / f'seed_{seed}' / f'radius_{radius:g}'
        summary = folder / 'summary.json'
        if summary.exists() and json.loads(summary.read_text())['status'] != 'running':
            futures[('done', key, radius)] = str(summary)
            return
        backend.check(not folder.exists(), f'Partial CCG folder (inspect, do not overwrite): {folder}')
        futures[pool.submit(backend.green_job, n, seed, state[key]['winner'], out / 'ccg',
                            str(manifest_path), radius)] = (key, radius)

    def finish(key, radius, summary_path):
        st = state[key]
        policy, problem = stopping_policy(summary_path)
        if policy is None:
            st['blocked'] = dict(radius=radius, **problem)
            print(utc(), f'BLOCKED N{key[0]} s{key[1]} r{radius:g}: {problem}', flush=True)
            return
        policy['validation'] = score(e, policy, st['x1'], st['x2'],
                                     out / 'validation' / f'N{key[0]}_s{key[1]}_r{radius:g}', 'validation')
        st['scores'][radius] = policy['validation']['mean']
        st['new'][radius] = policy
        print(utc(), f'N{key[0]} s{key[1]} r{radius:g}: validation {policy["validation"]["mean"]:.6f} '
              f'(MPs {policy["mp_count"]}, CCG {policy["ccg_wall_time_s"]:.0f}s)', flush=True)

    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=backend.configure_worker,
                             initargs=(str(manifest_path),)) as pool:
        futures = {}
        for key in state:
            for radius in FIRST:
                submit(pool, futures, key, radius)
        while futures:
            for marker in [f for f in futures if isinstance(f, tuple)]:
                _, key, radius = marker
                finish(key, radius, futures.pop(marker))
            running = [f for f in futures if not isinstance(f, tuple)]
            done = wait(running, return_when=FIRST_COMPLETED)[0] if running else set()
            for future in done:
                key, radius = futures.pop(future)
                try:
                    result = future.result()
                    finish(key, radius, result['summary_path'])
                except Exception as error:  # recorded, never retried or replaced
                    state[key]['blocked'] = dict(radius=radius, error=f'{type(error).__name__}: {error}')
                    print(utc(), f'FAILED N{key[0]} s{key[1]} r{radius:g}: {error}', flush=True)
            for key, st in state.items():
                busy = any(v[0] == key for v in futures.values() if not isinstance(v, str)) or any(
                    isinstance(m, tuple) and m[1] == key for m in futures)
                if busy or st['blocked'] or not all(r in st['scores'] for r in FIRST):
                    continue
                chosen = config.select_radius(st['scores'])
                nxt = [r for r in LADDER if r > max(st['scores'])]
                if chosen == max(st['scores']) and nxt:
                    submit(pool, futures, key, nxt[0])

    rows = []
    for (n, seed), st in sorted(state.items()):
        row = dict(R=R, Ntotal=n, seed=seed, base_radius=st['base_radius'], base_test_mean=st['base_test_mean'],
                   validation_ids=st['validation_ids'], scores={f'{r:g}': v for r, v in sorted(st['scores'].items())},
                   base_validation_reproduced=st['base_check'], blocked=st['blocked'],
                   new_policies={f'{r:g}': p for r, p in sorted(st['new'].items())})
        if st['blocked'] is None:
            chosen = config.select_radius(st['scores'])
            row.update(selected_radius=chosen, still_edge=chosen == max(st['scores']),
                       selected_policy=st['new'].get(chosen) or st['base'])
        rows.append(row)
    digest = seal(out / 'selections.json', dict(sealed_at_utc=utc(), rule=config.RADIUS_SELECTION_RULE,
                                                first=FIRST, ladder=LADDER, rows=rows, test_accessed=False))
    print(utc(), f'sealed selections {digest}', flush=True)

    import numpy as np
    tests = stop['tests'][str(R)]
    arrays = []
    for name in ('xi1', 'xi2'):
        info = tests['arrays'][name]
        backend.check(sha(info['file']) == info['file_sha256'], 'Test file changed')
        a = np.load(info['file'], allow_pickle=False)
        backend.check(hashlib.sha256(a.tobytes(order='C')).hexdigest() == info['array_sha256'], 'Test array changed')
        arrays.append(a)
    for row, st in zip(rows, (state[k] for k in sorted(state))):
        if row['blocked'] is not None or row['selected_radius'] == row['base_radius']:
            continue
        row['test'] = {}
        for label, policy in (('selected', row['selected_policy']), ('base_reproduce', st['base'])):
            folder = out / 'test' / f'N{row["Ntotal"]}_s{row["seed"]}_{label}'
            seal_path = out / 'test' / f'N{row["Ntotal"]}_s{row["seed"]}_{label}.seal.json'
            if not seal_path.exists():
                write(seal_path, dict(policy, test=dict(tests, seed=9999), selections_sha256=digest))
            row['test'][label] = score(e, policy, arrays[0], arrays[1], folder, 'oos', seal_path)
        backend.check(abs(row['test']['base_reproduce']['mean'] - row['base_test_mean']) <= 1e-9,
                      f'Base test mean not reproduced: N{row["Ntotal"]} s{row["seed"]}')
    elapsed = time.perf_counter() - started
    write(out / 'results.json', dict(selections_sha256=digest, rows=rows, started_at_utc=start_utc,
                                     ended_at_utc=utc(), elapsed_s=elapsed, workers=args.workers,
                                     timing_note='elapsed is this invocation; CCG wall times are per job and '
                                                 'concurrent, never summed as elapsed'))
    lines = ['# GREEN R10 Protocol A edge extension', '', 'Radii 1.0 and 2, then 3 and 4 while validation selects '
             'the largest radius tried. Same training/validation rows, stopping rule and evaluator; selections sealed '
             'before the test set. Triggered by validation selecting the grid edge; test results play no role.', '',
             '| N | Seed | Base radius | Validation scores (new radii) | Selected | Still edge | Test base -> new |',
             '|---:|---:|---:|---|---:|---|---|']
    for row in rows:
        new = ', '.join(f'{r}: {row["scores"][r]:.4f}' for r in row['new_policies'])
        if row['blocked'] is not None:
            lines.append(f'| {row["Ntotal"]} | {row["seed"]} | {row["base_radius"]:g} | {new} | blocked '
                         f'({row["blocked"]}) | | |')
            continue
        test = (f'{row["base_test_mean"]:.4f} -> {row["test"]["selected"]["mean"]:.4f}' if 'test' in row
                else 'unchanged')
        lines.append(f'| {row["Ntotal"]} | {row["seed"]} | {row["base_radius"]:g} | {new} | '
                     f'{row["selected_radius"]:g} | {"yes" if row["still_edge"] else "no"} | {test} |')
    lines += ['', '## Runtime (seconds)', '', '| N | Seed | Radius | MPs | CCG job | Validation eval |',
              '|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        for r, p in row['new_policies'].items():
            lines.append(f'| {row["Ntotal"]} | {row["seed"]} | {r} | {p["mp_count"]} | {p["ccg_wall_time_s"]:.1f} | '
                         f'{p["validation"]["wall_time_s"]:.2f} |')
    lines += ['', f'Invocation elapsed {elapsed:.1f} s ({elapsed / 3600:.2f} h), {args.workers} single-thread CCG '
              'workers; concurrent job times are not summed. Cached nominal training is excluded (historical).']
    (out / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    return 0 if all(r['blocked'] is None for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
