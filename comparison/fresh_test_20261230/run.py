"""One-time evaluation of the final Protocol A policies on a new test set (30 December 2026).

Why: the seed-9999 test set had been inspected in earlier exploratory radius sweeps. This script evaluates the
already selected policies, without any training or selection, on 10,000 scenarios from a seed that was never used.

Policies (10 training seeds x N=50/200/800 x R=3, R=10, R=3 with shipping fee = 90 per method):
  neural_ccg  stored checkpoint at the final validation-selected radius (src/evaluate.py; strict Gurobi projection)
  sro_fa      stored policy at the final validation-selected radius (sro_nn_split_20261015/run.py)
  saa_knn     not stored historically as policies, so rebuilt from the training data with the original functions
The final selections are read with the existing merge in paired_tests_validation.py.

Steps, in order (each refuses to overwrite its output):
  fit-knn   rebuild the SAA-kNN policies from training data only (use few workers: default Gurobi threads)
  control   evaluate everything on the old seed-9999 set and compare with the stored per-seed means
  seal      write plan.json: new seed, policy hashes, tests, reporting commitment (before the new set exists)
  test      generate the new set once and evaluate every sealed policy once
  report    paired tests and tables

Usage: nice -n 19 ../ap_env/bin/python -B comparison/fresh_test_20261230/run.py STEP --workers 12
"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ.update({k: '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')})
os.environ.setdefault('GRB_LICENSE_FILE', '/data/home/aviyac/gurobi.lic')

import gurobipy as gp  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import truncnorm  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HISTORY = ROOT / 'workspace/05_history/original_paths'
SELECTED = HISTORY / 'retailers_moreau_training_selected'
sys.path.insert(0, str(ROOT))
from src import evaluate as neural  # noqa: E402


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


paired = module('paired', ROOT / 'comparison/paper_figures/statistical_tests_validation_20261103/'
                                 'paired_tests_validation.py')
sro = module('sro', SELECTED / 'sro_nn_split_20261015/run.py')

OLD_SEED, NEW_SEED, N_TEST = 9999, 20261230, 10000
FEE, KNN_FEE_THRESHOLD = .1, 1e-6
METHODS = ('neural_ccg', 'sro_fa', 'saa_knn')
KNN_DIR = HERE / 'knn_policies'
# For LPs the default setting races several algorithms, so tied optima can change between runs. In this case the race
# returned another optimum than the stored one; primal simplex (and four repeated default runs) return the stored one.
LP_METHOD = {('R10', 800, 1): gp.GRB.METHOD_PRIMAL}
KEYS = [(case, n, s) for case, _ in paired.CASES for n in paired.SIZES for s in paired.SEEDS]


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=1, allow_nan=False)


def locate(path):
    """Map a recorded historical path to its present location; content is checked by hash afterwards."""
    text, home = str(path), '/data/home/aviyac/'
    for prefix in (home + 'retailers_experiment/archive/', home):
        if text.startswith(prefix) and (HISTORY / text[len(prefix):]).exists():
            return HISTORY / text[len(prefix):]
    if Path(text).exists():
        return Path(text)
    raise FileNotFoundError(text)


def is_shipping(case):
    return case == 'shipping_R3'


def dimension(case):
    return 10 if case == 'R10' else 3


# ---- final policies ---------------------------------------------------------------------------------------------

def stored_policies():
    """Final neural and SRO-FA policies with recorded hashes and stored seed-9999 means."""
    nn, fa = paired.load()
    names = {'R3': 'R3', 'R10': 'R10', 'R3_shipping': 'shipping_R3'}
    policies = {}
    for row in json.loads(paired.SOURCES['selections'].read_text())['selections']:
        if row['source'] == 'neural_ccg':
            result = json.loads((ROOT / row['new_test_file']).read_text())
            policies[('neural_ccg', names[row['setting']], row['N'], row['seed'])] = dict(
                path=result['checkpoint'], sha256=result['checkpoint_sha256'], state_sha256=result['state_sha256'])
    for key in ('nn_r10_extension', 'nn_r3_extension'):
        for row in json.loads(paired.SOURCES[key].read_text())['rows']:
            if row['selected_radius'] != row['base_radius']:
                p = row['selected_policy']
                policies[('neural_ccg', f"R{row['R']}", row['Ntotal'], row['seed'])] = dict(
                    path=p['checkpoint'], sha256=p['checkpoint_sha256'], state_sha256=p['state_sha256'])
    production = json.loads((SELECTED / 'sro_nn_split_20261015/runs/production_v1/test_results.json').read_text())
    extension = json.loads(paired.SOURCES['sro_fa_extension'].read_text())
    for row in production['results'] + extension['results']:
        if row['method'] == 'FA' and row['rho'] == fa[(row['case'], row['n'], row['seed'])][0]:
            policies[('sro_fa', row['case'], row['n'], row['seed'])] = dict(
                path=row['policy_path'], sha256=row['policy_sha256'])
    specs = []
    for method, final in (('neural_ccg', nn), ('sro_fa', fa)):
        for key in KEYS:
            spec = dict(policies[(method, *key)], method=method, case=key[0], n=key[1], seed=key[2],
                        radius=final[key][0], stored_mean=final[key][1])
            spec['path'] = str(locate(spec['path']))
            if sha(spec['path']) != spec['sha256']:
                raise ValueError(f'Policy file differs from its recorded hash: {spec}')
            specs.append(spec)
    return specs


def knn_specs():
    folder = SELECTED / 'green_fullN_cv_20261011/runs/production_v1/published_with_comparators'
    stored = {}
    for case, _ in paired.CASES:
        for panel in json.loads((folder / case / 'plot_data.json').read_text())['panels']:
            for s, value in zip(panel['saa_knn']['seeds'], panel['saa_knn']['oos']['per_seed'], strict=True):
                stored[(case, panel['Ntotal'], s)] = value
    specs = []
    for key in KEYS:
        path = KNN_DIR / '{}_N{}_s{}.npz'.format(*key)
        specs.append(dict(method='saa_knn', case=key[0], n=key[1], seed=key[2], radius=None,
                          stored_mean=stored[key], path=str(path), sha256=sha(path)))
    return specs


# ---- SAA-kNN ----------------------------------------------------------------------------------------------------

def knn_source(case, n):
    if is_shipping(case):
        return HISTORY / f'retailers_with_shipping/N{n}/rho_sweep/eval_sweep_shipping_10k.py'
    name = {('R3', 50): 'eval_sweep_net16_v2_10k', ('R3', 200): 'eval_sweep_net16_v2_N200_10k',
            ('R3', 800): 'eval_sweep_net16_v2_N800_10k', ('R10', 50): 'eval_sweep_net16_v2_N50_R10',
            ('R10', 200): 'eval_sweep_net16_v2_N200_R10', ('R10', 800): 'eval_sweep_net16_v2_N800_R10_10k'}[case, n]
    return HISTORY / f'retailers_problem/{case}/N{n}/rho_sweep_net16_v2/{name}.py'


class StrictModel(gp.Model):
    """The original SAA functions do not check the solver status; this does."""
    def optimize(self, *args):
        super().optimize(*args)
        if self.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f'SAA solve ended with status {self.Status}')


class StrictGurobi:
    """Default thread count, as in the original runs. The SAA problems have several optimal solutions, and the one
    returned (hence the kNN labels) depends on the thread count; one thread does not reproduce the stored values."""
    Model, quicksum, Env = StrictModel, staticmethod(gp.quicksum), gp.Env


def knn_functions(case, n):
    """Take the original definitions from the historical script without running the script."""
    constants = {'N_TRAIN', 'R', 'c', 'h', 'b', 'f_ship', 'KNN_K_GRID'}
    functions = {'gen', 'scenario_costs', 'mean_cost', 'knn_Q2', 'knn_Q2_loo', 'saa_lp_Q2', 'saa_milp_full'}
    body = []
    for node in ast.parse(knn_source(case, n).read_text()).body:
        names = {x.id for t in getattr(node, 'targets', []) for x in ast.walk(t) if isinstance(x, ast.Name)}
        grid_rule = isinstance(node, ast.If) and 'KNN_K_GRID' in ast.unparse(node.test)
        if (isinstance(node, ast.FunctionDef) and node.name in functions) or (names and names <= constants) or grid_rule:
            body.append(node)
    space = dict(np=np, gp=StrictGurobi, GRB=gp.GRB, truncnorm=truncnorm)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(knn_source(case, n)), 'exec'), space)
    if space['N_TRAIN'] != n or space['R'] != dimension(case):
        raise ValueError(f'Unexpected constants in {knn_source(case, n)}')
    return space


def first_stage(case, n, seed):
    if is_shipping(case):
        path = HISTORY / f'retailers_with_shipping/N{n}/seed_{seed}_nominal.pth'
    else:
        folder = HISTORY / f'retailers_problem/{case}/N{n}/saainit_net16_v2'
        path = folder / f'seed_{seed}_summary.json'
        if not path.exists():  # same rule as the original R=10, N=800 script
            path = folder / f'seed_{seed}_nominal.pth'
    data = (json.loads(path.read_text()) if path.suffix == '.json'
            else torch.load(path, map_location='cpu', weights_only=False))
    return float(data['saa_Q10']), np.array(data['saa_Q1r'], dtype=float), path


def fit_knn(key):
    case, n, seed = key
    started = time.perf_counter()
    f = knn_functions(case, n)
    if key in LP_METHOD:
        def env_with_method(empty=True):
            env = gp.Env(empty=empty)
            env.setParam('Method', LP_METHOD[key])
            return env
        f['gp'] = type('PrimalGurobi', (StrictGurobi,), dict(Env=staticmethod(env_with_method)))
    q10, q1r, source = first_stage(case, n, seed)
    x1, x2 = f['gen'](n, seed)
    labels = f['saa_milp_full'](x1, x2)[2] if is_shipping(case) else f['saa_lp_Q2'](q10, q1r, x1, x2)
    grid = f['KNN_K_GRID']
    loo = [f['mean_cost'](q10, q1r, f['knn_Q2_loo'](x1, labels, q10, k=k), x1, x2) for k in grid]
    k = min(zip(loo, grid))[1]
    path = KNN_DIR / f'{case}_N{n}_s{seed}.npz'
    np.savez(path, q10=q10, q1r=q1r, x1=x1, q2=labels, k=k)
    return dict(case=case, n=n, seed=seed, k=int(k), grid=[int(v) for v in grid], loo=loo, policy=str(path),
                policy_sha256=sha(path), first_stage=str(source), first_stage_sha256=sha(source),
                code=str(knn_source(case, n)), code_sha256=sha(knn_source(case, n)),
                wall_time_s=time.perf_counter() - started)


# ---- evaluation -------------------------------------------------------------------------------------------------

_tests = _output = _seed = _workers = None


def initialize(output, seed, workers):
    global _tests, _output, _seed, _workers
    torch.set_num_threads(1)
    _output, _seed, _workers = Path(output), seed, workers
    _tests = {}
    for R in (3, 10):
        with np.load(_output / f'test_R{R}.npz') as data:
            _tests[R] = data['xi1'], data['xi2']


def array_record(a):
    return dict(array_sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest(), shape=list(a.shape), dtype=str(a.dtype))


def evaluate(spec):
    started, begun = time.perf_counter(), utc()
    if sha(spec['path']) != spec['sha256']:
        raise ValueError(f'Policy changed: {spec}')
    name = '{method}_{case}_N{n}_s{seed}'.format(**spec)
    folder = _output / 'jobs' / name
    folder.mkdir(parents=True)
    x1, x2 = _tests[dimension(spec['case'])]
    threshold, extra = 0., {}
    if spec['method'] == 'neural_ccg':
        test = dict(seed=_seed, n_test=len(x1), arrays=dict(xi1=array_record(x1), xi2=array_record(x2)))
        seal = folder / 'input_seal.json'
        write(seal, dict(checkpoint=spec['path'], checkpoint_sha256=spec['sha256'],
                         state_sha256=spec['state_sha256'], test=test))
        model = neural.load_model(spec['path'], dimension(spec['case']))
        record = neural.evaluate_policy(model, x1, x2, folder, dict(
            role='oos', input_seal=dict(path=str(seal), sha256=sha(seal)), worker_count=_workers))
        q10, q1r = record['q10'], np.asarray(record['q1r'], dtype=record['inventory_dtype'])
        q2 = np.load(folder / 'shipments.npy')
        extra = dict(status_counts=record['status_counts'], solves=record['solves_accepted'])
    elif spec['method'] == 'sro_fa':
        with np.load(spec['path']) as saved:
            policy = {k: saved[k] for k in saved.files}
        q10, q1r = float(policy['q10']), policy['q1r']
        policy['q10'] = q10
        q2, _ = sro.shipments('FA', policy, x1, policy['part_lo'], policy['part_hi'])
        extra = dict(original_function_mean=sro.cost(policy, q2, x1, x2, is_shipping(spec['case']))['mean'])
    else:
        threshold = KNN_FEE_THRESHOLD
        with np.load(spec['path']) as p:
            q10, q1r = float(p['q10']), p['q1r']
            q2 = knn_functions(spec['case'], spec['n'])['knn_Q2'](x1, p['x1'], p['q2'], q10, k=int(p['k']))
    costs = neural.scenario_costs(q10, q1r, q2, x1, x2)
    if is_shipping(spec['case']):
        extra['mean_fee_raw_positive'] = float((costs + FEE * (q2 > 0).sum(axis=1)).mean())
        costs = costs + FEE * (q2 > threshold).sum(axis=1)
    if costs.shape != (len(x1),) or not np.isfinite(costs).all():
        raise FloatingPointError(name)
    np.save(folder / 'scenario_costs.npy', costs)
    return dict(spec, **extra, mean=float(costs.mean()), costs=str((folder / 'scenario_costs.npy').relative_to(HERE)),
                costs_sha256=sha(folder / 'scenario_costs.npy'), start_utc=begun, end_utc=utc(),
                wall_time_s=time.perf_counter() - started)


def evaluate_all(output, seed, specs, workers):
    started = time.perf_counter()
    output.mkdir()
    arrays = {}
    for R in (3, 10):
        x1, x2 = (np.asarray(a, dtype=np.float64) for a in sro.old.generate_data(N_TEST, seed, R))
        np.savez(output / f'test_R{R}.npz', xi1=x1, xi2=x2)
        arrays[R] = dict(xi1=array_record(x1), xi2=array_record(x2))
        if seed == OLD_SEED and not arrays[R]['xi1']['array_sha256'].startswith(sro.TEST_XI1_SHA[R]):
            raise ValueError('The seed-9999 test set was not reproduced')
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(str(output), seed, workers)) as pool:
        rows = list(pool.map(evaluate, specs))
    write(output / 'results.json', dict(
        seed=seed, n_test=N_TEST, arrays=arrays, workers=workers, threads_per_worker=1, ended_utc=utc(),
        elapsed_s=time.perf_counter() - started, host=platform.node(), versions=versions(), results=rows))
    return rows


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                torch=torch.__version__, gurobi='.'.join(map(str, gp.gurobi.version())))


# ---- steps ------------------------------------------------------------------------------------------------------

def step_fit_knn(workers):
    KNN_DIR.mkdir()
    started = time.perf_counter()
    order = sorted(KEYS, key=lambda k: (not is_shipping(k[0]), -k[1]))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(fit_knn, order))
    write(KNN_DIR / 'fits.json', dict(elapsed_s=time.perf_counter() - started, workers=workers,
                                      threads_per_solve='Gurobi default', logical_cpus=os.cpu_count(),
                                      ended_utc=utc(), versions=versions(), fits=rows))


def step_control(workers):
    rows = evaluate_all(HERE / 'control_seed9999', OLD_SEED, stored_policies() + knn_specs(), workers)
    for method in METHODS:
        gaps = np.array([abs(r['mean'] - r['stored_mean']) for r in rows if r['method'] == method])
        print(f'{method}: {len(gaps)} policies, {int((gaps == 0).sum())} exact, max |difference| {gaps.max():.3g}')
        for r in rows:
            if r['method'] == method and abs(r['mean'] - r['stored_mean']) > 1e-9:
                print('  ', r['case'], r['n'], r['seed'], r['stored_mean'], r['mean'])


def step_seal(_):
    if (HERE / 'test').exists():
        raise RuntimeError('The new test set already exists')
    control = HERE / 'control_seed9999/results.json'
    if any(abs(r['mean'] - r['stored_mean']) > 1e-9 for r in json.loads(control.read_text())['results']):
        raise ValueError('The control did not reproduce the stored results')
    write(HERE / 'plan.json', dict(
        written_utc=utc(), purpose=__doc__.split('\n\n')[1], new_seed=NEW_SEED, n_test=N_TEST,
        generator='generate_data in retailers_problem/select_sro_fa_rho_by_validation.py; one draw per R; '
                  'the shipping setting uses the R=3 draw',
        fees='0.1 per shipment: q2 > 0 for neural_ccg and sro_fa, q2 > 1e-6 for saa_knn (unchanged rules)',
        analysis='Per setting (9): paired difference of per-seed means, neural_ccg minus sro_fa, 10 training seeds; '
                 'two-sided paired t-test with 95% confidence interval and exact two-sided Wilcoxon signed-rank test; '
                 'unadjusted p-values and Holm-adjusted p-values over the nine settings for each test. saa_knn: means.',
        commitment='No policy, radius, k, fee rule or test is changed after this file is written. The new set is '
                   'evaluated once and all nine settings are reported whatever the outcome. Results on seed 9999 '
                   'remain reported separately.',
        limitation='The training seeds 0-9 and design choices were used during method development, so the tests are '
                   'conditional on these training samples.',
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                     (Path(__file__).resolve(), ROOT / 'src/evaluate.py', Path(sro.__file__), sro.OLD_PATH,
                      Path(paired.__file__), *(knn_source(c, n) for c, _ in paired.CASES for n in paired.SIZES))},
        control=dict(path=str(control.relative_to(HERE)), sha256=sha(control)),
        policies=stored_policies() + knn_specs()))
    digest = sha(HERE / 'plan.json')
    (HERE / 'plan.sha256').write_text(digest + '\n')
    print('sealed', digest)


def step_test(workers):
    plan = json.loads((HERE / 'plan.json').read_text())
    if sha(HERE / 'plan.json') != (HERE / 'plan.sha256').read_text().strip():
        raise ValueError('The sealed plan changed')
    for path, digest in plan['code_sha256'].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f'Code changed after sealing: {path}')
    evaluate_all(HERE / 'test', plan['new_seed'], plan['policies'], workers)


def holm(p):
    order, adjusted, running = np.argsort(p), np.empty(len(p)), 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def analyse(path):
    data = json.loads(path.read_text())
    mean = {(r['method'], r['case'], r['n'], r['seed']): r['mean'] for r in data['results']}
    rows = []
    for case, label in paired.CASES:
        for n in paired.SIZES:
            v = {m: np.array([mean[m, case, n, s] for s in paired.SEEDS]) for m in METHODS}
            d = v['neural_ccg'] - v['sro_fa']
            t = stats.ttest_rel(v['neural_ccg'], v['sro_fa'])
            low, high = t.confidence_interval(.95)
            rows.append(dict(
                case=case, label=label, N=n, **{f'{m}_mean': float(v[m].mean()) for m in METHODS},
                difference=float(d.mean()), se=float(stats.sem(d)), ci95=[float(low), float(high)],
                percent=float(100 * d.mean() / v['sro_fa'].mean()), wins=int((d < 0).sum()), t_p=float(t.pvalue),
                wilcoxon_p=float(stats.wilcoxon(v['neural_ccg'], v['sro_fa'], method='exact').pvalue),
                **{f'{m}_per_seed': v[m].tolist() for m in METHODS}))
    for test in ('t_p', 'wilcoxon_p'):
        for row, value in zip(rows, holm([r[test] for r in rows])):
            row[test + '_holm'] = float(value)
    return rows


def step_report(_):
    sources = dict(new=HERE / 'test/results.json', seed_9999=HERE / 'control_seed9999/results.json')
    tables = {k: analyse(p) for k, p in sources.items()}
    write(HERE / 'analysis.json', dict(difference='neural_ccg - sro_fa (negative = neural cheaper)',
                                       plan_sha256=sha(HERE / 'plan.json'),
                                       sources={k: sha(p) for k, p in sources.items()}, **tables))
    lines = ['# Final Protocol A policies on two test sets', '',
             'Per-seed test means, ten training seeds. Difference = Neural CCG - SRO-FA (negative = Neural CCG cheaper).',
             'p-values: unadjusted, with Holm over the nine settings in parentheses.', '']
    for key, title in (('new', f'New test set (seed {NEW_SEED}, evaluated once after sealing plan.json)'),
                       ('seed_9999', 'Test set used during development (seed 9999, descriptive)')):
        lines += [f'## {title}', '',
                  '| Setting | N | Neural CCG | SRO-FA | SAA-kNN | Difference (SE) | 95% CI | % | Wins | t-test p | Wilcoxon p |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        lines += ['| {label} | {N} | {neural_ccg_mean:.3f} | {sro_fa_mean:.3f} | {saa_knn_mean:.3f} | '
                  '{difference:+.3f} ({se:.3f}) | [{ci95[0]:.3f}, {ci95[1]:.3f}] | {percent:+.1f} | {wins}/10 | '
                  '{t_p:.2g} ({t_p_holm:.2g}) | {wilcoxon_p:.2g} ({wilcoxon_p_holm:.2g}) |'.format(**r)
                  for r in tables[key]]
        lines.append('')
    data = {k: json.loads(p.read_text()) for k, p in sources.items()}
    lines += ['## Evaluation wall-clock time per policy (seconds)', '',
              '| Test set | Method | Policies | Mean | Median | Min | Max |', '|---|---|---:|---:|---:|---:|---:|']
    for key, d in data.items():
        for m in METHODS:
            t = [r['wall_time_s'] for r in d['results'] if r['method'] == m]
            lines.append(f'| {key} | {m} | {len(t)} | {np.mean(t):.2f} | {np.median(t):.2f} | {min(t):.2f} | {max(t):.2f} |')
    fits = json.loads((KNN_DIR / 'fits.json').read_text())
    lines += ['', 'Sweep elapsed: ' + '; '.join(f"{k} {d['elapsed_s']:.0f} s with {d['workers']} workers"
                                                for k, d in data.items())
              + f"; SAA-kNN fits {fits['elapsed_s']:.0f} s with {fits['workers']} workers and the default Gurobi threads. "
              + 'Evaluations use one thread per worker; shared server.']
    with (HERE / 'RESULTS.md').open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    steps = {'fit-knn': step_fit_knn, 'control': step_control, 'seal': step_seal, 'test': step_test,
             'report': step_report}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=steps)
    parser.add_argument('--workers', type=int, default=12)
    arguments = parser.parse_args()
    steps[arguments.step](arguments.workers)
