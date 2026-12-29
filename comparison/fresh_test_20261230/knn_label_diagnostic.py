"""Diagnostic: does SAA-kNN depend on which optimal SAA solution supplies its labels? (30 December 2026)

The SAA linear programs of R=3 and R=10 (no fee) have many optimal recourse solutions, all with the same training cost.
SAA-kNN interpolates these recourse decisions, so another optimal solution gives another policy. For each LP algorithm
the labels are refitted, k is chosen by the same leave-one-out rule, and the policy is evaluated on the OLD seed-9999
test set only. Nothing here uses the new test set or changes a reported result.
"""
from concurrent.futures import ProcessPoolExecutor
import time

import run
from run import gp, json, np

LABELS = {'primal': dict(Method=0), 'dual': dict(Method=1), 'barrier_crossover': dict(Method=2),
          'barrier_interior': dict(Method=2, Crossover=0)}


def job(key):
    case, n, seed = key
    x1t, x2t = run.sro.old.generate_data(run.N_TEST, run.OLD_SEED, run.dimension(case))
    f = run.knn_functions(case, n)
    q10, q1r, _ = run.first_stage(case, n, seed)
    x1, x2 = f['gen'](n, seed)
    rows = []
    for name, parameters in LABELS.items():
        def env(empty=True):
            e = gp.Env(empty=empty)
            for k, v in dict(parameters, Threads=1).items():
                e.setParam(k, v)
            return e
        f['gp'] = type('G', (run.StrictGurobi,), dict(Env=staticmethod(env)))
        started = time.perf_counter()
        labels = f['saa_lp_Q2'](q10, q1r, x1, x2)
        loo = [f['mean_cost'](q10, q1r, f['knn_Q2_loo'](x1, labels, q10, k=k), x1, x2) for k in f['KNN_K_GRID']]
        best, k = min(zip(loo, f['KNN_K_GRID']))
        rows.append(dict(case=case, n=n, seed=seed, labels=name, k=int(k), loo=best,
                         training_cost=f['mean_cost'](q10, q1r, labels, x1, x2),
                         test_9999=f['mean_cost'](q10, q1r, f['knn_Q2'](x1t, x1, labels, q10, k=k), x1t, x2t),
                         wall_time_s=time.perf_counter() - started))
    return rows


if __name__ == '__main__':
    keys = [k for k in run.KEYS if not run.is_shipping(k[0])]
    with ProcessPoolExecutor(12) as pool:
        rows = [r for part in pool.map(job, keys) for r in part]
    run.write(run.HERE / 'knn_label_diagnostic.json', dict(test_seed=run.OLD_SEED, workers=12, results=rows))
    control = json.loads((run.HERE / 'control_seed9999/results.json').read_text())['results']
    for case in ('R3', 'R10'):
        for n in run.paired.SIZES:
            pick = lambda name, field: np.array([r[field] for r in rows if (r['case'], r['n'], r['labels']) == (case, n, name)])
            ref = {m: np.mean([r['mean'] for r in control if (r['method'], r['case'], r['n']) == (m, case, n)]) for m in run.METHODS}
            print(case, n, 'reported', {k: round(v, 3) for k, v in ref.items()},
                  {name: (round(pick(name, 'test_9999').mean(), 3), 'loo', round(pick(name, 'loo').mean(), 3)) for name in LABELS},
                  'max training-cost spread', max(np.ptp([pick(name, 'training_cost')[s] for name in LABELS]) for s in range(10)))
