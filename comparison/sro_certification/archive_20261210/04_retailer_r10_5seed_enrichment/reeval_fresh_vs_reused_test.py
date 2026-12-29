"""Re-evaluate the 15 frozen R=10 enrichment checkpoints on genuinely independent fresh (20261215) vs reused (9999) 10k test draws."""
from __future__ import annotations
import importlib.util, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/home/aviyac/retailers_experiment")
CAMPAIGN_HIST = ROOT / "workspace/05_history/original_paths/retailers_moreau_training_selected/green_R10_N50_N200_N800_20260924"
CAMPAIGN_PHYS = ROOT / "green/runs/R10_N50_N200_N800"
PYTHON = "/data/home/aviyac/ap_env/bin/python"
SEEDS = (0, 1, 2, 3, 4)
ARMS = ("nominal", "random", "adversarial")


def generate_r10_test(seed: int, n_test: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    from scipy.stats import truncnorm
    st = np.random.get_state()
    try:
        np.random.seed(seed)
        x1 = truncnorm.rvs(-6.0 / 2.5, np.inf, loc=6.0, scale=2.5, size=(n_test, 10))
        mu2 = 2.0 * (6.0 - x1) ** 2
        x2 = truncnorm.rvs(-mu2 / 2.5, np.inf, loc=mu2, scale=2.5)
    finally:
        np.random.set_state(st)
    return np.asarray(x1, dtype=np.float64), np.asarray(x2, dtype=np.float64)


def worker():
    sys.path.insert(0, str(CAMPAIGN_PHYS))
    import torch
    torch.set_num_threads(1)
    import r10_core as core
    import r10_pool as pool_mod

    reused_x1, reused_x2 = generate_r10_test(9999, 10000)
    fresh_x1, fresh_x2 = generate_r10_test(20261215, 10000)
    assert not np.allclose(reused_x1, fresh_x1), "Test draws must be distinct!"

    def eval_arr(model, x1, x2):
        t0 = time.perf_counter()
        pts = np.hstack([x1, x2])
        with torch.no_grad():
            c_list = []
            for k in range(0, len(pts), 2000):
                sub = pts[k:k+2000]
                p_obj = pool_mod.restricted_objective([sub[j:j+1] for j in range(len(sub))])(model)
                c_list.append(p_obj.detach().cpu().numpy())
            arr = np.concatenate(c_list)
        return dict(mean=float(arr.mean()), sd=float(arr.std(ddof=1)), se=float(arr.std(ddof=1)/math.sqrt(len(arr))), n=int(len(arr)), seconds=time.perf_counter()-t0)

    summ_p = HERE / "r10_enrichment_summary.json"
    summ = json.loads(summ_p.read_text())
    for s_rec in summ["per_seed"]:
        s = int(s_rec["seed"])
        for arm in ARMS:
            ck = Path(s_rec["arms"][arm]["checkpoint"])
            state = torch.load(ck, map_location="cpu", weights_only=True)
            model = core.model_from_state(state)
            s_rec["arms"][arm]["oos_reused"] = eval_arr(model, reused_x1, reused_x2)
            s_rec["arms"][arm]["oos_fresh"] = eval_arr(model, fresh_x1, fresh_x2)
        # update per-seed file too
        (HERE / f"seeds/seed_{s}/seed_result.json").write_text(json.dumps(s_rec, indent=2) + "\n")

    # Recompute aggregates & paired tests
    def paired_stats(a, b):
        d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
        n = len(d); sd = float(d.std(ddof=1)); se = sd / math.sqrt(n)
        t_res = stats.ttest_rel(a, b); ci_h = float(stats.t.ppf(0.975, n - 1) * se)
        return dict(n=n, mean_diff=float(d.mean()), sd_diff=sd, se_diff=se, ci95=[float(d.mean()-ci_h), float(d.mean()+ci_h)],
                    wins_a_lt_b=int((d < -1e-12).sum()), ties=int((np.abs(d) <= 1e-12).sum()), losses=int((d > 1e-12).sum()),
                    paired_t_p=float(t_res.pvalue))

    seed_recs = summ["per_seed"]
    for arm in ARMS:
        summ["by_arm"][arm]["oos_fresh_mean"] = float(np.mean([r["arms"][arm]["oos_fresh"]["mean"] for r in seed_recs]))
        summ["by_arm"][arm]["oos_fresh_sd"] = float(np.std([r["arms"][arm]["oos_fresh"]["mean"] for r in seed_recs], ddof=1))
        summ["by_arm"][arm]["oos_reused_mean"] = float(np.mean([r["arms"][arm]["oos_reused"]["mean"] for r in seed_recs]))
        summ["by_arm"][arm]["oos_reused_sd"] = float(np.std([r["arms"][arm]["oos_reused"]["mean"] for r in seed_recs], ddof=1))
    for metric, key in [("oos_fresh", "oos_fresh"), ("oos_reused", "oos_reused")]:
        summ["paired"][metric] = dict(
            adv_minus_rand=paired_stats([r["arms"]["adversarial"][key]["mean"] for r in seed_recs], [r["arms"]["random"][key]["mean"] for r in seed_recs]),
            adv_minus_nom=paired_stats([r["arms"]["adversarial"][key]["mean"] for r in seed_recs], [r["arms"]["nominal"][key]["mean"] for r in seed_recs]),
            rand_minus_nom=paired_stats([r["arms"]["random"][key]["mean"] for r in seed_recs], [r["arms"]["nominal"][key]["mean"] for r in seed_recs]),
        )
    summ["test_draws_verified_distinct"] = True
    summ_p.write_text(json.dumps(summ, indent=2) + "\n")
    print("R10 FRESH vs REUSED 10K TEST RE-EVALUATED (DISTINCT DRAWS VERIFIED):")
    for a in ARMS:
        b = summ["by_arm"][a]
        print(f"  {a:12s}: UB={b['ap_ub_mean']:.3f} | sep={b['separation_gap_pct_mean']:.2f}% | gap={b['global_gap_pct_mean']:.2f}% | fresh10k={b['oos_fresh_mean']:.4f}±{b['oos_fresh_sd']:.4f} | reused10k={b['oos_reused_mean']:.4f}±{b['oos_reused_sd']:.4f}")
    print("Paired adv - rand (fresh10k):", summ["paired"]["oos_fresh"]["adv_minus_rand"])
    print("Paired adv - rand (global_gap_pct):", summ["paired"]["global_gap_pct"]["adv_minus_rand"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker()
    else:
        spec = importlib.util.spec_from_file_location("run_legacy", ROOT / ".consolidation_20261005/run_legacy.py")
        compat = importlib.util.module_from_spec(spec); spec.loader.exec_module(compat)
        mapping = json.loads((ROOT / ".consolidation_20261005/paths.json").read_text())
        home = Path(mapping["historical_home"])
        roots = {n: home / p for n, p in mapping["physical_roots"].items()}
        wrapped = compat.namespace_command(home, roots, CAMPAIGN_HIST, [PYTHON, "-B", str(Path(__file__)), "worker"])
        subprocess.run(wrapped, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, check=True)
