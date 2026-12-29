# Reproducing the retailer results

This file explains how to regenerate the retailer results of the thesis and manuscript from the code in this
repository ([AviyaCo/retailers-thesis](https://github.com/AviyaCo/retailers-thesis)). It covers both protocols for
all three experiments (R=3, R=10, R=3 with fixed shipping fee f=0.1), N = 50/200/800, seeds 0–9:

- Neural CCG (Moreau "green" policy),
- SRO-FA,
- SAA-kNN,
- the clairvoyant ("lower bound") references,
- figures, paired statistical tests and timing reports.

## 1. What the repository contains, and what it does not

### Training-SRO certificates (26 November 2026)

The evaluation-only entry point is
[comparison/sro_certification/run.py](comparison/sro_certification/run.py).
It uses the archived GREEN stopping-checkpoint manifest and recorded
validation choices (including the 18-November amendment), without retraining
or selecting on SRO comparisons. Ntotal=50 means **40 training centers** in
Protocol A. Nominal, other-radius endpoints, intermediate states and BLACK
continuation are grouped only when the architecture and projection are identical.
SRO-FA is replayed on the same neural target boxes.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
ap_env/bin/python -B -m unittest discover \
  -s retailers_experiment/comparison/sro_certification -p test_run.py
ap_env/bin/python -B retailers_experiment/comparison/sro_certification/run.py prepare \
  --output retailers_experiment/comparison/sro_certification/<new-run> --seeds 0
# Run the next command inside a named tmux session; keep stdout/stderr in run.log.
ap_env/bin/python -B -u retailers_experiment/comparison/sro_certification/run.py run \
  --output retailers_experiment/comparison/sro_certification/<new-run> \
  --seeds 0 --workers 2 --ap-seconds 30 --lp-seconds 30
ap_env/bin/python -B retailers_experiment/comparison/sro_certification/report.py \
  retailers_experiment/comparison/sro_certification/<new-run>
```

Commands above run from the home-repository root. `prepare` creates an exclusive
output and binds checkpoints, original training rows/pools and computational
sources before solves. `run` refuses source changes; outputs are not overwritten.
The initial pilot is `pilot_20261126`; the validated ten-seed extension is
`all_seeds_20261126`. Raw results, numerical certificate tables, models, logs,
solutions and per-phase/per-policy timing records remain on the original server.
The published source alone cannot replace missing checkpoint/pool artifacts.
The completed runs retain their launched source read-only in `frozen/run.py`.
Original intermediate-checkpoint manifests inherited primary-target pool/timing
metadata, without affecting checkpoint identities or AP/replay calculations.
Fresh preparation now binds each intermediate's own pool/candidate ID and marks
its unmeasured training runtime unavailable; original numerical evidence is
unchanged. Reprepare into a fresh directory to use the corrected metadata.
Runtime summaries include count, mean, median, minimum and maximum by selected
target radius, alongside the measured whole-invocation elapsed time.

The finite-scenario LP shares root decisions and observed-history shipment
decisions across **all** uncertainty sets. All box corners strengthen it;
independent PI LPs at all corners give a second lower bound. Fixed-policy AP
**ObjBound** supplies upper bounds, whereas admissible replay supplies lower
bounds. Certificates refer to the canonical **real-arithmetic** coefficient
map with frozen Torch-computed inventory constants. Float32 replay is checked at
witnesses, but no global rounding-error certificate is claimed. Positive fixed
charges, new expected-cost data, and frozen-policy radius profiles are excluded.

| In this repository | Not included (kept on the original server) |
|---|---|
| All source code (`.py`, `.sh`), including each campaign's launch-time source snapshots and tests | Model checkpoints (`.pth`), pools, raw evaluation arrays (`.npy/.npz`) |
| READMEs, STATUS/RESULTS reports, configs, launch/invocation receipts | Per-job JSON records (`jobs/`, `ccg_results/`), logs |
| Final paper figures (PNG/PDF) | The large figure inputs `plot_data_R3/R10.json` and the shipping `plot_data.json` (98–146 MB each) |
| Small final-result JSONs: Protocol A selections and per-seed test means, full-N plot data, paired-test outputs, runtime reports | The 810 full-N training summaries (12 GB) |
| `requirements.txt`, `setup_env.sh`, the exact Moreau 0.4.0 package | Gurobi licence (install your own) |
|  | The SRO authors' original Julia SRO-FA code (no licence to redistribute); unpublished manuscript drafts |

The small final-result JSONs are **reproduction targets**: compare a rerun with them.
Re-rendering the figures or rerunning the paired tests needs the large inputs listed above. The scripts verify
their SHA-256. Without them, regenerate the inputs by rerunning the pipeline (sections 4–6).

## 2. Environment

One command recreates everything except the Gurobi license (needs `python3.11`, `tmux`, internet):

```sh
cd /data/home/aviyac/retailers_experiment
bash setup_env.sh                      # creates /data/home/aviyac/ap_env (or: bash setup_env.sh /other/path)
export GRB_LICENSE_FILE=/path/to/gurobi.lic
```

`setup_env.sh` creates the virtual environment and installs [requirements.txt](requirements.txt). That file is
the exact `pip freeze` of the environment that produced every result: Python 3.11.13, Linux x86_64, numpy 2.4.2,
scipy 1.17.1, torch 2.10.0 (CUDA 12.8 build; all numerics ran on CPU), gurobipy 13.0.1, cvxpy 1.8.1,
cvxpylayers 1.0.3, matplotlib 3.10.8, scikit-learn 1.8.0. The script then runs the unit tests.

- **Moreau 0.4.0**, the differentiable QP projection layer, is loaded only from
  `archive/hydro_rcr_rescaled/.moreau_diagnostic_deps` (checked in `src/policy.py`). That folder is saved in Git.
  If it is missing, `setup_env.sh` reinstalls it from PyPI, and a PyPI rebuild was checked to be byte-identical
  (2026-11-18).
- **Gurobi 13** needs a valid license (`GRB_LICENSE_FILE`). It is used for the AP, the evaluation QPs, SRO-FA and the
  references. The license is never committed.
- The path-compatibility runner below also needs `bwrap` (Bubblewrap).

Clone the repository to `/data/home/aviyac/retailers_experiment`, because the historical scripts and their
manifests contain absolute paths:

```sh
git clone https://github.com/AviyaCo/retailers-thesis.git /data/home/aviyac/retailers_experiment
```

Each worker must stay single-threaded:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Each launcher already sets the Torch and Gurobi thread counts.

### Running historical campaign code

The campaigns were written for their original paths (e.g.
`/data/home/aviyac/retailers_moreau_training_selected/...`). They now live under
[workspace/05_history/original_paths/](workspace/05_history/original_paths/). Run
them through the compatibility runner, which maps the old paths read-only and
makes only one fresh output folder writable:

```sh
cd /data/home/aviyac/retailers_experiment
/data/home/aviyac/ap_env/bin/python -B .consolidation_20261005/run_legacy.py \
    --cwd <campaign folder> --write <new empty output folder> -- \
    /data/home/aviyac/ap_env/bin/python -B -u <script.py> <arguments>
```

Start `tmux` first, then run this command inside the pane; an existing tmux server
does not inherit the mapping. Never write into existing result folders. The
exact original command of each campaign is in its `*.invocation.json` /
`*.launch.json` file next to it.

## 3. Shared setup

- **Data:** `src/config.py::split_data`. Data seed s sets the global NumPy seed;
  ξ1, ξ2 are truncated normals. Protocol A permutes rows with `default_rng(100000+s)` and
  keeps the first 4N/5 for training (40/160/640) and the last N/5 for validation (10/40/160).
- **Main test set (Protocol A):** 10,000 scenarios from seed 20261230, generated on 30 December 2026 after all policies,
  radii and tests had been fixed; each policy was evaluated on it once (section 8).
- **Development test set:** 10,000 scenarios from seed 9999, used by every campaign below and by the figures. It was
  inspected in earlier exploratory sweeps, so results on it are descriptive.
- **Neural CCG radii:** 0, .001, .003, .01, .03, .2, .4, .7, 1.5; learning rates .005/.01/.05.
- **Stopping rule:** first candidate with relative AP–pool gap < 1%, cap 40 MPs. The method returns the
  stopping checkpoint with its own pool.

The campaigns below hold the code that produced the paper numbers. They call `src/evaluate.py` (test scoring),
`src/config.py` (Protocol A split) and `src/plot.py` (figure checks) from this folder.

## 4. Protocol A — validation-selected radius (paper Table)

All paths below are relative to
`workspace/05_history/original_paths/retailers_moreau_training_selected/`.

| Step | Method | Folder / entry point |
|---|---|---|
| A1 | Neural CCG, R3 N50 | `N50_R3_train40_val10/` (`launch.sh`, `ccg_training.py`) |
| A1 | Neural CCG, R3 N200/N800 | `green_R3_N200_N800_20260923/run_campaign.py` (see its README/STARTUP) |
| A1 | Neural CCG, R10 | `green_R10_N50_N200_N800_20260924/` |
| A1 | Neural CCG, shipping | `shipping_nominal_R3_N50_N200_N800_20260924/` → `shipping_green_launch_20260925/` → `shipping_live_green_20260926/` → `shipping_advisory_continue_20260928/` (5 advisory policies) |
| A2 | Stopping-checkpoint replay on the test set, R3/R10 | [comparison/stopping_checkpoint_20260928/](comparison/stopping_checkpoint_20260928/README.md): `launch.py preflight …`, then `launch.py production …` |
| A2 | Stopping-checkpoint replay, shipping | `shipping_stopping_20261005/` |
| A3 | Radius selection on validation, R3/R10 | `green_validation_R3_R10_20261015/run_validation.py` (command in its README) |
| A3 | Radius selection, shipping | `shipping_validation_qpositive_20261006/launch.py` |
| A4 | SRO-FA on the same split | `sro_nn_split_20261015/run.py --output runs/<new> --workers 28` (resumable) |
| — | SAA-kNN | Same policy in both protocols; see section 6 |

Selections are sealed (`selections.json`, `selection_seal.json`) before any test cost is read.

**Radius rule since 18 November 2026:** the largest radius within 1e-6 of the minimum validation score
(`src/config.py::select_radius`, used by all three Protocol A pipelines and the legacy selectors). It replaced
"exact tie → smaller radius". The sealed selection files above record the original runs under the old rule and stay
unchanged. The current selections are re-derived from their stored validation scores, without retraining, by:

```sh
/data/home/aviyac/ap_env/bin/python -B comparison/paper_figures/radius_selection_20261118/reselect.py
```

Results are in [radius_selection_20261118/RESULTS.md](comparison/paper_figures/radius_selection_20261118/RESULTS.md).
21 Neural CCG seeds (R=3, with and without shipping) move from ρ=0 to ρ=0.03. They are the identical policy, so no
test cost changes. Paste-ready thesis text:
`comparison/paper_figures/radius_selection_20261118/thesis_text_radius_selection_20261118.tex`. Radius selections
run inside the original training campaigns keep the old rule: their sources are hash-pinned by the campaigns that
trained the reported policies, and those selections are superseded and unreported.

Targets in Git:

- `green_validation_R3_R10_20261015/production_v1/results.json` (+ `RESULTS.md`)
- `shipping_validation_qpositive_20261006/production_v1/selected_test_results.json`
- `sro_nn_split_20261015/runs/production_v1/test_results.json`

### Edge extension of the validation-selected radius (25 November 2026)

Rule (user): where validation selects the largest radius of the grid (1.5), train the next radius on the **same
training rows**, score it on the **same validation rows**, and continue while validation still selects the largest
radius tried; ladder 2, 3, 4. For Neural CCG, radius 1.0 is also added for those seeds (the grid jumps from 0.7 to 1.5).
Seeds that did not select 1.5 are not extended. New selections are sealed before the test arrays are read, and only
they are test-scored. The justification is the validation rule alone: a selection at the grid edge means the validation minimum may lie beyond the grid; test results play no role in which seeds or radii are extended.

Edge cases: Neural CCG R=10 N=50 seeds 2, 5, 7, 8, 9 and R=3 N=50 seed 1; SRO-FA R=10 N=50 seeds 0, 2, 3, 4, 8, N=200
all seeds, N=800 seed 6 (R=3 and shipping never selected the edge). Commands, from the repository root inside tmux
(paths relative to `workspace/05_history/original_paths/retailers_moreau_training_selected/`):

| Method | Entry point | Output |
|---|---|---|
| SRO-FA | `sro_nn_split_20261015/run.py --output runs/edge_extension_20261125 --extend-edges runs/production_v1 --ladder 2 3 4 --workers 8` (from its folder) | `runs/edge_extension_20261125/` |
| Neural CCG, R=10 | `green_R10_N50_N200_N800_20260924/extension_radius2_20260925/edge_extension.py --output edge_extension_20261125 --workers 10` | same folder |
| Neural CCG, R=3 N=50 | `N50_R3_train40_val10/edge_extension.py --output edge_extension_20261125 --workers 2` | same folder |

Both Neural CCG drivers run through `run_legacy.py` (`--cwd <driver folder> --write <driver folder>/<output>`;
the output folder must exist), reuse the frozen controllers with the saved nominal LR winners (stopping rule, 40-MP
cap and AP gates unchanged), score the GREEN stopping checkpoint with `src.evaluate.evaluate_policy`, and first
re-score the original radius-1.5 policy, which must reproduce its stored validation score exactly (`--check-only`
runs only this preflight). The R=10 driver uses `extension_radius2_20260925/backend.py`, generalized on 25 November
from the never-run radius-2 design to the radii 1, 2, 3, 4 (an indentation error that prevented import was fixed;
its unit tests pass). Results: each output's `RESULTS.md`/`results.json` (SRO-FA: `RESULTS.md`, `test_results.json`).

**Outcome (finished 25 November 2026).** Every extended selection is now interior to its grid; radii 3 and 4 were
never selected.

| Method | Setting | Seeds extended | New selections | Mean test cost (10 seeds), before -> after |
|---|---|---|---|---|
| Neural CCG | R=10 N=50 | 2, 5, 7, 8, 9 | seeds 2, 9: 1.5 -> 1.0; others stay 1.5 (radius 2 never best) | 73.0281 ± 1.7643 -> 73.0062 ± 1.7428 |
| Neural CCG | R=3 N=50 | 1 | stays 1.5 (1.0: 18.855, 1.5: 18.129, 2: 19.237) | unchanged (20.5449) |
| SRO-FA | R=10 N=50 | 0, 2, 3, 4, 8 | seeds 2, 3, 8: 1.5 -> 2 (radius 3 worse); 0, 4 stay 1.5 | 73.8966 ± 0.9076 -> 73.8921 ± 0.9078 |
| SRO-FA | R=10 N=200 | all | all stay 1.5 (radius 2 worse on every seed) | unchanged (72.5903) |
| SRO-FA | R=10 N=800 | 6 | stays 1.5 | unchanged (72.2893) |

The original radius-1.5 policies reproduced their stored validation and test values exactly. The Protocol A paired tests
(`comparison/paper_figures/statistical_tests_validation_20261103/paired_tests_validation.py`) read these sealed
extended selections; only the R=10 N=50 row changes (NN - SRO-FA -0.886 (SE 0.600), t-test p 0.17, Wilcoxon p
0.084, 9/10). The Protocol B figures are full-sample sweeps without radius selection and are unaffected. Runtime: Neural CCG
radius 1.0 took 0.5-3.2 h and radius 2 1.2-5.3 h per seed (5.37 h elapsed, 10 workers); SRO-FA N=800 radius 2 took
7.1 h, N=200 84-108 s, N=50 2-4 s (7.1 h elapsed, 8 workers). The server load was 80-210 on 72 CPUs during these
runs, so these times are not comparable with the historical ones.

## 5. Protocol B — full-sample radius sweep (paper figures)

| Method | Entry point |
|---|---|
| Neural CCG, all 3 experiments | `green_fullN_cv_20261011/runner.py --output runs/<new> --workers 16`. Five-fold LR CV, full-N refit, 810 CCG configurations. Resume with `green_fullN_cv_20261011_resume/resume.py`; the logged single retry is `rerun_with_retry.py`. See README, STATUS, VALIDATION. |
| SRO-FA, R3 | `../retailers_problem/R3/N{50,200,800}/sro_fa/sro_fa_sweep.py` |
| SRO-FA, R10 | `../retailers_problem/R10/sro_fa/sro_fa_sweep.py` |
| SRO-FA, shipping | `../retailers_with_shipping/N{50,200,800}/sro_fa/sro_fa_shipping_sweep.py` (solver-status audit: `../retailers_with_shipping/run_sro_fa_solver_status_audit.py`) |
| SRO-FA + LDR (R3, supplementary) | `sro_nn_split_20261015/run_full_n.py` |

Targets in Git: `green_fullN_cv_20261011/runs/production_v1/published/{R3,R10,shipping_R3}/plot_data.json`
and `training_seal.json`, `RESULTS.md`, `runtime_report.json`.

### Full-N radius extension to 1 and 2 (26 November 2026)

Because the Protocol A edge extension selected radius 1 (Neural CCG) and 2 (SRO-FA) for some seeds, the full-N
figures are extended to these radii (user decision), for all three experiments, N = 50/200/800, seeds 0-9:

| Method | Entry point (relative to `workspace/05_history/original_paths/retailers_moreau_training_selected/`) |
|---|---|
| Neural CCG, radii 1 and 2 (180 configurations) | `green_fullN_radius_extension_20261126/extend.py --output runs/production_v1 --workers 20` through `run_legacy.py` (`--cwd` that folder, `--write` its `runs/`); `--preflight` first |
| SRO-FA, radius 2 (90 fits) | `sro_nn_split_20261015/run_full_n.py --method FA --cases R3 R10 shipping_R3 --radii 2 --check-radius 1.5 --output runs/fullN_FA_r2_20261126 --workers 8` (from its folder) |
| Figures | `python -m comparison.paper_figures.render_epsilon --extended` → `published_straight_epsilon_extended_r2/`, `shipping_published_straight_epsilon_extended_r2/` |

**Status (checked 29 November 2026): not completed.** Both production runs were launched on 26 November
(Neural CCG 09:50, 20 workers) and terminated by SIGTERM (exit 143) at 10:14 the same day. The reason is not
recorded in the logs; the server was oversubscribed by concurrent Hydro jobs at the time. Only the SRO-FA
radius-1.5 reproduction check finished (60/60 test costs identical, `reproduction_check.json`). No radius-1 or
radius-2 configuration of either method finished. The `*_extended_r2/` figure folders do not exist. The
manuscript figures and text use the original grid (up to 1.5).

`extend.py` reuses the frozen backend, the cached full-N nominal policies, the GREEN controller and the evaluation
helpers of `green_fullN_cv_20261011`; it only admits radii 1 and 2 in its own processes and manifests. Its preflight
reran three original configurations (identical learned states and stopping candidates) and re-scored three original
policies (identical test and own-pool means). The SRO-FA run first refits radius 1.5 for N = 50 and 200 and must
reproduce all 60 historical full-N test costs; it did. Shipping uses the historical full-N shipping sweep's own
definitions (3,000 s limit, 1% MIP gap, 2 threads, incumbent kept), because the shared `run.py` solver did not
reproduce that curve (kept as evidence in `runs/_failed_shipping_reproduction_fullN_FA_r2_20261126/`).

## 6. SAA-kNN and clairvoyant references

Paths relative to `workspace/05_history/original_paths/`. These values are saved
historical comparators that the figure scripts reuse unchanged. Their numbers are
in the large local `plot_data` files.

- **SAA-kNN** (neighbor-level leave-one-out choice of k), implemented in the historical evaluation sweeps:
  - R3: `retailers_problem/R3/N*/rho_sweep_net16_v2/eval_sweep_net16_v2*_10k.py`
  - shipping: `retailers_with_shipping/N*/rho_sweep/eval_sweep_shipping_10k.py`
  - comparison check: `retailers_problem/test_neural_vs_knn.py`
  - R10: `retailers_problem/R10/N*/rho_sweep_net16_v2/eval_sweep_net16_v2_N*_R10*.py`; the joined
    comparator evaluation is in `retailers_moreau_training_selected/green_R10_N50_N200_N800_20260924/comparison_20260925/`
    (`evaluation.py`, `run_comparison.py`).

  These scripts were traced but not rerun when the repository was prepared. Before a rerun, confirm that the
  regenerated per-seed values equal the figure's saved values.
- **Conditional clairvoyant references (one million scenario pairs, seed 42):**
  - R3 LP 19.395: `retailers_problem/R3/saa_cond_lb.py` / `saa_cond_lb_large.py`, scored by `eval_cond_lb_seed9999.py`
  - R10 LP 58.184: `retailers_problem/R10/saa_cond_lb_1m.py` / `saa_cond_lb_large.py`
  - shipping MIP (incumbent 19.568, bound 19.488): `retailers_with_shipping/N50/saa_cond_mip_1m_shipping_exact.py`
- **Empirical clairvoyant on the 10,000 test scenarios:**
  - R3 19.385: `retailers_problem/R3/N50/rho_sweep_net16_v2/compute_lb_10k.py`
  - R10 57.870: `green_R10_N50_N200_N800_20260924/comparison_20260925/oracle.py`

None of these are certified population lower bounds.

## 7. Figures

From this folder (`retailers_experiment`):

```sh
/data/home/aviyac/ap_env/bin/python -m unittest comparison.paper_figures.test_render
/data/home/aviyac/ap_env/bin/python -m comparison.paper_figures.render_epsilon        # final R3, R10, shipping figures
/data/home/aviyac/ap_env/bin/python -m comparison.paper_figures.best_radius_shipping  # hindsight best radius, shipping
```

`render_epsilon.py` reuses `render.py` / `render_shipping.py` / `full_n.py`. It refuses to overwrite an existing
output folder and verifies the SHA-256 of every input. Final figures:
[published_straight_epsilon/](comparison/paper_figures/published_straight_epsilon/) and
[shipping_published_straight_epsilon/](comparison/paper_figures/shipping_published_straight_epsilon/)
(17 × 5.5 cm; bands are seed 20/80 percentiles).

## 8. Statistical tests

Paired across the ten seeds (same training data and test set): two-sided paired t-test, exact Wilcoxon
signed-rank, Holm correction within each family.

```sh
# Protocol B: matched radius and each method's hindsight-best radius; also R=10 adversary timing
/data/home/aviyac/ap_env/bin/python comparison/paper_figures/paired_tests.py
# Protocol A: NN vs SRO-FA at validation-selected radii (reads radius_selection_20261118/selections_new_rule.json;
# run reselect.py first)
/data/home/aviyac/ap_env/bin/python comparison/paper_figures/statistical_tests_validation_20261103/paired_tests_validation.py
```

Saved outputs:

- [statistical_tests_20261102/RESULTS.md](comparison/paper_figures/statistical_tests_20261102/RESULTS.md):
  `paired_tests.json`, `best_radius_hindsight*.json`, `R10_adversary_timing_fullN.json`
- [statistical_tests_validation_20261103/RESULTS.md](comparison/paper_figures/statistical_tests_validation_20261103/RESULTS.md)

### Main test set (30 December 2026)

[comparison/fresh_test_20261230/](comparison/fresh_test_20261230/RESULTS.md) evaluates the 270 final policies on seed 20261230.
Run the steps of `run.py` in this order: `fit-knn`, `control`, `seal`, `test`, `report`. Results already exist and are
never overwritten; copy the script to a new folder at the same level to repeat it.

- `control` reproduces the stored seed-9999 means: 180/180 Neural CCG and SRO-FA values exactly, 90/90 SAA-kNN values
  within 4e-15.
- `plan.json` (SHA-256 in `plan.sha256`) was written before the new set existed. It holds the policy hashes and the tests.
- **SAA-kNN depends on the optimal SAA solution that the solver returns.** The stored values need the default Gurobi thread
  count, and for R=10, N=800, seed 1 primal simplex. `knn_label_diagnostic.py` (seed 9999 only) shows that other
  optimal solutions change its mean cost by up to 3.4. With barrier and crossover it is cheaper than Neural CCG at R=10, N=800
  (67.07 against 68.25) and equal at R=3, N=50 (20.536 against 20.545).

## 9. Timing

Each campaign records monotonic wall time per model and phase (nominal, CV, each AP/MP, evaluation) and
whole-sweep elapsed time separately; concurrent job times are never summed. Saved reports:

- Protocol B NN: `green_fullN_cv_20261011/runs/production_v1/runtime_report.json` (`RESULTS.md`)
- Protocol A NN replay: [comparison/stopping_checkpoint_20260928/production_v1/published/RESULTS.md](comparison/stopping_checkpoint_20260928/production_v1/published/RESULTS.md)
- Shipping: `shipping_stopping_20261005/production_v2/published/runtime_report.json`,
  `shipping_validation_qpositive_20261006/production_v1/runtime_report.json`, `shipping_runtime_comparison_20261005/RESULTS.md`
- SRO-FA split: `sro_nn_split_20261015/README.md` and `runs/production_v1/RESULTS.md`
- Earlier timing comparison: `TIMING_COMPARISON_20260924.md`
- R=10 adversary timing: `comparison/paper_figures/statistical_tests_20261102/R10_adversary_timing_fullN.json`

Timings were measured on gold-srv2 (72 logical CPUs) under varying load. A rerun elsewhere gives different times.

## 10. Code tests

```sh
cd /data/home/aviyac/retailers_experiment
/data/home/aviyac/ap_env/bin/python -B -m unittest discover -s tests          # src/ evaluation, split, plot
/data/home/aviyac/ap_env/bin/python -B -m unittest comparison.paper_figures.test_render
```

Each campaign folder also has its own `test_*.py` (run from that folder through the compatibility runner).
These are correctness checks, not experiment stages.

## 11. Caveats

- Numerical reproduction was not re-run as part of this backup. Exact equality also depends on package
  versions, Gurobi version and CPU. Compare reruns with the saved targets, allowing solver-tolerance differences.
- Shipping: advisory AP activation/duplicate checks (approved), one logged Gurobi retry (Protocol B, N200 s9 ρ1.5),
  and historical SRO-FA time-limited incumbents. See the manuscript and each campaign README.

## Updating this repository (after every Retailers change)

On the original server, from the home folder:

```sh
cd /data/home/aviyac
ap_env/bin/python -B retailers_experiment/.archive_migration/git_code_backup.py --dry-run   # review selection
ap_env/bin/python -B retailers_experiment/.archive_migration/git_code_backup.py --commit    # local commit
git push retailers-thesis retailers-thesis-main:main                                        # from a VS Code terminal
```

The script uses a private Git index in the home repository. The checked-out `WIP` branch and its index are
untouched, and `WIP` (which contains environments and a licence file) is never pushed. The earlier private backup
branch `backup/retailers-code-plots-20260930` of `AviyaCo/gold-srv2-homedir` is kept unchanged as history.

## One working version of the code

The working code is the code that produced the results (decision of 18 November 2026):

- the campaign scripts listed in sections 4–8 (under `workspace/05_history/original_paths/` and `comparison/`);
- the modules they call in `src/`: `evaluate.py`, `artifacts.py`, `config.py`, `plot.py`, with tests in `tests/`.

Edit these in place and never create a parallel copy or "v2". The per-launch source snapshots (`frozen/`,
`inputs/`, `source_snapshot/`, per-run copies) record exactly which code made which result: never edit them.
The unused training CLI of the September rewrite (`run.py` and `src/ap|ccg|policy|select_lr|training.py`)
produced no result. It was moved to a local archive and is not part of this repository.

Known pre-existing test failure: `comparison/stopping_checkpoint_20260928/test_selection.py::BoundedArchiveTest`
expects checkpoints under `archive/`. Since the 5 October consolidation they live under `workspace/`. The test
checks a path location only, not a numerical result.
