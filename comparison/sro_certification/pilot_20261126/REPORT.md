# CV-frozen zero-fee R3 SRO certificates

Completed seed results: 1. Invocation status: **completed**.
Two single-thread workers; per-AP and per-LP budget 30.0 s.
Ntotal=50; the original 80/20 split supplies **Ntrain=40** centers.
No retraining, new radius selection, reserved/final data, or expected-cost evaluation.

## Certificate interpretation

These are **numerical solver certificates for real-arithmetic inference**, using the canonical AP coefficient map and Torch-computed fixed softplus inventory constants. Every finite-pool cost is independently replayed with the primal Gurobi QP. The float32 target/cost path is separately checked at adversarial witnesses. This does not bound floating-point rounding over the entire uncertainty box, and therefore is **not an exact certificate for every binary floating-point execution**. Tiny negative interval widths or positive error lower bounds at about 1e-9 are solver noise, not substantive findings. Pairwise conclusions require separation exceeding 1e-4; this guard is not a proven global rounding allowance.

## Mathematical construction

The root inventory decisions Q10 and Q1r are common to all scenarios. Recourse shipments are indexed only by the observed xi1 vector, globally across boxes, and satisfy q2 >= 0 and sum(q2) <= Q10. Each sample has its own cost epigraph. The cost is exactly the original maximum of three affine branches plus inventory cost. Removing the neural restriction and retaining a finite admissible scenario pool yields L_tree <= V*. Shared prefixes use exact equality, never rounded clustering.

Augmentation adds all 64 vertices of each six-dimensional demand box; after AP evaluation, the common policy-evaluation pool also contains admissible attacks from all evaluated policies. The PI optimal value is convex in demand: it is a partial minimization of a jointly convex max-affine cost over an uncertainty-independent inventory/shipment feasible set. Thus its maximum over a box occurs at a vertex. All vertex LPs must finish OPTIMAL. The PI value relaxes both root and shipment information restrictions and is a global lower bound.

A maximization AP uses ObjBound, not its incumbent, for U; independent admissible replay supplies objective lower bounds. Time limits are explicit and finite upper bounds may remain usable. No neural MP loss is used as a global lower bound.

Within one identical policy class on one fixed seed/target-radius instance, U_best=min_j U_j implies V_NN* <= U_best. Hence approximation error <= U_best-L, optimization error of j >= max(0,L_j-U_best), and optimization error of j <= U_j-L. The two errors are not individually identified. BLACK continuation and GREEN have identical 7-16-16-3 ReLU architecture and Euclidean simplex projection here; their different training controllers do not change that class. Different seeds are never pooled into one error bound.

## Checkpoint and selection identities

The frozen manifest records every checkpoint SHA256, training-data SHA256, original row ID, own-pool identity and alias. GREEN uses the assessed stopping checkpoint, not the historical minimum-AP/returned checkpoint. Exact duplicate states are evaluated once. All original GREEN radius endpoints, same-radius BLACK continuation, and intermediate states through the selected stop are included. The recorded 18-November radius amendment is used without reselection; old and amended radii are retained separately. This is the retailer paper's **validation-selected 80/20 Protocol A**, not a newly introduced five-fold CV protocol.
For the 26-November launched runs, intermediate candidates inherited target-instance pool/timing metadata in the preparation manifest; those fields describe the primary selected target, not the intermediate checkpoint's own pool/training time. Their independent checkpoint SHA256 and AP/replay identities are correct, and the inherited fields are not used to compute their bounds. The working preparation code now binds the intermediate's own pool and candidate ID and leaves its unmeasured training time unavailable. The original launched code is preserved read-only under frozen/run.py; original manifests and results are unchanged.

SRO-FA is frozen at its own recorded validation choice and evaluated at the **neural target radius**, not its training radius. Its common-pool maximum is only a lower bound; no upper bound is claimed. Its historical closed-cell, first-match boundary convention is retained.

## Table A

| Configuration | Seed | Ntrain | Radius | Global LB | Selected NN LB | Selected NN UB | Relative global gap | Invocation seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R3 zero fee | 0 | 40 | 0.400000 | 20.466916 | 20.731481 | 20.735211 | 0.013109 | 66.667142 |

## Table B

| Seed | Target radius | Policy | SRO LB | SRO UB | Interval width | Expected cost | AP sweep elapsed seconds | Pool replay seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.400000 | green_R3_N50_s0_rho0 | 20.974030 | 20.974065 | 0.000035 | unavailable | 1.819062 | 2.569419 |
| 0 | 0.400000 | green_R3_N50_s0_rho0.2 | 20.828056 | 20.828056 | 0.000000 | unavailable | 1.667255 | 2.563722 |
| 0 | 0.400000 | green_R3_N50_s0_rho0.4 | 20.731481 | 20.735211 | 0.003730 | unavailable | 2.323090 | 2.728169 |
| 0 | 0.400000 | black_R3_N50_s0_rho0.4 | 20.502968 | 20.502968 | -0.000000 | unavailable | 1.790825 | 2.575992 |
| 0 | 0.400000 | green_R3_N50_s0_rho0.7 | 20.690499 | 20.690501 | 0.000002 | unavailable | 1.620358 | 2.616039 |
| 0 | 0.400000 | green_R3_N50_s0_rho1.5 | 21.893450 | 21.893454 | 0.000004 | unavailable | 1.539257 | 2.665067 |
| 0 | 0.400000 | candidate_01 | 21.153898 | 21.153983 | 0.000085 | unavailable | 1.761354 | 2.701017 |
| 0 | 0.400000 | candidate_02 | 20.830612 | 20.830628 | 0.000016 | unavailable | 1.602736 | 2.745478 |
| 0 | 0.400000 | SRO-FA | 21.004140 | unavailable | unavailable | unavailable | unavailable | 0.009311 |

## Table C

| Seed | Radius | Comparator | Selected NN UB | Comparator LB | Minimum improvement | Minimum relative improvement | Conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.400000 | green_R3_N50_s0_rho0 | 20.735211 | 20.974030 | 0.238819 | 0.011386 | neural numerically certified better |
| 0 | 0.400000 | green_R3_N50_s0_rho0.2 | 20.735211 | 20.828056 | 0.092845 | 0.004458 | neural numerically certified better |
| 0 | 0.400000 | black_R3_N50_s0_rho0.4 | 20.735211 | 20.502968 | unavailable | unavailable | comparator numerically certified better |
| 0 | 0.400000 | green_R3_N50_s0_rho0.7 | 20.735211 | 20.690499 | unavailable | unavailable | comparator numerically certified better |
| 0 | 0.400000 | green_R3_N50_s0_rho1.5 | 20.735211 | 21.893450 | 1.158239 | 0.052903 | neural numerically certified better |
| 0 | 0.400000 | candidate_01 | 20.735211 | 21.153898 | 0.418687 | 0.019792 | neural numerically certified better |
| 0 | 0.400000 | candidate_02 | 20.735211 | 20.830612 | 0.095401 | 0.004580 | neural numerically certified better |
| 0 | 0.400000 | SRO-FA | 20.735211 | 21.004140 | 0.268929 | 0.012804 | neural numerically certified better |

## Table D

| Seed | Initial pool LB | Augmented pool LB | PI LB | Strongest LB | PI seconds |
| --- | --- | --- | --- | --- | --- |
| 0 | 20.424219 | 20.466916 | 14.183471 | 20.466916 | 27.950567 |

## Table E

| Seed | Policy | Total error UB | Approximation error UB | Optimization error LB | Optimization error UB | Same-class best UB |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | green_R3_N50_s0_rho0 | 0.507149 | 0.036052 | 0.471062 | 0.507149 | 20.502968 |
| 0 | green_R3_N50_s0_rho0.2 | 0.361140 | 0.036052 | 0.325088 | 0.361140 | 20.502968 |
| 0 | green_R3_N50_s0_rho0.4 | 0.268295 | 0.036052 | 0.228513 | 0.268295 | 20.502968 |
| 0 | black_R3_N50_s0_rho0.4 | 0.036052 | 0.036052 | 0.000000 | 0.036052 | 20.502968 |
| 0 | green_R3_N50_s0_rho0.7 | 0.223585 | 0.036052 | 0.187531 | 0.223585 | 20.502968 |
| 0 | green_R3_N50_s0_rho1.5 | 1.426538 | 0.036052 | 1.390482 | 1.426538 | 20.502968 |
| 0 | candidate_01 | 0.687067 | 0.036052 | 0.650930 | 0.687067 | 20.502968 |
| 0 | candidate_02 | 0.363712 | 0.036052 | 0.327644 | 0.363712 | 20.502968 |

## Runtime and scope

{'count': 1, 'mean': 66.66714164987206, 'median': 66.66714164987206, 'minimum': 66.66714164987206, 'maximum': 66.66714164987206, 'unit': 'seconds', 'overall_sweep_elapsed_seconds': 67.70226798579097, 'current_scope': 'certification only; cached training is not current model training', 'by_target_radius': {0.4: {'Ntrain': 40, 'method': 'frozen-policy certification', 'count': 1, 'mean': 66.66714164987206, 'median': 66.66714164987206, 'minimum': 66.66714164987206, 'maximum': 66.66714164987206, 'unit': 'seconds'}}}

Per-box wall times, solver runtimes, statuses, gaps, iterations and timestamps are preserved in AP result files. Per-policy AP sweep elapsed time is not the sum of concurrent box wall times. Historical nominal and CCG timings, when recorded by the replay manifest, remain cached metadata rather than new training timings. SRO-FA construction/optimization and independent expected-cost evaluation were not rerun. Unavailable historical fields require a rerun to measure, not an estimate.

## Limitations and expansion

Only R3, Ntotal=50, zero fixed fee is covered here. R10 and larger samples are not inferred from these results. No SDDP/TS-DDR retailer comparison is applicable. No population expected-cost optimality follows from a training SRO gap. No frozen-policy robustness profile is included: other-radius-trained checkpoints are reevaluated on the same target, not scored on their own training-radius objectives. Seed zero is an implementation pilot, not independent confirmation; repeated seed-zero results in a full cohort must not be counted twice.

Frozen execution manifest: [manifest.json](./manifest.json); source identity includes 5 computational files.
Raw completed results: [results.json](./results.json); solver models/logs/solutions and witness replays are under each seed folder.
