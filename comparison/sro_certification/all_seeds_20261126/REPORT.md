# CV-frozen zero-fee R3 SRO certificates

Completed seed results: 10. Invocation status: **completed**.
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
| R3 zero fee | 0 | 40 | 0.400000 | 20.466916 | 20.731481 | 20.735211 | 0.013109 | 64.611802 |
| R3 zero fee | 1 | 40 | 1.500000 | 24.608242 | 27.196185 | 27.196209 | 0.105167 | 72.146172 |
| R3 zero fee | 2 | 40 | 0.400000 | 16.758326 | 17.227514 | 17.228522 | 0.028057 | 63.484145 |
| R3 zero fee | 3 | 40 | 0.200000 | 16.486801 | 16.750445 | 16.750445 | 0.015991 | 56.926933 |
| R3 zero fee | 4 | 40 | 0.030000 | 20.774266 | 20.871454 | 20.871460 | 0.004679 | 52.967722 |
| R3 zero fee | 5 | 40 | 0.030000 | 21.579580 | 21.654965 | 21.654965 | 0.003493 | 53.023741 |
| R3 zero fee | 6 | 40 | 0.030000 | 18.862173 | 18.980122 | 18.980122 | 0.006253 | 53.113705 |
| R3 zero fee | 7 | 40 | 0.030000 | 19.135641 | 20.505136 | 20.505136 | 0.071568 | 48.673488 |
| R3 zero fee | 8 | 40 | 0.400000 | 21.057571 | 21.308517 | 21.308528 | 0.011918 | 72.806559 |
| R3 zero fee | 9 | 40 | 0.200000 | 17.007240 | 17.245391 | 17.248848 | 0.014206 | 63.288064 |

## Table B

| Seed | Target radius | Policy | SRO LB | SRO UB | Interval width | Expected cost | AP sweep elapsed seconds | Pool replay seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.400000 | green_R3_N50_s0_rho0 | 20.974030 | 20.974065 | 0.000035 | unavailable | 1.907190 | 2.812204 |
| 0 | 0.400000 | green_R3_N50_s0_rho0.2 | 20.828056 | 20.828056 | 0.000000 | unavailable | 1.751927 | 2.711730 |
| 0 | 0.400000 | green_R3_N50_s0_rho0.4 | 20.731481 | 20.735211 | 0.003730 | unavailable | 1.747090 | 1.929733 |
| 0 | 0.400000 | black_R3_N50_s0_rho0.4 | 20.502968 | 20.502968 | -0.000000 | unavailable | 1.916632 | 1.913281 |
| 0 | 0.400000 | green_R3_N50_s0_rho0.7 | 20.690499 | 20.690501 | 0.000002 | unavailable | 1.662808 | 1.932516 |
| 0 | 0.400000 | green_R3_N50_s0_rho1.5 | 21.893450 | 21.893454 | 0.000004 | unavailable | 1.586611 | 1.956952 |
| 0 | 0.400000 | candidate_01 | 21.153898 | 21.153983 | 0.000085 | unavailable | 1.875517 | 2.867078 |
| 0 | 0.400000 | candidate_02 | 20.830612 | 20.830628 | 0.000016 | unavailable | 1.739659 | 2.857868 |
| 0 | 0.400000 | SRO-FA | 21.004140 | unavailable | unavailable | unavailable | unavailable | 0.009351 |
| 1 | 1.500000 | green_R3_N50_s1_rho0 | 31.745470 | 31.745528 | 0.000058 | unavailable | 1.809328 | 2.835797 |
| 1 | 1.500000 | green_R3_N50_s1_rho0.2 | 30.876408 | 30.948824 | 0.072417 | unavailable | 1.930085 | 2.077484 |
| 1 | 1.500000 | green_R3_N50_s1_rho0.4 | 29.738945 | 29.768332 | 0.029387 | unavailable | 2.030647 | 2.098489 |
| 1 | 1.500000 | green_R3_N50_s1_rho0.7 | 29.540050 | 29.578455 | 0.038405 | unavailable | 1.779797 | 2.877944 |
| 1 | 1.500000 | green_R3_N50_s1_rho1.5 | 27.196185 | 27.196209 | 0.000024 | unavailable | 1.755265 | 2.843673 |
| 1 | 1.500000 | black_R3_N50_s1_rho1.5 | 26.851975 | 26.851979 | 0.000004 | unavailable | 1.664771 | 2.956631 |
| 1 | 1.500000 | candidate_01 | 31.013002 | 31.013054 | 0.000051 | unavailable | 1.986571 | 3.005388 |
| 1 | 1.500000 | candidate_02 | 28.721689 | 28.721757 | 0.000068 | unavailable | 1.858927 | 2.697773 |
| 1 | 1.500000 | candidate_03 | 27.975781 | 27.975801 | 0.000020 | unavailable | 1.769862 | 1.956581 |
| 1 | 1.500000 | candidate_04 | 27.564634 | 27.564635 | 0.000001 | unavailable | 1.743426 | 1.971172 |
| 1 | 1.500000 | SRO-FA | 29.214348 | unavailable | unavailable | unavailable | unavailable | 0.005501 |
| 2 | 0.400000 | green_R3_N50_s2_rho0 | 17.849516 | 17.849524 | 0.000009 | unavailable | 1.766410 | 2.863429 |
| 2 | 0.400000 | green_R3_N50_s2_rho0.2 | 17.544798 | 17.544813 | 0.000015 | unavailable | 1.709195 | 2.819908 |
| 2 | 0.400000 | green_R3_N50_s2_rho0.4 | 17.227514 | 17.228522 | 0.001008 | unavailable | 1.927915 | 2.810170 |
| 2 | 0.400000 | black_R3_N50_s2_rho0.4 | 17.059477 | 17.059606 | 0.000129 | unavailable | 1.888388 | 2.818327 |
| 2 | 0.400000 | green_R3_N50_s2_rho0.7 | 17.373657 | 17.374304 | 0.000647 | unavailable | 1.720210 | 2.773829 |
| 2 | 0.400000 | green_R3_N50_s2_rho1.5 | 19.168591 | 19.168658 | 0.000066 | unavailable | 1.518309 | 1.963000 |
| 2 | 0.400000 | candidate_01 | 17.550642 | 17.550653 | 0.000010 | unavailable | 1.873436 | 1.983400 |
| 2 | 0.400000 | candidate_02 | 17.334271 | 17.334274 | 0.000003 | unavailable | 1.771183 | 2.969623 |
| 2 | 0.400000 | SRO-FA | 18.529483 | unavailable | unavailable | unavailable | unavailable | 0.008961 |
| 3 | 0.200000 | green_R3_N50_s3_rho0 | 16.913725 | 16.913727 | 0.000002 | unavailable | 1.542715 | 2.745639 |
| 3 | 0.200000 | green_R3_N50_s3_rho0.2 | 16.750445 | 16.750445 | 0.000000 | unavailable | 1.655315 | 1.833812 |
| 3 | 0.200000 | black_R3_N50_s3_rho0.2 | 16.512043 | 16.512047 | 0.000004 | unavailable | 1.617242 | 2.125990 |
| 3 | 0.200000 | green_R3_N50_s3_rho0.4 | 16.569110 | 16.569110 | -0.000000 | unavailable | 1.578896 | 2.851355 |
| 3 | 0.200000 | green_R3_N50_s3_rho0.7 | 16.963185 | 16.963185 | -0.000000 | unavailable | 1.649649 | 2.822592 |
| 3 | 0.200000 | green_R3_N50_s3_rho1.5 | 17.440004 | 17.440556 | 0.000552 | unavailable | 1.537265 | 2.858795 |
| 3 | 0.200000 | candidate_01 | 16.837006 | 16.837006 | 0.000000 | unavailable | 1.571685 | 2.840194 |
| 3 | 0.200000 | SRO-FA | 17.168235 | unavailable | unavailable | unavailable | unavailable | 0.008744 |
| 4 | 0.030000 | green_R3_N50_s4_rho0 | 20.871454 | 20.871460 | 0.000006 | unavailable | 1.676237 | 1.775910 |
| 4 | 0.030000 | black_R3_N50_s4_rho0.03 | 20.856181 | 20.856181 | -0.000000 | unavailable | 1.583101 | 2.847530 |
| 4 | 0.030000 | green_R3_N50_s4_rho0.2 | 20.983605 | 20.983605 | -0.000000 | unavailable | 1.678201 | 2.911632 |
| 4 | 0.030000 | green_R3_N50_s4_rho0.4 | 20.966026 | 20.966026 | -0.000000 | unavailable | 1.604867 | 2.940021 |
| 4 | 0.030000 | green_R3_N50_s4_rho0.7 | 21.162538 | 21.162538 | 0.000000 | unavailable | 1.554614 | 2.963680 |
| 4 | 0.030000 | green_R3_N50_s4_rho1.5 | 22.551300 | 22.551300 | 0.000000 | unavailable | 1.578484 | 2.847602 |
| 4 | 0.030000 | SRO-FA | 21.184286 | unavailable | unavailable | unavailable | unavailable | 0.008754 |
| 5 | 0.030000 | green_R3_N50_s5_rho0 | 21.654965 | 21.654965 | -0.000000 | unavailable | 1.638888 | 1.854557 |
| 5 | 0.030000 | black_R3_N50_s5_rho0.03 | 21.643094 | 21.643094 | -0.000000 | unavailable | 1.545556 | 2.728842 |
| 5 | 0.030000 | green_R3_N50_s5_rho0.2 | 21.634401 | 21.634401 | -0.000000 | unavailable | 1.658700 | 2.754704 |
| 5 | 0.030000 | green_R3_N50_s5_rho0.4 | 21.721521 | 21.721521 | -0.000000 | unavailable | 1.631416 | 2.775683 |
| 5 | 0.030000 | green_R3_N50_s5_rho0.7 | 22.017755 | 22.017755 | 0.000000 | unavailable | 1.575420 | 2.757369 |
| 5 | 0.030000 | green_R3_N50_s5_rho1.5 | 24.628523 | 24.628523 | -0.000000 | unavailable | 1.655258 | 2.697568 |
| 5 | 0.030000 | SRO-FA | 23.347377 | unavailable | unavailable | unavailable | unavailable | 0.008694 |
| 6 | 0.030000 | green_R3_N50_s6_rho0 | 18.980122 | 18.980122 | -0.000000 | unavailable | 1.622629 | 2.530425 |
| 6 | 0.030000 | black_R3_N50_s6_rho0.03 | 18.869289 | 18.869290 | 0.000001 | unavailable | 1.555943 | 2.768526 |
| 6 | 0.030000 | green_R3_N50_s6_rho0.2 | 18.958908 | 18.958908 | -0.000000 | unavailable | 1.608814 | 2.741772 |
| 6 | 0.030000 | green_R3_N50_s6_rho0.4 | 18.991572 | 18.991572 | 0.000000 | unavailable | 1.594373 | 2.845270 |
| 6 | 0.030000 | green_R3_N50_s6_rho0.7 | 19.514811 | 19.514812 | 0.000002 | unavailable | 1.527747 | 2.836346 |
| 6 | 0.030000 | green_R3_N50_s6_rho1.5 | 20.755543 | 20.755543 | 0.000000 | unavailable | 1.557993 | 2.591210 |
| 6 | 0.030000 | SRO-FA | 20.100051 | unavailable | unavailable | unavailable | unavailable | 0.008302 |
| 7 | 0.030000 | green_R3_N50_s7_rho0 | 20.505136 | 20.505136 | -0.000000 | unavailable | 1.435750 | 2.426213 |
| 7 | 0.030000 | black_R3_N50_s7_rho0.03 | 19.836656 | 19.836656 | -0.000000 | unavailable | 1.412850 | 2.265710 |
| 7 | 0.030000 | green_R3_N50_s7_rho0.2 | 19.873996 | 19.874062 | 0.000066 | unavailable | 1.417001 | 1.691207 |
| 7 | 0.030000 | green_R3_N50_s7_rho0.4 | 19.963618 | 19.963618 | 0.000000 | unavailable | 1.471114 | 2.754151 |
| 7 | 0.030000 | green_R3_N50_s7_rho0.7 | 20.037229 | 20.037229 | -0.000000 | unavailable | 1.490406 | 2.785305 |
| 7 | 0.030000 | green_R3_N50_s7_rho1.5 | 20.591162 | 20.591162 | -0.000000 | unavailable | 1.615755 | 2.625006 |
| 7 | 0.030000 | SRO-FA | 20.124995 | unavailable | unavailable | unavailable | unavailable | 0.008385 |
| 8 | 0.400000 | green_R3_N50_s8_rho0 | 22.201428 | 22.201444 | 0.000016 | unavailable | 1.471715 | 2.885187 |
| 8 | 0.400000 | green_R3_N50_s8_rho0.2 | 22.045268 | 22.045821 | 0.000553 | unavailable | 1.597447 | 2.933515 |
| 8 | 0.400000 | green_R3_N50_s8_rho0.4 | 21.308517 | 21.308528 | 0.000011 | unavailable | 1.712025 | 2.942283 |
| 8 | 0.400000 | black_R3_N50_s8_rho0.4 | 21.217650 | 21.217653 | 0.000002 | unavailable | 1.685087 | 2.943613 |
| 8 | 0.400000 | green_R3_N50_s8_rho0.7 | 21.792064 | 21.792981 | 0.000917 | unavailable | 1.631538 | 2.866089 |
| 8 | 0.400000 | green_R3_N50_s8_rho1.5 | 22.526861 | 22.526868 | 0.000006 | unavailable | 1.751689 | 2.813901 |
| 8 | 0.400000 | candidate_01 | 22.049516 | 22.049524 | 0.000008 | unavailable | 1.640869 | 2.887949 |
| 8 | 0.400000 | candidate_02 | 21.759030 | 21.759035 | 0.000005 | unavailable | 1.675009 | 2.909792 |
| 8 | 0.400000 | candidate_03 | 22.066452 | 22.066460 | 0.000008 | unavailable | 1.791917 | 2.961241 |
| 8 | 0.400000 | candidate_04 | 21.444415 | 21.444417 | 0.000003 | unavailable | 1.701750 | 2.157190 |
| 8 | 0.400000 | SRO-FA | 22.744359 | unavailable | unavailable | unavailable | unavailable | 0.007570 |
| 9 | 0.200000 | green_R3_N50_s9_rho0 | 17.792321 | 17.792327 | 0.000006 | unavailable | 1.538134 | 3.086055 |
| 9 | 0.200000 | green_R3_N50_s9_rho0.2 | 17.245391 | 17.248848 | 0.003457 | unavailable | 1.721527 | 2.928847 |
| 9 | 0.200000 | black_R3_N50_s9_rho0.2 | 17.177596 | 17.177597 | 0.000001 | unavailable | 1.651300 | 2.746870 |
| 9 | 0.200000 | green_R3_N50_s9_rho0.4 | 17.255808 | 17.256421 | 0.000613 | unavailable | 1.652774 | 2.867468 |
| 9 | 0.200000 | green_R3_N50_s9_rho0.7 | 17.572896 | 17.572910 | 0.000014 | unavailable | 1.728876 | 2.846006 |
| 9 | 0.200000 | green_R3_N50_s9_rho1.5 | 19.070808 | 19.073149 | 0.002341 | unavailable | 1.575545 | 2.780491 |
| 9 | 0.200000 | candidate_01 | 17.299336 | 17.299346 | 0.000010 | unavailable | 1.611991 | 2.876471 |
| 9 | 0.200000 | candidate_02 | 17.336682 | 17.336685 | 0.000003 | unavailable | 1.735434 | 2.662576 |
| 9 | 0.200000 | SRO-FA | 18.592183 | unavailable | unavailable | unavailable | unavailable | 0.008889 |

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
| 1 | 1.500000 | green_R3_N50_s1_rho0 | 27.196209 | 31.745470 | 4.549260 | 0.143304 | neural numerically certified better |
| 1 | 1.500000 | green_R3_N50_s1_rho0.2 | 27.196209 | 30.876408 | 3.680198 | 0.119191 | neural numerically certified better |
| 1 | 1.500000 | green_R3_N50_s1_rho0.4 | 27.196209 | 29.738945 | 2.542735 | 0.085502 | neural numerically certified better |
| 1 | 1.500000 | green_R3_N50_s1_rho0.7 | 27.196209 | 29.540050 | 2.343841 | 0.079345 | neural numerically certified better |
| 1 | 1.500000 | black_R3_N50_s1_rho1.5 | 27.196209 | 26.851975 | unavailable | unavailable | comparator numerically certified better |
| 1 | 1.500000 | candidate_01 | 27.196209 | 31.013002 | 3.816793 | 0.123071 | neural numerically certified better |
| 1 | 1.500000 | candidate_02 | 27.196209 | 28.721689 | 1.525479 | 0.053112 | neural numerically certified better |
| 1 | 1.500000 | candidate_03 | 27.196209 | 27.975781 | 0.779572 | 0.027866 | neural numerically certified better |
| 1 | 1.500000 | candidate_04 | 27.196209 | 27.564634 | 0.368424 | 0.013366 | neural numerically certified better |
| 1 | 1.500000 | SRO-FA | 27.196209 | 29.214348 | 2.018138 | 0.069080 | neural numerically certified better |
| 2 | 0.400000 | green_R3_N50_s2_rho0 | 17.228522 | 17.849516 | 0.620993 | 0.034790 | neural numerically certified better |
| 2 | 0.400000 | green_R3_N50_s2_rho0.2 | 17.228522 | 17.544798 | 0.316275 | 0.018027 | neural numerically certified better |
| 2 | 0.400000 | black_R3_N50_s2_rho0.4 | 17.228522 | 17.059477 | unavailable | unavailable | comparator numerically certified better |
| 2 | 0.400000 | green_R3_N50_s2_rho0.7 | 17.228522 | 17.373657 | 0.145135 | 0.008354 | neural numerically certified better |
| 2 | 0.400000 | green_R3_N50_s2_rho1.5 | 17.228522 | 19.168591 | 1.940069 | 0.101211 | neural numerically certified better |
| 2 | 0.400000 | candidate_01 | 17.228522 | 17.550642 | 0.322120 | 0.018354 | neural numerically certified better |
| 2 | 0.400000 | candidate_02 | 17.228522 | 17.334271 | 0.105749 | 0.006101 | neural numerically certified better |
| 2 | 0.400000 | SRO-FA | 17.228522 | 18.529483 | 1.300961 | 0.070210 | neural numerically certified better |
| 3 | 0.200000 | green_R3_N50_s3_rho0 | 16.750445 | 16.913725 | 0.163280 | 0.009654 | neural numerically certified better |
| 3 | 0.200000 | black_R3_N50_s3_rho0.2 | 16.750445 | 16.512043 | unavailable | unavailable | comparator numerically certified better |
| 3 | 0.200000 | green_R3_N50_s3_rho0.4 | 16.750445 | 16.569110 | unavailable | unavailable | comparator numerically certified better |
| 3 | 0.200000 | green_R3_N50_s3_rho0.7 | 16.750445 | 16.963185 | 0.212740 | 0.012541 | neural numerically certified better |
| 3 | 0.200000 | green_R3_N50_s3_rho1.5 | 16.750445 | 17.440004 | 0.689559 | 0.039539 | neural numerically certified better |
| 3 | 0.200000 | candidate_01 | 16.750445 | 16.837006 | 0.086561 | 0.005141 | neural numerically certified better |
| 3 | 0.200000 | SRO-FA | 16.750445 | 17.168235 | 0.417790 | 0.024335 | neural numerically certified better |
| 4 | 0.030000 | black_R3_N50_s4_rho0.03 | 20.871460 | 20.856181 | unavailable | unavailable | comparator numerically certified better |
| 4 | 0.030000 | green_R3_N50_s4_rho0.2 | 20.871460 | 20.983605 | 0.112145 | 0.005344 | neural numerically certified better |
| 4 | 0.030000 | green_R3_N50_s4_rho0.4 | 20.871460 | 20.966026 | 0.094565 | 0.004510 | neural numerically certified better |
| 4 | 0.030000 | green_R3_N50_s4_rho0.7 | 20.871460 | 21.162538 | 0.291078 | 0.013754 | neural numerically certified better |
| 4 | 0.030000 | green_R3_N50_s4_rho1.5 | 20.871460 | 22.551300 | 1.679840 | 0.074490 | neural numerically certified better |
| 4 | 0.030000 | SRO-FA | 20.871460 | 21.184286 | 0.312826 | 0.014767 | neural numerically certified better |
| 5 | 0.030000 | black_R3_N50_s5_rho0.03 | 21.654965 | 21.643094 | unavailable | unavailable | comparator numerically certified better |
| 5 | 0.030000 | green_R3_N50_s5_rho0.2 | 21.654965 | 21.634401 | unavailable | unavailable | comparator numerically certified better |
| 5 | 0.030000 | green_R3_N50_s5_rho0.4 | 21.654965 | 21.721521 | 0.066556 | 0.003064 | neural numerically certified better |
| 5 | 0.030000 | green_R3_N50_s5_rho0.7 | 21.654965 | 22.017755 | 0.362791 | 0.016477 | neural numerically certified better |
| 5 | 0.030000 | green_R3_N50_s5_rho1.5 | 21.654965 | 24.628523 | 2.973558 | 0.120736 | neural numerically certified better |
| 5 | 0.030000 | SRO-FA | 21.654965 | 23.347377 | 1.692413 | 0.072488 | neural numerically certified better |
| 6 | 0.030000 | black_R3_N50_s6_rho0.03 | 18.980122 | 18.869289 | unavailable | unavailable | comparator numerically certified better |
| 6 | 0.030000 | green_R3_N50_s6_rho0.2 | 18.980122 | 18.958908 | unavailable | unavailable | comparator numerically certified better |
| 6 | 0.030000 | green_R3_N50_s6_rho0.4 | 18.980122 | 18.991572 | 0.011450 | 0.000603 | neural numerically certified better |
| 6 | 0.030000 | green_R3_N50_s6_rho0.7 | 18.980122 | 19.514811 | 0.534689 | 0.027399 | neural numerically certified better |
| 6 | 0.030000 | green_R3_N50_s6_rho1.5 | 18.980122 | 20.755543 | 1.775421 | 0.085540 | neural numerically certified better |
| 6 | 0.030000 | SRO-FA | 18.980122 | 20.100051 | 1.119929 | 0.055718 | neural numerically certified better |
| 7 | 0.030000 | black_R3_N50_s7_rho0.03 | 20.505136 | 19.836656 | unavailable | unavailable | comparator numerically certified better |
| 7 | 0.030000 | green_R3_N50_s7_rho0.2 | 20.505136 | 19.873996 | unavailable | unavailable | comparator numerically certified better |
| 7 | 0.030000 | green_R3_N50_s7_rho0.4 | 20.505136 | 19.963618 | unavailable | unavailable | comparator numerically certified better |
| 7 | 0.030000 | green_R3_N50_s7_rho0.7 | 20.505136 | 20.037229 | unavailable | unavailable | comparator numerically certified better |
| 7 | 0.030000 | green_R3_N50_s7_rho1.5 | 20.505136 | 20.591162 | 0.086026 | 0.004178 | neural numerically certified better |
| 7 | 0.030000 | SRO-FA | 20.505136 | 20.124995 | unavailable | unavailable | unresolved |
| 8 | 0.400000 | green_R3_N50_s8_rho0 | 21.308528 | 22.201428 | 0.892901 | 0.040218 | neural numerically certified better |
| 8 | 0.400000 | green_R3_N50_s8_rho0.2 | 21.308528 | 22.045268 | 0.736740 | 0.033419 | neural numerically certified better |
| 8 | 0.400000 | black_R3_N50_s8_rho0.4 | 21.308528 | 21.217650 | unavailable | unavailable | comparator numerically certified better |
| 8 | 0.400000 | green_R3_N50_s8_rho0.7 | 21.308528 | 21.792064 | 0.483536 | 0.022189 | neural numerically certified better |
| 8 | 0.400000 | green_R3_N50_s8_rho1.5 | 21.308528 | 22.526861 | 1.218334 | 0.054084 | neural numerically certified better |
| 8 | 0.400000 | candidate_01 | 21.308528 | 22.049516 | 0.740988 | 0.033606 | neural numerically certified better |
| 8 | 0.400000 | candidate_02 | 21.308528 | 21.759030 | 0.450502 | 0.020704 | neural numerically certified better |
| 8 | 0.400000 | candidate_03 | 21.308528 | 22.066452 | 0.757924 | 0.034347 | neural numerically certified better |
| 8 | 0.400000 | candidate_04 | 21.308528 | 21.444415 | 0.135887 | 0.006337 | neural numerically certified better |
| 8 | 0.400000 | SRO-FA | 21.308528 | 22.744359 | 1.435831 | 0.063129 | neural numerically certified better |
| 9 | 0.200000 | green_R3_N50_s9_rho0 | 17.248848 | 17.792321 | 0.543473 | 0.030545 | neural numerically certified better |
| 9 | 0.200000 | black_R3_N50_s9_rho0.2 | 17.248848 | 17.177596 | unavailable | unavailable | comparator numerically certified better |
| 9 | 0.200000 | green_R3_N50_s9_rho0.4 | 17.248848 | 17.255808 | 0.006960 | 0.000403 | neural numerically certified better |
| 9 | 0.200000 | green_R3_N50_s9_rho0.7 | 17.248848 | 17.572896 | 0.324048 | 0.018440 | neural numerically certified better |
| 9 | 0.200000 | green_R3_N50_s9_rho1.5 | 17.248848 | 19.070808 | 1.821960 | 0.095537 | neural numerically certified better |
| 9 | 0.200000 | candidate_01 | 17.248848 | 17.299336 | 0.050488 | 0.002919 | neural numerically certified better |
| 9 | 0.200000 | candidate_02 | 17.248848 | 17.336682 | 0.087834 | 0.005066 | neural numerically certified better |
| 9 | 0.200000 | SRO-FA | 17.248848 | 18.592183 | 1.343335 | 0.072253 | neural numerically certified better |

## Table D

| Seed | Initial pool LB | Augmented pool LB | PI LB | Strongest LB | PI seconds |
| --- | --- | --- | --- | --- | --- |
| 0 | 20.424219 | 20.466916 | 14.183471 | 20.466916 | 27.420738 |
| 1 | 24.197959 | 24.608242 | 18.278261 | 24.608242 | 23.522676 |
| 2 | 16.635624 | 16.758326 | 12.808479 | 16.758326 | 23.891603 |
| 3 | 16.428118 | 16.486801 | 11.858735 | 16.486801 | 23.340672 |
| 4 | 20.723784 | 20.774266 | 14.677038 | 20.774266 | 23.120093 |
| 5 | 21.529602 | 21.579580 | 16.035403 | 21.579580 | 23.438989 |
| 6 | 18.811011 | 18.862173 | 13.457619 | 18.862173 | 23.424203 |
| 7 | 19.084821 | 19.135641 | 13.847008 | 19.135641 | 21.748618 |
| 8 | 20.989702 | 21.057571 | 14.857892 | 21.057571 | 22.553714 |
| 9 | 16.972243 | 17.007240 | 12.731301 | 17.007240 | 22.603214 |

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
| 1 | green_R3_N50_s1_rho0 | 7.137286 | 2.243737 | 4.893491 | 7.137286 | 26.851979 |
| 1 | green_R3_N50_s1_rho0.2 | 6.340582 | 2.243737 | 4.024429 | 6.340582 | 26.851979 |
| 1 | green_R3_N50_s1_rho0.4 | 5.160090 | 2.243737 | 2.886966 | 5.160090 | 26.851979 |
| 1 | green_R3_N50_s1_rho0.7 | 4.970213 | 2.243737 | 2.688072 | 4.970213 | 26.851979 |
| 1 | green_R3_N50_s1_rho1.5 | 2.587967 | 2.243737 | 0.344207 | 2.587967 | 26.851979 |
| 1 | black_R3_N50_s1_rho1.5 | 2.243737 | 2.243737 | 0.000000 | 2.243737 | 26.851979 |
| 1 | candidate_01 | 6.404812 | 2.243737 | 4.161024 | 6.404812 | 26.851979 |
| 1 | candidate_02 | 4.113515 | 2.243737 | 1.869710 | 4.113515 | 26.851979 |
| 1 | candidate_03 | 3.367559 | 2.243737 | 1.123802 | 3.367559 | 26.851979 |
| 1 | candidate_04 | 2.956393 | 2.243737 | 0.712655 | 2.956393 | 26.851979 |
| 2 | green_R3_N50_s2_rho0 | 1.091198 | 0.301280 | 0.789910 | 1.091198 | 17.059606 |
| 2 | green_R3_N50_s2_rho0.2 | 0.786486 | 0.301280 | 0.485192 | 0.786486 | 17.059606 |
| 2 | green_R3_N50_s2_rho0.4 | 0.470196 | 0.301280 | 0.167909 | 0.470196 | 17.059606 |
| 2 | black_R3_N50_s2_rho0.4 | 0.301280 | 0.301280 | 0.000000 | 0.301280 | 17.059606 |
| 2 | green_R3_N50_s2_rho0.7 | 0.615978 | 0.301280 | 0.314051 | 0.615978 | 17.059606 |
| 2 | green_R3_N50_s2_rho1.5 | 2.410332 | 0.301280 | 2.108986 | 2.410332 | 17.059606 |
| 2 | candidate_01 | 0.792327 | 0.301280 | 0.491036 | 0.792327 | 17.059606 |
| 2 | candidate_02 | 0.575947 | 0.301280 | 0.274665 | 0.575947 | 17.059606 |
| 3 | green_R3_N50_s3_rho0 | 0.426926 | 0.025246 | 0.401678 | 0.426926 | 16.512047 |
| 3 | green_R3_N50_s3_rho0.2 | 0.263644 | 0.025246 | 0.238398 | 0.263644 | 16.512047 |
| 3 | black_R3_N50_s3_rho0.2 | 0.025246 | 0.025246 | 0.000000 | 0.025246 | 16.512047 |
| 3 | green_R3_N50_s3_rho0.4 | 0.082310 | 0.025246 | 0.057064 | 0.082310 | 16.512047 |
| 3 | green_R3_N50_s3_rho0.7 | 0.476385 | 0.025246 | 0.451139 | 0.476385 | 16.512047 |
| 3 | green_R3_N50_s3_rho1.5 | 0.953755 | 0.025246 | 0.927957 | 0.953755 | 16.512047 |
| 3 | candidate_01 | 0.350205 | 0.025246 | 0.324959 | 0.350205 | 16.512047 |
| 4 | green_R3_N50_s4_rho0 | 0.097195 | 0.081915 | 0.015274 | 0.097195 | 20.856181 |
| 4 | black_R3_N50_s4_rho0.03 | 0.081915 | 0.081915 | 0.000000 | 0.081915 | 20.856181 |
| 4 | green_R3_N50_s4_rho0.2 | 0.209339 | 0.081915 | 0.127424 | 0.209339 | 20.856181 |
| 4 | green_R3_N50_s4_rho0.4 | 0.191760 | 0.081915 | 0.109845 | 0.191760 | 20.856181 |
| 4 | green_R3_N50_s4_rho0.7 | 0.388272 | 0.081915 | 0.306357 | 0.388272 | 20.856181 |
| 4 | green_R3_N50_s4_rho1.5 | 1.777035 | 0.081915 | 1.695120 | 1.777035 | 20.856181 |
| 5 | green_R3_N50_s5_rho0 | 0.075385 | 0.054821 | 0.020564 | 0.075385 | 21.634401 |
| 5 | black_R3_N50_s5_rho0.03 | 0.063514 | 0.054821 | 0.008693 | 0.063514 | 21.634401 |
| 5 | green_R3_N50_s5_rho0.2 | 0.054821 | 0.054821 | 0.000000 | 0.054821 | 21.634401 |
| 5 | green_R3_N50_s5_rho0.4 | 0.141941 | 0.054821 | 0.087120 | 0.141941 | 21.634401 |
| 5 | green_R3_N50_s5_rho0.7 | 0.438175 | 0.054821 | 0.383354 | 0.438175 | 21.634401 |
| 5 | green_R3_N50_s5_rho1.5 | 3.048943 | 0.054821 | 2.994122 | 3.048943 | 21.634401 |
| 6 | green_R3_N50_s6_rho0 | 0.117949 | 0.007117 | 0.110832 | 0.117949 | 18.869290 |
| 6 | black_R3_N50_s6_rho0.03 | 0.007117 | 0.007117 | 0.000000 | 0.007117 | 18.869290 |
| 6 | green_R3_N50_s6_rho0.2 | 0.096735 | 0.007117 | 0.089618 | 0.096735 | 18.869290 |
| 6 | green_R3_N50_s6_rho0.4 | 0.129400 | 0.007117 | 0.122282 | 0.129400 | 18.869290 |
| 6 | green_R3_N50_s6_rho0.7 | 0.652640 | 0.007117 | 0.645521 | 0.652640 | 18.869290 |
| 6 | green_R3_N50_s6_rho1.5 | 1.893371 | 0.007117 | 1.886253 | 1.893371 | 18.869290 |
| 7 | green_R3_N50_s7_rho0 | 1.369495 | 0.701016 | 0.668479 | 1.369495 | 19.836656 |
| 7 | black_R3_N50_s7_rho0.03 | 0.701016 | 0.701016 | 0.000000 | 0.701016 | 19.836656 |
| 7 | green_R3_N50_s7_rho0.2 | 0.738422 | 0.701016 | 0.037340 | 0.738422 | 19.836656 |
| 7 | green_R3_N50_s7_rho0.4 | 0.827977 | 0.701016 | 0.126962 | 0.827977 | 19.836656 |
| 7 | green_R3_N50_s7_rho0.7 | 0.901588 | 0.701016 | 0.200572 | 0.901588 | 19.836656 |
| 7 | green_R3_N50_s7_rho1.5 | 1.455521 | 0.701016 | 0.754506 | 1.455521 | 19.836656 |
| 8 | green_R3_N50_s8_rho0 | 1.143873 | 0.160082 | 0.983776 | 1.143873 | 21.217653 |
| 8 | green_R3_N50_s8_rho0.2 | 0.988250 | 0.160082 | 0.827615 | 0.988250 | 21.217653 |
| 8 | green_R3_N50_s8_rho0.4 | 0.250957 | 0.160082 | 0.090864 | 0.250957 | 21.217653 |
| 8 | black_R3_N50_s8_rho0.4 | 0.160082 | 0.160082 | 0.000000 | 0.160082 | 21.217653 |
| 8 | green_R3_N50_s8_rho0.7 | 0.735410 | 0.160082 | 0.574411 | 0.735410 | 21.217653 |
| 8 | green_R3_N50_s8_rho1.5 | 1.469297 | 0.160082 | 1.309209 | 1.469297 | 21.217653 |
| 8 | candidate_01 | 0.991953 | 0.160082 | 0.831863 | 0.991953 | 21.217653 |
| 8 | candidate_02 | 0.701464 | 0.160082 | 0.541377 | 0.701464 | 21.217653 |
| 8 | candidate_03 | 1.008889 | 0.160082 | 0.848799 | 1.008889 | 21.217653 |
| 8 | candidate_04 | 0.386846 | 0.160082 | 0.226762 | 0.386846 | 21.217653 |
| 9 | green_R3_N50_s9_rho0 | 0.785086 | 0.170357 | 0.614723 | 0.785086 | 17.177597 |
| 9 | green_R3_N50_s9_rho0.2 | 0.241608 | 0.170357 | 0.067793 | 0.241608 | 17.177597 |
| 9 | black_R3_N50_s9_rho0.2 | 0.170357 | 0.170357 | 0.000000 | 0.170357 | 17.177597 |
| 9 | green_R3_N50_s9_rho0.4 | 0.249181 | 0.170357 | 0.078210 | 0.249181 | 17.177597 |
| 9 | green_R3_N50_s9_rho0.7 | 0.565670 | 0.170357 | 0.395299 | 0.565670 | 17.177597 |
| 9 | green_R3_N50_s9_rho1.5 | 2.065909 | 0.170357 | 1.893211 | 2.065909 | 17.177597 |
| 9 | candidate_01 | 0.292106 | 0.170357 | 0.121739 | 0.292106 | 17.177597 |
| 9 | candidate_02 | 0.329444 | 0.170357 | 0.159084 | 0.329444 | 17.177597 |

## Runtime and scope

{'count': 10, 'mean': 60.10423309225589, 'median': 60.10749860852957, 'minimum': 48.673488380387425, 'maximum': 72.80655881669372, 'unit': 'seconds', 'overall_sweep_elapsed_seconds': 607.9446955490857, 'current_scope': 'certification only; cached training is not current model training', 'by_target_radius': {0.03: {'Ntrain': 40, 'method': 'frozen-policy certification', 'count': 4, 'mean': 51.94466406758875, 'median': 52.99573164852336, 'minimum': 48.673488380387425, 'maximum': 53.11370459292084, 'unit': 'seconds'}, 0.2: {'Ntrain': 40, 'method': 'frozen-policy certification', 'count': 2, 'mean': 60.10749860852957, 'median': 60.10749860852957, 'minimum': 56.92693293001503, 'maximum': 63.28806428704411, 'unit': 'seconds'}, 0.4: {'Ntrain': 40, 'method': 'frozen-policy certification', 'count': 3, 'mean': 66.96750187935929, 'median': 64.61180160101503, 'minimum': 63.4841452203691, 'maximum': 72.80655881669372, 'unit': 'seconds'}, 1.5: {'Ntrain': 40, 'method': 'frozen-policy certification', 'count': 1, 'mean': 72.14617179706693, 'median': 72.14617179706693, 'minimum': 72.14617179706693, 'maximum': 72.14617179706693, 'unit': 'seconds'}}}

Per-box wall times, solver runtimes, statuses, gaps, iterations and timestamps are preserved in AP result files. Per-policy AP sweep elapsed time is not the sum of concurrent box wall times. Historical nominal and CCG timings, when recorded by the replay manifest, remain cached metadata rather than new training timings. SRO-FA construction/optimization and independent expected-cost evaluation were not rerun. Unavailable historical fields require a rerun to measure, not an estimate.

## Limitations and expansion

Only R3, Ntotal=50, zero fixed fee is covered here. R10 and larger samples are not inferred from these results. No SDDP/TS-DDR retailer comparison is applicable. No population expected-cost optimality follows from a training SRO gap. No frozen-policy robustness profile is included: other-radius-trained checkpoints are reevaluated on the same target, not scored on their own training-radius objectives. Seed zero is an implementation pilot, not independent confirmation; repeated seed-zero results in a full cohort must not be counted twice.

Frozen execution manifest: [manifest.json](./manifest.json); source identity includes 5 computational files.
Raw completed results: [results.json](./results.json); solver models/logs/solutions and witness replays are under each seed folder.
