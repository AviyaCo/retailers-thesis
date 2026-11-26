# SRO-FA edge extension of the validation-selected radius

Base: `/data/home/aviyac/retailers_experiment/workspace/05_history/original_paths/retailers_moreau_training_selected/sro_nn_split_20261015/runs/production_v1`. Ladder [2.0, 3.0, 4.0]; edge seeds only; selections sealed before the test set. Triggered by validation selecting the grid edge; test results play no role.

| Case | N | Seed | Base radius | New radius | Still at edge | Validation | Test (base -> new) |
|---|---:|---:|---:|---:|---|---:|---|
| R10 | 50 | 0 | 1.5 | 1.5 | no | 84.9247 | 72.9600 -> 72.9600 |
| R10 | 50 | 2 | 1.5 | 2 | no | 72.7230 | 73.0421 -> 73.1383 |
| R10 | 50 | 3 | 1.5 | 2 | no | 80.3228 | 73.3589 -> 73.1966 |
| R10 | 50 | 4 | 1.5 | 1.5 | no | 70.8701 | 73.7948 -> 73.7948 |
| R10 | 50 | 8 | 1.5 | 2 | no | 80.3194 | 72.9527 -> 72.9745 |
| R10 | 200 | 0 | 1.5 | 1.5 | no | 76.5321 | 72.8343 -> 72.8343 |
| R10 | 200 | 1 | 1.5 | 1.5 | no | 75.2557 | 72.7200 -> 72.7200 |
| R10 | 200 | 2 | 1.5 | 1.5 | no | 72.0861 | 72.7722 -> 72.7722 |
| R10 | 200 | 3 | 1.5 | 1.5 | no | 74.3500 | 72.3294 -> 72.3294 |
| R10 | 200 | 4 | 1.5 | 1.5 | no | 69.9497 | 72.9518 -> 72.9518 |
| R10 | 200 | 5 | 1.5 | 1.5 | no | 67.2327 | 72.4352 -> 72.4352 |
| R10 | 200 | 6 | 1.5 | 1.5 | no | 73.6099 | 72.6327 -> 72.6327 |
| R10 | 200 | 7 | 1.5 | 1.5 | no | 69.5720 | 72.5529 -> 72.5529 |
| R10 | 200 | 8 | 1.5 | 1.5 | no | 68.4879 | 72.3623 -> 72.3623 |
| R10 | 200 | 9 | 1.5 | 1.5 | no | 71.2536 | 72.3120 -> 72.3120 |
| R10 | 800 | 6 | 1.5 | 1.5 | no | 74.6291 | 72.4353 -> 72.4353 |

## Runtime

| Job | Seconds |
|---|---:|
| FA_R10_N200_s0_r2 | 89.8 |
| FA_R10_N200_s1_r2 | 102.7 |
| FA_R10_N200_s2_r2 | 83.9 |
| FA_R10_N200_s3_r2 | 104.0 |
| FA_R10_N200_s4_r2 | 83.1 |
| FA_R10_N200_s5_r2 | 105.0 |
| FA_R10_N200_s6_r2 | 108.2 |
| FA_R10_N200_s7_r2 | 93.9 |
| FA_R10_N200_s8_r2 | 104.9 |
| FA_R10_N200_s9_r2 | 93.8 |
| FA_R10_N50_s0_r2 | 2.9 |
| FA_R10_N50_s2_r2 | 2.9 |
| FA_R10_N50_s2_r3 | 3.0 |
| FA_R10_N50_s3_r2 | 2.2 |
| FA_R10_N50_s3_r3 | 3.4 |
| FA_R10_N50_s4_r2 | 1.6 |
| FA_R10_N50_s8_r2 | 2.7 |
| FA_R10_N50_s8_r3 | 4.4 |
| FA_R10_N800_s6_r2 | 25563.1 |

Elapsed 25661.0 s (7.13 h), 8 single-thread workers; concurrent job times are not summed. Per-round elapsed is in selection_seal.json.
