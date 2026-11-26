# GREEN R10 Protocol A edge extension

Radii 1.0 and 2, then 3 and 4 while validation selects the largest radius tried. Same training/validation rows, stopping rule and evaluator; selections sealed before the test set. Triggered by validation selecting the grid edge; test results play no role.

| N | Seed | Base radius | Validation scores (new radii) | Selected | Still edge | Test base -> new |
|---:|---:|---:|---|---:|---|---|
| 50 | 2 | 1.5 | 1: 69.9536, 2: 72.1318 | 1 | no | 71.4438 -> 71.7695 |
| 50 | 5 | 1.5 | 1: 79.2289, 2: 78.7168 | 1.5 | no | unchanged |
| 50 | 7 | 1.5 | 1: 69.2849, 2: 70.0585 | 1.5 | no | unchanged |
| 50 | 8 | 1.5 | 1: 78.3141, 2: 78.7181 | 1.5 | no | unchanged |
| 50 | 9 | 1.5 | 1: 74.9393, 2: 75.1705 | 1 | no | 73.0688 -> 72.5244 |

## Runtime (seconds)

| N | Seed | Radius | MPs | CCG job | Validation eval |
|---:|---:|---:|---:|---:|---:|
| 50 | 2 | 1 | 32 | 11458.8 | 0.08 |
| 50 | 2 | 2 | 16 | 19237.3 | 0.07 |
| 50 | 5 | 1 | 22 | 7330.8 | 0.04 |
| 50 | 5 | 2 | 13 | 11925.0 | 0.08 |
| 50 | 7 | 1 | 7 | 3021.7 | 0.04 |
| 50 | 7 | 2 | 7 | 4658.5 | 0.03 |
| 50 | 8 | 1 | 22 | 7352.1 | 0.04 |
| 50 | 8 | 2 | 16 | 12176.7 | 0.05 |
| 50 | 9 | 1 | 3 | 1669.3 | 0.07 |
| 50 | 9 | 2 | 13 | 4291.0 | 0.03 |

Invocation elapsed 19316.3 s (5.37 h), 10 single-thread CCG workers; concurrent job times are not summed. Cached nominal training is excluded (historical).
