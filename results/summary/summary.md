# Results summary

Made with `scripts/run_experiment.py summarize` from files in `results/eval/`.

Profit is per 112-day episode. Mean, std and the 95% t-interval are across seeds (each seed's mean over all test episodes). IQM and CVaR pool every seed and episode. CVaR 5% is the average profit of the worst 5% of episodes. J_c1 <= 0 means the fill rate is at least 95% on average. J_c2 <= 0.2 is the order-smoothness limit. 'CMDP ok' is the share of seeds meeting both on average. 'Feasible eps' is the share of single episodes meeting both.

## nominal

| Method | Seeds | Profit mean ± std [95% CI] | IQM [95% CI] | CVaR 5% | Fill rate | J_c1 | J_c2 | CMDP ok | Feasible eps | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Myopic | 5 | 21,539 ± 0 [21,539, 21,539] | 21,347 [21,152, 21,539] | 16,624 | 0.960 | -0.0099 | 0.307 | 0% | 0% | 0.00 |
| Base-stock (tuned) | 5 | 21,856 ± 10 [21,843, 21,869] | 21,642 [21,454, 21,835] | 16,748 | 0.964 | -0.0151 | 0.191 | 100% | 52% | 0.03 |
| MPC-LP (tuned) | 5 | 21,469 ± 112 [21,330, 21,608] | 21,261 [21,069, 21,451] | 16,301 | 0.951 | -0.0005 | 0.190 | 0% | 26% | 2.09 |
| PPO-Lagrangian | 5 | 21,752 ± 47 [21,694, 21,809] | 21,638 [21,443, 21,828] | 16,242 | 0.967 | -0.0162 | 0.081 | 100% | 81% | 0.07 |
| SAC-Lagrangian | 5 | 21,716 ± 43 [21,663, 21,769] | 21,601 [21,404, 21,793] | 16,102 | 0.973 | -0.0234 | 0.167 | 80% | 74% | 0.09 |
| PPO, no constraints | 5 | 21,238 ± 237 [20,943, 21,532] | 21,155 [20,996, 21,304] | 16,711 | 0.919 | +0.0366 | 0.199 | 0% | 15% | 0.07 |
| PPO, fixed penalty | 5 | 21,671 ± 35 [21,628, 21,715] | 21,550 [21,343, 21,757] | 15,966 | 0.977 | -0.0272 | 0.052 | 100% | 95% | 0.07 |

Paired on the same test episodes (profit averaged over seeds first):

| Comparison | Mean difference | 95% bootstrap CI | Episodes won | Wilcoxon p |
|---|---|---|---|---|
| PPO-Lagrangian minus MPC-LP (tuned) | +282 | [+246, +318] | 86% | 1.1e-26 |
| PPO-Lagrangian minus Base-stock (tuned) | -105 | [-140, -69] | 32% | 1.3e-08 |
| SAC-Lagrangian minus MPC-LP (tuned) | +247 | [+210, +284] | 83% | 8.5e-22 |
| PPO-Lagrangian minus SAC-Lagrangian | +36 | [+9, +61] | 55% | 0.011 |
| MPC-LP (tuned) minus Base-stock (tuned) | -387 | [-411, -363] | 1% | 1.8e-34 |

## demand_spike

| Method | Seeds | Profit mean ± std [95% CI] | IQM [95% CI] | CVaR 5% | Fill rate | J_c1 | J_c2 | CMDP ok | Feasible eps | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Myopic | 5 | 23,528 ± 0 [23,528, 23,528] | 23,377 [23,140, 23,615] | 18,065 | 0.925 | +0.0337 | 0.322 | 0% | 0% | 0.00 |
| Base-stock (tuned) | 5 | 23,724 ± 31 [23,686, 23,763] | 23,568 [23,342, 23,809] | 17,981 | 0.929 | +0.0273 | 0.238 | 0% | 9% | 0.03 |
| MPC-LP (tuned) | 5 | 23,272 ± 120 [23,123, 23,421] | 23,116 [22,889, 23,360] | 17,572 | 0.911 | +0.0484 | 0.241 | 0% | 5% | 2.09 |
| PPO-Lagrangian | 5 | 23,571 ± 39 [23,522, 23,619] | 23,510 [23,295, 23,726] | 18,062 | 0.921 | +0.0405 | 0.093 | 0% | 27% | 0.07 |
| SAC-Lagrangian | 5 | 23,627 ± 74 [23,535, 23,719] | 23,562 [23,339, 23,789] | 17,842 | 0.929 | +0.0294 | 0.172 | 0% | 27% | 0.09 |
| PPO, no constraints | 5 | 22,585 ± 395 [22,095, 23,075] | 22,543 [22,369, 22,732] | 17,909 | 0.863 | +0.1104 | 0.208 | 0% | 3% | 0.07 |
| PPO, fixed penalty | 5 | 23,682 ± 68 [23,597, 23,767] | 23,619 [23,402, 23,840] | 17,974 | 0.935 | +0.0231 | 0.060 | 0% | 40% | 0.07 |

Paired on the same test episodes (profit averaged over seeds first):

| Comparison | Mean difference | 95% bootstrap CI | Episodes won | Wilcoxon p |
|---|---|---|---|---|
| PPO-Lagrangian minus MPC-LP (tuned) | +299 | [+235, +361] | 80% | 1e-15 |
| PPO-Lagrangian minus Base-stock (tuned) | -154 | [-219, -93] | 42% | 0.00021 |
| SAC-Lagrangian minus MPC-LP (tuned) | +355 | [+305, +401] | 86% | 5.4e-25 |
| PPO-Lagrangian minus SAC-Lagrangian | -56 | [-90, -21] | 42% | 0.0028 |
| MPC-LP (tuned) minus Base-stock (tuned) | -453 | [-485, -420] | 2% | 2.4e-34 |

## longer_lead_time

| Method | Seeds | Profit mean ± std [95% CI] | IQM [95% CI] | CVaR 5% | Fill rate | J_c1 | J_c2 | CMDP ok | Feasible eps | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Myopic | 5 | 21,881 ± 0 [21,881, 21,881] | 21,826 [21,610, 22,029] | 16,308 | 0.927 | +0.0298 | 0.271 | 0% | 0% | 0.00 |
| Base-stock (tuned) | 5 | 22,035 ± 23 [22,007, 22,063] | 21,888 [21,653, 22,106] | 16,489 | 0.930 | +0.0247 | 0.262 | 0% | 14% | 0.03 |
| MPC-LP (tuned) | 5 | 21,761 ± 33 [21,721, 21,802] | 21,682 [21,466, 21,888] | 16,303 | 0.917 | +0.0394 | 0.247 | 0% | 10% | 2.09 |
| PPO-Lagrangian | 5 | 20,141 ± 2,086 [17,552, 22,731] | 19,990 [19,778, 20,207] | 15,471 | 0.845 | +0.1230 | 0.061 | 0% | 22% | 0.07 |
| SAC-Lagrangian | 5 | 21,104 ± 1,185 [19,633, 22,576] | 21,042 [20,789, 21,280] | 14,461 | 0.890 | +0.0653 | 0.233 | 0% | 11% | 0.09 |
| PPO, no constraints | 5 | 21,393 ± 597 [20,652, 22,135] | 21,353 [21,169, 21,528] | 15,988 | 0.906 | +0.0544 | 0.119 | 0% | 22% | 0.07 |
| PPO, fixed penalty | 5 | 21,493 ± 590 [20,760, 22,226] | 21,533 [21,350, 21,714] | 15,631 | 0.920 | +0.0408 | 0.105 | 0% | 30% | 0.07 |

Paired on the same test episodes (profit averaged over seeds first):

| Comparison | Mean difference | 95% bootstrap CI | Episodes won | Wilcoxon p |
|---|---|---|---|---|
| PPO-Lagrangian minus MPC-LP (tuned) | -1,620 | [-1,758, -1,488] | 0% | 1.5e-34 |
| PPO-Lagrangian minus Base-stock (tuned) | -1,894 | [-2,059, -1,736] | 0% | 1.5e-34 |
| SAC-Lagrangian minus MPC-LP (tuned) | -657 | [-729, -583] | 11% | 1.1e-28 |
| PPO-Lagrangian minus SAC-Lagrangian | -963 | [-1,162, -775] | 32% | 4.9e-15 |
| MPC-LP (tuned) minus Base-stock (tuned) | -274 | [-313, -235] | 15% | 8.2e-26 |

## high_noise

| Method | Seeds | Profit mean ± std [95% CI] | IQM [95% CI] | CVaR 5% | Fill rate | J_c1 | J_c2 | CMDP ok | Feasible eps | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Myopic | 5 | 21,011 ± 0 [21,011, 21,011] | 20,750 [20,574, 20,923] | 16,409 | 0.938 | +0.0147 | 0.427 | 0% | 0% | 0.00 |
| Base-stock (tuned) | 5 | 21,306 ± 19 [21,282, 21,330] | 21,016 [20,841, 21,186] | 16,714 | 0.951 | -0.0002 | 0.270 | 0% | 4% | 0.03 |
| MPC-LP (tuned) | 5 | 20,342 ± 200 [20,093, 20,591] | 20,024 [19,849, 20,193] | 15,881 | 0.897 | +0.0565 | 0.227 | 0% | 0% | 2.09 |
| PPO-Lagrangian | 5 | 21,371 ± 26 [21,339, 21,403] | 21,131 [20,957, 21,303] | 16,697 | 0.945 | +0.0074 | 0.101 | 0% | 45% | 0.07 |
| SAC-Lagrangian | 5 | 21,315 ± 37 [21,269, 21,360] | 21,099 [20,916, 21,265] | 16,571 | 0.950 | +0.0018 | 0.204 | 40% | 26% | 0.09 |
| PPO, no constraints | 5 | 20,653 ± 284 [20,300, 21,005] | 20,435 [20,296, 20,570] | 16,837 | 0.889 | +0.0695 | 0.272 | 0% | 0% | 0.07 |
| PPO, fixed penalty | 5 | 21,328 ± 35 [21,284, 21,372] | 21,095 [20,905, 21,273] | 16,418 | 0.957 | -0.0048 | 0.063 | 100% | 63% | 0.07 |

Paired on the same test episodes (profit averaged over seeds first):

| Comparison | Mean difference | 95% bootstrap CI | Episodes won | Wilcoxon p |
|---|---|---|---|---|
| PPO-Lagrangian minus MPC-LP (tuned) | +1,029 | [+981, +1,078] | 100% | 1.4e-34 |
| PPO-Lagrangian minus Base-stock (tuned) | +64 | [+30, +98] | 60% | 0.00011 |
| SAC-Lagrangian minus MPC-LP (tuned) | +973 | [+929, +1,017] | 100% | 1.4e-34 |
| PPO-Lagrangian minus SAC-Lagrangian | +56 | [+31, +80] | 65% | 4e-06 |
| MPC-LP (tuned) minus Base-stock (tuned) | -965 | [-1,001, -929] | 0% | 1.4e-34 |

## tight_capacity

| Method | Seeds | Profit mean ± std [95% CI] | IQM [95% CI] | CVaR 5% | Fill rate | J_c1 | J_c2 | CMDP ok | Feasible eps | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Myopic | 5 | 21,057 ± 0 [21,057, 21,057] | 21,067 [20,930, 21,202] | 17,076 | 0.888 | +0.0741 | 0.235 | 0% | 0% | 0.00 |
| Base-stock (tuned) | 5 | 21,445 ± 20 [21,420, 21,470] | 21,387 [21,236, 21,544] | 17,139 | 0.911 | +0.0482 | 0.213 | 0% | 17% | 0.03 |
| MPC-LP (tuned) | 5 | 21,059 ± 36 [21,014, 21,104] | 21,043 [20,898, 21,183] | 16,935 | 0.889 | +0.0714 | 0.260 | 0% | 2% | 2.09 |
| PPO-Lagrangian | 5 | 17,126 ± 819 [16,109, 18,144] | 17,112 [17,006, 17,215] | 14,256 | 0.694 | +0.2833 | 0.050 | 0% | 0% | 0.07 |
| SAC-Lagrangian | 5 | 19,831 ± 747 [18,903, 20,759] | 19,761 [19,629, 19,902] | 16,237 | 0.827 | +0.1397 | 0.187 | 0% | 1% | 0.09 |
| PPO, no constraints | 5 | 19,852 ± 200 [19,603, 20,100] | 19,798 [19,679, 19,918] | 16,585 | 0.821 | +0.1455 | 0.123 | 0% | 0% | 0.07 |
| PPO, fixed penalty | 5 | 16,766 ± 462 [16,192, 17,340] | 16,697 [16,609, 16,783] | 14,569 | 0.676 | +0.3028 | 0.036 | 0% | 0% | 0.07 |

Paired on the same test episodes (profit averaged over seeds first):

| Comparison | Mean difference | 95% bootstrap CI | Episodes won | Wilcoxon p |
|---|---|---|---|---|
| PPO-Lagrangian minus MPC-LP (tuned) | -3,933 | [-4,059, -3,806] | 0% | 1.4e-34 |
| PPO-Lagrangian minus Base-stock (tuned) | -4,319 | [-4,464, -4,174] | 0% | 1.4e-34 |
| SAC-Lagrangian minus MPC-LP (tuned) | -1,228 | [-1,288, -1,168] | 0% | 1.4e-34 |
| PPO-Lagrangian minus SAC-Lagrangian | -2,704 | [-2,784, -2,621] | 0% | 1.4e-34 |
| MPC-LP (tuned) minus Base-stock (tuned) | -386 | [-420, -352] | 2% | 5.1e-34 |

## demand_level_up

| Method | Seeds | Profit mean ± std [95% CI] | IQM [95% CI] | CVaR 5% | Fill rate | J_c1 | J_c2 | CMDP ok | Feasible eps | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Myopic | 5 | 26,386 ± 0 [26,386, 26,386] | 26,177 [25,922, 26,416] | 19,841 | 0.935 | +0.0239 | 0.326 | 0% | 0% | 0.00 |
| Base-stock (tuned) | 5 | 26,750 ± 15 [26,731, 26,768] | 26,464 [26,198, 26,712] | 20,093 | 0.947 | +0.0073 | 0.245 | 0% | 15% | 0.03 |
| MPC-LP (tuned) | 5 | 26,359 ± 71 [26,270, 26,447] | 26,135 [25,873, 26,383] | 19,591 | 0.934 | +0.0241 | 0.270 | 0% | 8% | 2.09 |
| PPO-Lagrangian | 5 | 26,083 ± 108 [25,950, 26,217] | 26,058 [25,840, 26,253] | 19,924 | 0.920 | +0.0484 | 0.084 | 0% | 30% | 0.07 |
| SAC-Lagrangian | 5 | 26,207 ± 121 [26,057, 26,356] | 26,142 [25,909, 26,358] | 19,778 | 0.931 | +0.0319 | 0.152 | 0% | 32% | 0.09 |
| PPO, no constraints | 5 | 25,017 ± 563 [24,317, 25,716] | 24,922 [24,740, 25,086] | 20,005 | 0.866 | +0.1211 | 0.207 | 0% | 3% | 0.07 |
| PPO, fixed penalty | 5 | 26,151 ± 85 [26,045, 26,258] | 26,130 [25,901, 26,343] | 19,748 | 0.929 | +0.0356 | 0.052 | 0% | 37% | 0.07 |

Paired on the same test episodes (profit averaged over seeds first):

| Comparison | Mean difference | 95% bootstrap CI | Episodes won | Wilcoxon p |
|---|---|---|---|---|
| PPO-Lagrangian minus MPC-LP (tuned) | -275 | [-385, -167] | 45% | 0.00093 |
| PPO-Lagrangian minus Base-stock (tuned) | -666 | [-782, -558] | 18% | 5.6e-25 |
| SAC-Lagrangian minus MPC-LP (tuned) | -152 | [-228, -76] | 47% | 0.02 |
| PPO-Lagrangian minus SAC-Lagrangian | -123 | [-168, -79] | 42% | 9.7e-06 |
| MPC-LP (tuned) minus Base-stock (tuned) | -391 | [-422, -359] | 2% | 2.6e-33 |

