# echelon-rl

Constrained reinforcement learning compared with optimization baselines on a small inventory network.

One warehouse buys from a supplier and ships to three stores. Demand is random, follows a weekly pattern and moves
between quiet, normal and busy periods that the planner cannot see directly. Supplier orders take 4 days to arrive and
shipments to stores take 2. Each day the planner picks how much to order and how much to send to each store. It has
to keep at least a 95% fill rate, and it should not change its supplier order too much from one day to the next.

I wanted to answer two questions.

1. Can an RL policy trained with Lagrange multipliers do better than a tuned base-stock policy and a rolling-horizon
   linear program, under the same constraints?
2. If it does, does that still hold when conditions change in ways it never saw during training?

## Setup

The problem is a constrained MDP. One episode is 112 days.

- **State.** Warehouse and store stock, orders and shipments still in transit, yesterday's demand, two moving
  averages of demand per store, yesterday's order, day of week and time left in the episode (34 numbers). The busy or
  quiet period itself is hidden.
- **Action.** The supplier order q_t and the shipments s_1t, s_2t, s_3t (continuous).
- **Demand.** Negative binomial with mean mu_k (1 + 0.2 sin(2 pi t / 7)) m(z_t), with mu = (20, 14, 8) and
  m = (0.7, 1.0, 1.5) for the hidden period z_t. z_t is a Markov chain that stays in the same state with
  probability 0.95. Demand that cannot be met is lost.
- **Reward.** Daily profit: 10 per unit sold, minus 5 per unit bought, 0.5 per unit shipped and a small holding cost.
  Stock left at the end is valued at cost, so no policy gains by running the shelves empty on the last day.
- **Constraints**, as averages over the episode (mu_tot = 42 is the average total demand):
  - c1 = (lost sales - 0.05 demand) / mu_tot must be at most 0, which is a fill rate of at least 95%.
  - c2 = |q_t - q_(t-1)| / mu_tot must be at most 0.20. This keeps supplier orders from jumping around (the bullwhip
    effect).
- **Hard limits.** The supplier ships at most 90 units a day, the warehouse holds at most 400 and the stores hold
  120, 90 and 60. Every action from every method goes through the same projection onto these limits
  (`src/echelon/env/projection.py`). Shipments are scaled down if the warehouse does not have enough stock.

## Methods

- **Myopic.** Order what sold yesterday.
- **Base-stock.** Order up to a target based on a demand forecast plus safety stock, with order smoothing. The two
  safety factors and the smoothing weight are tuned over 448 settings.
- **MPC-LP.** Each day, solve a 14-day linear program (HiGHS through scipy) with a point forecast, the fill-rate and
  smoothness limits written in as constraints, and apply the first day. The forecast inflation and the share of the
  smoothness budget it may use are tuned over 35 settings.
- **PPO-Lagrangian.** PPO with separate value heads for reward and for each constraint, GAE for each, and Lagrange
  multipliers updated by dual ascent.
- **SAC-Lagrangian.** SAC with twin reward critics, a cost critic, target networks, automatic entropy tuning and the
  same multiplier update.
- **Two ablations.** PPO with the constraints switched off, and PPO with a fixed penalty of 1 instead of learned
  multipliers.

The baselines are tuned on training scenarios, and RL checkpoints are picked on separate validation scenarios. Both
use the same rule: the highest profit among settings that meet both constraints on average. The test scenarios are
not used for any choice.

Each method has 5 seeds. For RL a seed is one training run. For the tuned baselines it is a different set of tuning
scenarios. Every seed is tested on the same 200 episodes, so the methods can be compared episode by episode.
For each method I report the mean and spread over seeds, the interquartile mean, CVaR 5% (the average of the worst
5% of episodes), how often the constraints are met, and the time per decision. Pairs of methods are compared with a
bootstrap interval and a Wilcoxon signed-rank test.

All policies are trained or tuned on the normal setting only. Then they are tested on five changed versions
(`configs/stress_tests.yaml`).

| Test | Change |
|---|---|
| demand_spike | random 5-day surges at 1.8 times normal demand |
| longer_lead_time | supplier 4 to 6 days, stores 2 to 3 days |
| high_noise | much noisier daily demand (dispersion 10 to 3) |
| tight_capacity | supplier 90 to 60 units a day, warehouse 400 to 250 |
| demand_level_up | every period 25% busier |

## Results

These come from a run on the MSU HPCC (Slurm job arrays, AMD CPU nodes) on Dec 2, 2026. The full tables are in
`results/summary/summary.md`. A PPO seed trained in about 2.5 minutes (3M steps on 2 cores) and a SAC seed in about
15 minutes (0.5M steps).

### Normal conditions

| Method | Profit per episode (mean ± std over seeds) | CVaR 5% | Fill rate | Order change (limit 0.20) | Seeds meeting both constraints | Episodes meeting both | ms per decision |
|---|---|---|---|---|---|---|---|
| Myopic | 21,539 ± 0 | 16,624 | 0.960 | 0.307 | 0 of 5 | 0% | 0.00 |
| Base-stock | 21,856 ± 10 | 16,748 | 0.964 | 0.191 | 5 of 5 | 52% | 0.03 |
| MPC-LP | 21,469 ± 112 | 16,301 | 0.951 | 0.190 | 0 of 5 | 26% | 2.09 |
| PPO-Lagrangian | 21,752 ± 47 | 16,242 | 0.967 | 0.081 | 5 of 5 | 81% | 0.07 |
| SAC-Lagrangian | 21,716 ± 43 | 16,102 | 0.973 | 0.167 | 4 of 5 | 74% | 0.09 |
| PPO, no constraints | 21,238 ± 237 | 16,711 | 0.919 | 0.199 | 0 of 5 | 15% | 0.07 |
| PPO, fixed penalty | 21,671 ± 35 | 15,966 | 0.977 | 0.052 | 5 of 5 | 95% | 0.07 |

Paired on the same 200 test episodes:

| Comparison | Difference per episode | 95% CI | Episodes won | Wilcoxon p |
|---|---|---|---|---|
| PPO-Lagrangian minus MPC-LP | +282 | [+246, +318] | 86% | 1e-26 |
| SAC-Lagrangian minus MPC-LP | +247 | [+210, +284] | 83% | 8e-22 |
| PPO-Lagrangian minus base-stock | -105 | [-140, -69] | 32% | 1e-8 |

The tuned base-stock policy made the most money, about 0.5% more than PPO-Lagrangian, so RL did not beat the best
baseline on profit. PPO-Lagrangian did meet both constraints with much steadier supplier orders (0.08 against 0.19),
and it met them in more individual episodes (81% against 52%). Both RL agents beat the linear program by about 250 to
280 per episode. The linear program sat right at the limits and went slightly over them on every seed. I think this is
mostly because it plans on a single forecast.

Without the constraint terms PPO dropped to a 91.9% fill rate. A fixed penalty of 1 happened to meet the constraints here,
but it made less profit, and a good fixed value is hard to know without trying several. In the training curves the
multipliers go up while a constraint is broken and come back to zero once it is met.

### Changed conditions

Profit per episode (mean over 5 seeds), with the fill rate in brackets. Nothing was retrained or retuned.

| Test | Base-stock | MPC-LP | PPO-Lagrangian | SAC-Lagrangian |
|---|---|---|---|---|
| demand_spike | 23,724 (0.929) | 23,272 (0.911) | 23,571 (0.921) | 23,627 (0.929) |
| longer_lead_time | 22,035 (0.930) | 21,761 (0.917) | 20,141 ± 2,086 (0.845) | 21,104 ± 1,185 (0.890) |
| high_noise | 21,306 (0.951) | 20,342 (0.897) | 21,371 (0.945) | 21,315 (0.950) |
| tight_capacity | 21,445 (0.911) | 21,059 (0.889) | 17,126 ± 819 (0.694) | 19,831 ± 747 (0.827) |
| demand_level_up | 26,750 (0.947) | 26,359 (0.934) | 26,083 (0.920) | 26,207 (0.931) |

With noisier demand PPO-Lagrangian came out on top, 64 per episode ahead of base-stock (95% CI 30 to 98), and both RL
agents beat the linear program in every episode.

Longer lead times and a smaller supplier went badly for RL. PPO-Lagrangian lost 1,900 and 4,300 per episode against
base-stock, its fill rate fell to 85% and 69%, and the seeds disagreed a lot. Base-stock and the linear program take
the lead times and capacities as inputs, so they adjust on their own. The networks only ever saw the training values.
SAC held up better than PPO here.

Under most of these tests no method kept the 95% fill rate.

So in this setting a constrained RL policy can come close to a well-tuned heuristic and give steadier orders, but it
does not carry over when lead times or capacity change. The next thing I want to try is training on a range of lead
times and capacities, and a scenario-based linear program as a stronger optimization baseline.

![Profit, fill rate and order changes under each test](results/summary/stress_profit.png)
![Training curves, mean and spread over 5 seeds](results/summary/training_curves.png)

## Code

```text
configs/                  environment, agents, ablations, tuning grids, stress tests, smoke-test budgets
src/echelon/env/          simulator (vectorized numpy), scenario generator, action projection
src/echelon/baselines/    myopic and base-stock policies, rolling-horizon LP, grid search
src/echelon/agents/       PPO-Lagrangian, SAC-Lagrangian, networks, normalizer, multipliers
src/echelon/eval/         rollouts, metrics, statistics, report tables and figures
src/echelon/utils/        seeding, configs, checkpoints, logging
scripts/run_experiment.py train, tune, evaluate, summarize, smoke
scripts/slurm/            sbatch scripts (one array task per seed) and submit_all.sh
tests/                    unit and integration tests
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make lint typecheck test   # ruff, mypy, pytest
make smoke                 # whole pipeline with tiny budgets, a few minutes
```

On a Slurm cluster, set the module, environment and repository paths at the top of `scripts/slurm/env.sh`, then run
from the repository root:

```bash
sbatch scripts/slurm/smoke.sb       # tests and smoke run on a compute node
bash scripts/slurm/submit_all.sh    # tune and train, then evaluate, then summarize
```

Training jobs ask Slurm for a signal 3 minutes before the time limit. The trainer saves a checkpoint, the job
requeues itself and picks up from there. Use the same node type the Python environment was built on, since compiled
wheels can crash on older CPUs.

## Limitations

- The simulator is synthetic. The numbers are chosen to look like a real network, not fitted to one.
- The linear program uses a point forecast. A scenario-based or chance-constrained version would be a fairer test.
- The constraints are met on average, as a constrained MDP defines them, not in every episode. That is why the
  per-episode rate is reported too.
- The RL hyperparameters are the defaults in `configs/`. I did not search over them.
