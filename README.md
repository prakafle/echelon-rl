# echelon-rl: constrained reinforcement learning against optimization baselines for a two-echelon inventory network

A distribution center (DC) buys from a supplier and ships to three stores. Demand is random, has a weekly cycle and
switches between hidden low, normal and busy regimes. Orders take days to arrive. Every day the planner decides how
much to buy and how much to send to each store. It has to keep a 95% fill rate and must not swing its supplier orders
too much from day to day.

The project asks one question. Can a reinforcement learning policy trained with Lagrange multipliers beat tuned
optimization baselines (a rolling-horizon linear program and a forecast-driven base-stock policy) while meeting the
same constraints? And does any advantage survive conditions it never saw in training?

Everything here (simulator, baselines, agents, statistics, Slurm jobs) is in this repository. Every number in the
results section is read from files that the code writes.

## Problem formulation (constrained MDP)

Time is in days, t = 0, ..., T-1 with T = 112 (16 weeks). Stores k = 1, 2, 3.

**State** s_t (34 numbers, all observed by the agent)
- DC stock on hand I0_t and store stock I_kt.
- Supplier orders in transit (L0 = 4 day lead time) and DC-to-store shipments in transit (L1 = 2 days). The
  observation has 8 and 3 slots so the same network can be tested on longer lead times.
- Yesterday's demand and two smoothed, deseasonalized demand levels per store (fast and slow moving averages).
- Yesterday's supplier order, day of week (sin, cos) and t / T.
- The demand regime z_t is **hidden**. The agent only sees its effect through recent demand.

**Action** a_t = (q_t, s_1t, s_2t, s_3t), continuous. q_t is the supplier order and s_kt the shipment to store k.

**Hard constraints**, enforced by projecting every proposed action onto the feasible set (same projection for every
method, `src/echelon/env/projection.py`):
- 0 <= q_t <= min(90, 400 - DC inventory position),
- 0 <= s_kt <= C_k - store inventory position, with C = (120, 90, 60),
- sum_k s_kt <= I0_t (if not, shipments are scaled down in proportion).

**Transition.** Demand D_kt ~ NegativeBinomial with mean mu_k (1 + 0.2 sin(2 pi t / 7)) m(z_t), mu = (20, 14, 8),
m = (0.7, 1.0, 1.5), dispersion r = 10. The regime z_t is a Markov chain that stays put with probability 0.95.
Sales are min(stock, demand). Unmet demand is lost. Orders and shipments arrive after their lead times.

**Reward** (profit, in dollars)
r_t = 10 sales_t - 5 q_t - 0.5 sum_k s_kt - 0.05 I0_t - 0.10 sum_k I_kt, plus leftover stock valued at cost on the
last day (so no policy gains by emptying the shelves at the end).

**Constraint costs**, as long-run averages, with mu_tot = 42 the total base demand
- c1_t = (lost_t - 0.05 demand_t) / mu_tot, need E[mean_t c1_t] <= 0, which is a fill rate of at least 95%.
- c2_t = |q_t - q_{t-1}| / mu_tot, need E[mean_t c2_t] <= 0.20. This limits the bullwhip effect on the supplier.

The problem is max_pi E[sum_t r_t] subject to J_ck(pi) <= d_k. The agents use gamma = 0.99.

## Methods

| Method | Type | What it does |
|---|---|---|
| Myopic | heuristic | Orders yesterday's total demand and ships each store what it sold yesterday. |
| Base-stock (tuned) | heuristic | Echelon base-stock with a demand-level forecast, safety factors (z_store, z_dc) and order smoothing omega. Grid of 448 settings. |
| MPC-LP (tuned) | optimization | Rolling 14-day linear program solved each day with HiGHS. It uses a point forecast inflated by kappa and builds the fill-rate and smoothness budgets in as constraints with penalized slack. It applies the first day and solves again. kappa and the budget share eta are tuned. |
| PPO-Lagrangian | on-policy RL | Gaussian policy, GAE(0.95) for the reward and for each cost, separate value heads. Advantage (A_r - sum lambda_k A_ck)/(1 + sum lambda_k). Projected dual ascent on lambda. |
| SAC-Lagrangian | off-policy RL | Tanh-Gaussian actor, twin reward critics and a cost critic with target networks, automatic entropy temperature, the same dual ascent. |
| PPO, no constraints | ablation | lambda = 0. Shows what the constraints cost and what ignoring them buys. |
| PPO, fixed penalty | ablation | lambda fixed at 1. Shows why learned multipliers are used instead of a hand-set penalty. |

**Fair tuning and selection.** Baselines are tuned on training scenarios (seed dependent). RL checkpoints are chosen on
separate validation scenarios. The same rule is used for both: highest average profit among settings that meet both
constraints on average, otherwise smallest violation. Test scenarios are never used for any choice.

**Evaluation.** Each method has 5 seeds. For RL a seed is a training run. For the baselines it is a separate set of
tuning scenarios. Each seed is evaluated on 200 fixed test episodes per stress test. All methods and seeds see
exactly the same demand paths, so comparisons are paired. Reported numbers:
- mean, std and 95% t-interval of profit across seeds,
- interquartile mean (IQM) with a bootstrap interval, pooled over seeds and episodes,
- CVaR 5% (average of the worst 5% of episodes) for tail risk,
- fill rate, both constraint values, share of seeds meeting the CMDP constraints, share of single episodes that do,
- median decision latency for one network (batch size 1, CPU),
- paired differences with a bootstrap interval, a Wilcoxon signed-rank test and the share of episodes won.

**Stress tests** (`configs/stress_tests.yaml`). Every method is trained or tuned only on the nominal setting.

| Name | Change |
|---|---|
| demand_spike | random 5-day surges at 1.8 times normal demand |
| longer_lead_time | supplier lead time 4 to 6 days, store lead time 2 to 3 |
| high_noise | demand dispersion 10 to 3 (much noisier days) |
| tight_capacity | supplier 90 to 60 units a day, DC 400 to 250 |
| demand_level_up | every regime 25% busier |

## Results

RESULTS_PLACEHOLDER

## Repository layout

```text
configs/                 YAML configs (env, agents, ablations, baselines tuning grids, stress tests, smoke budgets)
src/echelon/env/         CMDP simulator (vectorized numpy), scenario generator, action projection
src/echelon/baselines/   myopic and base-stock heuristics, rolling-horizon LP (scipy HiGHS), grid-search tuning
src/echelon/agents/      PPO-Lagrangian, SAC-Lagrangian, networks, normalizer, Lagrange multipliers
src/echelon/eval/        rollouts, metrics, statistics, stress-test loader, report (tables and figures)
src/echelon/utils/       seeding and thread control, YAML configs, atomic checkpoints, preemption flag, logging
scripts/run_experiment.py   CLI: train, tune, evaluate, summarize, smoke
scripts/slurm/           sbatch scripts (job arrays over seeds, requeue on preemption) and submit_all.sh
tests/                   unit and integration tests (physics, projection feasibility, LP, GAE, duals, resume, CLI)
results/summary/         committed summary tables and figures; raw runs and evaluations are git-ignored
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make lint typecheck test      # ruff, mypy --strict, pytest
make smoke                    # whole pipeline on tiny budgets, about 3 minutes on a laptop
make all                      # full study locally (slow for SAC and the LP; use Slurm)
```

On a Slurm cluster, edit the three variables at the top of `scripts/slurm/env.sh`, then from the repository root

```bash
sbatch scripts/slurm/smoke.sb        # tests and the smoke pipeline on a compute node
bash scripts/slurm/submit_all.sh     # tune + train (job arrays over seeds) -> evaluate -> summarize
SEEDS=0-9 bash scripts/slurm/submit_all.sh   # more seeds
```

Training jobs ask Slurm for a warning signal 3 minutes before the time limit (`--signal=B:USR1@180`). The trainer
saves a checkpoint (written atomically) and exits with code 3. The job then requeues itself and resumes from that
checkpoint. Threads are pinned to the allocated cores (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`), and seeds fix numpy,
torch and the scenario streams.

## Limitations

- The simulator is synthetic. Its parameters are chosen to be realistic in shape, not fitted to any real network.
- The MPC uses a point forecast. A scenario-based (stochastic) program, or chance constraints, would be the natural
  stronger baseline and is not implemented yet.
- Constraints are met on average (the CMDP definition), not in every episode. The per-episode rate is reported
  separately for that reason.
- Agents are trained on CPU. Budgets are 3M environment steps for PPO and 0.5M for SAC. No hyperparameter search
  was run for the agents beyond the defaults in `configs/`.
