# RL for Optimal Trade Execution

A compact **reinforcement-learning framework for optimal trade execution**. An agent works a
large parent order over a fixed horizon, choosing at each step how much of the remaining
inventory to sell (or buy) into a simulated limit order book, so as to minimise implementation
shortfall, market impact and inventory risk. It is benchmarked against the classical
strategies used on trading desks, including the closed-form **Almgren-Chriss** optimum.

> **Results (v0.3): [RESULTS.md](RESULTS.md) on the simulator, [REAL_DATA.md](REAL_DATA.md)
> on real market data.** On a recalibrated simulator, with 10 training seeds per
> configuration and 5,000 held-out test episodes:
>
> - With no signal, PPO recovers the closed-form Almgren-Chriss optimum to within
>   **0.09 bps** (95% CI 0.05–0.12) on a 28.9 bps objective after a GPU tuning study
>   (pre-registered 2M-step run: 0.47 bps).
> - With a realistic order-book signal (IC 0.025–0.05), it does **not** beat a two-line rule
>   that uses the same signal; the tuned policy pulls ahead from IC 0.10.
> - Out of its training distribution it loses 5.5 bps against the optimum, mostly at twice
>   the training volatility (and 0.8 bps without that regime and a mean-reverting one where
>   it beats the optimum).
> - A batched GPU copy of the environment runs ~29M steps/s and matches the reference to
>   1e-12.
>
> Replayed through the same environment on 30,110 windows of real 2024–2026 crypto futures
> prices (pre-registered, scored once):
>
> - The tuned policy stays **+0.06 bps** from the Almgren-Chriss optimum (95% CI 0.03–0.10;
>   simulator +0.09), and no policy gains or loses by reacting to real price paths.
> - The order-flow signal the simulator assumes is absent at a 20-minute horizon (IC −0.007
>   against 0.075); the policies trained to use one lose 1.7–4.3 bps.
> - The trader's own market impact is still the simulator's model, bracketed at half and
>   twice its size.
>
> The weights and tables behind every number are committed; `scripts/reproduce.py` and
> `scripts/reproduce_real.py` re-score them. The v0.1 results were withdrawn after an audit
> ([what went wrong](RESULTS.md#what-went-wrong-in-v01-and-how-it-was-found)); see
> [ROADMAP.md](ROADMAP.md) for the plan.

---

## ✨ What's inside

| Area | What's included |
|------|-----------------|
| **Environment** | A **Gymnasium** env over a simulated **limit order book**: depth ladder, spread and imbalance dynamics, convex book-walk slippage, temporary + permanent impact, commissions, optional latency. |
| **Price dynamics** | Explicit **Brownian-motion** processes with exact discretisations: **arithmetic** BM (the Almgren-Chriss world), **geometric** BM, **Ornstein-Uhlenbeck**, plus **exp-OU stochastic volatility** with clustering and a **leverage** correlation. Named RNG substreams, **Brownian-bridge** latency fills and **antithetic** variates. |
| **Calibration** | Impact and price risk genuinely trade off: dumping the order at arrival costs ~158 bps, TWAP ~19 bps with ~104 bps of price risk, and the order-book signal has a realistic information coefficient (~0.075). Pinned by tests; `scripts/calibrate.py` reports it. |
| **Objective** | The Almgren-Chriss mean-variance objective, `J = IS + λ·Σ(σ_t x_t)²` in bps. Mark-to-market rewards sum to exactly `−J`, and the Almgren-Chriss baseline shares the same λ, so with no signal its schedule is the optimum. |
| **Actions** | Relative to TWAP: `a ∈ [−1, 1]`, where −1 waits, 0 trades at the TWAP pace and +1 liquidates now, so an untrained policy starts as TWAP. Discrete agents choose from a grid of TWAP multipliers. |
| **Baselines** | **TWAP**, **VWAP**, **Almgren-Chriss** (closed-form optimum), plus the nulls an agent must beat: **DumpAtStart**, **WaitThenDump** and **SignalRule** (AC pace tilted by the book signal, one coefficient fitted on validation seeds). |
| **RL agents** | **PPO** (Stable-Baselines3) and **DQN / Double DQN** written from scratch in PyTorch. |
| **GPU path** | A **batched PyTorch environment** that steps thousands of episodes at once (CPU or GPU), checked step by step against the reference environment, and a compact **PPO** that trains on it (`rlx train --agent vecppo`). Trained actors are scored on the reference environment like every other run. |
| **Real-data replay** | Binance USD-M 1-minute bars from the public archive (checksummed), cut into 20-minute windows and replayed through the unchanged environment: **real price paths and order flow**, causal volatility forecasts, and the simulator's impact model on top. A batched replay engine for CPU or GPU, intervals that resample calendar days and training seeds, and reading rules fixed in a **pre-registration** before the test period was scored. |
| **Evaluation** | Every strategy runs on the same pre-drawn market paths (**common random numbers**), so comparisons are paired. Bootstrap CIs with the **training seed as the unit of analysis**, and **Holm** correction across all comparisons. |
| **Reproducibility** | Each run folder records its config, git SHA, library versions and the **SHA-256 of its weights**; loading refuses weights that don't match. |

---

## Quickstart

```bash
pip install -e ".[rl,dev]"
```

Train, evaluate on held-out test seeds, and write a report:

```bash
rlx train --agent ppo --seeds 0-9 --regime abm_ac_optimal --experiment e1
```
```bash
rlx evaluate --experiment e1 --episodes 2000 --antithetic
```
```bash
rlx report --experiment e1
```

- `rlx train` writes one folder per seed to `runs/<experiment>/<Agent>/seed_<k>/`. Seeds that
  are already complete are skipped, so an interrupted job can simply be re-launched.
- `rlx evaluate` scores every run of the experiment plus the baselines on a block of test
  seeds that training never sees, and writes `results/<experiment>/` (per-episode CSV, summary,
  figures).
- `rlx report` turns that into `results/<experiment>/REPORT.md`: the objective, the level,
  spread and tail of implementation shortfall, the paired gap to Almgren-Chriss with a 95% CI
  across training seeds, Holm-adjusted p-values, a degenerate-policy count, and which
  checkpoint each run kept.

### How training works

- **Budget and speed.** The default is 2M environment steps per seed. PPO steps 16
  environments in one process (`--n-envs`), at roughly 6–7k steps/s on one CPU core, so
  about five minutes per seed (DoubleDQN, which trains one environment with a gradient
  update every 4 steps, takes ~25 minutes). Subprocess workers are slower here: the
  environment is cheap and inter-process overhead dominates. Run seeds in parallel as
  separate processes instead.
- **Three disjoint seed blocks.** Training draws its own episodes; **validation** seeds start
  at 1,000,000 and are used only to pick checkpoints; **test** seeds start at 2,000,000 and
  are touched only by `rlx evaluate`.
- **Checkpoint selection.** Every `--eval-every` steps (default 100k), and once before
  training, the deterministic policy is scored on `--val-episodes` (default 1,000)
  validation episodes. The weights with the lowest mean objective are the ones saved.
  `val_curve.csv` in each run folder shows the whole curve, including whether training
  improved on the untrained policy at all.
- **Rewards are O(1).** `reward_scale` is 0.01 (one unit per 100 bps); reported numbers use
  the unscaled `objective_bps`.

`rlx train --config run.yaml` accepts a full `RunConfig` in YAML (see `config/default.yaml` for
the market and execution sections); explicit flags override it.

Use the library directly:

```python
from rl_execution.config import ExecutionConfig
from rl_execution.envs import ExecutionEnv
from rl_execution.baselines import TWAP, AlmgrenChriss
from rl_execution.backtest import compare_strategies, paired_is_table
from rl_execution.experiments import get_regime

factory = lambda: ExecutionEnv(get_regime("abm_ac_optimal"), ExecutionConfig(side="sell"))
results = compare_strategies(factory, {"TWAP": TWAP(), "AC": AlmgrenChriss()},
                             n_episodes=400, progress=False, antithetic=True)
print(paired_is_table(results, benchmark="TWAP", block=2))
```

### Real market data

```bash
pip install -e ".[rl,dev,data]"
```
```bash
rlx fetch-data
```
```bash
rlx build-data
```
```bash
rlx replay --experiment e1t_C --split validation --out results/real/try
```
```bash
rlx replay-report --results results/real/try
```

- `rlx fetch-data` downloads the public 1-minute bars (600 monthly files, about 1 GB, every
  checksum verified) into `data/`, which git ignores; `rlx build-data` cuts them into
  20-minute bins and writes a data-quality report.
- `rlx replay` scores committed policies and the baselines on real windows
  (`--engine batched --device cuda` on a GPU), and `rlx replay-report` writes the report with
  the pre-registered reading rules. `rlx data-report` compares real windows with the
  simulator's: tails, clustering, intraday volatility, the order-flow signal's IC.
- The test period (2024 onwards) was scored once, as pre-registered in
  [docs/prereg/](docs/prereg/real_data_replay.md); [REAL_DATA.md](REAL_DATA.md) has the
  results, and `scripts/lab/run_replay.sh` runs the whole study on a GPU machine.

---

## 🧱 Project structure

```
rl_execution/
├── config.py             # MarketConfig / ExecutionConfig / RewardConfig / RunConfig
├── envs/
│   ├── brownian.py       # RNG substreams, Wiener increments, Brownian bridge, antithetics
│   ├── processes.py      # ABM / GBM / OU price processes + exp-OU stochastic volatility
│   ├── lob.py            # order-book snapshot + market-order book walking
│   ├── market.py         # market simulator: pre-drawn exogenous paths + impact overlay
│   └── execution_env.py  # the Gymnasium environment
├── baselines/            # TWAP, VWAP, Almgren-Chriss
├── agents/               # PPO (SB3 wrapper) and DQN / Double DQN (PyTorch)
├── backtest/             # uniform backtesting engine, paired comparisons
├── metrics/              # execution-quality metrics, bootstrap CIs, multiple testing
├── experiments/          # regime presets, domain randomisation, cross-regime runner
├── viz/                  # plotting
├── vec/                  # batched torch env (GPU path) + the PPO that trains on it
├── replay/               # real-data replay: Binance bars → 20-minute bins → forecasts →
│                         #   episode stores; replay env, batched engine, statistics, reports
├── training.py           # training + run folders (config, weights, provenance)
└── cli.py                # rlx train | evaluate | report | sweep | fetch-data | build-data |
                          #     replay | replay-report | data-report
scripts/    calibrate.py, bench_throughput.py, brownian_demo.py,
            reproduce.py (re-score the committed runs), reproduce_real.py (the same for the
            real-data replay), make_figures.py (RESULTS.md and REAL_DATA.md figures)
scripts/lab/  setup, bring-up checks, the Phase 4 run, the tuning study and the real-data
            replay for a GPU machine
config/     default.yaml
runs/, results/  the runs and evaluations behind RESULTS.md (weights, configs, tables);
            results/real/ the replay behind REAL_DATA.md
docs/figures/    RESULTS.md and REAL_DATA.md figures (light and dark)
docs/prereg/     the real-data pre-registration
data/       market data for the replay (git-ignored; `rlx fetch-data`, `rlx build-data`)
tests/      pytest suite
```

---

## 🌊 Brownian price dynamics

`MarketConfig.price_process` selects how the mid-price moves. Each option is an explicit SDE
with an **exact** discretisation:

| Process | SDE | Exact step |
|---|---|---|
| `abm` | `dS = mu S0 dt + sigma S0 dW` | `S + mu S0 dt + sigma S0 sqrt(dt) Z` |
| `gbm` | `dS = mu S dt + sigma S dW` | `S exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)` |
| `ou`  | `dS = kappa (S0 - S) dt + sigma S0 dW` | mean-reverting, stationary variance preserved |

Layered on top: `vol_process="expou"` gives an exponential-OU log-volatility with genuine
**clustering** (so the env's `volatility` feature carries forecast value), `leverage_corr < 0`
makes volatility rise after the price falls, and `latency_steps > 0` prices a delayed fill on
the **Brownian bridge** between the two decision steps.

Two properties matter beyond realism:

* **Common random numbers hold.** The whole exogenous market (price, volatility, imbalance,
  spread, volume, per-level depth) is drawn at `reset()`, and market impact is an additive
  overlay. Nothing an agent does can consume randomness that would move the market, so two
  strategies on one seed face bit-identical markets and paired differences cancel the shared
  price risk.
* **Ground truth for the learner.** Under `abm` with no alpha and linear impact, the
  closed-form **Almgren-Chriss** schedule is provably optimal. The `abm_ac_optimal` regime
  turns "did the agent solve the problem?" into a measurable schedule distance
  (`schedule_gap_table`) rather than another cost comparison.

```bash
python scripts/brownian_demo.py          # paths, QQ-plot, vol clustering, quadratic variation
```

---

## ⚡ Training on a GPU machine

The SB3 and DQN agents use the numpy environment, one episode at a time, so for them a
machine's **CPU cores** matter more than its GPU: run several seeds in parallel, one process
each (`rlx train --seeds 3`, `--seeds 4`, ...; completed seeds are skipped), with
`OMP_NUM_THREADS=1` so they don't fight over threads.

The **GPU path** is `vecppo`: PPO on the batched environment in `rl_execution/vec/`, which
steps every episode of a rollout at once. On a laptop CPU it already runs at ~0.9M
environment steps/s (vs ~5k for the numpy env); on one lab GPU (RTX 4000 Ada) it reached
~29M, and a 5M-step VecPPO run takes ~2 minutes:

```bash
rlx train --agent vecppo --device cuda --seeds 0-9 --timesteps 5000000 --regime abm_ac_optimal --experiment e1_vec
```

Its checkpoints are selected on the numpy simulator's own validation episodes, and
`rlx evaluate` scores it on the numpy environment, so its numbers are directly comparable to
the SB3 runs. `scripts/lab/README.md` is the step-by-step for a lab machine (setup, a
bring-up check, the full Phase 4 run, bringing results back), and
`scripts/bench_throughput.py` measures throughput. A CUDA build of PyTorch is needed:

```bash
nvidia-smi
```
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Pick the `cuXXX` wheel that matches the CUDA version `nvidia-smi` reports.

## 🛠 Troubleshooting

- **`OMP: Error #15: ... libiomp5md.dll already initialized`** (Windows + Anaconda + PyTorch).
  The package sets `KMP_DUPLICATE_LIB_OK=TRUE` on Windows before torch is imported. If you
  import torch *before* `rl_execution`, set that environment variable yourself.

## ⚠️ Interpreting the numbers

The default market's order-book signal is calibrated to a realistic strength (observed
information coefficient ~0.075, per-step R² under 1%). Any edge a learned policy shows is
only as meaningful as that calibration: report improvements together with the signal
strength that produced them, compare against `SignalRule` (the two-line way to use the same
signal), and use `abm_ac_optimal` (no signal) to check that a learner recovers the known
optimum. The simulator is a research tool, not a P&L forecast. On real crypto futures data
the order-flow signal turns out to be absent at the 20-minute horizon
([REAL_DATA.md](REAL_DATA.md)): the E2 results say what a signal of a given strength would
be worth, not that one exists there.

## ✅ Testing

```bash
python -m pytest -q
```

To re-score the committed policies and check the published tables (E1 and the tuned
VecPPO; `--all` for everything):

```bash
python scripts/reproduce.py --quick
```

The real-data results need the market data first (`rlx fetch-data && rlx build-data`);
`--all` re-scores every committed replay, `--device cuda` on a GPU:

```bash
python scripts/reproduce_real.py --quick
```

## 📦 Requirements

Python ≥ 3.10; numpy / pandas / scipy / gymnasium / matplotlib / seaborn, plus `torch` and
`stable-baselines3` for the agents (the `rl` extra) and `pyarrow` for the real-data replay
(the `data` extra). See `requirements.txt`.

## License

MIT.
