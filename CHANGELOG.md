# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0]

### Added: the trained policies on real market data (roadmap Phase 6)
- **`REAL_DATA.md`**: the committed policies and the baselines replayed on 30,110 windows of
  2024–2026 Binance futures data and read against a pre-registration. R1: the E1 policies
  on normalised and raw prices, next to their simulator results. R2: E3's policy against a
  volatility-aware optimum, by volatility band. R3: the real order-flow signal, and the E2
  policies on it against a shuffled-signal control. R4: own impact at 0.5× and 2×. Also the
  data against the simulator, the departures from the pre-registration, limits, and how to
  reproduce. Six figures, light and dark.
- **`docs/prereg/real_data_replay.md`**: what is run, how it is measured and how each result
  is read, committed before the test period was scored.
- **`rl_execution/replay/`**, the replay. `sources/binance.py` fetches the public 1-minute
  bars and checks every file against its published SHA-256. `bins.py` and `schema.py` cut
  20-minute bins and report data quality. `forecasts.py` makes causal volatility forecasts
  (chosen by QLIKE on validation) and the order-flow feature. `episodes.py` builds stores of
  windows: normalised or raw prices, mirror pairs, shuffled-signal and shuffled-path
  placebos. `env.py` replays a stored window through the unchanged `ExecutionEnv`.
  `runner.py` (one episode at a time, the reference) and `batched.py` (the GPU path's batched
  environment, on a CPU or a GPU) score policies and baselines. `stats.py`, `report.py` and
  `diagnostics.py` provide intervals that resample calendar days and training seeds, the
  reading rules, the cost decomposition, and the real data against the simulator's.
- **CLI**: `rlx fetch-data`, `rlx build-data`, `rlx replay`, `rlx replay-report`,
  `rlx data-report`.
- **`AlmgrenChrissTV`**: the Almgren-Chriss optimum when the volatility forecast varies within
  the horizon (a tridiagonal solve), equal to `AlmgrenChriss` at constant volatility.
- **`scripts/reproduce_real.py`**: repeats each committed replay from its `meta.json` and
  checks the tables at 1e-3 bps. It identifies the data by its raw files: the binned table
  can differ in the last bit between platforms, and does between the lab machine and the
  laptop.
- **`scripts/lab/run_replay.sh`, `scripts/lab/check_replay.py`**: the whole study on a GPU
  machine (data, a check of the batched engine against the reference on real windows, the
  experiments, the diagnostics, one archive to bring back).
- **`scripts/make_figures.py`** draws the `REAL_DATA.md` figures too (`--only real`), and
  `--compute-tails` derives the shortfall tails they plot (`results/real/is_tails.csv`).
- The results behind `REAL_DATA.md` are committed under `results/real/` (reports, tables and
  metadata, no per-episode tables), with the validation rehearsal and the lab's console log.
- A `data` extra (`pyarrow`), also in `dev` and `requirements.txt`.

### Changed
- `ExecutionEnv.reset` builds its market through a new `_make_market` method, which the
  replay overrides. Nothing else in the environment changed, and every simulator result is
  as before.
- The changelog's former `[Unreleased]` section is now `[0.2.0]`, the version those changes
  were released as.

## [0.2.0]

### Added: results and write-up (roadmap Phase 5)
- **`RESULTS.md`**: E1, E2, E3 and the GPU path, with tables (objective, mean / sd / CVaR95
  of implementation shortfall, effective steps, schedule distance, paired gap to
  Almgren-Chriss with CIs across training seeds), figures in light and dark, the verdicts
  against the pre-registered criteria, the GPU tuning study, and what went wrong in v0.1.
- **The runs and evaluations behind it are committed**: config, weights, provenance and
  validation curve of every reported run (~16 MB, no training logs), and each evaluation's
  report and tables (no per-episode CSVs). `.gitignore` allow-lists them by name; everything
  else under `runs/` and `results/` stays ignored.
- **`scripts/reproduce.py`**: re-runs each committed evaluation from its `meta.json`
  (verifying every weight hash on load), rebuilds both E2 sweeps, and compares the tables
  with the committed ones to 1e-3 bps. `--quick` checks E1 and the tuned VecPPO.
- **`scripts/make_figures.py`**: the `RESULTS.md` figures from the committed tables, plus the
  Almgren-Chriss cost-risk frontier on the E1 test block (`results/frontier/`).
- `rlx report` adds `IS_cvar95` (mean of the worst 5% of implementation shortfall) and writes
  `per_seed.csv`, the per-seed gaps behind each mean and CI.

### Changed
- `meta.json` records run folders relative to the project, so results move between machines
  and checkouts; `rlx report --runs-dir` finds run folders recorded elsewhere.
- `pyproject.toml` names the author, and the unused `tensorboard` dependency is dropped from
  the `rl` extra and `requirements.txt` (nothing logs to TensorBoard; Stable-Baselines3 only
  imports it when asked to).

### Fixed
- `RESULTS.md` said all 21 committed results passed the reproduction check. There are 20:
  the run also re-scored a superseded 4-seed result that exists only locally and was never
  committed (it failed, because more seeds were later trained into its runs folder, and
  `reproduce.py` now refuses such a result up front). All 20 committed results and both E2
  sweeps passed. The message of the commit that added `RESULTS.md` repeats the wrong count.

### Added: the GPU path (roadmap Phase 4)
- **`rl_execution/vec/torch_env.py`**: `BatchedExecutionEnv` steps `N` episodes in
  lockstep as tensor operations on a CPU or a GPU. It has the same book, fills, impact,
  mark-to-market reward and observation as `ExecutionEnv`, and one market per episode, so
  a batch can also cover the domain-randomised family (`sample_randomized_markets`). Paths
  are either drawn in torch (`generate_paths`) or copied from the numpy simulator for given
  seeds (`reference_paths`). Episodes that finish early keep stepping with zero reward, and
  `step` reports which ones were alive. Latency and ambient volume are not modelled.
- **`rl_execution/vec/ppo.py`, `rlx train --agent vecppo`**: a compact PPO on the batched
  env whose defaults mirror the SB3 runs (64-64 tanh, orthogonal init, log-std -1, Adam
  eps 1e-5, linear lr decay, gamma 1, GAE 0.95, clip 0.2, 10 epochs, 256 environments per
  rollout). Checkpoints are selected on the numpy simulator's validation episodes replayed
  in one batch. The trained actor is saved as a plain torch module, loaded by `load_run`
  and scored by `rlx evaluate` on the numpy env.
- **Parity tests** (`tests/test_vec_env.py`). On identical markets: float64 rewards to
  1e-14, objectives to 1e-12, fills and observations exact up to float32 rounding, over
  eight regimes, both sides and both action spaces. Float32 stays within float32
  resolution. Torch-drawn markets match the numpy statistics. Batched validation equals
  `evaluate`, an untrained VecPPO is TWAP, and actors round-trip through a file.
- **`scripts/bench_throughput.py`** and **`scripts/lab/`**: a throughput benchmark, and a
  kit for a GPU lab machine (setup for Linux and Windows, a bring-up check that tests the
  env on the GPU against the reference, the full Phase 4 run, packing results to bring
  back).

- **Tuning study for the lab** (`scripts/lab/run_tuning.sh`, `run_e2_tuned.sh`,
  `pick_config.py`, `configs/`). Four VecPPO configurations for E1 (more steps, or 16× and 64×
  larger batches). Each is scored on a tuning block of validation seeds, disjoint from both
  checkpoint selection and the test block. A rule fixed in advance picks the winner, and only
  the winner is tested. E2 is then redone with it. `QUICK=1` is a few-minute dry run.

### Added: Phase 3 tooling
- `rlx evaluate` writes `schedules.csv`, and the report gains `L1_vs_AC` (distance of the
  mean schedule from Almgren-Chriss).
- The E2 signal-sweep regimes `signal_ic000..200`, and the E3 split `IN_DISTRIBUTION` /
  `HELD_OUT` with `outside_randomized_support()`. Randomised experiments are reported by
  split, with a degradation table.
- `rlx evaluate --jobs N` evaluates regimes in parallel processes, one regime in memory at a
  time. `rlx sweep` reports E2's improvement over AC and `SignalRule` against IC.
- PPO's `lr_end_fraction` lets the linear learning-rate decay stop above zero.

### Fixed
- `rlx evaluate` ran DQN agents in the continuous action space (the saved config keeps
  the CLI default), which scored every DoubleDQN seed exactly like DumpAtStart. Agents now
  declare their action space, and a mismatched environment raises.
- Exact ties (e.g. `SignalRule` with a fitted coefficient of 0 against Almgren-Chriss) were
  reported as significant differences of 1e-12 bps. Below 1e-6 bps they are now ties.

### Changed: training (roadmap Phase 2)
- **Checkpoint selection on validation seeds.** Every `eval_every` env steps (default 100k)
  and once before training, the deterministic policy is scored on `val_episodes` (default
  1,000) episodes from the validation block (seeds from 1,000,000; antithetic pairs for a
  fixed market). The best weights are the ones saved. Each run folder gains `val_curve.csv`,
  and `provenance.json` records the selected step and the untrained, selected and final
  validation objectives. Test seeds (from 2,000,000) stay untouched until `rlx evaluate`.
- **PPO** trains on a `DummyVecEnv` of `n_envs` environments (default 16; ~3x the
  single-env throughput, and faster than subprocess workers for this cheap environment),
  with `gamma = 1`, `log_std_init = -1` (initial action noise ~0.37 around the TWAP pace
  rather than 1.0), a learning rate decaying linearly from 3e-4, and 256 steps per env per
  rollout. Sub-environment seeds are spread `1000` apart per training seed so seeds never
  share episodes.
- **DoubleDQN**: `gamma = 1`, Polyak target updates (`tau = 0.005`) instead of hard copies,
  a 200k buffer, 5k warm-up steps and epsilon annealed over the first 30% of training --
  plus the settings that made it learn at all: a **dueling** head (state value and action
  advantage learned separately), batch 1024, learning rate 5e-5 and one update every 4
  steps. A different trade size moves the objective by a fraction of a bp while each
  target carries tens of bps of price noise, so per-action Q estimates were noisier than
  the gaps between them and the greedy policy flipped; with the earlier settings no
  checkpoint ever beat the untrained network.
- **Rewards are O(1)**: `reward_scale` now defaults to 0.01 (one unit per 100 bps). In raw
  bps the value loss dominated PPO's jointly clipped gradient.
- `RunConfig` gains `n_envs`, `eval_every`, `val_episodes` and `val_base_seed` (replacing
  the unused `eval_episodes` / `eval_base_seed`), and the default budget is 2M steps.
  `rlx train` gains `--n-envs`, `--eval-every` and `--val-episodes`.
- `train_agent` returns a `TrainingResult` (agent, per-episode log with the objective,
  validation curve, selected step); `train_log.csv` records env steps, return and objective.
- **Report**: an `n_degenerate` column counts trained seeds whose policy trades in fewer
  than 5 effective steps, and a "Checkpoint selection" table plus validation-curve figure
  show what each run kept.

### Changed: the problem formulation (roadmap Phase 1)
- **Calibrated market defaults** so impact and price risk trade off: per-step volatility
  0.004 (was 0.02), temporary impact 1.5e-4 (was 1e-5), permanent impact 2e-5 (was 5e-6),
  stationary imbalance scaling on, and `imbalance_alpha` 4.5e-4 for an observed information
  coefficient of ~0.075 (v0.1's signal was ~0.43). Dumping at arrival now costs ~158 bps and
  TWAP ~19 bps with ~104 bps of price risk. `rl_execution.experiments.calibration` and
  `scripts/calibrate.py` measure all of this and solve for the signal strength and risk
  aversion; `tests/test_calibration.py` pins the bands. All regimes and the domain
  randomiser were rebuilt around the new defaults; the randomiser's ranges stop short of the
  `low_vol` / `high_vol` / `thin` / `deep` presets so those can be held out.
- **Reward = the Almgren-Chriss objective, exactly.** Mark-to-market rewards (fill cost
  against the decision-time mid, plus the P&L of the inventory still held, minus
  `lambda * (sigma_t x)^2`) sum to exactly `-(IS + lambda * sum sigma^2 x^2)`, tested to
  1e-8 across price processes, sides and latency. The risk term uses the model volatility
  for the step (the old realised-volatility estimate was zero at reset). Removed the
  double-counted `temp_impact_penalty` and the `unexecuted_penalty` / `force_liquidation`
  flags: the last step always liquidates. `risk_aversion` is now per bps^2 (1.4e-3, giving
  an Almgren-Chriss urgency kappa*T ~2.5) and `reward_scale` defaults to 1 (rewards in bps).
- **Almgren-Chriss uses the reward's own risk aversion** (`ac_risk_aversion`), so in a
  signal-free arithmetic-Brownian market it is the optimum of the agents' objective.
- **TWAP-relative action**: `a in [-1, 1]`, -1 waits, 0 trades at the TWAP pace, +1
  liquidates now; the discrete space is a grid of TWAP multipliers. An untrained PPO policy
  now starts as TWAP instead of "wait, then dump". Baselines go through the same interface
  via `ExecutionEnv.fraction_to_action`.
- **Observation**: 7 O(1) features (inventory, time, price move in sigma units, imbalance,
  volatility ratio, spread, depth against a fixed reference); price move and imbalance are
  signed by side; `prev_action` dropped; the depth feature now distinguishes thin and deep
  markets.
- **Report**: ranks on the objective `J`, compares against Almgren-Chriss by default
  (`--benchmark`, `--metric`), and adds IS tail, effective steps traded and the fitted
  SignalRule coefficient.

### Added
- Null baselines `DumpAtStart`, `WaitThenDump` and `SignalRule` (AC pace tilted by the book
  signal, coefficient fitted per regime on validation seeds via the new `BaseStrategy.fit`).
- `effective_steps` and `objective_bps` episode metrics.

### Fixed
- `_stack_mean` and `schedule_gap` truncated schedules to the shortest episode, so a
  front-loaded policy looked half as far from TWAP as it is; both now zero-pad.

### Changed: lean core

A lean core: fewer moving parts, each one trained and tested properly.

### Removed
- The non-Brownian `legacy` price walk, together with `rng_mode` (independent substreams are
  now the only mode), the always-adverse latency model and the bit-identity tests that pinned
  them. The legacy walk let a strategy's own trades consume the random draws that drove the
  price, so paired comparisons were not true common random numbers.
- A2C, SAC and SB3-DQN; the agents are now PPO and the from-scratch DQN / Double DQN.
- The POV and Random baselines.
- Real-LOB replay (`rl_execution.data`), the multi-agent simulator and the Streamlit dashboard.
- MLflow / W&B tracking, the model registry, Optuna HPO, the multi-seed harness and the
  deflated / probabilistic Sharpe helpers.
- Docker files, issue / PR templates, `CONTRIBUTING.md` and internal planning documents.
- The v0.1 `results/`, `models/` sidecars and `reports/REPORT.md`. They could not be
  regenerated from the repository, and the published PPO row matched a do-nothing policy.

### Changed
- Every price process is Brownian; the default is arithmetic BM (`price_process: abm`), and
  the `sideways` regime and mean-reverting randomised draws use `ou`.
- One command line, `rlx train | evaluate | report`, replaces the five `rlx-*` entry points and
  the wrapper scripts. `train --seeds 0-9` trains several seeds and skips completed ones.
- Runs live in `runs/<experiment>/<Agent>/seed_<k>/` with `config.yaml`, weights,
  `train_log.csv` and `provenance.json`, which now records the weights' SHA-256; `load_run`
  refuses weights that do not match.
- `rlx evaluate` uses a dedicated block of test seeds and supports `--antithetic`; `rlx report`
  takes the training seed as the unit of analysis for confidence intervals and Holm-corrects
  across every comparison.
- Python 3.10+; numpy 2 is allowed; CI runs a single lint, type-check and test job.
- The Windows OpenMP workaround (`KMP_DUPLICATE_LIB_OK`) is only applied on Windows.

### Fixed
- The agent tests now train past `learning_starts`, so the DQN tests run gradient updates.

## [0.1.1]

### Added
- Sandboxed smoke runs: `rlx-experiments` and `rlx-multiseed` gain `--out-dir` / `--models-dir`,
  and `--quick` defaults them to `results/quick/` and `models/quick/` (figures follow the results
  directory), so a tiny-budget smoke run can no longer overwrite published results, models or
  figures. Both directories are gitignored.
- Brownian-motion price dynamics:
  - `rl_execution.envs.brownian`: named RNG **substreams** (`Stream` / `NoiseStreams`, spawned
    from one seed via `SeedSequence`), Wiener increments (`BrownianEngine`), the **Brownian
    bridge** (`bridge_value`, `BrownianEngine.bridge` / `.refine`), Cholesky-correlated normals
    and a choice of ziggurat or **inverse-CDF** normal generation (monotone in the uniform, so
    antithetic pairing is exact and QMC constructions are possible).
  - `rl_execution.envs.processes`: explicit SDEs with **exact** discretisations — arithmetic
    Brownian motion (`abm`), geometric Brownian motion (`gbm`, with the Itô correction the old
    `S*(1+r)` update omitted), Ornstein-Uhlenbeck (`ou`), plus an **exp-OU stochastic
    volatility** producing genuine volatility clustering and a **leverage** correlation
    between the price and volatility Brownians.
  - The whole exogenous market (price, volatility, imbalance, spread, volume, per-level depth)
    is now drawn at `reset()` under a Brownian process, with permanent impact applied as an
    additive overlay. Agent actions can no longer consume randomness that perturbs the market,
    so `compare_strategies` / `paired_is_table` are genuine common random numbers.
  - `latency_model="bridge"` prices a delayed fill on the Brownian bridge between the two
    decision steps (unbiased) instead of the always-adverse folded normal; the deviation is
    now transient in both the synthetic and historical simulators.
  - `evaluate(antithetic=True)` pairs each seed with its `Z -> -Z` twin; `paired_bootstrap_ci`
    and `paired_is_table` gain `block=` so dependent pairs are resampled as blocks.
  - New regimes `abm_ac_optimal`, `gbm_medium`, `clustered_vol`, `leverage`, and
    `schedule_gap` / `schedule_gap_table` to measure how far a learned policy's schedule sits
    from the closed-form Almgren-Chriss trajectory in the regime where it is provably optimal.
  - `imbalance_ou_scaling=True` switches the latent imbalance to the stationary
    `sqrt(1 - phi^2)` innovation; the historical `1 - phi` scaling made the realised factor
    about 2.5x weaker than `imbalance_strength` / `imbalance_alpha` implied.
  - `scripts/brownian_demo.py` plus `plot_brownian_paths`, `plot_return_qq` and `plot_vol_acf`.
  - `MarketConfig` gains `price_process`, `dt`, `rng_mode`, `normal_method`, `vol_process`,
    `vol_persistence`, `leverage_corr`, `imbalance_ou_scaling` and `latency_model`, all
    range-validated. **All default to the legacy behaviour**, which is covered by a
    bit-identity regression test, so existing results and configs are unaffected.
- Statistical & research rigor:
  - `rl_execution.metrics.stats`: percentile **bootstrap CIs**, a **paired** bootstrap that
    preserves common-random-number pairing, Holm / Benjamini-Hochberg multiple-testing
    correction (uses `statsmodels` when present, exact NumPy fallback otherwise) and the
    **deflated / probabilistic Sharpe ratio** (Bailey-López de Prado).
  - `paired_is_table` now also reports the paired-bootstrap CI and a two-sided p-value of
    `vs_<bench>`; new `corrected_significance` Holm-corrects the paired tests across the whole
    regime × strategy grid so a significant regime is not cherry-picked from many tests.
  - `rl_execution.experiments.run_multiseed`: multi-seed train/eval with the **training seed**
    as the unit of analysis — an across-seed bootstrap CI (the headline) plus a within-run
    episode CI — reusing already-trained `{config_hash, seed}` models from the registry instead
    of retraining (optional `joblib` parallelism over seeds).
  - Optuna **hyperparameter optimization** (`optimize`, `make_study`, `search_space`):
    resumable SQLite-backed studies and per-algorithm search spaces, selecting on a validation
    split of seeds/regimes disjoint from the final evaluation.
  - `rlx-experiments` now also writes `results/corrected_significance.csv`; a new `rlx-multiseed`
    CLI produces the across-seed CIs, and `rlx-report` renders the corrected-significance,
    across-seed and statistical-methods sections.
  - `tracking` extra gains `statsmodels`, `optuna` and `joblib`.
- Reproducibility & experiment tracking:
  - A swappable experiment-tracking abstraction (`rl_execution.tracking`) with MLflow-local
    (default, fully offline), Weights & Biases (opt-in, lazy) and Null (CI/tests) backends,
    selected via `get_tracker`.
  - A versioned **model registry** (MLflow local file store) with run lineage — models are
    registered as numbered versions instead of overwriting `models/<agent>.*`.
  - Deterministic global seeding (`set_global_seeds`: python/numpy/torch/cuDNN/SB3), wired
    into training so a single seed reproduces a run.
  - Provenance stamping: every saved model's JSON sidecar now records
    `{git_sha, git_dirty, config_hash, data_hash, lib_versions, seed, python, platform, created_at}`.
  - `RunConfig` — a single serialisable object that fully describes a run, round-tripping to
    YAML (`rlx-train --config run.yaml --seed 3`) with pydantic range validation.
  - `rlx-train` / `rlx-experiments` now seed, log params/metrics/artifacts to the tracker and
    register a model version; new flags `--config`, `--tracker`, `--experiment`,
    `--no-register`, `--save-config`.
  - Optional `tracking` extra: `pip install -e ".[tracking]"` (mlflow, wandb, omegaconf, pydantic).
- Continuous-integration workflow (lint, format check, type check, test matrix, coverage).
- `ruff`, `black`, `mypy` and `pre-commit` configuration with enforced quality gates.
- Console entry points (`rlx-train`, `rlx-evaluate`, `rlx-experiments`, `rlx-report`) backed by
  a new `rl_execution.cli` package; the files under `scripts/` are now thin wrappers with no
  `sys.path` manipulation.
- Containerised workflow via `Dockerfile` and `docker-compose.yml` (CPU).
- Repository hygiene: `LICENSE`, `CONTRIBUTING.md`, `.gitattributes`, `.dockerignore`,
  issue/PR templates.

### Changed
- `MarketConfig` now coerces every field to its declared type at construction and raises
  `ValueError` on junk. A YAML typo such as `imbalance_ou_scaling: false# oops` previously
  reached validation as a truthy *string*, silently switching a setting on for a whole run.
- Replaced the blanket `warnings.filterwarnings("ignore")` in the command-line tools with a
  scoped helper that silences only known third-party warning noise.

## [0.1.0]

### Added
- Initial RL optimal-execution framework: limit-order-book simulator, Gymnasium environment,
  classical baselines (TWAP, VWAP, POV, Random, Almgren-Chriss), from-scratch DQN/DoubleDQN and
  Stable-Baselines3 (PPO/A2C/SAC) agents, a uniform backtesting engine, cross-regime experiment
  runners, execution-quality metrics, visualisation, a Streamlit dashboard and an auto-generated
  research report.
