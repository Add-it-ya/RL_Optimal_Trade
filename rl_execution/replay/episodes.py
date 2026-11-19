"""Episode stores: market windows in the exact shape the execution environment replays.

An :class:`EpisodeStore` holds, for each split (``validation`` / ``test``), one row of
metadata per window and the stacked exogenous paths of every window: ``mid``, ``sigma``,
``imbalance``, ``spread`` and ``volume`` (and, optionally, the per-level depth noise).
:meth:`EpisodeStore.episode` turns one window into the ``(MarketConfig, MarketPaths)`` pair
that :class:`~rl_execution.replay.env.ReplayExecutionEnv` feeds to the unchanged
environment.

Seeds address windows the way the rest of the repo addresses episodes: window ``w`` of the
validation split answers to seed ``1,000,000 + w`` and window ``w`` of the test split to
``2,000,000 + w``.  So ``evaluate(..., base_seed=..., antithetic=True)`` and every paired
statistic built on it work unchanged.  In a replay the ``antithetic`` twin of a window is its
**mirror image** (:func:`mirror_paths`): the path reflected about its arrival price, which
turns a sell on the real path into a buy on it.

Stores come from two places:

* :meth:`EpisodeStore.from_simulator` harvests the simulator's own paths, so a replay can be
  checked against the native environment (it must reproduce it exactly);
* :meth:`EpisodeStore.build` (real data) turns 20-minute bins of market data into windows.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from rl_execution.cli import TEST_BASE_SEED
from rl_execution.config import ExecutionConfig, MarketConfig
from rl_execution.envs.processes import MarketPaths
from rl_execution.experiments.runner import VALIDATION_BASE_SEED
from rl_execution.replay.schema import column_bytes

#: Splits of a store, in the order their seed blocks come.
SPLIT_NAMES: Tuple[str, ...] = ("validation", "test")
#: First seed of each split's block; window ``w`` answers to ``base + w``.
SPLIT_BASE_SEEDS: Dict[str, int] = {"validation": VALIDATION_BASE_SEED, "test": TEST_BASE_SEED}
#: Width of a seed block (the calibration block starts at 3,000,000).
SEED_BLOCK = 1_000_000
#: Market parameters that may differ from window to window (the rest come from the base).
OVERRIDES: Tuple[str, ...] = ("volatility", "temporary_impact", "permanent_impact")
#: Paths stored for every window; depth noise is optional (absent means a noiseless book).
PATH_ARRAYS: Tuple[str, ...] = ("mid", "sigma", "imbalance", "spread", "volume")
DEPTH_ARRAYS: Tuple[str, ...] = ("depth_bid", "depth_ask")

PathLike = Union[str, Path]


def mirror_paths(paths: MarketPaths) -> MarketPaths:
    """The mirror image of a window: the path reflected about its arrival price.

    ``mid' = 2 mid_0 - mid``, the imbalance negated and the two sides of the book swapped.
    A sell on the mirrored window is then exactly a buy on the original one, so scoring both
    halves of a pair scores the window in both directions and the market's own drift cancels.
    """
    return MarketPaths(
        mid=2.0 * float(paths.mid[0]) - np.asarray(paths.mid, dtype=float),
        sigma=np.array(paths.sigma, dtype=float),
        imbalance=-np.asarray(paths.imbalance, dtype=float),
        spread=np.array(paths.spread, dtype=float),
        volume=np.array(paths.volume, dtype=float),
        depth_bid=np.array(paths.depth_ask, dtype=float),
        depth_ask=np.array(paths.depth_bid, dtype=float),
    )


def split_base_seed(split: str) -> int:
    if split not in SPLIT_BASE_SEEDS:
        raise KeyError(f"Unknown split '{split}'. Expected one of {SPLIT_NAMES}.")
    return SPLIT_BASE_SEEDS[split]


@dataclass
class _Split:
    """One split of a store: window metadata plus the stacked paths."""

    index: pd.DataFrame
    arrays: Dict[str, np.ndarray]

    def __post_init__(self) -> None:
        self.index = self.index.reset_index(drop=True)
        n = len(self.index)
        mid = self.arrays["mid"]
        if mid.ndim != 2 or mid.shape[0] != n:
            raise ValueError(f"mid must have shape (windows={n}, points); got {mid.shape}")
        points = mid.shape[1]
        expected = {
            "sigma": (n, points - 1),
            "imbalance": (n, points),
            "spread": (n, points),
            "volume": (n, points),
        }
        for name, shape in expected.items():
            if self.arrays[name].shape != shape:
                raise ValueError(f"{name} must have shape {shape}; got {self.arrays[name].shape}")
        depth = [name for name in DEPTH_ARRAYS if name in self.arrays]
        if depth and len(depth) != 2:
            raise ValueError("depth_bid and depth_ask must be given together")
        for name in depth:
            shape = self.arrays[name].shape
            if len(shape) != 3 or shape[:2] != (n, points):
                raise ValueError(f"{name} must have shape (windows, points, levels); got {shape}")
        missing = [c for c in OVERRIDES if c not in self.index]
        if missing:
            raise ValueError(f"window index lacks the per-window config columns {missing}")
        # plain arrays for the per-episode lookups (pandas row access is slow)
        self.overrides = self.index[list(OVERRIDES)].to_numpy(dtype=float)

    @property
    def n(self) -> int:
        return len(self.index)

    @property
    def points(self) -> int:
        return int(self.arrays["mid"].shape[1])


class EpisodeStore:
    """Market windows for the replay, per split, plus the base market configuration.

    ``splits`` maps a split name to ``(index, arrays)``: ``index`` has one row per window
    (at least the per-window config columns :data:`OVERRIDES`; real-data stores add the
    symbol, start time, date, forecast and scaling) and ``arrays`` the stacked paths
    ``mid[W, P]``, ``sigma[W, P-1]``, ``imbalance``, ``spread``, ``volume[W, P]`` and, when
    the book carries noise, ``depth_bid`` / ``depth_ask[W, P, levels]``.  A window's config
    is the base config with its own :data:`OVERRIDES`.
    """

    def __init__(
        self,
        base_config: MarketConfig,
        splits: Mapping[str, Tuple[pd.DataFrame, Mapping[str, np.ndarray]]],
        build_args: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.base_config = replace(base_config)
        self.build_args: Dict[str, Any] = dict(build_args or {})
        self._splits: Dict[str, _Split] = {}
        for name, (index, arrays) in splits.items():
            split_base_seed(name)  # validates the name
            self._splits[name] = _Split(
                index=index.copy(),
                arrays={k: np.ascontiguousarray(v, dtype=float) for k, v in arrays.items()},
            )

    # ------------------------------------------------------------------ access
    @property
    def splits(self) -> List[str]:
        return [s for s in SPLIT_NAMES if s in self._splits]

    def n(self, split: str) -> int:
        """Number of windows in ``split`` (0 when the store has no such split)."""
        s = self._splits.get(split)
        return 0 if s is None else s.n

    def frame(self, split: str) -> pd.DataFrame:
        """The window metadata of ``split``, one row per window in window order."""
        return self._get(split).index.copy()

    def arrays(self, split: str) -> Dict[str, np.ndarray]:
        """The stacked paths of ``split`` (read-only views)."""
        out = {}
        for name, arr in self._get(split).arrays.items():
            view = arr.view()
            view.flags.writeable = False
            out[name] = view
        return out

    def locate(self, seed: int) -> Tuple[str, int]:
        """``(split, window)`` that ``seed`` names.  Raises ``IndexError`` outside the store."""
        seed = int(seed)
        for split, base in SPLIT_BASE_SEEDS.items():
            if base <= seed < base + SEED_BLOCK:
                window = seed - base
                if window >= self.n(split):
                    raise IndexError(
                        f"seed {seed:,} names window {window:,} of the {split} split, which has "
                        f"{self.n(split):,} windows"
                    )
                return split, window
        raise IndexError(
            f"seed {seed:,} is in no split's block "
            f"({', '.join(f'{s} {b:,}+' for s, b in SPLIT_BASE_SEEDS.items())})"
        )

    def window_config(self, split: str, window: int) -> MarketConfig:
        s = self._get(split)
        self._check_window(s, split, window)
        volatility, temporary, permanent = (float(v) for v in s.overrides[window])  # OVERRIDES
        return replace(
            self.base_config,
            volatility=volatility,
            temporary_impact=temporary,
            permanent_impact=permanent,
        )

    def episode(
        self, split: str, window: int, mirror: bool = False
    ) -> Tuple[MarketConfig, MarketPaths]:
        """The market configuration and exogenous paths of one window (or its mirror)."""
        s = self._get(split)
        self._check_window(s, split, window)
        a = s.arrays
        if "depth_bid" in a:
            depth_bid, depth_ask = a["depth_bid"][window].copy(), a["depth_ask"][window].copy()
        else:
            depth_bid = np.ones((s.points, int(self.base_config.n_levels)))
            depth_ask = depth_bid.copy()
        paths = MarketPaths(
            mid=a["mid"][window].copy(),
            sigma=a["sigma"][window].copy(),
            imbalance=a["imbalance"][window].copy(),
            spread=a["spread"][window].copy(),
            volume=a["volume"][window].copy(),
            depth_bid=depth_bid,
            depth_ask=depth_ask,
        )
        if mirror:
            paths = mirror_paths(paths)
        return self.window_config(split, window), paths

    def _get(self, split: str) -> _Split:
        if split not in self._splits:
            raise KeyError(f"This store has no '{split}' split (it has {self.splits}).")
        return self._splits[split]

    @staticmethod
    def _check_window(s: _Split, split: str, window: int) -> None:
        if not 0 <= int(window) < s.n:
            raise IndexError(f"window {window} outside the {split} split (0..{s.n - 1})")

    # ------------------------------------------------------------------ construction
    @classmethod
    def build(
        cls,
        bins: pd.DataFrame,
        *,
        spec: Optional[Any] = None,
        splits: Optional[Any] = None,
        mode: str = "normalised",
        liquidity: str = "deep",
        seasonal: bool = False,
        impact_mult: float = 1.0,
        imbalance: str = "flow",
        sigma: str = "flat",
        path: str = "real",
        order_seed: int = 0,
        shuffle_seed: int = 1,
    ) -> "EpisodeStore":
        """Windows of real market data, mapped onto the simulator's units.

        ``mode``: ``"normalised"`` scales each window's moves so its forecast per-step
        volatility is the training value (0.004); ``"raw"`` keeps them, sets the window's
        ``volatility`` to its forecast and scales both impact coefficients with it.
        ``seasonal``: the per-step volatility follows the forecast intraday pattern (only for
        policies trained with a varying volatility input).  ``imbalance``: ``"flow"`` (the
        standardised taker-flow imbalance of the bin that just ended), ``"zero"`` or
        ``"shuffled"`` (another window's flow, same symbol and split).  ``path``: ``"real"``
        or ``"shuffled"`` (a placebo: the window's 19 holding-step bins in a random order, each
        bin's move together with its own flow, so any link across bins is broken and the
        link within a bin kept).

        Every store built from the same bins keeps the same windows in the same order,
        whatever these options, so window ``w`` is the same real window in all of them.
        See :func:`build_windows` for the filters and the exact mapping.
        """
        from rl_execution.replay.bins import Splits, WindowSpec

        return build_windows(
            cls,
            bins,
            spec=spec or WindowSpec(),
            splits=splits or Splits(),
            mode=mode,
            liquidity=liquidity,
            seasonal=seasonal,
            impact_mult=impact_mult,
            imbalance=imbalance,
            sigma=sigma,
            path=path,
            order_seed=order_seed,
            shuffle_seed=shuffle_seed,
        )

    @classmethod
    def from_paths(
        cls,
        base_config: MarketConfig,
        paths: Sequence[MarketPaths],
        split: str = "test",
        index: Optional[pd.DataFrame] = None,
        depth_noise: bool = True,
        build_args: Optional[Mapping[str, Any]] = None,
    ) -> "EpisodeStore":
        """A one-split store from ready-made paths, every window on ``base_config``.

        ``depth_noise=False`` drops the per-level depth noise (a noiseless, symmetric book,
        as in the real-data stores).
        """
        if not paths:
            raise ValueError("no paths given")
        arrays = {name: np.stack([getattr(p, name) for p in paths]) for name in PATH_ARRAYS}
        if depth_noise:
            for name in DEPTH_ARRAYS:
                arrays[name] = np.stack([getattr(p, name) for p in paths])
        frame = index.copy() if index is not None else pd.DataFrame({"window": range(len(paths))})
        for name in OVERRIDES:
            if name not in frame:
                frame[name] = float(getattr(base_config, name))
        return cls(base_config, {split: (frame, arrays)}, build_args=build_args)

    @classmethod
    def from_simulator(
        cls,
        regime: Union[str, MarketConfig],
        seeds: Sequence[int],
        split: str = "test",
        exec_config: Optional[ExecutionConfig] = None,
        depth_noise: bool = True,
    ) -> "EpisodeStore":
        """Harvest the simulator's own exogenous paths for ``seeds`` as windows ``0..n-1``.

        Window ``w`` holds exactly the market the native environment draws for
        ``seeds[w]``, so replaying it must reproduce the native episode to the last bit
        (falsification test F1).  ``regime`` is a regime name or a ``MarketConfig``.
        """
        from rl_execution.envs.execution_env import ExecutionEnv
        from rl_execution.experiments.regimes import get_regime

        name = regime if isinstance(regime, str) else "custom"
        config = get_regime(regime) if isinstance(regime, str) else replace(regime)
        env = ExecutionEnv(config, exec_config or ExecutionConfig())
        harvested: List[MarketPaths] = []
        for seed in seeds:
            env.reset(seed=int(seed))
            assert env.market is not None and env.market.paths is not None
            p = env.market.paths
            harvested.append(
                MarketPaths(*(np.array(getattr(p, k), dtype=float) for k in _PATH_FIELDS))
            )
        index = pd.DataFrame(
            {
                "window": np.arange(len(harvested)),
                "symbol": name,
                "seed": [int(s) for s in seeds],
                # every simulated window is its own cluster
                "date": [f"sim-{w:06d}" for w in range(len(harvested))],
            }
        )
        args = {"source": "simulator", "regime": name, "n_windows": len(harvested)}
        if len(harvested):
            args.update({"first_seed": int(seeds[0]), "last_seed": int(seeds[-1])})
        return cls.from_paths(
            config, harvested, split=split, index=index, depth_noise=depth_noise, build_args=args
        )

    # ------------------------------------------------------------------ persistence
    def save(self, path: PathLike) -> Path:
        """Write ``<path>.npz`` (paths, base config, build arguments) + ``<path>.parquet``."""
        stem = Path(path)
        if stem.suffix in (".npz", ".parquet"):
            stem = stem.with_suffix("")
        stem.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {}
        for split, s in self._splits.items():
            for name, arr in s.arrays.items():
                payload[f"{split}__{name}"] = arr
        meta = {
            "format": 1,
            "base_config": self.base_config.to_dict(),
            "build_args": self.build_args,
            "splits": self.splits,
        }
        payload["__meta__"] = np.array(json.dumps(meta, sort_keys=True, default=_json_default))
        np.savez_compressed(stem.with_suffix(".npz"), **payload)  # type: ignore[arg-type]
        frames = [s.index.assign(split=split) for split, s in self._splits.items()]
        pd.concat(frames, ignore_index=True).to_parquet(stem.with_suffix(".parquet"), index=False)
        return stem.with_suffix(".npz")

    @classmethod
    def load(cls, path: PathLike) -> "EpisodeStore":
        stem = Path(path)
        if stem.suffix in (".npz", ".parquet"):
            stem = stem.with_suffix("")
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
            meta = json.loads(str(data["__meta__"]))
            arrays = {k: np.array(data[k]) for k in data.files if k != "__meta__"}
        frames = pd.read_parquet(stem.with_suffix(".parquet"))
        splits = {}
        for split in meta["splits"]:
            index = frames[frames["split"] == split].drop(columns="split")
            prefix = f"{split}__"
            split_arrays = {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}
            splits[split] = (index.reset_index(drop=True), split_arrays)
        return cls(MarketConfig.from_dict(meta["base_config"]), splits, meta["build_args"])

    def fingerprint(self) -> str:
        """SHA-256 over the base config, the build arguments, every path and every index value.

        Stable across save / load and machines, so a result's ``meta.json`` can name exactly
        which episodes it was scored on.
        """
        h = hashlib.sha256()
        head = {"base_config": self.base_config.to_dict(), "build_args": self.build_args}
        h.update(json.dumps(head, sort_keys=True, default=_json_default).encode("utf-8"))
        for split in self.splits:
            s = self._splits[split]
            h.update(f"|split={split}".encode())
            for name in sorted(s.arrays):
                arr = np.ascontiguousarray(s.arrays[name], dtype="<f8")
                h.update(f"|{name}{arr.shape}".encode())
                h.update(arr.tobytes())
            for col in sorted(s.index.columns):
                h.update(f"|{col}".encode())
                h.update(column_bytes(s.index[col]))
        return h.hexdigest()


_PATH_FIELDS = ("mid", "sigma", "imbalance", "spread", "volume", "depth_bid", "depth_ask")

# --------------------------------------------------------------------------- real-data build
MODES = ("normalised", "raw")
SIGMA_ESTIMATORS = ("flat", "ewma_1d", "ewma_2d", "ewma_4d")
IMBALANCE_VARIANTS = ("flow", "zero", "shuffled")
PATH_VARIANTS = ("real", "shuffled")
#: Version of the real-data build; a cached store built by another version is rebuilt.
#: 2: the path placebo shuffles whole bins (each move with its own flow).
STORE_VERSION = 2
#: The simulator's ambient volume level that real volumes are rescaled to (recorded only).
_VOLUME_LEVEL = 2000.0


def sigma_forecast(bins: pd.DataFrame, name: str) -> pd.Series:
    """The per-bin volatility forecast called ``name`` (see :data:`SIGMA_ESTIMATORS`)."""
    from rl_execution.replay import forecasts as fc
    from rl_execution.replay.schema import BINS_PER_DAY

    if name == "flat":
        return fc.sigma_flat(bins)
    if name in SIGMA_ESTIMATORS:
        return fc.sigma_ewma(bins, float(name[len("ewma_") : -1]) * BINS_PER_DAY)
    raise KeyError(f"Unknown volatility forecast '{name}'. Expected one of {SIGMA_ESTIMATORS}.")


def _donors(symbols: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each row, another row of the same symbol (a random cycle: nobody is its own donor)."""
    donor = np.arange(symbols.size)
    for symbol in dict.fromkeys(symbols):
        rows = np.flatnonzero(symbols == symbol)
        if rows.size < 2:
            continue
        order = rows[rng.permutation(rows.size)]
        donor[order] = np.roll(order, -1)
    return donor


def build_windows(
    cls,
    bins: pd.DataFrame,
    *,
    spec,
    splits,
    mode: str,
    liquidity: str,
    seasonal: bool,
    impact_mult: float,
    imbalance: str,
    sigma: str,
    path: str,
    order_seed: int,
    shuffle_seed: int,
) -> "EpisodeStore":
    """The real-data build behind :meth:`EpisodeStore.build`.

    **Windows.**  Every bin of a symbol at one of ``spec.starts_utc`` starts a candidate
    window of ``P = horizon + 2`` decision points ``t_k = t_0 + k * bin``.  A window is kept
    when the data filters of :func:`~rl_execution.replay.bins.window_data_flags` pass and
    every forecast it needs exists (at least three days of history, a positive volatility
    forecast, a seasonal pattern for its day, flow statistics); the split is the UTC date of
    ``t_0``.  Kept windows are sorted by (symbol, ``t_0``) and then put in the order of a fixed
    random permutation (``order_seed``), so any prefix of a split is a random sample of it.

    **Price.**  With ``rel_k = C(t_k) / C(t_0) - 1`` and the forecast ``s`` (flat) or the RMS
    ``s_ref`` of the per-step forecasts over the holding steps (seasonal):
    ``mid_k = 100 (1 + c rel_k)``, ``c = 0.004 / s_ref`` (normalised) or 1 (raw), floored at a
    tick.  ``sigma_k`` is 0.004 (normalised, flat), ``0.004 s_k / s_ref`` (normalised,
    seasonal) or the forecast itself (raw); the window's ``volatility`` is 0.004 or ``s_ref``.

    **Impact.**  The base book of ``liquidity``; in raw mode both impact coefficients scale
    with ``s_ref / 0.004``; ``impact_mult`` multiplies them in either mode.

    **Imbalance.**  ``clip((q_k - mean) / sd, -1, 1)`` with ``q_k`` the taker-flow imbalance
    of the bin ending at ``t_k`` and the trailing 28-day mean and sd at ``t_0``.
    """
    from rl_execution.replay import forecasts as fc
    from rl_execution.replay.bins import window_data_flags
    from rl_execution.replay.impact import TRAINING_VOLATILITY, replay_base_config
    from rl_execution.replay.schema import BIN_COLUMNS, frame_sha256, validate_bins

    for value, allowed, what in (
        (mode, MODES, "mode"),
        (imbalance, IMBALANCE_VARIANTS, "imbalance"),
        (path, PATH_VARIANTS, "path"),
        (sigma, SIGMA_ESTIMATORS, "sigma"),
    ):
        if value not in allowed:
            raise ValueError(f"{what} must be one of {allowed}, got {value!r}")
    validate_bins(bins, spec.bin_minutes)
    bins = bins.reset_index(drop=True)
    base = replay_base_config(liquidity)
    horizon, points = int(spec.horizon), int(spec.points)
    k_pts, k_steps = np.arange(points), np.arange(points - 1)

    sig = sigma_forecast(bins, sigma).to_numpy(dtype=float)
    seas = fc.seasonal_multiplier(bins).to_numpy(dtype=float)
    flow = fc.flow_imbalance(bins)
    flow_mean, flow_sd = (s.to_numpy(dtype=float) for s in fc.trailing_stats(bins, flow))
    q = flow.to_numpy(dtype=float)
    vol = bins["volume"].to_numpy(dtype=float)
    vol_mean = (
        bins["volume"]
        .groupby(bins["symbol"], sort=False)
        .transform(
            lambda x: x.rolling(fc.FLOW_LOOKBACK, min_periods=fc.MIN_HISTORY_BINS).mean().shift(1)
        )
        .to_numpy(dtype=float)
    )
    price = bins["price"].to_numpy(dtype=float)
    quote = bins["quote_volume"].to_numpy(dtype=float)

    candidates = []
    for _, grp in bins.groupby("symbol", sort=False):
        rows = grp.index.to_numpy()
        if rows.size > 1 and not np.all(np.diff(rows) == 1):
            raise ValueError("each symbol's bins must be one contiguous block in time order")
        flags = window_data_flags(grp, spec)
        flags["pos0"] = rows[flags["j0"].to_numpy()]
        candidates.append(flags)
    cand = pd.concat(candidates, ignore_index=True)
    cand["split"] = splits.of(cand["t0"]).to_numpy()
    p0 = cand["pos0"].to_numpy()
    with np.errstate(invalid="ignore"):
        forecast_ok = (
            np.isfinite(sig[p0])
            & (sig[p0] > 0)
            & np.isfinite(seas[p0[:, None] + k_steps]).all(axis=1)
            & np.isfinite(flow_mean[p0])
            & (flow_sd[p0] > 0)
            & np.isfinite(q[p0[:, None] + k_pts]).all(axis=1)
            & (vol_mean[p0] > 0)
        )
    cand["no_forecast"] = cand["data_ok"].to_numpy() & ~forecast_ok
    cand["kept"] = cand["data_ok"].to_numpy() & forecast_ok

    counts: Dict[str, Dict[str, int]] = {}
    out: Dict[str, Tuple[pd.DataFrame, Dict[str, np.ndarray]]] = {}
    for split in SPLIT_NAMES:
        c = cand[cand["split"] == split]
        counts[split] = {
            "candidates": int(len(c)),
            "missing_price": int(c["missing_price"].sum()),
            "missing_minutes": int(c["missing_minutes"].sum()),
            "zero_volume": int(c["zero_volume"].sum()),
            "dropped_data": int((~c["data_ok"]).sum()),
            "no_forecast": int(c["no_forecast"].sum()),
            "kept": int(c["kept"].sum()),
        }
        kept = c[c["kept"]].sort_values(["symbol", "t0"], kind="stable").reset_index(drop=True)
        if kept.empty:
            continue
        w0 = kept["pos0"].to_numpy()
        n = w0.size
        close = price[w0[:, None] + k_pts]
        rel = close / close[:, :1] - 1.0
        perms = None
        if path == "shuffled":  # placebo: the window's bins in a random order
            rng = np.random.default_rng([shuffle_seed, 1])
            perms = np.stack([rng.permutation(horizon - 1) for _ in range(n)])
            inc = np.diff(rel, axis=1)
            inc[:, : horizon - 1] = np.take_along_axis(inc[:, : horizon - 1], perms, axis=1)
            rel = np.concatenate([np.zeros((n, 1)), np.cumsum(inc, axis=1)], axis=1)
        s_steps = np.tile(sig[w0][:, None], (1, points - 1))
        if seasonal:
            s_steps = s_steps * np.sqrt(seas[w0[:, None] + k_steps])
            s_ref = np.sqrt(np.mean(s_steps[:, : horizon - 1] ** 2, axis=1))
        else:
            s_ref = sig[w0]
        if mode == "normalised":
            scale_c = TRAINING_VOLATILITY / s_ref
            volatility = np.full(n, TRAINING_VOLATILITY)
            sigma_path = TRAINING_VOLATILITY * (s_steps / s_ref[:, None])
            impact_scale = np.full(n, float(impact_mult))
        else:
            scale_c = np.ones(n)
            volatility = s_ref
            sigma_path = s_steps
            impact_scale = float(impact_mult) * s_ref / TRAINING_VOLATILITY
        mid = np.maximum(100.0 * (1.0 + scale_c[:, None] * rel), float(base.tick_size))

        z = (q[w0[:, None] + k_pts] - flow_mean[w0][:, None]) / flow_sd[w0][:, None]
        imb = np.clip(z, -1.0, 1.0)
        if perms is not None:
            # a bin's flow travels with its own move (the flow seen at t_{k+1} is that of the
            # bin [t_k, t_{k+1})); shuffling the moves alone would carry that same-bin link
            # into the future and manufacture a signal the real path does not have
            imb[:, 1:horizon] = np.take_along_axis(imb[:, 1:horizon], perms, axis=1)
        if imbalance == "zero":
            imb = np.zeros_like(imb)
        elif imbalance == "shuffled":
            donor = _donors(kept["symbol"].to_numpy(), np.random.default_rng([shuffle_seed, 0]))
            imb = imb[donor]

        index = pd.DataFrame(
            {
                "symbol": kept["symbol"].to_numpy(),
                "t0": kept["t0"],
                "date": kept["t0"].dt.strftime("%Y-%m-%d"),
                "start_bin": bins["bin_of_day"].to_numpy()[w0],
                "arrival_price": close[:, 0],
                "sigma_hat": sig[w0],
                "sigma_ref": s_ref,
                "scale_c": scale_c,
                "impact_scale": impact_scale,
                "volatility": volatility,
                "temporary_impact": float(base.temporary_impact) * impact_scale,
                "permanent_impact": float(base.permanent_impact) * impact_scale,
                "flow_mean": flow_mean[w0],
                "flow_sd": flow_sd[w0],
                "window_value": quote[w0[:, None] + np.arange(horizon)].sum(axis=1),
            }
        )
        arrays = {
            "mid": mid,
            "sigma": sigma_path,
            "imbalance": imb,
            "spread": np.full((n, points), float(base.base_spread)),
            "volume": _VOLUME_LEVEL * vol[w0[:, None] + k_pts] / vol_mean[w0][:, None],
        }
        perm = np.random.default_rng(order_seed).permutation(n)
        index = index.iloc[perm].reset_index(drop=True)
        index.insert(0, "window", np.arange(n))
        out[split] = (index, {k: v[perm] for k, v in arrays.items()})

    build_args = {
        "source": "bins",
        "version": STORE_VERSION,
        "bins_sha256": frame_sha256(bins[list(BIN_COLUMNS)]),
        "mode": mode,
        "liquidity": liquidity,
        "seasonal": bool(seasonal),
        "impact_mult": float(impact_mult),
        "imbalance": imbalance,
        "sigma": sigma,
        "path": path,
        "order_seed": int(order_seed),
        "shuffle_seed": int(shuffle_seed),
        "spec": {
            "horizon": horizon,
            "bin_minutes": int(spec.bin_minutes),
            "starts_utc": list(spec.starts_utc),
        },
        "splits": {"validation": list(splits.validation), "test": list(splits.test)},
        "counts": counts,
    }
    return cls(base, out, build_args)


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if isinstance(o, (tuple, set)):
        return list(o)
    raise TypeError(f"Object of type {type(o)} is not JSON serialisable")
