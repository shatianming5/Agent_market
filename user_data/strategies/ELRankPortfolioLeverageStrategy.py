from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

def _fallback_stoploss_from_open(
    open_relative_stop: float,
    current_profit: float,
    is_short: bool = False,
    leverage: float = 1.0,
) -> float:
    """Exact Freqtrade ``stoploss_from_open`` math when ``freqtrade`` is not installed."""
    _open_relative_stop = -abs(float(open_relative_stop))
    lev = max(1.0, float(leverage or 1.0))
    if is_short:
        denom = 1.0 - float(current_profit) / lev
        if denom <= 0.0:
            return 1.0
        stoploss = -1.0 + (1.0 - _open_relative_stop / lev) / denom
    else:
        denom = 1.0 + float(current_profit) / lev
        if denom <= 0.0:
            return 1.0
        stoploss = 1.0 - (1.0 + _open_relative_stop / lev) / denom
    return max(float(stoploss * lev), 0.0)


try:
    from freqtrade.strategy import IStrategy, stoploss_from_open
except ModuleNotFoundError:  # Allows direct import/testing in factor-lab-venv without freqtrade installed
    class IStrategy:  # type: ignore[no-redef]
        def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
            self.config: Dict[str, Any] = dict(config or {})

    stoploss_from_open = _fallback_stoploss_from_open  # type: ignore[assignment]


def _inject_project_paths() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "src" / "agent_market").exists():
            sys.path.insert(0, str(parent / "src"))
            sys.path.insert(0, str(parent))
            return parent
    root = here.parents[2]
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))
    return root


PROJECT_ROOT = _inject_project_paths()


def _paths():
    from agent_market import paths as _p
    return _p


def _pair_token(pair: str) -> str:
    raw = str(pair).split(":")[0].replace("/", "_")
    if raw.endswith("_USDT"):
        return f"{raw}_USDT"
    return raw


class ELRankPortfolioLeverageStrategy(IStrategy):
    """Cross-sectional rank portfolio strategy supporting both live candle-by-candle self-evaluation and static signal feathers."""

    timeframe = (os.environ.get("RP_TIMEFRAME") or "4h").strip() or "4h"
    can_short = True
    minimal_roi = {"0": 100.0}
    stoploss = -0.30
    use_custom_stoploss = True
    use_exit_signal = True
    position_adjustment_enable = True
    process_only_new_candles = True
    startup_candle_count: int = (
        1 if (os.environ.get("RP_SIGNAL_MODE") or "auto").strip().lower() == "static" else 240
    )

    _signals_by_pair: Dict[str, DataFrame]
    _signal_dir: Optional[Path] = None
    _live_cache_key: Optional[tuple] = None
    _live_signals_by_pair: Dict[str, DataFrame]
    _live_last_report: Optional[Dict[str, Any]] = None

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        try:
            super().__init__(config or {})
        except TypeError:
            super().__init__()
            if not hasattr(self, "config"):
                self.config = dict(config or {})
        self.reset_signal_cache()
        if self._signal_mode() != "static":
            from agent_market.factor_lab.timeframes import bars_for_hours

            # factor look-back + derived-column warmup, and the 30-day rp_volume_ratio window of the risk columns
            self.startup_candle_count = max(240, self._live_factor_lookback_bars() + 1,
                                            bars_for_hours(24 * 30, str(getattr(self, "timeframe", "4h"))) + 1)
        if self._effective_stop_mode() == "none":
            self.stoploss = -0.99
            self.use_custom_stoploss = False

    def _live_factor_lookback_bars(self) -> int:
        """Longest warmup of the factors live mode evaluates: look-back (DSL windows or a tensor factor's W(f)) plus
        the warmup of the derived columns it reads, which live mode builds from the same candles."""
        from agent_market.factor_lab.live_evaluator import load_live_selected_factors
        from agent_market.factor_lab.rank_portfolio_signals import factor_warmup_bars

        raw_scfg = (self.config or {}).get("factor_lab_shadow") if isinstance(self.config, dict) else None
        scfg: Dict[str, Any] = dict(raw_scfg) if isinstance(raw_scfg, dict) else {}
        try:
            factors, _ = load_live_selected_factors(
                expressions_file=os.environ.get("RP_EXPRESSIONS_FILE") or scfg.get("expressions_file") or None,
                selected_factors_file=os.environ.get("RP_SELECTED_FACTORS_FILE") or scfg.get("selected_factors_file") or None,
                tag=os.environ.get("RP_TAG") or scfg.get("tag") or None,
                max_factors=int(self._env_float("RP_MAX_FACTORS", float(scfg.get("max_factors", 30.0)))),
            )
        except (FileNotFoundError, ValueError):  # no factor file yet: live evaluation reports it per candle
            return 0
        return max((factor_warmup_bars(f.expression) for f in factors), default=0)

    def _effective_stop_mode(self) -> str:
        raw = os.environ.get("RP_STOP_MODE")
        if raw in (None, ""):
            scfg = (self.config or {}).get("factor_lab_shadow") if isinstance(getattr(self, "config", None), dict) else None
            if isinstance(scfg, dict) and scfg.get("stop_mode") is not None:
                raw = str(scfg.get("stop_mode"))
        mode = str(raw or "stateful").strip().lower()
        return mode if mode in {"stateful", "none"} else "stateful"

    @staticmethod
    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name)
        if raw in (None, ""):
            return float(default)
        try:
            return float(raw)
        except Exception:
            return float(default)

    @staticmethod
    def _env_bool(name: str, default: bool = False) -> bool:
        raw = os.environ.get(name)
        if raw in (None, ""):
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _signal_mode() -> str:
        mode = (os.environ.get("RP_SIGNAL_MODE") or "auto").strip().lower()
        return mode if mode in {"auto", "live", "static"} else "auto"

    def reset_signal_cache(self) -> None:
        self._signals_by_pair = {}
        self._signal_dir = None
        self._live_cache_key = None
        self._live_signals_by_pair = {}
        self._live_last_report = None

    def _resolve_signal_dir(self) -> Path:
        if self._signal_dir is not None:
            return self._signal_dir
        env_dir = os.environ.get("RP_SIGNAL_DIR")
        if env_dir:
            path = _paths().resolve_repo_path(env_dir)
            self._signal_dir = path
            return path
        tag = os.environ.get("RP_TAG", "gpt54_purealpha_v2_full1000_fix1")
        path = _paths().artifacts_root() / "rank_portfolio" / tag / "signals"
        if path.exists():
            self._signal_dir = path
            return path
        root = _paths().artifacts_root() / "rank_portfolio"
        candidates = sorted(root.glob("*/signals"), key=lambda p: p.stat().st_mtime, reverse=True) if root.exists() else []
        self._signal_dir = candidates[0] if candidates else path
        return self._signal_dir

    def _load_pair_signals(self, pair: str) -> DataFrame:
        if pair in self._signals_by_pair:
            return self._signals_by_pair[pair]

        signal_dir = self._resolve_signal_dir()
        token = _pair_token(pair)
        candidates = [
            signal_dir / f"{token}.feather",
            signal_dir / f"{token.removesuffix('_USDT')}.feather",
            signal_dir / "all.feather",
        ]
        sig = pd.DataFrame()
        for path in candidates:
            if not path.exists():
                continue
            loaded = pd.read_feather(path)
            loaded["date"] = pd.to_datetime(loaded["date"], utc=True)
            if path.name == "all.feather" and "pair" in loaded.columns:
                base_pair = str(pair).split(":")[0]
                loaded = loaded.loc[loaded["pair"].astype(str) == base_pair]
            sig = loaded
            break
        if sig.empty:
            sig = pd.DataFrame(columns=[
                "date", "rp_score", "rp_rank", "rp_side", "rp_target_weight",
                "rp_leverage", "rp_stop_pct", "rp_kill_mode", "rp_rebalance",
                "rp_exit_long", "rp_exit_short",
            ])
        keep = [
            "date", "rp_score", "rp_score_z", "rp_rank", "rp_side",
            "rp_target_weight", "rp_leverage", "rp_stop_pct", "rp_liq_distance", "rp_kill_mode",
            "rp_rebalance", "rp_exit_long", "rp_exit_short",
        ]
        keep = [col for col in keep if col in sig.columns]
        sig = sig[keep].drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        self._signals_by_pair[pair] = sig
        return sig

    def _collect_dp_ohlcv_panel(self, current_pair: str, current_df: DataFrame) -> Dict[str, DataFrame]:
        base_current = str(current_pair).split(":")[0] if current_pair else ""
        panel: Dict[str, DataFrame] = {}
        dp = getattr(self, "dp", None)
        whitelist: list[str] = []
        if dp is not None and hasattr(dp, "current_whitelist"):
            try:
                whitelist = list(dp.current_whitelist() or [])
            except Exception:
                whitelist = []
        if current_pair and current_pair not in whitelist:
            whitelist.append(current_pair)
        for p in whitelist:
            base_p = str(p).split(":")[0]
            if base_p == base_current and not current_df.empty:
                panel[base_p] = current_df
                continue
            if dp is not None and hasattr(dp, "ohlcv"):
                try:
                    other = dp.ohlcv(p, self.timeframe)
                    if other is not None and not other.empty:
                        panel[base_p] = other
                except Exception:
                    continue
        if base_current and base_current not in panel and not current_df.empty:
            panel[base_current] = current_df
        return panel

    def _evaluate_live_signals_for_pair(self, pair: str, current_df: DataFrame) -> DataFrame:
        from agent_market.factor_lab.live_evaluator import (
            evaluate_live_rank_panel,
            load_live_selected_factors,
        )
        from agent_market.factor_lab.rank_portfolio_models import RISK_PROFILE_AGGRESSIVE, RiskConfig

        panel = self._collect_dp_ohlcv_panel(pair, current_df)
        if not panel:
            return pd.DataFrame()

        raw_scfg = (self.config or {}).get("factor_lab_shadow") if isinstance(self.config, dict) else None
        shadow_cfg: Dict[str, Any] = dict(raw_scfg) if isinstance(raw_scfg, dict) else {}
        shadow_cfg_items = tuple(sorted((str(k), repr(v)) for k, v in shadow_cfg.items()))

        key_items = []
        for p_name in sorted(panel):
            sub = panel[p_name]
            max_ts = pd.to_datetime(sub["date"], utc=True).max()
            key_items.append((p_name, int(len(sub)), int(max_ts.value) if pd.notna(max_ts) else -1))
        rp_env_items = tuple(sorted((k, v) for k, v in os.environ.items() if k.startswith("RP_")))
        brake_env_path = os.environ.get("RP_CONSENSUS_BRAKE_FILE") or str(shadow_cfg.get("consensus_brake_file") or "")
        brake_mtime = -1
        if brake_env_path:
            try:
                bp = _paths().resolve_repo_path(brake_env_path)
                brake_mtime = bp.stat().st_mtime_ns if bp.exists() else -1
            except Exception:
                brake_mtime = -1
        cache_key = (
            self.timeframe,
            rp_env_items,
            shadow_cfg_items,
            brake_mtime,
            tuple(key_items),
        )
        base_pair = str(pair).split(":")[0]
        if self._live_cache_key != cache_key:
            expr_file = os.environ.get("RP_EXPRESSIONS_FILE") or shadow_cfg.get("expressions_file") or None
            sf_file = os.environ.get("RP_SELECTED_FACTORS_FILE") or shadow_cfg.get("selected_factors_file") or None
            tag = os.environ.get("RP_TAG") or shadow_cfg.get("tag") or None
            max_factors_default = float(shadow_cfg.get("max_factors", 30.0))
            max_factors = int(self._env_float("RP_MAX_FACTORS", max_factors_default))
            factors, factor_meta = load_live_selected_factors(
                expressions_file=expr_file,
                selected_factors_file=sf_file,
                tag=tag,
                max_factors=max_factors,
            )
            profile = (
                os.environ.get("RP_RISK_PROFILE")
                or str(shadow_cfg.get("risk_profile") or RISK_PROFILE_AGGRESSIVE)
            ).strip() or RISK_PROFILE_AGGRESSIVE

            def _opt_float(env_key: str, cfg_key: str) -> Optional[float]:
                raw = os.environ.get(env_key)
                if raw not in (None, ""):
                    return float(raw)
                val = shadow_cfg.get(cfg_key)
                return float(val) if val is not None else None

            def _opt_int(env_key: str, cfg_key: str) -> Optional[int]:
                raw = os.environ.get(env_key)
                if raw not in (None, ""):
                    return int(raw)
                val = shadow_cfg.get(cfg_key)
                return int(val) if val is not None else None

            def _opt_str(env_key: str, cfg_key: str) -> Optional[str]:
                raw = os.environ.get(env_key)
                if raw not in (None, ""):
                    return str(raw)
                val = shadow_cfg.get(cfg_key)
                return str(val) if val is not None else None

            def _opt_bool(env_key: str, cfg_key: str) -> Optional[bool]:
                raw = os.environ.get(env_key)
                if raw not in (None, ""):
                    return str(raw).strip().lower() not in {"0", "false", "no", "off"}
                val = shadow_cfg.get(cfg_key)
                return bool(val) if val is not None else None

            has_env_rebal = any(
                os.environ.get(k) not in (None, "")
                for k in ("RP_REBALANCE_BARS", "RP_REBALANCE_MINUTES", "RP_REBALANCE_HOURS")
            )
            if has_env_rebal:
                rebal_bars = (
                    int(os.environ["RP_REBALANCE_BARS"])
                    if os.environ.get("RP_REBALANCE_BARS") not in (None, "")
                    else None
                )
                rebal_min = (
                    int(os.environ["RP_REBALANCE_MINUTES"])
                    if os.environ.get("RP_REBALANCE_MINUTES") not in (None, "")
                    else None
                )
                rebal_hrs = (
                    int(os.environ["RP_REBALANCE_HOURS"])
                    if (
                        rebal_min is None
                        and rebal_bars is None
                        and os.environ.get("RP_REBALANCE_HOURS") not in (None, "")
                    )
                    else None
                )
            else:
                rebal_bars = int(shadow_cfg["rebalance_bars"]) if shadow_cfg.get("rebalance_bars") is not None else None
                rebal_min = int(shadow_cfg["rebalance_minutes"]) if shadow_cfg.get("rebalance_minutes") is not None else None
                rebal_hrs = (
                    int(shadow_cfg["rebalance_hours"])
                    if (rebal_min is None and rebal_bars is None and shadow_cfg.get("rebalance_hours") is not None)
                    else None
                )
            risk_cfg = RiskConfig.from_profile(
                profile,
                timeframe=self.timeframe,
                gross_cap=_opt_float("RP_GROSS_CAP", "gross_cap"),
                net_cap=_opt_float("RP_NET_CAP", "net_cap"),
                top_k=_opt_int("RP_TOP_K", "top_k"),
                single_pair_cap=_opt_float("RP_SINGLE_PAIR_CAP", "single_pair_cap"),
                side_mode=_opt_str("RP_SIDE_MODE", "side_mode"),
                min_abs_score_z=_opt_float("RP_SCORE_THRESHOLD", "score_threshold"),
                hold_score_threshold=_opt_float("RP_HOLD_SCORE_THRESHOLD", "hold_score_threshold"),
                hold_buffer_k=_opt_int("RP_HOLD_BUFFER_K", "hold_buffer_k"),
                stop_mode=_opt_str("RP_STOP_MODE", "stop_mode"),
                rebalance_hours=rebal_hrs,
                rebalance_minutes=rebal_min,
                rebalance_bars=rebal_bars,
                rebalance_anchor=(
                    os.environ.get("RP_REBALANCE_ANCHOR")
                    or str(shadow_cfg.get("rebalance_anchor") or "utc_epoch")
                ).strip() or "utc_epoch",
                risk_per_trade=_opt_float("RP_RISK_PER_TRADE", "risk_per_trade"),
                leverage_cap=_opt_float("RP_MAX_LEVERAGE", "leverage_cap"),
                edge_mode=_opt_str("RP_EDGE_MODE", "edge_mode"),
                edge_lookback_hours=_opt_int("RP_EDGE_LOOKBACK_HOURS", "edge_lookback_hours"),
                edge_min_periods=_opt_int("RP_EDGE_MIN_PERIODS", "edge_min_periods"),
                edge_deadband=_opt_float("RP_EDGE_DEADBAND", "edge_deadband"),
                basis=_opt_str("RP_BASIS", "basis"),
                weighting=_opt_str("RP_WEIGHTING", "weighting"),
                ewma_lambda=_opt_float("RP_EWMA_LAMBDA", "ewma_lambda"),
                horizon_mode=_opt_str("RP_HORIZON_MODE", "horizon_mode"),
                failclosed_policy=_opt_str("RP_FAILCLOSED_POLICY", "failclosed_policy"),
                tau_cg_cgpro_hours=_opt_float("RP_TAU_CG_CGPRO_HOURS", "tau_cg_cgpro_hours"),
                tau_funding_hours=_opt_float("RP_TAU_FUNDING_HOURS", "tau_funding_hours"),
                strict_sidecar_failclosed=_opt_bool("RP_STRICT_SIDECAR_FAILCLOSED", "strict_sidecar_failclosed"),
            )

            trading_start_raw = os.environ.get("RP_TRADING_START") or shadow_cfg.get("trading_start") or None
            if trading_start_raw:
                ts_start = pd.Timestamp(trading_start_raw)
                trading_start = ts_start.tz_localize("UTC") if ts_start.tzinfo is None else ts_start.tz_convert("UTC")
            else:
                trading_start = None

            brake_source: Any = os.environ.get("RP_CONSENSUS_BRAKE_FILE") or shadow_cfg.get("consensus_brake_file") or None
            if brake_source is None:
                l_scale = os.environ.get("RP_CONSENSUS_MAX_NET_LONG_SCALE")
                s_scale = os.environ.get("RP_CONSENSUS_MAX_NET_SHORT_SCALE")
                if l_scale not in (None, "") or s_scale not in (None, ""):
                    brake_source = {
                        "max_net_long_scale": float(l_scale) if l_scale not in (None, "") else 1.0,
                        "max_net_short_scale": float(s_scale) if s_scale not in (None, "") else 1.0,
                    }
            if self._env_bool("RP_LSR_CROWDING_FILTER", False) or bool(shadow_cfg.get("apply_lsr_crowding", False)):
                raise ValueError(
                    "apply_lsr_crowding / RP_LSR_CROWDING_FILTER is permanently disabled for symmetric long/short neutrality"
                )
            signals, eval_report = evaluate_live_rank_panel(
                panel,
                selected_factors=factors,
                risk_cfg=risk_cfg,
                timeframe=self.timeframe,
                trading_start=trading_start,
                cg_dir=os.environ.get("RP_CG_DIR") or shadow_cfg.get("cg_dir") or None,
                cg_pro_dir=os.environ.get("RP_CG_PRO_DIR") or shadow_cfg.get("cg_pro_dir") or None,
                lsr_dir=os.environ.get("RP_LSR_DIR") or shadow_cfg.get("lsr_dir") or None,
                funding_dir=os.environ.get("RP_FUNDING_DIR") or shadow_cfg.get("funding_dir") or None,
                apply_lsr_crowding=False,
                consensus_brake=brake_source,
                strict_sidecar_failclosed=bool(getattr(risk_cfg, "strict_sidecar_failclosed", True)),
            )
            eval_report["factor_source"] = factor_meta
            keep = [
                "date", "rp_score", "rp_score_z", "rp_rank", "rp_side",
                "rp_target_weight", "rp_leverage", "rp_stop_pct", "rp_liq_distance", "rp_kill_mode",
                "rp_rebalance", "rp_failclosed_halt", "rp_exit_long", "rp_exit_short",
            ]
            keep = [c for c in keep if c in signals.columns]
            by_pair: Dict[str, DataFrame] = {}
            for p_key, sub in signals.groupby("pair", sort=False):
                by_pair[str(p_key)] = sub[keep].drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
            self._live_signals_by_pair = by_pair
            self._live_last_report = eval_report
            self._live_cache_key = cache_key
        return self._live_signals_by_pair.get(base_pair, pd.DataFrame())

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        pair = str(metadata.get("pair") or "") if isinstance(metadata, dict) else ""
        df = dataframe.copy()
        df["date"] = pd.to_datetime(df["date"], utc=True)
        mode = self._signal_mode()
        sig = pd.DataFrame()
        if mode in {"static", "auto"}:
            sig = self._load_pair_signals(pair)
        if mode == "live" or (
            mode == "auto"
            and not df.empty
            and (sig.empty or pd.to_datetime(sig["date"], utc=True).max() < df["date"].max())
        ):
            sig = self._evaluate_live_signals_for_pair(pair, df)
        if not sig.empty:
            df = df.merge(sig, on="date", how="left")
        defaults: Dict[str, Any] = {
            "rp_score": 0.0,
            "rp_score_z": 0.0,
            "rp_rank": 0,
            "rp_side": 0,
            "rp_target_weight": 0.0,
            "rp_leverage": 1.0,
            "rp_stop_pct": 0.10,
            "rp_liq_distance": 0.99,
            "rp_kill_mode": "normal",
            "rp_rebalance": False,
            "rp_failclosed_halt": False,
            "rp_exit_long": False,
            "rp_exit_short": False,
        }
        for col, value in defaults.items():
            if col not in df.columns:
                df[col] = value
            elif col == "rp_kill_mode":
                df[col] = df[col].fillna(str(value)).astype(str)
            elif col in {"rp_rebalance", "rp_failclosed_halt", "rp_exit_long", "rp_exit_short"}:
                default_bool = bool(value)
                df[col] = df[col].map(lambda x: bool(x) if pd.notna(x) else default_bool)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(float(value))
        return df

    def _current_signal_row(self, pair: str, current_time: Any) -> Optional[pd.Series]:
        try:
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        except Exception:
            return None
        if df is None or df.empty:
            return None
        ts = pd.Timestamp(current_time)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        dates = pd.to_datetime(df["date"], utc=True)
        rows = df.loc[dates <= ts]
        if rows.empty:
            return None
        return rows.iloc[-1]

    def leverage(
        self,
        pair: str,
        current_time: Any,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs: Any,
    ) -> float:
        row = self._current_signal_row(pair, current_time)
        lev = float(proposed_leverage or 1.0)
        if row is not None:
            lev = float(row.get("rp_leverage", lev) or lev)
        env_cap = self._env_float("RP_MAX_LEVERAGE", float(max_leverage))
        return max(1.0, min(float(lev), float(max_leverage), env_cap))

    def custom_stake_amount(
        self,
        pair: str,
        current_time: Any,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs: Any,
    ) -> float:
        row = self._current_signal_row(pair, current_time)
        if row is None:
            return proposed_stake
        target_weight = abs(float(row.get("rp_target_weight", 0.0) or 0.0))
        lev = max(1.0, float(leverage or row.get("rp_leverage", 1.0) or 1.0))
        try:
            equity = float(self.wallets.get_total_stake_amount())
        except Exception:
            equity = float(self.config.get("dry_run_wallet", max_stake) if hasattr(self, "config") else max_stake)
        stake = equity * target_weight / lev
        if min_stake is not None:
            stake = max(stake, float(min_stake))
        return max(0.0, min(float(stake), float(max_stake)))

    def custom_stoploss(
        self,
        pair: str,
        trade: Any,
        current_time: Any,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs: Any,
    ) -> float:
        if self._effective_stop_mode() == "none":
            return 1.0
        row = self._current_signal_row(pair, current_time)
        stop = float(row.get("rp_stop_pct", 0.10) if row is not None else 0.10)
        stop = max(0.005, min(0.30, stop))
        lev = max(1.0, float(getattr(trade, "leverage", 1.0) or 1.0))
        # Freqtrade custom_stoploss is relative to current_rate and, in
        # futures mode, represents leveraged trade risk. Convert the research
        # engine's entry-relative price stop to a fixed open-relative stop so
        # short trades do not trail down from each candle's low in backtests.
        return stoploss_from_open(
            -min(0.99, stop * lev),
            current_profit,
            is_short=bool(getattr(trade, "is_short", False)),
            leverage=lev,
        )

    def adjust_trade_position(
        self,
        trade: Any,
        current_time: Any,
        current_rate: float,
        current_profit: float,
        min_stake: Optional[float],
        max_stake: float,
        current_entry_rate: float = 0.0,
        current_exit_rate: float = 0.0,
        current_fee_rate: float = 0.0,
        current_profit_abs: Optional[float] = None,
        **kwargs: Any,
    ) -> Optional[float]:
        """Continuous rebalance sizing for same-side holds; returns None on exits or side-flips."""
        pair = str(getattr(trade, "pair", "") or "")
        if not pair:
            return None
        row = self._current_signal_row(pair, current_time)
        if row is None:
            return None
        if not bool(row.get("rp_rebalance", False)):
            return None
        if str(row.get("rp_kill_mode", "normal")) in {"daily_halt", "failclosed_halt"}:
            return None

        target_weight = float(row.get("rp_target_weight", 0.0) or 0.0)
        target_side = 1 if target_weight > 1e-12 else (-1 if target_weight < -1e-12 else 0)
        trade_side = -1 if bool(getattr(trade, "is_short", False)) else 1
        # Cross-zero side-flips & zero-target flattens must exit first via populate_exit_trend before re-entering.
        if target_side == 0 or target_side != trade_side:
            return None

        lev = max(1.0, float(getattr(trade, "leverage", row.get("rp_leverage", 1.0)) or 1.0))
        try:
            equity = float(self.wallets.get_total_stake_amount())
        except Exception:
            equity = float(self.config.get("dry_run_wallet", max_stake) if hasattr(self, "config") else max_stake)
        target_stake = equity * abs(target_weight) / lev
        current_stake = float(getattr(trade, "stake_amount", 0.0) or 0.0)
        delta_stake = target_stake - current_stake
        if abs(delta_stake) <= 1e-6:
            return None
        if min_stake is not None and abs(delta_stake) < float(min_stake):
            return None
        if delta_stake < 0.0 and abs(delta_stake) >= current_stake * (1.0 - 1e-6):
            return None
        if delta_stake > 0.0:
            return float(min(delta_stake, float(max_stake)))
        return float(delta_stake)

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        active = (
            (df["volume"] > 0)
            & (~df["rp_kill_mode"].astype(str).isin(["daily_halt", "failclosed_halt"]))
            & df["rp_rebalance"].astype(bool)
        )
        df.loc[active & (df["rp_side"].astype(float) > 0), ["enter_long", "enter_tag"]] = (1, "rp_long")
        df.loc[active & (df["rp_side"].astype(float) < 0), ["enter_short", "enter_tag"]] = (1, "rp_short")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        active = df["volume"] > 0
        side = df["rp_side"].astype(float)
        exit_long = df["rp_exit_long"].astype(bool) if "rp_exit_long" in df.columns else False
        exit_short = df["rp_exit_short"].astype(bool) if "rp_exit_short" in df.columns else False
        df.loc[active & ((side <= 0) | exit_long), "exit_long"] = 1
        df.loc[active & ((side >= 0) | exit_short), "exit_short"] = 1
        return df
