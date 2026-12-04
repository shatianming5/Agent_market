from __future__ import annotations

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

    timeframe = "4h"
    can_short = True
    minimal_roi = {"0": 100.0}
    stoploss = -0.99
    use_custom_stoploss = False
    use_exit_signal = True
    position_adjustment_enable = True
    process_only_new_candles = True
    startup_candle_count: int = 240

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
        cfg_tf = (self.config or {}).get("timeframe") if isinstance(getattr(self, "config", None), dict) else None
        scfg = self._shadow_config()
        eff_tf = str(scfg.get("timeframe") or cfg_tf or self.timeframe).strip()
        if eff_tf:
            self.timeframe = eff_tf
        self.reset_signal_cache()
        if self._signal_mode() == "static":
            self.startup_candle_count = 1
        else:
            from agent_market.factor_lab.timeframes import bars_for_hours

            # factor look-back + derived-column warmup, and the 30-day rp_volume_ratio window of the risk columns
            self.startup_candle_count = max(240, self._live_factor_lookback_bars() + 1,
                                            bars_for_hours(24 * 30, str(getattr(self, "timeframe", "4h"))) + 1)

    def _shadow_config(self) -> Dict[str, Any]:
        raw_scfg = (self.config or {}).get("factor_lab_shadow") if isinstance(getattr(self, "config", None), dict) else None
        return dict(raw_scfg) if isinstance(raw_scfg, dict) else {}

    def _live_factor_lookback_bars(self) -> int:
        """Longest warmup of the factors live mode evaluates: look-back (DSL windows or a tensor factor's W(f)) plus
        the warmup of the derived columns it reads, which live mode builds from the same candles."""
        from agent_market.factor_lab.live_evaluator import load_live_selected_factors
        from agent_market.factor_lab.rank_portfolio_signals import factor_warmup_bars

        scfg = self._shadow_config()
        try:
            factors, _ = load_live_selected_factors(
                expressions_file=scfg.get("expressions_file") or None,
                selected_factors_file=scfg.get("selected_factors_file") or None,
                tag=scfg.get("tag") or None,
                max_factors=int(scfg.get("max_factors", 30)),
            )
        except (FileNotFoundError, ValueError):  # no factor file yet: live evaluation reports it per candle
            return 0
        return max((factor_warmup_bars(f.expression) for f in factors), default=0)

    def _signal_mode(self) -> str:
        scfg = self._shadow_config()
        mode = str(scfg.get("signal_mode") or "auto").strip().lower()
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
        scfg = self._shadow_config()
        cfg_dir = scfg.get("signal_dir")
        if cfg_dir:
            path = _paths().resolve_repo_path(str(cfg_dir))
            self._signal_dir = path
            return path
        tag = str(scfg.get("tag") or "").strip()
        if tag:
            path = _paths().artifacts_root() / "rank_portfolio" / tag / "signals"
            if path.exists():
                self._signal_dir = path
                return path
        root = _paths().artifacts_root() / "rank_portfolio"
        candidates = sorted(root.glob("*/signals"), key=lambda p: p.stat().st_mtime, reverse=True) if root.exists() else []
        self._signal_dir = candidates[0] if candidates else (root / (tag or "default") / "signals")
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
                "rp_leverage", "rp_kill_mode", "rp_rebalance",
                "rp_exit_long", "rp_exit_short",
            ])
        keep = [
            "date", "rp_score", "rp_score_z", "rp_rank", "rp_side",
            "rp_target_weight", "rp_leverage", "rp_liq_distance", "rp_kill_mode",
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
        from agent_market.factor_lab.rank_portfolio_models import RISK_PROFILE_UNIFIED, RiskConfig

        panel = self._collect_dp_ohlcv_panel(pair, current_df)
        if not panel:
            return pd.DataFrame()

        shadow_cfg = self._shadow_config()
        shadow_cfg_items = tuple(sorted((str(k), repr(v)) for k, v in shadow_cfg.items()))

        key_items = []
        for p_name in sorted(panel):
            sub = panel[p_name]
            max_ts = pd.to_datetime(sub["date"], utc=True).max()
            key_items.append((p_name, int(len(sub)), int(max_ts.value) if pd.notna(max_ts) else -1))
        brake_cfg_path = str(shadow_cfg.get("consensus_brake_file") or "")
        brake_mtime = -1
        if brake_cfg_path:
            try:
                bp = _paths().resolve_repo_path(brake_cfg_path)
                brake_mtime = bp.stat().st_mtime_ns if bp.exists() else -1
            except Exception:
                brake_mtime = -1
        cache_key = (
            self.timeframe,
            shadow_cfg_items,
            brake_mtime,
            tuple(key_items),
        )
        base_pair = str(pair).split(":")[0]
        if self._live_cache_key != cache_key:
            factors, factor_meta = load_live_selected_factors(
                expressions_file=shadow_cfg.get("expressions_file") or None,
                selected_factors_file=shadow_cfg.get("selected_factors_file") or None,
                tag=shadow_cfg.get("tag") or None,
                max_factors=int(shadow_cfg.get("max_factors", 30)),
            )
            profile = str(shadow_cfg.get("risk_profile") or RISK_PROFILE_UNIFIED).strip() or RISK_PROFILE_UNIFIED

            def _opt_float(cfg_key: str) -> Optional[float]:
                val = shadow_cfg.get(cfg_key)
                return float(val) if val is not None else None

            def _opt_int(cfg_key: str) -> Optional[int]:
                val = shadow_cfg.get(cfg_key)
                return int(val) if val is not None else None

            def _opt_str(cfg_key: str) -> Optional[str]:
                val = shadow_cfg.get(cfg_key)
                return str(val) if val is not None else None

            def _opt_bool(cfg_key: str) -> Optional[bool]:
                val = shadow_cfg.get(cfg_key)
                return bool(val) if val is not None else None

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
                gross_cap=_opt_float("gross_cap"),
                net_cap=_opt_float("net_cap"),
                top_k=_opt_int("top_k"),
                min_pairs_for_top_k=_opt_int("min_pairs_for_top_k"),
                low_pair_top_k=_opt_int("low_pair_top_k"),
                single_pair_cap=_opt_float("single_pair_cap"),
                side_mode=_opt_str("side_mode"),
                min_abs_score_z=_opt_float("score_threshold"),
                hold_score_threshold=_opt_float("hold_score_threshold"),
                hold_buffer_k=_opt_int("hold_buffer_k"),
                rebalance_hours=rebal_hrs,
                rebalance_minutes=rebal_min,
                rebalance_bars=rebal_bars,
                rebalance_anchor=str(shadow_cfg.get("rebalance_anchor") or "utc_epoch").strip() or "utc_epoch",
                leverage_cap=_opt_float("leverage_cap"),
                basis=_opt_str("basis"),
                weighting=_opt_str("weighting"),
                ewma_lambda=_opt_float("ewma_lambda"),
                horizon_mode=_opt_str("horizon_mode"),
                failclosed_policy=_opt_str("failclosed_policy"),
                tau_cg_cgpro_hours=_opt_float("tau_cg_cgpro_hours"),
                tau_funding_hours=_opt_float("tau_funding_hours"),
                strict_sidecar_failclosed=_opt_bool("strict_sidecar_failclosed"),
                exclude_pairs=shadow_cfg.get("exclude_pairs"),
            )

            trading_start_raw = shadow_cfg.get("trading_start") or None
            if trading_start_raw:
                ts_start = pd.Timestamp(trading_start_raw)
                trading_start = ts_start.tz_localize("UTC") if ts_start.tzinfo is None else ts_start.tz_convert("UTC")
            else:
                trading_start = None

            brake_source: Any = shadow_cfg.get("consensus_brake_file") or shadow_cfg.get("consensus_brake") or None
            if bool(shadow_cfg.get("apply_lsr_crowding", False)):
                raise ValueError(
                    "apply_lsr_crowding is permanently disabled for symmetric long/short neutrality"
                )
            signals, eval_report = evaluate_live_rank_panel(
                panel,
                selected_factors=factors,
                risk_cfg=risk_cfg,
                timeframe=self.timeframe,
                trading_start=trading_start,
                cg_dir=shadow_cfg.get("cg_dir") or None,
                cg_pro_dir=shadow_cfg.get("cg_pro_dir") or None,
                lsr_dir=shadow_cfg.get("lsr_dir") or None,
                funding_dir=shadow_cfg.get("funding_dir") or None,
                apply_lsr_crowding=False,
                consensus_brake=brake_source,
                strict_sidecar_failclosed=bool(getattr(risk_cfg, "strict_sidecar_failclosed", True)),
            )
            eval_report["factor_source"] = factor_meta
            keep = [
                "date", "rp_score", "rp_score_z", "rp_rank", "rp_side",
                "rp_target_weight", "rp_leverage", "rp_liq_distance", "rp_kill_mode",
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
        cfg_cap = self._shadow_config().get("leverage_cap")
        cap = min(float(max_leverage), float(cfg_cap)) if cfg_cap is not None else float(max_leverage)
        return max(1.0, min(float(lev), cap))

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
