"""Zero-key dry_run=true shadow trading book and backtest dollar reconciler.

Drives ``ELRankPortfolioLeverageStrategy`` strictly candle-by-candle (each bar ``T`` sees
only closed candles ``<= T``) under a hard zero-exchange-credential ``dry_run=true`` safety
gate, records virtual ``$10,000`` account equity/orders, and reconciles the shadow ledger
against an independent full-window batch ``factor_pnl.simulate_dollar_ledger`` backtest.
"""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from agent_market import paths as repo_paths
from agent_market.freqtrade_preflight import assert_raw_ohlcv

from . import consensus_overlay, data as data_mod
from .coinglass_client import CoinglassClient
from .coinglass_history import download_coinglass_history, download_coinglass_pro_history
from .factor_pnl import simulate_dollar_ledger
from .live_evaluator import (
    evaluate_live_rank_panel,
    load_live_selected_factors,
)
from .lsr_collector import collect_lsr_batch_snapshot
from .paths import FUNDING_DIR
from .rank_portfolio_models import (
    RISK_PROFILE_UNIFIED,
    RiskConfig,
    _normalize_pair,
    snap_funding_timestamp,
)
from .rank_portfolio_signals import _market_data_path
from .timeframes import normalize_timeframe

DEFAULT_SHADOW_CONFIG = "user_data/config_okx_futures_shadow_dryrun.json"
_FORBIDDEN_EXCHANGE_CRED_KEYS: tuple[str, ...] = (
    "key",
    "secret",
    "password",
    "apiKey",
    "api_key",
    "privateKey",
    "private_key",
    "uid",
    "walletAddress",
)
_FORBIDDEN_ENV_CRED_VARS: tuple[str, ...] = (
    "FREQTRADE__EXCHANGE__KEY",
    "FREQTRADE__EXCHANGE__SECRET",
    "FREQTRADE__EXCHANGE__PASSWORD",
    "FREQTRADE__EXCHANGE__API_KEY",
    "FREQTRADE__EXCHANGE__APIKEY",
    "FREQTRADE__EXCHANGE__PRIVATE_KEY",
    "FREQTRADE__EXCHANGE__UID",
)


class ShadowSafetyError(RuntimeError):
    """Raised when a shadow or trade run violates dry_run=true or zero-exchange-key rules."""


def assert_zero_key_dry_run_config(
    config_paths: str | Path | Sequence[str | Path],
    *,
    cli_args: Optional[Sequence[str]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Fail-closed check: require ``dry_run is True`` and zero exchange API credentials."""
    env = os.environ if environ is None else environ
    args_list = list(cli_args or ())
    for bad_flag in ("--live", "--no-dry-run", "--dry-run=false", "--dry-run=0"):
        if bad_flag in args_list:
            raise ShadowSafetyError(f"refusing non-dry-run CLI flag: {bad_flag}")

    env_dry = str(env.get("FREQTRADE__DRY_RUN", "")).strip().lower()
    if env_dry and env_dry not in {"true", "1"}:
        raise ShadowSafetyError(f"refusing FREQTRADE__DRY_RUN={env_dry!r}; shadow trading requires dry_run=true")

    for env_key in _FORBIDDEN_ENV_CRED_VARS:
        if str(env.get(env_key, "")).strip():
            raise ShadowSafetyError(f"refusing non-empty exchange credential env var: {env_key}")

    raw_list = [config_paths] if isinstance(config_paths, (str, Path)) else list(config_paths)
    if not raw_list:
        raise ShadowSafetyError("at least one Freqtrade config JSON is required to verify dry_run=true")

    merged: Dict[str, Any] = {}
    exchange_merged: Dict[str, Any] = {}
    for raw in raw_list:
        cfg_path = repo_paths.resolve_repo_path(str(raw))
        if not cfg_path.exists() and not Path(raw).is_absolute():
            fallback = (repo_paths.REPO_ROOT / str(raw)).resolve()
            if fallback.exists():
                cfg_path = fallback
        if not cfg_path.exists():
            raise FileNotFoundError(f"shadow config not found: {cfg_path}")
        payload = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, Mapping):
            raise ShadowSafetyError(f"invalid JSON object in {cfg_path}")
        merged.update(payload)
        if isinstance(payload.get("exchange"), Mapping):
            exchange_merged.update(payload["exchange"])
    merged["exchange"] = exchange_merged

    if merged.get("dry_run") is not True:
        raise ShadowSafetyError(
            f"refusing config with dry_run={merged.get('dry_run')!r}; shadow trading requires boolean dry_run=true"
        )
    for cred_key in _FORBIDDEN_EXCHANGE_CRED_KEYS:
        val = exchange_merged.get(cred_key)
        if val is not None and str(val).strip() != "":
            raise ShadowSafetyError(
                f"refusing config with non-empty exchange.{cred_key}; shadow trading forbids exchange API keys"
            )
    return merged


@contextmanager
def _scoped_env(overrides: Mapping[str, Optional[str]]) -> Iterator[None]:
    saved: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


class _ShadowDataProvider:
    """Minimal Freqtrade DataProvider shim over closed OHLCV slices."""

    def __init__(self, ohlcv_by_pair: Mapping[str, pd.DataFrame], timeframe: str) -> None:
        self._timeframe = timeframe
        self._whitelist = [f"{_normalize_pair(p)}:USDT" for p in ohlcv_by_pair]
        self._ohlcv = {_normalize_pair(p): df.copy() for p, df in ohlcv_by_pair.items()}
        self._analyzed: Dict[str, pd.DataFrame] = {}

    def current_whitelist(self) -> List[str]:
        return list(self._whitelist)

    def ohlcv(self, pair: str, timeframe: Optional[str] = None, **_: Any) -> pd.DataFrame:
        return self._ohlcv.get(_normalize_pair(pair), pd.DataFrame()).copy()

    def set_analyzed(self, pair: str, df: pd.DataFrame) -> None:
        self._analyzed[_normalize_pair(pair)] = df

    def get_analyzed_dataframe(self, pair: str, timeframe: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[datetime]]:
        df = self._analyzed.get(_normalize_pair(pair), pd.DataFrame())
        return df, None


class _ShadowWallets:
    def __init__(self, equity_usd: float) -> None:
        self._equity_usd = float(equity_usd)

    def get_total_stake_amount(self) -> float:
        return self._equity_usd


_STRATEGY_CLS_CACHE: Optional[Any] = None


def _load_strategy_class() -> Any:
    global _STRATEGY_CLS_CACHE
    if _STRATEGY_CLS_CACHE is not None:
        return _STRATEGY_CLS_CACHE
    strat_path = Path(__file__).resolve().parents[3] / "user_data" / "strategies" / "ELRankPortfolioLeverageStrategy.py"
    spec = importlib.util.spec_from_file_location("agent_market_el_rank_strategy", strat_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load strategy from {strat_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _STRATEGY_CLS_CACHE = module.ELRankPortfolioLeverageStrategy
    return _STRATEGY_CLS_CACHE


def _shadow_dir(shadow_id: str, shadow_root: Optional[str | Path] = None) -> Path:
    base = Path(shadow_root) if shadow_root is not None else (repo_paths.artifacts_root() / "factor_lab" / "shadow")
    out = base / str(shadow_id)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _load_raw_ohlcv_panel(
    pairs: Sequence[str],
    *,
    venue: str,
    timeframe: str,
    data_dir: Optional[Path] = None,
    as_of: Optional[pd.Timestamp] = None,
) -> Dict[str, pd.DataFrame]:
    tf = normalize_timeframe(timeframe)
    panel: Dict[str, pd.DataFrame] = {}
    missing: List[str] = []
    for raw_pair in pairs:
        norm_pair = _normalize_pair(raw_pair)
        path = _market_data_path(norm_pair, timeframe=tf, data_venue=venue, data_dir=data_dir)
        if not path.exists():
            missing.append(str(path))
            continue
        df = pd.read_feather(path)
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.as_unit("ns")
        df = df[["date", "open", "high", "low", "close", "volume"]].drop_duplicates("date", keep="last").sort_values("date")
        if as_of is not None:
            df = df.loc[df["date"] <= as_of]
        df = df.reset_index(drop=True)
        if not df.empty:
            panel[norm_pair] = df
    if not panel:
        raise FileNotFoundError(f"no {venue} {tf} raw OHLCV feathers found; missing={missing[:8]}")
    return panel


def _load_shadow_funding_panel(
    pairs: Sequence[str],
    *,
    funding_dir: Optional[str | Path] = None,
) -> Dict[Tuple[str, pd.Timestamp], float]:
    """Load 8h funding rates honoring ``funding_dir`` or ``AGENT_MARKET_USER_DATA_ROOT``."""
    f_root = Path(funding_dir) if funding_dir is not None else (repo_paths.user_data_root() / "data" / "funding")
    if not f_root.exists() and funding_dir is None:
        f_root = FUNDING_DIR
    panel: Dict[Tuple[str, pd.Timestamp], float] = {}
    for raw_pair in pairs:
        norm = _normalize_pair(raw_pair).upper().replace(" ", "")
        sym = norm.split("/")[0]
        pf = f_root / f"{sym}_USDT-funding.feather"
        if not pf.exists():
            continue
        try:
            df = pd.read_feather(pf)
            df["date"] = pd.to_datetime(df["date"], utc=True)
            for ts, rate in zip(df["date"], df["funding_rate"]):
                panel[(norm, snap_funding_timestamp(ts))] = float(rate)
        except Exception:
            continue
    return panel


def _resolve_venue_data_dir(cfg: Mapping[str, Any], venue: str, data_dir_override: Optional[str | Path]) -> Optional[Path]:
    if data_dir_override is not None:
        return repo_paths.resolve_repo_path(str(data_dir_override))
    raw_datadir = str(cfg.get("datadir") or "").strip()
    if not raw_datadir:
        return None
    dd = repo_paths.resolve_repo_path(raw_datadir)
    fut_sub = dd / "futures"
    if venue in {"okx", "bybit", "binance"} and fut_sub.exists():
        return fut_sub
    return dd


def _collect_okx_bbo_telemetry(
    pairs: Sequence[str],
    cfg_payload: Mapping[str, Any],
    *,
    venue: str,
    fetch_live: bool = False,
) -> Dict[str, Any]:
    """G4 execution pricing / OKX BBO spread & depth telemetry (network-free unless fetch_live=True)."""
    entry_p = cfg_payload.get("entry_pricing") if isinstance(cfg_payload.get("entry_pricing"), Mapping) else {}
    exit_p = cfg_payload.get("exit_pricing") if isinstance(cfg_payload.get("exit_pricing"), Mapping) else {}
    use_ob = bool(entry_p.get("use_order_book", False))
    entry_side = str(entry_p.get("price_side", "other") or "other")
    exit_side = str(exit_p.get("price_side", "other") or "other")
    maker_mode = use_ob and entry_side == "same" and exit_side == "same"
    pricing_mode = "maker_bbo" if maker_mode else "taker_cross"
    assumed_cost_bps = 2.5 if maker_mode else 7.0

    by_pair: Dict[str, Dict[str, Any]] = {}
    source = "offline_fallback"
    if fetch_live and venue == "okx":
        try:
            resp = requests.get(
                "https://www.okx.com/api/v5/market/tickers",
                params={"instType": "SWAP"},
                timeout=5,
            )
            if resp.status_code == 200:
                raw_items = (resp.json() or {}).get("data") or []
                ticker_map = {str(it.get("instId") or ""): it for it in raw_items if isinstance(it, Mapping)}
                source = "okx_public_tickers"
                for p in pairs:
                    norm = _normalize_pair(p)
                    inst_id = f"{norm.split('/')[0]}-USDT-SWAP"
                    it = ticker_map.get(inst_id)
                    if it:
                        bid = float(it.get("bidPx") or 0.0)
                        ask = float(it.get("askPx") or 0.0)
                        bid_sz = float(it.get("bidSz") or 0.0)
                        ask_sz = float(it.get("askSz") or 0.0)
                        mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else 0.0
                        spread_bps = ((ask - bid) / mid * 10000.0) if mid > 0 else None
                        by_pair[norm] = {
                            "source": source,
                            "inst_id": inst_id,
                            "bid_px": bid,
                            "ask_px": ask,
                            "bid_sz": bid_sz,
                            "ask_sz": ask_sz,
                            "spread_bps": round(spread_bps, 4) if spread_bps is not None else None,
                            "bid_depth_usd": round(bid * bid_sz, 2),
                            "ask_depth_usd": round(ask * ask_sz, 2),
                            "pricing_mode": pricing_mode,
                            "assumed_cost_bps": assumed_cost_bps,
                        }
        except Exception:
            source = "offline_fallback"

    for p in pairs:
        norm = _normalize_pair(p)
        if norm not in by_pair:
            by_pair[norm] = {
                "source": "offline_fallback",
                "pricing_mode": pricing_mode,
                "use_order_book": use_ob,
                "entry_price_side": entry_side,
                "exit_price_side": exit_side,
                "spread_bps": None,
                "bid_depth_usd": None,
                "ask_depth_usd": None,
                "assumed_cost_bps": assumed_cost_bps,
            }

    spreads = [v["spread_bps"] for v in by_pair.values() if v.get("spread_bps") is not None]
    return {
        "source": source,
        "pricing_mode": pricing_mode,
        "use_order_book": use_ob,
        "entry_price_side": entry_side,
        "exit_price_side": exit_side,
        "assumed_cost_bps": assumed_cost_bps,
        "median_spread_bps": round(float(np.median(spreads)), 4) if spreads else None,
        "by_pair": by_pair,
    }


def run_shadow_step(
    *,
    shadow_id: str = "okx_4h_shadow",
    ft_config: str | Path = DEFAULT_SHADOW_CONFIG,
    expressions_file: Optional[str | Path] = None,
    selected_factors_file: Optional[str | Path] = None,
    tag: Optional[str] = None,
    max_factors: int = 30,
    timeframe: Optional[str] = None,
    pairs: Optional[Sequence[str] | str] = None,
    data_dir: Optional[str | Path] = None,
    cg_dir: Optional[str | Path] = None,
    cg_pro_dir: Optional[str | Path] = None,
    lsr_dir: Optional[str | Path] = None,
    funding_dir: Optional[str | Path] = None,
    trading_start: Optional[str] = None,
    as_of: Optional[str] = None,
    max_new_bars: Optional[int] = None,
    reset: bool = False,
    refresh_ohlcv: bool = False,
    refresh_funding: bool = False,
    refresh_cg: bool = False,
    refresh_cg_pro: bool = False,
    refresh_lsr: bool = False,
    refresh_consensus_brake: bool = False,
    consensus_symbols: Optional[str] = None,
    consensus_anchor_symbol: Optional[str] = None,
    apply_lsr_crowding: Optional[bool] = None,
    lsr_crowding_damp: Optional[float] = None,
    consensus_brake_file: Optional[str | Path] = None,
    capital_usd: Optional[float] = None,
    min_notional_usd: float = 10.0,
    risk_profile: str = RISK_PROFILE_UNIFIED,
    rebalance_hours: Optional[int] = None,
    rebalance_anchor: Optional[str] = None,
    side_mode: Optional[str] = None,
    top_k: Optional[int] = None,
    gross_cap: Optional[float] = None,
    net_cap: Optional[float] = None,
    single_pair_cap: Optional[float] = None,
    edge_mode: Optional[str] = None,
    score_threshold: Optional[float] = None,
    hold_score_threshold: Optional[float] = None,
    hold_buffer_k: Optional[int] = None,
    stop_mode: Optional[str] = None,
    risk_per_trade: Optional[float] = None,
    leverage_cap: Optional[float] = None,
    tau_cg_cgpro_hours: Optional[float] = None,
    tau_funding_hours: Optional[float] = None,
    failclosed_policy: Optional[str] = None,
    strict_sidecar_failclosed: Optional[bool] = None,
    basis: Optional[str] = None,
    weighting: Optional[str] = None,
    ewma_lambda: Optional[float] = None,
    horizon_mode: Optional[str] = None,
    shadow_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Advance the zero-key ``dry_run=true`` shadow book causally up to ``as_of`` (or latest bar)."""
    cfg_payload = assert_zero_key_dry_run_config(ft_config)
    venue = str((cfg_payload.get("exchange") or {}).get("name") or "okx").strip().lower()
    tf = normalize_timeframe(timeframe or str(cfg_payload.get("timeframe") or "4h"))
    resolved_data_dir = _resolve_venue_data_dir(cfg_payload, venue, data_dir)

    userdir = repo_paths.resolve_repo_path(str(cfg_payload.get("user_data_dir") or "user_data"))
    extra_dd = [resolved_data_dir.parent if (resolved_data_dir and resolved_data_dir.name == "futures") else resolved_data_dir] if resolved_data_dir else None
    assert_raw_ohlcv(userdir, extra_datadirs=extra_dd, include_userdir_data=not bool(extra_dd))

    if pairs is None:
        raw_wl = (cfg_payload.get("exchange") or {}).get("pair_whitelist") or []
        pair_list = [_normalize_pair(p) for p in raw_wl]
    elif isinstance(pairs, str):
        pair_list = [_normalize_pair(p) for p in pairs.split(",") if p.strip()]
    else:
        pair_list = [_normalize_pair(p) for p in pairs]

    out_dir = _shadow_dir(shadow_id, shadow_root=shadow_root)
    state_path = out_dir / "shadow_state.json"
    sig_path = out_dir / "shadow_signals.feather"
    orders_path = out_dir / "shadow_orders.jsonl"
    shadow_cfg = cfg_payload.get("factor_lab_shadow") if isinstance(cfg_payload.get("factor_lab_shadow"), Mapping) else {}

    if reset:
        for p_clean in (state_path, sig_path, orders_path, out_dir / "consensus_brake.json"):
            if p_clean.exists():
                p_clean.unlink()

    prev_state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    if prev_state is not None and pairs is None and set(prev_state.get("pairs") or ()) != set(pair_list):
        raise ValueError(
            f"shadow_id={shadow_id!r} persisted pairs {prev_state.get('pairs')} differ from config pairs {pair_list}; "
            "pass --reset (or a new --shadow-id) to start a clean shadow book"
        )
    eff_cg_dir = str(cg_dir) if cg_dir is not None else (prev_state.get("cg_dir") if prev_state else shadow_cfg.get("cg_dir"))
    eff_cg_pro_dir = (
        str(cg_pro_dir)
        if cg_pro_dir is not None
        else (prev_state.get("cg_pro_dir") if prev_state else shadow_cfg.get("cg_pro_dir"))
    )
    eff_lsr_dir = str(lsr_dir) if lsr_dir is not None else (prev_state.get("lsr_dir") if prev_state else shadow_cfg.get("lsr_dir"))
    eff_funding_dir = (
        str(funding_dir) if funding_dir is not None else (prev_state.get("funding_dir") if prev_state else shadow_cfg.get("funding_dir"))
    )
    if bool(apply_lsr_crowding) or bool(shadow_cfg.get("apply_lsr_crowding", False)):
        raise ValueError("apply_lsr_crowding is permanently disabled for symmetric long/short neutrality")
    eff_apply_crowding = False
    eff_crowding_damp = 0.5
    raw_anchor = str(
        rebalance_anchor
        if rebalance_anchor is not None
        else (shadow_cfg.get("rebalance_anchor") or "utc_epoch")
    ).strip().lower()
    if raw_anchor not in {"utc_epoch", "window_start"}:
        raise ValueError(f"rebalance_anchor must be 'utc_epoch' or 'window_start', got {raw_anchor!r}")
    eff_rebalance_anchor = raw_anchor
    cfg_brake_default = shadow_cfg.get("consensus_brake_file")
    eff_brake_file = (
        str(consensus_brake_file)
        if consensus_brake_file is not None
        else (
            prev_state.get("consensus_brake_file")
            if prev_state
            else (str(cfg_brake_default) if cfg_brake_default else None)
        )
    )

    refresh_report: Dict[str, Any] = {
        "ohlcv": "skipped",
        "funding": "skipped",
        "cg": "skipped",
        "cg_pro": "skipped",
        "lsr": "skipped",
        "consensus_brake": "skipped",
    }
    if refresh_ohlcv:
        now_utc = datetime.now(timezone.utc)
        start_dl = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
        end_dl = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
        if venue == "okx":
            with redirect_stdout(sys.stderr):
                dl_counts = data_mod.download_okx_futures(
                    start=start_dl,
                    end=end_dl,
                    pairs=pair_list,
                    timeframe=tf,
                    data_dir=resolved_data_dir or data_mod.OKX_FUTURES_DIR,
                )
            refresh_report["ohlcv"] = dl_counts
        else:
            refresh_report["ohlcv"] = f"unsupported_live_refresh_venue:{venue}"

    if refresh_funding:
        now_utc = datetime.now(timezone.utc)
        start_dl = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
        end_dl = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
        if venue == "okx":
            with redirect_stdout(sys.stderr):
                refresh_report["funding"] = data_mod.download_funding(
                    start=start_dl,
                    end=end_dl,
                    pairs=pair_list,
                    funding_dir=eff_funding_dir,
                    incremental=True,
                )
        else:
            refresh_report["funding"] = f"unsupported_live_refresh_venue:{venue}"

    if refresh_cg:
        now_utc = datetime.now(timezone.utc)
        start_dl = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
        end_dl = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            client = CoinglassClient()
            refresh_report["cg"] = download_coinglass_history(
                pair_list,
                timeframe=tf,
                exchange="OKX" if venue == "okx" else "Binance",
                start=start_dl,
                end=end_dl,
                cg_dir=eff_cg_dir,
                client=client,
            )
        except (ValueError, RuntimeError) as exc:
            if "COINGLASS_API_KEY" in str(exc):
                refresh_report["cg"] = "skipped_missing_api_key"
            else:
                raise

    if refresh_cg_pro:
        now_utc = datetime.now(timezone.utc)
        start_dl = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
        end_dl = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            client = CoinglassClient()
            refresh_report["cg_pro"] = download_coinglass_pro_history(
                pair_list,
                timeframe=tf,
                start=start_dl,
                end=end_dl,
                out_dir=eff_cg_pro_dir,
                client=client,
            )
        except (ValueError, RuntimeError) as exc:
            if "COINGLASS_API_KEY" in str(exc):
                refresh_report["cg_pro"] = "skipped_missing_api_key"
            else:
                raise

    if refresh_lsr:
        try:
            client = CoinglassClient()
            refresh_report["lsr"] = collect_lsr_batch_snapshot(pair_list, lsr_dir=eff_lsr_dir, client=client)
        except (ValueError, RuntimeError) as exc:
            if "COINGLASS_API_KEY" in str(exc):
                refresh_report["lsr"] = "skipped_missing_api_key"
            else:
                raise

    if refresh_consensus_brake:
        try:
            client = CoinglassClient()
            syms = consensus_symbols or str(shadow_cfg.get("consensus_symbols") or "BTC,ETH,SOL,DOGE,BNB")
            anchor = consensus_anchor_symbol or str(shadow_cfg.get("consensus_anchor_symbol") or "BTC")
            fetched = consensus_overlay.fetch_consensus_signals(symbols=syms, client=client)
            brake_dec = consensus_overlay.compute_macro_risk_brake(fetched, anchor_symbol=anchor)
            if not eff_brake_file:
                eff_brake_file = str(out_dir / "consensus_brake.json")
            brake_path = repo_paths.resolve_repo_path(eff_brake_file)
            brake_path.parent.mkdir(parents=True, exist_ok=True)
            prev_brake_doc: Dict[str, Any] = {}
            if brake_path.exists():
                try:
                    loaded_doc = json.loads(brake_path.read_text(encoding="utf-8-sig"))
                    if isinstance(loaded_doc, dict):
                        prev_brake_doc = loaded_doc
                except Exception:
                    prev_brake_doc = {}
            hist = list(prev_brake_doc.get("history")) if isinstance(prev_brake_doc.get("history"), list) else []
            snap_ts = datetime.now(timezone.utc).isoformat()
            hist.append({"timestamp": snap_ts, "brake": brake_dec.to_dict()})
            brake_doc = {
                "updated_at": snap_ts,
                "brake": brake_dec.to_dict(),
                "requested_symbols": fetched.get("requested_symbols", []),
                "missing_symbols": fetched.get("missing_symbols", []),
                "history": hist,
            }
            brake_path.write_text(json.dumps(brake_doc, indent=2, default=str), encoding="utf-8")
            refresh_report["consensus_brake"] = brake_dec.to_dict()
        except (ValueError, RuntimeError) as exc:
            if "COINGLASS_API_KEY" in str(exc):
                refresh_report["consensus_brake"] = "skipped_missing_api_key"
            else:
                raise

    as_of_ts: Optional[pd.Timestamp] = None
    if as_of:
        ts_tmp = pd.Timestamp(as_of)
        as_of_ts = ts_tmp.tz_localize("UTC") if ts_tmp.tzinfo is None else ts_tmp.tz_convert("UTC")

    raw_panel = _load_raw_ohlcv_panel(pair_list, venue=venue, timeframe=tf, data_dir=resolved_data_dir, as_of=as_of_ts)
    missing_pairs = [p for p in pair_list if p not in raw_panel]
    if missing_pairs:
        raise FileNotFoundError(f"missing OHLCV feathers for configured shadow pairs: {missing_pairs}")
    # Only commit complete cross-section bars where every configured pair has closed that bar.
    common_max_ts = min(pd.to_datetime(df["date"], utc=True).max() for df in raw_panel.values())
    raw_panel = {p: df.loc[df["date"] <= common_max_ts].reset_index(drop=True) for p, df in raw_panel.items()}
    date_sets = [set(pd.to_datetime(df["date"], utc=True)) for df in raw_panel.values()]
    all_dates = sorted(set.intersection(*date_sets)) if date_sets else []
    if not all_dates:
        raise ValueError("no closed OHLCV bars available across all shadow pairs")

    if prev_state is not None:
        risk_dict = dict(prev_state["risk_config"])
        risk_dict["exclude_pairs"] = tuple(risk_dict.get("exclude_pairs") or ())
        risk_dict["rebalance_anchor"] = eff_rebalance_anchor
        risk_cfg = RiskConfig(**risk_dict)
        cap = float(prev_state["capital_usd"])
        min_notional = float(prev_state["min_notional_usd"])
        eff_start_ts = pd.Timestamp(prev_state["trading_start"])
        if eff_start_ts.tzinfo is None:
            eff_start_ts = eff_start_ts.tz_localize("UTC")
        f_cfg = prev_state["factor_spec"]
        factors, factor_meta = load_live_selected_factors(
            expressions_file=f_cfg.get("expressions_file"),
            selected_factors_file=f_cfg.get("selected_factors_file"),
            tag=f_cfg.get("tag"),
            max_factors=int(f_cfg.get("max_factors", max_factors)),
        )
    else:
        eff_expr = expressions_file if expressions_file is not None else shadow_cfg.get("expressions_file")
        eff_sf = selected_factors_file if selected_factors_file is not None else shadow_cfg.get("selected_factors_file")
        eff_tag = tag if tag is not None else shadow_cfg.get("tag")
        eff_max_f = int(shadow_cfg.get("max_factors", max_factors)) if max_factors == 30 and "max_factors" in shadow_cfg else int(max_factors)
        factors, factor_meta = load_live_selected_factors(
            expressions_file=eff_expr,
            selected_factors_file=eff_sf,
            tag=eff_tag,
            max_factors=eff_max_f,
        )
        def _cfg_or(arg: Any, key: str, cast: Any) -> Any:
            if arg is not None:
                return cast(arg)
            val = shadow_cfg.get(key)
            return cast(val) if val is not None else None

        env_rebal_bars = os.environ.get("RP_REBALANCE_BARS")
        env_rebal_mins = os.environ.get("RP_REBALANCE_MINUTES")
        env_rebal_hrs = os.environ.get("RP_REBALANCE_HOURS")
        has_rebal_override = (
            rebalance_hours is not None
            or env_rebal_hrs not in (None, "")
            or env_rebal_mins not in (None, "")
            or env_rebal_bars not in (None, "")
        )
        eff_rebal_hours = (
            int(rebalance_hours)
            if rebalance_hours is not None
            else (int(env_rebal_hrs) if env_rebal_hrs not in (None, "") else _cfg_or(None, "rebalance_hours", int))
        )
        eff_rebal_minutes = (
            int(env_rebal_mins)
            if env_rebal_mins not in (None, "")
            else (
                None
                if (rebalance_hours is not None or env_rebal_hrs not in (None, ""))
                else _cfg_or(None, "rebalance_minutes", int)
            )
        )
        eff_rebal_bars = (
            int(env_rebal_bars)
            if env_rebal_bars not in (None, "")
            else (None if has_rebal_override else _cfg_or(None, "rebalance_bars", int))
        )

        env_strict_fc = os.environ.get("RP_STRICT_SIDECAR_FAILCLOSED")
        eff_strict_fc = (
            bool(strict_sidecar_failclosed)
            if strict_sidecar_failclosed is not None
            else (
                str(env_strict_fc).strip().lower() not in {"0", "false", "no", "off"}
                if env_strict_fc not in (None, "")
                else _cfg_or(None, "strict_sidecar_failclosed", bool)
            )
        )

        risk_cfg = RiskConfig.from_profile(
            str(shadow_cfg.get("risk_profile") or risk_profile),
            timeframe=tf,
            rebalance_hours=eff_rebal_hours,
            rebalance_minutes=eff_rebal_minutes,
            rebalance_bars=eff_rebal_bars,
            rebalance_anchor=eff_rebalance_anchor,
            side_mode=_cfg_or(side_mode, "side_mode", str),
            top_k=_cfg_or(top_k, "top_k", int),
            gross_cap=_cfg_or(gross_cap, "gross_cap", float),
            net_cap=_cfg_or(net_cap, "net_cap", float),
            single_pair_cap=_cfg_or(single_pair_cap, "single_pair_cap", float),
            edge_mode=_cfg_or(edge_mode, "edge_mode", str),
            min_abs_score_z=_cfg_or(score_threshold, "score_threshold", float),
            hold_score_threshold=_cfg_or(hold_score_threshold, "hold_score_threshold", float),
            hold_buffer_k=_cfg_or(hold_buffer_k, "hold_buffer_k", int),
            stop_mode=_cfg_or(stop_mode, "stop_mode", str),
            risk_per_trade=_cfg_or(risk_per_trade, "risk_per_trade", float),
            leverage_cap=_cfg_or(leverage_cap, "leverage_cap", float),
            basis=_cfg_or(basis, "basis", str),
            weighting=_cfg_or(weighting, "weighting", str),
            ewma_lambda=_cfg_or(ewma_lambda, "ewma_lambda", float),
            horizon_mode=_cfg_or(horizon_mode, "horizon_mode", str),
            failclosed_policy=_cfg_or(failclosed_policy, "failclosed_policy", str),
            tau_cg_cgpro_hours=_cfg_or(tau_cg_cgpro_hours, "tau_cg_cgpro_hours", float),
            tau_funding_hours=_cfg_or(tau_funding_hours, "tau_funding_hours", float),
            strict_sidecar_failclosed=eff_strict_fc,
        )
        cap = float(capital_usd if capital_usd is not None else (cfg_payload.get("dry_run_wallet") or 10000.0))
        min_notional = float(min_notional_usd)
        eff_start_raw = trading_start or shadow_cfg.get("trading_start")
        if eff_start_raw:
            ts_s = pd.Timestamp(eff_start_raw)
            eff_start_ts = ts_s.tz_localize("UTC") if ts_s.tzinfo is None else ts_s.tz_convert("UTC")
        else:
            default_idx = max(0, len(all_dates) - 24)
            eff_start_ts = pd.Timestamp(all_dates[default_idx])

    existing_sig = pd.read_feather(sig_path) if sig_path.exists() else pd.DataFrame()
    last_eval_date: Optional[pd.Timestamp] = None
    if not existing_sig.empty:
        existing_sig["date"] = pd.to_datetime(existing_sig["date"], utc=True).dt.as_unit("ns")
        last_eval_date = pd.Timestamp(existing_sig["date"].max())

    candidate_dates = [
        pd.Timestamp(d)
        for d in all_dates
        if pd.Timestamp(d) >= eff_start_ts and (last_eval_date is None or pd.Timestamp(d) > last_eval_date)
    ]
    if max_new_bars is not None and int(max_new_bars) > 0:
        candidate_dates = candidate_dates[: int(max_new_bars)]

    StrategyCls = _load_strategy_class()
    f_spec = (
        dict(prev_state["factor_spec"])
        if prev_state is not None
        else {
            "expressions_file": str(eff_expr) if eff_expr is not None else None,
            "selected_factors_file": str(eff_sf) if eff_sf is not None else None,
            "tag": str(eff_tag) if eff_tag is not None else None,
            "max_factors": int(eff_max_f),
        }
    )

    env_map: Dict[str, Optional[str]] = {
        "RP_SIGNAL_MODE": "live",
        "RP_TIMEFRAME": tf,
        "RP_EXPRESSIONS_FILE": f_spec.get("expressions_file"),
        "RP_SELECTED_FACTORS_FILE": f_spec.get("selected_factors_file"),
        "RP_TAG": f_spec.get("tag"),
        "RP_MAX_FACTORS": str(f_spec.get("max_factors", max_factors)),
        "RP_RISK_PROFILE": risk_cfg.profile,
        "RP_GROSS_CAP": str(risk_cfg.gross_cap),
        "RP_NET_CAP": str(risk_cfg.net_cap),
        "RP_SINGLE_PAIR_CAP": str(risk_cfg.single_pair_cap),
        "RP_TOP_K": str(risk_cfg.top_k),
        "RP_SIDE_MODE": str(risk_cfg.side_mode),
        "RP_SCORE_THRESHOLD": str(risk_cfg.min_abs_score_z),
        "RP_HOLD_SCORE_THRESHOLD": str(risk_cfg.hold_score_threshold) if risk_cfg.hold_score_threshold is not None else None,
        "RP_HOLD_BUFFER_K": str(risk_cfg.hold_buffer_k),
        "RP_STOP_MODE": str(risk_cfg.stop_mode),
        "RP_REBALANCE_MINUTES": str(risk_cfg.rebalance_minutes),
        "RP_REBALANCE_BARS": str(risk_cfg.rebalance_bars),
        "RP_REBALANCE_ANCHOR": eff_rebalance_anchor,
        "RP_RISK_PER_TRADE": str(risk_cfg.risk_per_trade),
        "RP_MAX_LEVERAGE": str(risk_cfg.leverage_cap),
        "RP_EDGE_MODE": str(risk_cfg.edge_mode),
        "RP_EDGE_LOOKBACK_HOURS": str(risk_cfg.edge_lookback_hours),
        "RP_EDGE_MIN_PERIODS": str(risk_cfg.edge_min_periods),
        "RP_EDGE_DEADBAND": str(risk_cfg.edge_deadband),
        "RP_BASIS": str(risk_cfg.basis),
        "RP_WEIGHTING": str(risk_cfg.weighting),
        "RP_EWMA_LAMBDA": str(risk_cfg.ewma_lambda),
        "RP_HORIZON_MODE": str(risk_cfg.horizon_mode),
        "RP_FAILCLOSED_POLICY": str(risk_cfg.failclosed_policy),
        "RP_TAU_CG_CGPRO_HOURS": str(risk_cfg.tau_cg_cgpro_hours),
        "RP_TAU_FUNDING_HOURS": str(risk_cfg.tau_funding_hours),
        "RP_STRICT_SIDECAR_FAILCLOSED": "1" if risk_cfg.strict_sidecar_failclosed else "0",
        "RP_TRADING_START": eff_start_ts.isoformat(),
        "RP_CG_DIR": eff_cg_dir,
        "RP_CG_PRO_DIR": eff_cg_pro_dir,
        "RP_LSR_DIR": eff_lsr_dir,
        "RP_FUNDING_DIR": eff_funding_dir,
        "RP_LSR_CROWDING_FILTER": "0",
        "RP_CONSENSUS_BRAKE_FILE": eff_brake_file,
    }

    bbo_telemetry = _collect_okx_bbo_telemetry(
        pair_list,
        cfg_payload,
        venue=venue,
        fetch_live=bool(refresh_ohlcv or refresh_funding or refresh_cg or refresh_cg_pro),
    )
    refresh_report["bbo"] = {
        "source": bbo_telemetry["source"],
        "pricing_mode": bbo_telemetry["pricing_mode"],
        "median_spread_bps": bbo_telemetry["median_spread_bps"],
    }

    new_slices: List[pd.DataFrame] = []
    appended_orders: List[Dict[str, Any]] = []
    last_eval_report: Optional[Dict[str, Any]] = None

    with _scoped_env(env_map):
        strategy = StrategyCls(config=dict(cfg_payload))
        strategy.timeframe = tf
        strategy.wallets = _ShadowWallets(cap)
        for bar_ts in candidate_dates:
            prefix_panel = {p: df.loc[df["date"] <= bar_ts].copy() for p, df in raw_panel.items()}
            dp = _ShadowDataProvider(prefix_panel, tf)
            strategy.dp = dp
            bar_rows: List[pd.DataFrame] = []
            for norm_pair in sorted(prefix_panel):
                ft_pair = f"{norm_pair}:USDT"
                p_df = prefix_panel[norm_pair]
                if p_df.empty:
                    continue
                ind = strategy.populate_indicators(p_df, {"pair": ft_pair})
                ind["enter_long"] = 0
                ind["enter_short"] = 0
                ind["enter_tag"] = ""
                ind["exit_long"] = 0
                ind["exit_short"] = 0
                ind = strategy.populate_entry_trend(ind, {"pair": ft_pair})
                ind = strategy.populate_exit_trend(ind, {"pair": ft_pair})
                dp.set_analyzed(ft_pair, ind)
                cur = ind.loc[pd.to_datetime(ind["date"], utc=True) == bar_ts].copy()
                if cur.empty:
                    continue
                cur["pair"] = norm_pair
                bar_rows.append(cur)
                row0 = cur.iloc[-1]
                w = float(row0.get("rp_target_weight", 0.0) or 0.0)
                if bool(row0.get("rp_rebalance")) and abs(w) > 1e-12:
                    side_label = "long" if w > 0 else "short"
                    lev = float(
                        strategy.leverage(
                            pair=ft_pair,
                            current_time=bar_ts,
                            current_rate=float(row0["close"]),
                            proposed_leverage=1.0,
                            max_leverage=float(risk_cfg.leverage_cap),
                            entry_tag=str(row0.get("enter_tag") or ""),
                            side=side_label,
                        )
                    )
                    stake = float(
                        strategy.custom_stake_amount(
                            pair=ft_pair,
                            current_time=bar_ts,
                            current_rate=float(row0["close"]),
                            proposed_stake=cap,
                            min_stake=0.0,
                            max_stake=cap,
                            leverage=lev,
                            entry_tag=str(row0.get("enter_tag") or ""),
                            side=side_label,
                        )
                    )
                    appended_orders.append(
                        {
                            "bar_date": bar_ts.isoformat(),
                            "pair": norm_pair,
                            "side": side_label,
                            "target_weight": w,
                            "leverage": lev,
                            "stake_usd": round(stake, 4),
                            "notional_usd": round(stake * lev, 4),
                            "stop_pct": float(row0.get("rp_stop_pct", 0.10)),
                            "enter_tag": str(row0.get("enter_tag") or ""),
                            "bbo_telemetry": bbo_telemetry["by_pair"].get(norm_pair, {}),
                        }
                    )
            if bar_rows:
                new_slices.append(pd.concat(bar_rows, ignore_index=True))
        last_eval_report = getattr(strategy, "_live_last_report", None)

    if new_slices:
        new_df = pd.concat(new_slices, ignore_index=True)
        new_df["date"] = pd.to_datetime(new_df["date"], utc=True).dt.as_unit("ns")
        combined = pd.concat([existing_sig, new_df], ignore_index=True) if not existing_sig.empty else new_df
        combined = combined.drop_duplicates(subset=["date", "pair"], keep="last").sort_values(["date", "pair"]).reset_index(drop=True)
        combined.to_feather(sig_path)
    else:
        combined = existing_sig

    if appended_orders:
        with orders_path.open("a", encoding="utf-8") as fh:
            for item in appended_orders:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    if combined.empty:
        raise ValueError("shadow signals panel is empty after step")

    funding_map = _load_shadow_funding_panel(
        sorted(combined["pair"].astype(str).unique()),
        funding_dir=eff_funding_dir,
    )
    ledger = simulate_dollar_ledger(
        combined,
        risk_cfg,
        capital_usd=cap,
        min_notional_usd=min_notional,
        funding_panel=funding_map,
        holding_mode="fixed_contracts",
    )

    latest_ts = pd.Timestamp(combined["date"].max())
    latest_slice = combined.loc[combined["date"] == latest_ts].sort_values("pair")
    pending_orders = [
        {
            "pair": str(r["pair"]),
            "side": "long" if float(r["rp_target_weight"]) > 0 else "short",
            "target_weight": float(r["rp_target_weight"]),
            "leverage": float(r["rp_leverage"]),
            "notional_usd": round(abs(float(r["rp_target_weight"])) * float(ledger["end_equity_usd"]), 2),
            "stop_pct": float(r["rp_stop_pct"]),
        }
        for _, r in latest_slice.loc[latest_slice["rp_target_weight"].abs() > 1e-12].iterrows()
    ]

    n_unique_dates = int(combined["date"].nunique())
    state_summary = {
        "shadow_id": shadow_id,
        "dry_run": True,
        "zero_exchange_keys_verified": True,
        "ft_config": str(ft_config),
        "venue": venue,
        "timeframe": tf,
        "pairs": list(raw_panel.keys()),
        "data_dir": str(resolved_data_dir) if resolved_data_dir is not None else None,
        "cg_dir": eff_cg_dir,
        "cg_pro_dir": eff_cg_pro_dir,
        "lsr_dir": eff_lsr_dir,
        "funding_dir": eff_funding_dir,
        "apply_lsr_crowding": False,
        "lsr_crowding_damp": eff_crowding_damp,
        "rebalance_anchor": eff_rebalance_anchor,
        "consensus_brake_file": eff_brake_file,
        "trading_start": eff_start_ts.isoformat(),
        "latest_evaluated_bar": latest_ts.isoformat(),
        "new_bars_evaluated": len(candidate_dates),
        "total_bars_tracked": n_unique_dates,
        "settled_bars": max(0, n_unique_dates - 2),
        "capital_usd": cap,
        "min_notional_usd": min_notional,
        "factor_spec": f_spec,
        "factor_meta": factor_meta,
        "risk_config": asdict(risk_cfg),
        "refresh": refresh_report,
        "bbo_telemetry": bbo_telemetry,
        "failclosed_status": {
            "failclosed_halt": bool(last_eval_report.get("failclosed_halt", False)) if isinstance(last_eval_report, Mapping) else False,
            "latest_bar_failclosed_halt": bool(latest_slice.get("rp_failclosed_halt", pd.Series(dtype=bool)).any()),
            "failclosed_reasons": list(last_eval_report.get("failclosed_reasons", [])) if isinstance(last_eval_report, Mapping) else [],
            "live_api_latency_status": "未验证 until G1/G4 telemetry runs",
        },
        "shadow_ledger": ledger,
        "pending_next_open_orders": pending_orders,
        "artifacts": {
            "state": str(state_path),
            "signals": str(sig_path),
            "orders": str(orders_path),
        },
    }
    state_path.write_text(json.dumps(state_summary, indent=2, default=str), encoding="utf-8")
    return state_summary


def reconcile_shadow_vs_backtest(
    shadow_id: str = "okx_4h_shadow",
    *,
    tolerance_usd: float = 0.05,
    shadow_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Reconcile incremental candle-by-candle shadow ledger vs independent full-window batch backtest."""
    out_dir = _shadow_dir(shadow_id, shadow_root=shadow_root)
    state_path = out_dir / "shadow_state.json"
    sig_path = out_dir / "shadow_signals.feather"
    if not state_path.exists() or not sig_path.exists():
        raise FileNotFoundError(f"shadow artifacts missing for shadow_id={shadow_id!r} under {out_dir}")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    shadow_signals = pd.read_feather(sig_path)
    shadow_signals["date"] = pd.to_datetime(shadow_signals["date"], utc=True).dt.as_unit("ns")

    max_shadow_ts = pd.Timestamp(shadow_signals["date"].max())
    trading_start_ts = pd.Timestamp(state["trading_start"])
    if trading_start_ts.tzinfo is None:
        trading_start_ts = trading_start_ts.tz_localize("UTC")

    risk_dict = dict(state["risk_config"])
    risk_dict["exclude_pairs"] = tuple(risk_dict.get("exclude_pairs") or ())
    rebalance_anchor = str(
        state.get("rebalance_anchor") or risk_dict.get("rebalance_anchor") or "utc_epoch"
    ).strip().lower()
    if rebalance_anchor not in {"utc_epoch", "window_start"}:
        raise ValueError(f"rebalance_anchor must be 'utc_epoch' or 'window_start', got {rebalance_anchor!r}")
    risk_dict["rebalance_anchor"] = rebalance_anchor
    risk_cfg = RiskConfig(**risk_dict)
    cap = float(state["capital_usd"])
    min_notional = float(state["min_notional_usd"])

    f_spec = state["factor_spec"]
    factors, _ = load_live_selected_factors(
        expressions_file=f_spec.get("expressions_file"),
        selected_factors_file=f_spec.get("selected_factors_file"),
        tag=f_spec.get("tag"),
        max_factors=int(f_spec.get("max_factors", 30)),
    )

    data_dir = Path(state["data_dir"]) if state.get("data_dir") else None
    raw_panel = _load_raw_ohlcv_panel(
        state["pairs"],
        venue=str(state["venue"]),
        timeframe=str(state["timeframe"]),
        data_dir=data_dir,
        as_of=max_shadow_ts,
    )

    batch_signals, batch_eval_report = evaluate_live_rank_panel(
        raw_panel,
        selected_factors=factors,
        risk_cfg=risk_cfg,
        timeframe=str(state["timeframe"]),
        trading_start=trading_start_ts,
        cg_dir=state.get("cg_dir"),
        cg_pro_dir=state.get("cg_pro_dir"),
        lsr_dir=state.get("lsr_dir"),
        funding_dir=state.get("funding_dir"),
        apply_lsr_crowding=False,
        consensus_brake=state.get("consensus_brake_file"),
        strict_sidecar_failclosed=bool(getattr(risk_cfg, "strict_sidecar_failclosed", True)),
    )
    batch_signals["date"] = pd.to_datetime(batch_signals["date"], utc=True).dt.as_unit("ns")

    funding_map = _load_shadow_funding_panel(
        sorted(shadow_signals["pair"].astype(str).unique()),
        funding_dir=state.get("funding_dir"),
    )
    shadow_ledger = simulate_dollar_ledger(
        shadow_signals,
        risk_cfg,
        capital_usd=cap,
        min_notional_usd=min_notional,
        funding_panel=funding_map,
        holding_mode="fixed_contracts",
    )
    expected_ledger = simulate_dollar_ledger(
        batch_signals,
        risk_cfg,
        capital_usd=cap,
        min_notional_usd=min_notional,
        funding_panel=funding_map,
        holding_mode="fixed_contracts",
    )

    merged_w = shadow_signals[["date", "pair", "rp_target_weight", "rp_side"]].merge(
        batch_signals[["date", "pair", "rp_target_weight", "rp_side"]],
        on=["date", "pair"],
        how="outer",
        suffixes=("_shadow", "_expected"),
    ).fillna(0.0)
    w_diff = (merged_w["rp_target_weight_shadow"] - merged_w["rp_target_weight_expected"]).abs()
    weight_max_abs_diff = float(w_diff.max()) if not w_diff.empty else 0.0
    position_match_rate = float((w_diff <= 1e-9).mean()) if not w_diff.empty else 1.0
    mismatched_rows = int((w_diff > 1e-6).sum())

    eq_drift = float(shadow_ledger["end_equity_usd"] - expected_ledger["end_equity_usd"])
    eq_drift_bps = float(abs(eq_drift) / max(cap, 1e-9) * 10000.0)
    net_drift = float(shadow_ledger["net_pnl_usd"] - expected_ledger["net_pnl_usd"])
    friction_drift = float(shadow_ledger["total_friction_usd"] - expected_ledger["total_friction_usd"])
    trade_diff = int(shadow_ledger["trades"] - expected_ledger["trades"])
    reconciled = bool(abs(eq_drift) <= float(tolerance_usd) and weight_max_abs_diff <= 1e-6)

    report = {
        "shadow_id": shadow_id,
        "reconciled": reconciled,
        "tolerance_usd": float(tolerance_usd),
        "rebalance_anchor": rebalance_anchor,
        "window": {
            "trading_start": trading_start_ts.isoformat(),
            "latest_bar": max_shadow_ts.isoformat(),
            "bars": int(shadow_signals["date"].nunique()),
            "pairs": list(state["pairs"]),
        },
        "shadow": {
            "end_equity_usd": float(shadow_ledger["end_equity_usd"]),
            "net_pnl_usd": float(shadow_ledger["net_pnl_usd"]),
            "gross_pnl_usd": float(shadow_ledger["gross_pnl_usd"]),
            "total_friction_usd": float(shadow_ledger["total_friction_usd"]),
            "max_drawdown_usd": float(shadow_ledger["max_drawdown_usd"]),
            "trades": int(shadow_ledger["trades"]),
        },
        "expected_backtest": {
            "end_equity_usd": float(expected_ledger["end_equity_usd"]),
            "net_pnl_usd": float(expected_ledger["net_pnl_usd"]),
            "gross_pnl_usd": float(expected_ledger["gross_pnl_usd"]),
            "total_friction_usd": float(expected_ledger["total_friction_usd"]),
            "max_drawdown_usd": float(expected_ledger["max_drawdown_usd"]),
            "trades": int(expected_ledger["trades"]),
        },
        "drift": {
            "equity_drift_usd": round(eq_drift, 6),
            "equity_drift_bps": round(eq_drift_bps, 4),
            "net_pnl_drift_usd": round(net_drift, 6),
            "friction_drift_usd": round(friction_drift, 6),
            "trade_count_diff": trade_diff,
            "weight_max_abs_diff": round(weight_max_abs_diff, 9),
            "position_match_rate": round(position_match_rate, 6),
            "mismatched_rows": mismatched_rows,
        },
        "batch_eval_report": batch_eval_report,
    }

    json_path = out_dir / "reconciliation_report.json"
    md_path = out_dir / "reconciliation_report.md"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_lines = [
        f"# Shadow vs Backtest Reconciliation (`{shadow_id}`)",
        "",
        f"- **Verdict**: `{'RECONCILED' if reconciled else 'DRIFT_DETECTED'}` (tolerance `${tolerance_usd:.2f}`)",
        f"- **Window**: `{trading_start_ts.isoformat()}` → `{max_shadow_ts.isoformat()}` ({report['window']['bars']} bars, {len(state['pairs'])} pairs)",
        "",
        "| Metric | Shadow (`dry_run=true`) | Expected (`factor-pnl` batch) | Drift |",
        "|---|---:|---:|---:|",
        f"| End Equity (USD) | ${shadow_ledger['end_equity_usd']:,.2f} | ${expected_ledger['end_equity_usd']:,.2f} | ${eq_drift:+,.4f} ({eq_drift_bps:.2f} bps) |",
        f"| Net PnL (USD) | ${shadow_ledger['net_pnl_usd']:+,.2f} | ${expected_ledger['net_pnl_usd']:+,.2f} | ${net_drift:+,.4f} |",
        f"| Total Friction (USD) | ${shadow_ledger['total_friction_usd']:,.2f} | ${expected_ledger['total_friction_usd']:,.2f} | ${friction_drift:+,.4f} |",
        f"| Trades | {shadow_ledger['trades']} | {expected_ledger['trades']} | {trade_diff:+d} |",
        f"| Position Match Rate | {position_match_rate * 100.0:.2f}% | 100.00% | max|Δw|={weight_max_abs_diff:.6g} |",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    report["artifacts"] = {"json": str(json_path), "markdown": str(md_path)}
    return report


__all__ = [
    "DEFAULT_SHADOW_CONFIG",
    "ShadowSafetyError",
    "assert_zero_key_dry_run_config",
    "reconcile_shadow_vs_backtest",
    "run_shadow_step",
]
