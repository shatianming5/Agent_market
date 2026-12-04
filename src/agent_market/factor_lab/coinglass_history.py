"""Coinglass v4 historical OI, funding & liquidation downloader + zero-lookahead merger."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from agent_market import paths as repo_paths
from .coinglass_client import CoinglassClient
from .paths import resolve_pairs

CG_RAW_COLS = [
    "date", "cg_oi_open", "cg_oi_high", "cg_oi_low", "cg_oi_close",
    "cg_funding_open", "cg_funding_high", "cg_funding_low", "cg_funding_close",
    "cg_liq_long_usd", "cg_liq_short_usd",
]
CG_COLS = [
    "cg_oi_usd", "cg_oi_chg_1", "cg_oi_chg_4", "cg_oi_chg_24", "cg_oi_z_24",
    "cg_price_oi_div_4", "cg_liq_long_usd", "cg_liq_short_usd", "cg_liq_imbalance",
    "cg_liq_total_z_24", "cg_funding_close", "cg_funding_chg_4", "cg_funding_z_24",
]
CG_MTF4H_COLS = ["cg4h_oi_chg_1", "cg4h_liq_imbalance", "cg4h_funding_close"]

_INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "12h": 720, "1d": 1440}
_ENDPOINTS = (
    ("/api/futures/open-interest/history", {"open": "cg_oi_open", "high": "cg_oi_high", "low": "cg_oi_low", "close": "cg_oi_close"}),
    ("/api/futures/funding-rate/history", {"open": "cg_funding_open", "high": "cg_funding_high", "low": "cg_funding_low", "close": "cg_funding_close"}),
    ("/api/futures/liquidation/history", {"long_liquidation_usd": "cg_liq_long_usd", "short_liquidation_usd": "cg_liq_short_usd"}),
)
_PRO_LIST = "Binance,OKX,Bybit"
# (endpoint, base symbol -> request params, raw field -> stored column) for <PAIR>-<tf>-cgpro.feather
_PRO_ENDPOINTS = (
    ("/api/futures/taker-buy-sell-volume/history", lambda b: {"exchange": "Binance", "symbol": f"{b}USDT"},
     {"taker_buy_volume_usd": "cg_taker_buy_usd", "taker_sell_volume_usd": "cg_taker_sell_usd"}),
    ("/api/futures/top-long-short-position-ratio/history", lambda b: {"exchange": "Binance", "symbol": f"{b}USDT"},
     {"top_position_long_percent": "cg_top_pos_long_pct", "top_position_short_percent": "cg_top_pos_short_pct", "top_position_long_short_ratio": "cg_top_pos_ls_ratio"}),
    ("/api/futures/top-long-short-account-ratio/history", lambda b: {"exchange": "Binance", "symbol": f"{b}USDT"},
     {"top_account_long_short_ratio": "cg_top_acct_ls_ratio"}),
    ("/api/futures/global-long-short-account-ratio/history", lambda b: {"exchange": "Binance", "symbol": f"{b}USDT"},
     {"global_account_long_short_ratio": "cg_global_acct_ls_ratio"}),
    ("/api/futures/open-interest/aggregated-history", lambda b: {"symbol": b},
     {"open": "cg_agg_oi_open", "high": "cg_agg_oi_high", "low": "cg_agg_oi_low", "close": "cg_agg_oi_close"}),
    ("/api/futures/liquidation/aggregated-history", lambda b: {"exchange_list": _PRO_LIST, "symbol": b},
     {"aggregated_long_liquidation_usd": "cg_agg_liq_long_usd", "aggregated_short_liquidation_usd": "cg_agg_liq_short_usd"}),
    ("/api/futures/orderbook/aggregated-ask-bids-history", lambda b: {"exchange_list": _PRO_LIST, "symbol": b},
     {"aggregated_bids_usd": "cg_ob_bids_usd", "aggregated_asks_usd": "cg_ob_asks_usd"}),
)
# Market-wide, one file for every pair; its `time` is in seconds.
_CB_PREMIUM_ENDPOINT = ("/api/coinbase-premium-index", {"premium": "cg_cb_premium", "premium_rate": "cg_cb_premium_rate"})
CG_PRO_COLS = [c for *_, cmap in _PRO_ENDPOINTS for c in cmap.values()]
CG_CB_PREMIUM_COLS = list(_CB_PREMIUM_ENDPOINT[1].values())
CB_PREMIUM_FILE = "coinbase_premium-{tf}.feather"


def default_coinglass_dir() -> Path:
    return repo_paths.user_data_root() / "data" / "coinglass"


def default_coinglass_pro_dir() -> Path:
    return repo_paths.user_data_root() / "data" / "coinglass_pro"


def _default_ohlcv_dir() -> Path:
    return repo_paths.user_data_root() / "data" / "kucoin"


def _timeframe_delta(timeframe: str) -> tuple[str, pd.Timedelta]:
    tf = str(timeframe or "1h").strip().lower()
    if tf not in _INTERVAL_MINUTES:
        raise ValueError(f"Unsupported Coinglass timeframe={timeframe!r}; expected one of {sorted(_INTERVAL_MINUTES)}")
    return tf, pd.Timedelta(minutes=_INTERVAL_MINUTES[tf])


def _normalize_pair(pair: str) -> tuple[str, str, str]:
    raw = str(pair or "").strip().upper().split(":", 1)[0]
    if "/" in raw:
        base, quote = raw.split("/", 1)
    elif "_" in raw:
        base, quote = raw.split("_", 1)
    elif raw.endswith("USDT") and len(raw) > 4:
        base, quote = raw[:-4], "USDT"
    else:
        raise ValueError(f"Unsupported pair format: {pair!r}")
    return f"{base}/{quote}", f"{base}_{quote}", f"{base}{quote}"


def _write_feather_atomic(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        df.to_feather(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _sort_dedupe_utc(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.as_unit("ns")
    out["_ts"] = out["date"].astype("int64")
    return out.sort_values("_ts", kind="mergesort").groupby("_ts", sort=True, as_index=False).last().drop(columns=["_ts"]).reset_index(drop=True)


def _empty_dated_frame(cols: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns, UTC]"), **{c: pd.Series(dtype="float64") for c in cols}})


def _fetch_endpoint_frame(
    cg_client: Any, endpoint: str, col_map: Mapping[str, str], *, params: Mapping[str, Any],
    tf: str, bar_ms: int, limit: int, sleep_s: float, fetch_start_ms: int | None, end_ms: int | None,
) -> pd.DataFrame:
    sleep_fn = getattr(cg_client, "_sleep_fn", time.sleep)
    base_params: dict[str, Any] = {**params, "interval": tf, "limit": int(limit)}
    windows: list[dict[str, Any]] = []
    now_ms = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    if fetch_start_ms is not None:
        eff_end = min(end_ms, now_ms) if end_ms is not None else now_ms
        step_ms = max(1, int(limit)) * bar_ms
        cursor = int(fetch_start_ms)
        while cursor <= eff_end:
            w_end = min(eff_end, cursor + step_ms - 1)
            windows.append({**base_params, "start_time": cursor, "end_time": w_end})
            cursor = w_end + 1
    else:
        windows.append({**base_params, **({"end_time": int(end_ms)} if end_ms is not None else {})})

    parsed: list[dict[str, Any]] = []
    for window in windows:
        payload, _ = cg_client.get_json(endpoint, params=window, expect="code_zero")
        for item in payload.get("data") or []:
            if not isinstance(item, Mapping) or item.get("time") is None:
                continue
            ts = float(item["time"])
            ts_ms = int(ts * 1000 if ts < 1e11 else ts)  # seconds-based endpoints (Coinbase premium)
            if ts_ms + bar_ms > now_ms:
                continue
            if (fetch_start_ms is not None and ts_ms < fetch_start_ms) or (end_ms is not None and ts_ms > end_ms):
                continue
            parsed.append({"_ts_ms": ts_ms, **{dst: item.get(src) for src, dst in col_map.items()}})
        if sleep_s > 0:  # pace every request, including across endpoints and pairs
            sleep_fn(float(sleep_s))

    dst_cols = list(col_map.values())
    if not parsed:
        return _empty_dated_frame(dst_cols)
    df = pd.DataFrame(parsed).sort_values("_ts_ms", kind="mergesort").drop_duplicates("_ts_ms", keep="last")
    df["date"] = pd.to_datetime(df["_ts_ms"].astype("int64"), unit="ms", utc=True).dt.as_unit("ns")
    for col in dst_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df[["date", *dst_cols]].reset_index(drop=True)


def download_coinglass_history(
    pairs: Sequence[str] | str | None = None, *, timeframe: str = "1h", exchange: str = "Binance",
    start: str | None = None, end: str | None = None, cg_dir: Path | str | None = None,
    client: Any = None, limit: int = 4500, sleep_s: float = 0.25,
) -> dict[str, int]:
    """Download Coinglass OI, funding & liquidation history into <PAIR>-<tf>-cg.feather."""
    tf, tf_delta = _timeframe_delta(timeframe)
    bar_ms = int(tf_delta.total_seconds() * 1000)
    cg_root = Path(cg_dir) if cg_dir is not None else default_coinglass_dir()
    cg_root.mkdir(parents=True, exist_ok=True)
    cg_client = client if client is not None else CoinglassClient()
    start_ms = int(pd.to_datetime(start, utc=True).value // 1_000_000) if start else None
    end_ms = int(pd.to_datetime(end, utc=True).value // 1_000_000) if end else None

    results: dict[str, int] = {}
    for raw_pair in resolve_pairs(pairs, timeframe=tf):
        canon_pair, sanitized, symbol = _normalize_pair(raw_pair)
        specs = [(ep, {"exchange": exchange, "symbol": symbol}, cmap) for ep, cmap in _ENDPOINTS]
        results[canon_pair] = _update_history_file(
            cg_client, cg_root / f"{sanitized}-{tf}-cg.feather", specs, CG_RAW_COLS,
            tf=tf, bar_ms=bar_ms, limit=limit, sleep_s=sleep_s, start_ms=start_ms, end_ms=end_ms,
        )
    return results


def _update_history_file(
    cg_client: Any, out_path: Path, specs: Sequence[tuple[str, Mapping[str, Any], Mapping[str, str]]], cols: Sequence[str], *,
    tf: str, bar_ms: int, limit: int, sleep_s: float, start_ms: int | None, end_ms: int | None,
) -> int:
    """Fetch every (endpoint, params, col_map) spec, outer-join on date and incrementally update one feather."""
    cols = list(cols)
    existing = _sort_dedupe_utc(pd.read_feather(out_path)) if out_path.exists() else None
    fetch_start_ms = start_ms
    if start_ms is not None and existing is not None and not existing.empty:
        if int(existing["date"].min().value // 1_000_000) <= start_ms + bar_ms:
            fetch_start_ms = max(start_ms, int(existing["date"].max().value // 1_000_000) - bar_ms)

    frames = [
        _fetch_endpoint_frame(cg_client, ep, cmap, params=params, tf=tf, bar_ms=bar_ms, limit=limit, sleep_s=sleep_s, fetch_start_ms=fetch_start_ms, end_ms=end_ms)
        for ep, params, cmap in specs
    ]
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="date", how="outer")
    for col in cols[1:]:
        merged[col] = pd.to_numeric(merged.get(col), errors="coerce").astype("float64")
    if merged.empty:
        return int(len(existing)) if existing is not None else 0
    combined = pd.concat([existing[cols], merged[cols]], ignore_index=True) if (existing is not None and not existing.empty) else merged[cols]
    final_df = _sort_dedupe_utc(combined)[cols]
    _write_feather_atomic(final_df, out_path)
    return int(len(final_df))


def download_coinglass_pro_history(
    pairs: Sequence[str] | str | None = None, *, timeframe: str = "4h", start: str | None = None, end: str | None = None,
    out_dir: Path | str | None = None, client: Any = None, limit: int = 4500, sleep_s: float = 6.3,
    include_cb_premium: bool = True,
) -> dict[str, int]:
    """Download Coinglass Pro history into <PAIR>-<tf>-cgpro.feather plus the market-wide coinbase_premium-<tf>.feather.

    Default ``sleep_s`` keeps under the 10 requests / 60 s Pro rate limit.
    """
    tf, tf_delta = _timeframe_delta(timeframe)
    bar_ms = int(tf_delta.total_seconds() * 1000)
    root = Path(out_dir) if out_dir is not None else default_coinglass_pro_dir()
    root.mkdir(parents=True, exist_ok=True)
    cg_client = client if client is not None else CoinglassClient()
    start_ms = int(pd.to_datetime(start, utc=True).value // 1_000_000) if start else None
    end_ms = int(pd.to_datetime(end, utc=True).value // 1_000_000) if end else None
    kw = dict(tf=tf, bar_ms=bar_ms, limit=limit, sleep_s=sleep_s, start_ms=start_ms, end_ms=end_ms)

    results: dict[str, int] = {}
    for raw_pair in resolve_pairs(pairs, timeframe=tf):
        canon_pair, sanitized, _ = _normalize_pair(raw_pair)
        base = canon_pair.split("/", 1)[0]
        specs = [(ep, params_fn(base), cmap) for ep, params_fn, cmap in _PRO_ENDPOINTS]
        results[canon_pair] = _update_history_file(cg_client, root / f"{sanitized}-{tf}-cgpro.feather", specs, ["date", *CG_PRO_COLS], **kw)
    if include_cb_premium:
        ep, cmap = _CB_PREMIUM_ENDPOINT
        results["coinbase_premium"] = _update_history_file(cg_client, root / CB_PREMIUM_FILE.format(tf=tf), [(ep, {}, cmap)], ["date", *CG_CB_PREMIUM_COLS], **kw)
    return results


def _rel_chg(series: pd.Series, bars: int) -> pd.Series:
    prev = series.shift(bars).where(series.shift(bars) > 0)
    return (series - prev) / prev


def _zscore(series: pd.Series, window: int = 24, min_periods: int = 3) -> pd.Series:
    return (series - series.rolling(window, min_periods=min_periods).mean()) / (series.rolling(window, min_periods=min_periods).std(ddof=0) + 1e-9)


def _prepare_cg_grid(cg_raw: pd.DataFrame, delta: pd.Timedelta) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    cg = _sort_dedupe_utc(cg_raw)
    if len(cg) > 1 and (cg["date"].diff().iloc[1:] != delta).any():
        grid = pd.date_range(cg["date"].min(), cg["date"].max(), freq=delta, tz="UTC").as_unit("ns")
        cg = cg.set_index("date").reindex(grid).reset_index(names="date")
    oi, fund = pd.to_numeric(cg["cg_oi_close"], errors="coerce"), pd.to_numeric(cg["cg_funding_close"], errors="coerce")
    raw_l, raw_s = pd.to_numeric(cg["cg_liq_long_usd"], errors="coerce"), pd.to_numeric(cg["cg_liq_short_usd"], errors="coerce")
    has_cg = oi.notna() | fund.notna() | raw_l.notna() | raw_s.notna()
    return cg, has_cg, oi, fund, raw_l.where(~has_cg, raw_l.fillna(0.0)).clip(lower=0.0), raw_s.where(~has_cg, raw_s.fillna(0.0)).clip(lower=0.0)


def _engineer_same_tf(cg_raw: pd.DataFrame, *, tf_delta: pd.Timedelta, max_date: pd.Timestamp) -> pd.DataFrame:
    base_cols = [c for c in CG_COLS if c != "cg_price_oi_div_4"]
    trimmed = _sort_dedupe_utc(cg_raw)
    trimmed = trimmed.loc[trimmed["date"] <= max_date].reset_index(drop=True)
    if trimmed.empty:
        return _empty_dated_frame(base_cols)
    cg, has_cg, oi, fund, liq_l, liq_s = _prepare_cg_grid(trimmed, tf_delta)
    liq_tot = liq_l + liq_s
    out = pd.DataFrame({
        "date": cg["date"], "cg_oi_usd": oi, "cg_oi_chg_1": _rel_chg(oi, 1), "cg_oi_chg_4": _rel_chg(oi, 4),
        "cg_oi_chg_24": _rel_chg(oi, 24), "cg_oi_z_24": _zscore(oi, 24),
        "cg_liq_long_usd": liq_l, "cg_liq_short_usd": liq_s, "cg_liq_imbalance": (liq_l - liq_s) / (liq_tot + 1.0),
        "cg_liq_total_z_24": _zscore(liq_tot, 24), "cg_funding_close": fund, "cg_funding_chg_4": fund.diff(4), "cg_funding_z_24": _zscore(fund, 24),
    })
    return out.loc[has_cg].reset_index(drop=True)


def _engineer_mtf4h(cg4_raw: pd.DataFrame, *, max_date: pd.Timestamp) -> pd.DataFrame:
    if cg4_raw.empty:
        return _empty_dated_frame(CG_MTF4H_COLS)
    cg4, has_cg4, oi4, fund4, liq_l4, liq_s4 = _prepare_cg_grid(cg4_raw, pd.Timedelta(hours=4))
    # Shift 4h bar open to close_time (date + 4h) so 08:00..12:00 bar is visible only from 12:00 UTC onward.
    out = pd.DataFrame({
        "date": cg4["date"] + pd.Timedelta(hours=4),
        "cg4h_oi_chg_1": _rel_chg(oi4, 1),
        "cg4h_liq_imbalance": (liq_l4 - liq_s4) / (liq_l4 + liq_s4 + 1.0),
        "cg4h_funding_close": fund4,
    })
    return out.loc[has_cg4 & (out["date"] <= max_date)].reset_index(drop=True)


def _resolve_target_feather(ohlcv_root: Path, sanitized: str, tf: str) -> Path:
    spot = ohlcv_root / f"{sanitized}-{tf}.feather"
    if spot.exists():
        return spot
    fut_token = f"{sanitized}_USDT" if sanitized.endswith("_USDT") else sanitized
    for cand in (ohlcv_root / f"{fut_token}-{tf}-futures.feather", ohlcv_root / f"{sanitized}-{tf}-futures.feather"):
        if cand.exists():
            return cand
    return spot


def _discover_any_pairs(pairs: Sequence[str] | str | None, *, ohlcv_root: Path, tf: str) -> list[str]:
    if isinstance(pairs, str) and pairs.strip().lower() == "auto" and ohlcv_root.exists():
        found = resolve_pairs("auto", data_dir=ohlcv_root, timeframe=tf)
        fut_suffix = f"-{tf}-futures.feather"
        fut_pairs = []
        for p in sorted(ohlcv_root.glob(f"*{fut_suffix}")):
            stem = p.name[: -len(fut_suffix)]
            if stem.endswith("_USDT_USDT"):
                stem = stem[:-5]
            fut_pairs.append(stem.replace("_", "/"))
        if fut_pairs and not list(ohlcv_root.glob(f"*-{tf}.feather")):
            return fut_pairs
        return found
    return resolve_pairs(pairs, data_dir=ohlcv_root, timeframe=tf)


def merge_coinglass_features(
    pairs: Sequence[str] | str | None = None, *, data_dir: Path | str | None = None,
    cg_dir: Path | str | None = None, timeframe: str = "1h", include_mtf4h: bool = True,
) -> dict[str, str]:
    """Causally merge Coinglass features (plus 4h MTF when on 1h) onto per-pair OHLCV feathers."""
    tf, tf_delta = _timeframe_delta(timeframe)
    ohlcv_root = Path(data_dir) if data_dir is not None else _default_ohlcv_dir()
    cg_root = Path(cg_dir) if cg_dir is not None else default_coinglass_dir()
    results: dict[str, str] = {}
    for raw_pair in _discover_any_pairs(pairs, ohlcv_root=ohlcv_root, tf=tf):
        canon_pair, sanitized, _ = _normalize_pair(raw_pair)
        p_target, p_cg = _resolve_target_feather(ohlcv_root, sanitized, tf), cg_root / f"{sanitized}-{tf}-cg.feather"
        if not p_target.exists() or not p_cg.exists():
            results[canon_pair] = "missing"
            continue
        df = _sort_dedupe_utc(pd.read_feather(p_target))
        drop_cols = [c for c in (*CG_COLS, *CG_MTF4H_COLS) if c in df.columns]
        clean_df = df.drop(columns=drop_cols) if drop_cols else df
        if clean_df.empty:
            results[canon_pair] = "empty"
            continue

        max_date = clean_df["date"].max()
        same_tf = _engineer_same_tf(pd.read_feather(p_cg), tf_delta=tf_delta, max_date=max_date)
        merged = pd.merge_asof(clean_df, same_tf, on="date", direction="backward", tolerance=tf_delta)
        merged["cg_price_oi_div_4"] = pd.to_numeric(merged["close"], errors="coerce").pct_change(4, fill_method=None) - merged["cg_oi_chg_4"]
        added = list(CG_COLS)

        p4_cg = cg_root / f"{sanitized}-4h-cg.feather"
        if include_mtf4h and tf == "1h" and p4_cg.exists():
            mtf4 = _engineer_mtf4h(pd.read_feather(p4_cg), max_date=max_date)
            merged = pd.merge_asof(merged, mtf4, on="date", direction="backward", tolerance=pd.Timedelta(hours=4))
            added.extend(CG_MTF4H_COLS)

        merged = merged[[*clean_df.columns, *added]].replace([np.inf, -np.inf], np.nan)
        bak = p_target.with_suffix(".feather.pre_cg.bak")
        if not bak.exists():
            _write_feather_atomic(clean_df, bak)
        _write_feather_atomic(merged, p_target)
        results[canon_pair] = f"+{len(added)} cols"
    return results


def restore_coinglass_backup(
    pairs: Sequence[str] | str | None = None, *, data_dir: Path | str | None = None, timeframe: str = "1h",
) -> dict[str, str]:
    """Restore per-pair OHLCV feathers from *.feather.pre_cg.bak snapshots."""
    tf, _ = _timeframe_delta(timeframe)
    ohlcv_root = Path(data_dir) if data_dir is not None else _default_ohlcv_dir()
    restored: dict[str, str] = {}
    for raw_pair in _discover_any_pairs(pairs, ohlcv_root=ohlcv_root, tf=tf):
        canon_pair, sanitized, _ = _normalize_pair(raw_pair)
        target = _resolve_target_feather(ohlcv_root, sanitized, tf)
        bak = target.with_suffix(".feather.pre_cg.bak")
        if bak.exists():
            shutil.copy2(bak, target)
            restored[canon_pair] = "restored"
        else:
            restored[canon_pair] = "missing"
    return restored
