"""Layer 2 Coinglass/LSR collector, causal merger, denoised ranking & crowding filter."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from agent_market import paths as repo_paths
from .data import _write_feather_atomic
from .paths import resolve_pairs
from .timeframes import TIMEFRAME_MINUTES

_LSR_SOURCE_MAP: tuple[tuple[str, str], ...] = (
    ("ratio", "lsr_ratio"), ("ratio_30m", "lsr_ratio_30m"), ("fresh_vs_stock_log_ratio", "lsr_fresh_vs_stock_log"),
    ("delta_30m", "lsr_delta_30m"), ("delta_4h", "lsr_delta_4h"), ("whale_ratio", "lsr_whale_ratio"),
    ("whale_delta_30m", "lsr_whale_delta_30m"), ("short_profit_share", "lsr_short_profit_share"),
)
LSR_COLS: list[str] = [dst for _, dst in _LSR_SOURCE_MAP]
_TS_COLS: tuple[str, ...] = ("date", "updated_at", "calculated_at", "whale_snapshot_ts", "ov_update_time", "whale_update_time")
_EXTRA_TF_MINUTES: dict[str, int] = {**TIMEFRAME_MINUTES, "30m": 30, "1d": 1440}


def _to_float(val: Any) -> float:
    if val is None or isinstance(val, bool) or val == "":
        return np.nan
    try:
        out = float(val)
        return out if math.isfinite(out) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _to_utc_ts(val: Any, *, unit: str) -> tuple[pd.Timestamp, float]:
    num = _to_float(val) if not isinstance(val, pd.Timestamp) else np.nan
    if math.isfinite(num) and num > 0.0:
        ts = pd.Timestamp(num, unit=unit, tz="UTC")
        return (ts.as_unit("ns") if hasattr(ts, "as_unit") else ts), (num if unit == "s" else num / 1000.0)
    ts = pd.to_datetime(val, utc=True, errors="coerce") if isinstance(val, (pd.Timestamp, str)) and val != "" else pd.NaT
    ts = ts.as_unit("ns") if (not pd.isna(ts) and hasattr(ts, "as_unit")) else ts
    return (pd.NaT, np.nan) if pd.isna(ts) else (ts, float(ts.value) / 1e9)


def _normalize_pair(raw: str) -> tuple[str, str]:
    s = str(raw or "").strip().upper()
    if not s:
        raise ValueError("pair/symbol must be non-empty")
    if "/" in s or "_" in s:
        parts = [p for p in s.split("/" if "/" in s else "_") if p]
        quote = (parts[1].split(":", 1)[0] if len(parts) > 1 else "") or "USDT"
        return parts[0], f"{parts[0]}/{quote}"
    base = s[:-4] if (s.endswith("USDT") and len(s) > 4) else s
    return base, f"{base}/USDT"


def _profit_share(row: Mapping[str, Any], direct_key: str, num_key: str, den_key: str) -> float:
    num, den = _to_float(row.get(num_key)), _to_float(row.get(den_key))
    return float(num / max(1.0, den)) if math.isfinite(num + den) else _to_float(row.get(direct_key))


def _resolve_client(client: Any) -> Any:
    if client is None:
        from .coinglass_client import CoinglassClient
        return CoinglassClient()
    return client


def _header_ci(headers: Mapping[str, str] | None, name: str) -> str | None:
    return next((v for k, v in (headers or {}).items() if str(k).lower() == name.lower()), None)


def _extract_rows(payload: Any) -> list[Mapping[str, Any]]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, Mapping)]
    if isinstance(payload, Mapping):
        for key in ("data", "signals", "ranking", "rows", "items"):
            if isinstance(payload.get(key), list):
                return [r for r in payload[key] if isinstance(r, Mapping)]
    return []


def _sort_utc_frame(df: pd.DataFrame, *, dedupe: bool = True, ts_cols: Sequence[str] = _TS_COLS) -> pd.DataFrame:
    out = df.copy()
    for col in ts_cols:
        if col in out.columns:
            s = pd.to_datetime(out[col], utc=True, errors="coerce")
            out[col] = s.dt.as_unit("ns") if hasattr(s.dt, "as_unit") else s
    out = out.dropna(subset=["date"])
    if out.empty:
        return out.reset_index(drop=True)
    out["_ns"] = out["date"].astype("int64")
    if dedupe:
        out = out.drop_duplicates(subset=["_ns"], keep="last")
    order = np.argsort(out["_ns"].to_numpy(dtype=np.int64, copy=False), kind="stable")
    return out.iloc[order].drop(columns=["_ns"]).reset_index(drop=True)


def parse_lsr_signal_row(row: Mapping[str, Any], *, default_updated_at: Any = None) -> dict[str, Any] | None:
    """Normalize one Manual v4 LSR signal/ranking row; returns None when found is False."""
    if not isinstance(row, Mapping) or row.get("found") is False:
        return None
    raw_sym = str(row.get("symbol") or row.get("pair") or "").strip().upper()
    if not raw_sym:
        return None
    base_sym, canonical_pair = _normalize_pair(raw_sym)
    symbol = raw_sym if ("/" not in raw_sym and "_" not in raw_sym and raw_sym.endswith("USDT")) else f"{base_sym}USDT"

    long_notional, short_notional = _to_float(row.get("long_notional")), _to_float(row.get("short_notional"))
    ratio = _to_float(row.get("ratio"))
    if not math.isfinite(ratio) and math.isfinite(long_notional + short_notional) and short_notional > 0:
        ratio = long_notional / short_notional
    ratio_30m, delta_30m = _to_float(row.get("ratio_30m")), _to_float(row.get("delta_30m"))
    ratio_30m_ago = ratio - delta_30m if math.isfinite(ratio + delta_30m) else np.nan
    fresh_log = math.log((ratio_30m + 1e-6) / (ratio + 1e-6)) if (math.isfinite(ratio + ratio_30m) and ratio > 0.0 and ratio_30m > 0.0) else np.nan
    whale_lq, whale_sq = _to_float(row.get("whale_long_qty")), _to_float(row.get("whale_short_qty"))
    whale_ratio = _to_float(row.get("whale_ratio"))
    if not math.isfinite(whale_ratio) and math.isfinite(whale_lq + whale_sq) and whale_sq > 0:
        whale_ratio = whale_lq / whale_sq

    updated_ts, updated_sec = _to_utc_ts(row.get("updated_at") if row.get("updated_at") is not None else default_updated_at, unit="s")
    calc_ts, _ = _to_utc_ts(row.get("calculated_at"), unit="s")
    whale_snap_ts, _ = _to_utc_ts(row.get("whale_snapshot_ts"), unit="s")
    ov_ts, ov_sec = _to_utc_ts(row.get("ov_update_time"), unit="ms")
    whale_upd_ts, _ = _to_utc_ts(row.get("whale_update_time"), unit="ms")
    ov_lag = max(0.0, updated_sec - ov_sec) if math.isfinite(updated_sec + ov_sec) else np.nan

    return {
        "date": updated_ts if not pd.isna(updated_ts) else calc_ts, "symbol": symbol, "pair": canonical_pair,
        "ratio": ratio, "ratio_30m": ratio_30m, "ratio_30m_ago_implied": ratio_30m_ago,
        "fresh_vs_stock_log_ratio": fresh_log, "delta_30m": delta_30m, "delta_4h": _to_float(row.get("delta_4h")),
        "long_notional": long_notional, "short_notional": short_notional,
        "long_traders": _to_float(row.get("long_traders")), "short_traders": _to_float(row.get("short_traders")),
        "oi_mcap_ratio": _to_float(row.get("oi_mcap_ratio")), "whale_ratio": whale_ratio,
        "whale_long_qty": whale_lq, "whale_short_qty": whale_sq, "whale_ratio_30m_ago": _to_float(row.get("whale_ratio_30m_ago")),
        "whale_delta_30m": _to_float(row.get("whale_delta_30m")), "whale_delta_4h": _to_float(row.get("whale_delta_4h")),
        "long_profit_share": _profit_share(row, "long_profit_share", "ov_long_profit_traders", "ov_long_traders"),
        "short_profit_share": _profit_share(row, "short_profit_share", "ov_short_profit_traders", "ov_short_traders"),
        "whale_long_profit_share": _profit_share(row, "whale_long_profit_share", "ov_long_profit_whales", "ov_long_whales"),
        "whale_short_profit_share": _profit_share(row, "whale_short_profit_share", "ov_short_profit_whales", "ov_short_whales"),
        "updated_at": updated_ts, "calculated_at": calc_ts, "whale_snapshot_ts": whale_snap_ts,
        "ov_update_time": ov_ts, "whale_update_time": whale_upd_ts, "ov_lag_seconds": ov_lag,
    }


def collect_lsr_batch_snapshot(
    pairs: Sequence[str] | str, *, mode: str = "trader",
    lsr_dir: Path | str | None = None, client: Any = None, chunk_size: int = 30,
) -> dict[str, Any]:
    """Fetch `/api/lsr/signals` in chunks and append deduplicated UTC history per pair."""
    mode_s, step = str(mode or "").strip().lower(), int(chunk_size)
    if mode_s not in {"trader", "whale"} or step < 1:
        raise ValueError(f"invalid mode={mode!r} or chunk_size={chunk_size!r}")

    sym_to_pair: dict[str, str] = {}
    for item in ([p.strip() for p in pairs.split(",") if p.strip()] if isinstance(pairs, str) else pairs):
        sym, pair = _normalize_pair(str(item))
        sym_to_pair.setdefault(sym, pair)
    ordered_syms = list(sym_to_pair)
    out_root = Path(lsr_dir) if lsr_dir is not None else (repo_paths.user_data_root() / "data" / "lsr")
    http, grouped, missing_symbols = _resolve_client(client), {}, []

    for idx in range(0, len(ordered_syms), step):
        chunk = ordered_syms[idx : idx + step]
        payload, _ = http.get_json("/api/lsr/signals", params={"symbols": ",".join(chunk), "mode": mode_s}, expect="success_true")
        top_upd = payload.get("updated_at") if isinstance(payload, Mapping) else None
        seen: set[str] = set()
        for raw_row in _extract_rows(payload):
            raw_sym = str(raw_row.get("symbol") or raw_row.get("pair") or "").strip().upper()
            base_sym = _normalize_pair(raw_sym)[0] if raw_sym else ""
            if base_sym:
                seen.add(base_sym)
            parsed = parse_lsr_signal_row(raw_row, default_updated_at=top_upd)
            if parsed is None:
                missing_symbols.append(raw_sym or f"{base_sym}USDT")
                continue
            parsed["pair"] = pair = sym_to_pair.get(base_sym, parsed["pair"])
            grouped.setdefault(pair, []).append(parsed)
        missing_symbols.extend(f"{sym}USDT" for sym in chunk if sym not in seen)

    saved_pairs, rows_by_pair = [], {}
    for pair, new_rows in grouped.items():
        new_df = _sort_utc_frame(pd.DataFrame(new_rows))
        if new_df.empty:
            continue
        target = out_root / f"{pair.replace('/', '_')}-lsr.feather"
        combined = _sort_utc_frame(pd.concat([pd.read_feather(target), new_df], ignore_index=True) if target.exists() else new_df)
        _write_feather_atomic(combined, target)
        saved_pairs.append(pair)
        rows_by_pair[pair] = int(len(combined))
    return {"saved_pairs": saved_pairs, "missing_symbols": missing_symbols, "rows_by_pair": rows_by_pair}


def merge_lsr_features(
    pairs: Sequence[str] | str | None = None, *, data_dir: Path | str | None = None,
    lsr_dir: Path | str | None = None, timeframe: str = "1h", max_staleness_hours: float = 12.0,
) -> dict[str, str]:
    """Causally merge per-pair LSR snapshots (`snapshot_date <= bar_close`) onto OHLCV feathers."""
    tf = str(timeframe or "1h").strip().lower()
    if tf not in _EXTRA_TF_MINUTES or float(max_staleness_hours) <= 0.0:
        raise ValueError(f"invalid timeframe={timeframe!r} or max_staleness_hours={max_staleness_hours!r}")

    ohlcv_root = Path(data_dir) if data_dir is not None else (repo_paths.user_data_root() / "data" / "kucoin")
    snap_root = Path(lsr_dir) if lsr_dir is not None else (repo_paths.user_data_root() / "data" / "lsr")
    bar_delta, tol = pd.Timedelta(minutes=_EXTRA_TF_MINUTES[tf]), pd.Timedelta(hours=float(max_staleness_hours))
    results: dict[str, str] = {}

    for raw_pair in resolve_pairs(pairs, data_dir=ohlcv_root, timeframe=tf):
        _, pair = _normalize_pair(raw_pair)
        sanitized = pair.replace("/", "_")
        p_ohlcv = ohlcv_root / f"{sanitized}-{tf}.feather"
        if not p_ohlcv.exists():
            fut_tok = f"{sanitized}_USDT" if sanitized.endswith("_USDT") else sanitized
            fut_cand = ohlcv_root / f"{fut_tok}-{tf}-futures.feather"
            if fut_cand.exists():
                p_ohlcv = fut_cand
        p_lsr = snap_root / f"{sanitized}-lsr.feather"
        if not p_ohlcv.exists() or not p_lsr.exists():
            results[pair] = "missing"
            continue
        df = _sort_utc_frame(pd.read_feather(p_ohlcv), dedupe=False, ts_cols=("date",)).drop(columns=LSR_COLS, errors="ignore")
        lsr = _sort_utc_frame(pd.read_feather(p_lsr))
        lsr_small = pd.DataFrame({"__bar_close__": lsr["date"]})
        for src_col, dst_col in _LSR_SOURCE_MAP:
            col_name = src_col if src_col in lsr.columns else dst_col
            lsr_small[dst_col] = pd.to_numeric(lsr[col_name], errors="coerce") if col_name in lsr.columns else np.nan
        bak = p_ohlcv.with_suffix(".feather.pre_lsr.bak")
        if not bak.exists():
            _write_feather_atomic(df, bak)
        merged = pd.merge_asof(df.assign(__bar_close__=df["date"] + bar_delta), lsr_small, on="__bar_close__", direction="backward", tolerance=tol)
        _write_feather_atomic(merged.drop(columns=["__bar_close__"]).replace([np.inf, -np.inf], np.nan), p_ohlcv)
        results[pair] = f"+{len(LSR_COLS)} cols"
    return results


def fetch_filtered_lsr_ranking(
    mode: str = "trader", *, sort: str = "ratio", order: str = "desc", limit: int = 50, max_pages: int = 5,
    min_total_notional_usd: float = 5_000_000.0, min_side_notional_usd: float = 250_000.0,
    min_traders: int = 80, require_positive_oi_mcap: bool = True,
    if_none_match: str | None = None, client: Any = None,
) -> dict[str, Any]:
    """Paginate `/api/lsr/ranking` (`1 <= limit <= 50`) and drop illiquid/equity-perp noise."""
    mode_s, order_s = str(mode or "").strip().lower(), str(order or "desc").strip().lower()
    if mode_s not in {"trader", "whale"} or order_s not in {"asc", "desc"}:
        raise ValueError(f"invalid mode={mode!r} or order={order!r}")
    if isinstance(limit, bool) or not (1 <= int(limit) <= 50) or int(max_pages) < 1:
        raise ValueError(f"limit must satisfy 1 <= limit <= 50 and max_pages >= 1 (got limit={limit!r}, max_pages={max_pages!r})")

    http, offset, pages_fetched, raw_count, kept, etag = _resolve_client(client), 0, 0, 0, [], if_none_match
    while pages_fetched < int(max_pages):
        params = {"mode": mode_s, "sort": str(sort), "order": order_s, "limit": int(limit), "offset": offset}
        payload, headers = http.get_json("/api/lsr/ranking", params=params, expect="success_true", if_none_match=if_none_match if pages_fetched == 0 else None)
        etag = (_header_ci(headers, "etag") or etag) if pages_fetched == 0 else etag
        is_304 = payload is None or (_header_ci(headers, ":status") or _header_ci(headers, "status")) == "304"
        if is_304 or (isinstance(payload, Mapping) and (payload.get("not_modified") is True or payload.get("status") in (304, "304", "not_modified"))):
            return {"status": "not_modified", "etag": etag, "mode": mode_s, "pages_fetched": 0, "raw_count": 0, "filtered_out_count": 0, "rows": []}

        pages_fetched += 1
        top_upd = payload.get("updated_at") if isinstance(payload, Mapping) else None
        page_rows = _extract_rows(payload)
        raw_count += len(page_rows)
        for raw_row in page_rows:
            parsed = parse_lsr_signal_row(raw_row, default_updated_at=top_upd)
            if parsed is None:
                continue
            ln, sn, lt, st, oi_mcap = parsed["long_notional"], parsed["short_notional"], parsed["long_traders"], parsed["short_traders"], parsed["oi_mcap_ratio"]
            ok_total = min_total_notional_usd <= 0 or (math.isfinite(ln + sn) and (ln + sn) >= min_total_notional_usd)
            ok_side = min_side_notional_usd <= 0 or (math.isfinite(ln + sn) and min(ln, sn) >= min_side_notional_usd)
            ok_traders = min_traders <= 0 or (math.isfinite(lt + st) and (lt + st) >= min_traders)
            ok_mcap = not require_positive_oi_mcap or (math.isfinite(oi_mcap) and oi_mcap > 0.0)
            if ok_total and ok_side and ok_traders and ok_mcap:
                kept.append(parsed)

        meta = payload["pagination"] if (isinstance(payload, Mapping) and "has_more" not in payload and isinstance(payload.get("pagination"), Mapping)) else (payload if isinstance(payload, Mapping) else {})
        next_off = meta.get("next_offset")
        if not bool(meta.get("has_more")) or next_off is None or int(next_off) <= offset or not page_rows:
            break
        offset = int(next_off)
    return {"status": "ok", "etag": etag, "mode": mode_s, "pages_fetched": pages_fetched, "raw_count": raw_count, "filtered_out_count": raw_count - len(kept), "rows": kept}


def apply_lsr_crowding_filter(
    weights: Mapping[str, float], snapshots: Mapping[str, Mapping[str, Any]], *, damp_factor: float = 0.5,
) -> dict[str, float]:
    """Damp weights fighting heavily in-profit whale walls without fresh 30m cohort support."""
    dfac = float(damp_factor)
    if not (0.0 <= dfac <= 1.0):
        raise ValueError(f"damp_factor must satisfy 0.0 <= damp_factor <= 1.0, got {damp_factor!r}")
    by_pair = {_normalize_pair(str(k))[1]: s for k, s in snapshots.items() if isinstance(s, Mapping) and str(k).strip()}
    out: dict[str, float] = {}
    for key, raw_w in weights.items():
        w = float(raw_w)
        snap = snapshots[key] if key in snapshots else (by_pair.get(_normalize_pair(str(key))[1]) if str(key).strip() else None)
        if w == 0.0 or not isinstance(snap, Mapping):
            out[key] = w
            continue
        wr, r30 = _to_float(snap.get("whale_ratio")), _to_float(snap.get("ratio_30m"))
        ws_ps = _profit_share(snap, "whale_short_profit_share", "ov_short_profit_whales", "ov_short_whales")
        wl_ps = _profit_share(snap, "whale_long_profit_share", "ov_long_profit_whales", "ov_long_whales")
        if w > 0.0 and math.isfinite(wr + ws_ps + r30) and wr < 0.25 and ws_ps >= 0.85 and r30 < 1.0:
            w *= dfac
        elif w < 0.0 and math.isfinite(wr + wl_ps + r30) and wr > 4.0 and wl_ps >= 0.85 and r30 > 1.0:
            w *= dfac
        out[key] = w
    return out


def restore_lsr_backup(
    pairs: Sequence[str] | str | None = None, *, data_dir: Path | str | None = None, timeframe: str = "1h",
) -> dict[str, str]:
    """Restore per-pair OHLCV feathers from *.feather.pre_lsr.bak snapshots."""
    import shutil
    tf = str(timeframe or "1h").strip().lower()
    ohlcv_root = Path(data_dir) if data_dir is not None else (repo_paths.user_data_root() / "data" / "kucoin")
    restored: dict[str, str] = {}
    for raw_pair in resolve_pairs(pairs, data_dir=ohlcv_root, timeframe=tf):
        _, pair = _normalize_pair(raw_pair)
        sanitized = pair.replace("/", "_")
        target = ohlcv_root / f"{sanitized}-{tf}.feather"
        if not target.exists():
            fut_tok = f"{sanitized}_USDT" if sanitized.endswith("_USDT") else sanitized
            fut_cand = ohlcv_root / f"{fut_tok}-{tf}-futures.feather"
            if fut_cand.exists():
                target = fut_cand
        bak = target.with_suffix(".feather.pre_lsr.bak")
        if bak.exists():
            shutil.copy2(bak, target)
            restored[pair] = "restored"
        else:
            restored[pair] = "missing"
    return restored


__all__ = ["LSR_COLS", "apply_lsr_crowding_filter", "collect_lsr_batch_snapshot", "fetch_filtered_lsr_ranking", "merge_lsr_features", "parse_lsr_signal_row", "restore_lsr_backup"]
