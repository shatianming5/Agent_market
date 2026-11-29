"""Layer 3: KOL macro consensus risk brake & cross-exchange funding overlay (Manual v4 §5.2 & §5.3)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

CONSENSUS_SIGNALS_PATH = "/api/lsr/consensus/v1/signals"
FUNDING_ARBITRAGE_PATH = "/api/lsr/funding-rate/arbitrage"


def _resolve_client(client: Any = None) -> Any:
    if client is None:
        from .coinglass_client import CoinglassClient
        return CoinglassClient()
    return client


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _base_symbol(value: str) -> str:
    raw = re.split(r"[/_-]", str(value or "").strip().upper().split(":")[0])[0].strip()
    return raw[:-4] if raw.endswith("USDT") and len(raw) > 4 else raw


def _canonical_pair(value: str) -> str:
    raw = str(value or "").strip().upper().split(":")[0].replace("_", "/")
    parts = [s.strip() for s in raw.split("/", 1)] if "/" in raw else []
    return f"{parts[0]}/{parts[1]}" if len(parts) == 2 else (f"{b}/USDT" if (b := _base_symbol(raw)) else "")


def _extract_warnings(item: Mapping[str, Any]) -> tuple[str, ...]:
    raw = item.get("warning", item.get("warnings"))
    items = () if raw is None else ((raw,) if isinstance(raw, str) or not isinstance(raw, Iterable) else raw)
    return tuple(s for x in items if x is not None and (s := str(x).strip()))


def _normalize_interval(value: Any) -> float | str | None:
    if value is None or isinstance(value, bool):
        return None
    text = re.sub(r"\s*(?:hours?|hrs?|h)$", "", str(value).strip().lower())
    return None if not text else (num if (num := _optional_float(text)) is not None else text)


@dataclass(frozen=True)
class RiskBrakeDecision:
    anchor_symbol: str
    status: str
    direction: str
    trust_adjusted_bias: float | None
    confidence: float
    max_net_long_scale: float
    max_net_short_scale: float
    snapshot_age_hours: float | None
    warnings: tuple[str, ...] = ()
    missing_symbols: tuple[str, ...] = ()
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "warnings": list(self.warnings), "missing_symbols": list(self.missing_symbols)}

    def __getitem__(self, key: str) -> Any: return self.to_dict()[key]
    def get(self, key: str, default: Any = None) -> Any: return self.to_dict().get(key, default)


def fetch_consensus_signals(symbols: Sequence[str] | str | None = None, *, client: Any = None) -> dict[str, Any]:
    """Fetch `/api/lsr/consensus/v1/signals` and explicitly track skipped symbols."""
    raw_syms = [] if symbols is None else (symbols.replace(";", ",").split(",") if isinstance(symbols, str) else list(symbols))
    requested = list(dict.fromkeys(s for item in raw_syms if (s := _base_symbol(str(item)))))
    params = {"symbols": ",".join(requested)} if requested else None
    payload, meta = _resolve_client(client).get_json(CONSENSUS_SIGNALS_PATH, params=params, expect="any_json")
    if not isinstance(payload, list):
        raise ValueError(f"expected top-level JSON list from {CONSENSUS_SIGNALS_PATH}, got {type(payload).__name__}")
    signals_by_symbol = {
        base: {**dict(item), "base_symbol": base, "warnings": list(_extract_warnings(item))}
        for item in payload
        if isinstance(item, Mapping) and (base := _base_symbol(str(item.get("display_symbol") or item.get("symbol") or "")))
    }
    return {
        "signals": signals_by_symbol, "raw_items": list(payload), "requested_symbols": requested,
        "returned_symbols": list(signals_by_symbol.keys()),
        "missing_symbols": [sym for sym in requested if sym not in signals_by_symbol], "meta": dict(meta or {}),
    }


def compute_macro_risk_brake(
    consensus_data: Mapping[str, Any] | Sequence[Mapping[str, Any]], *, anchor_symbol: str = "BTC",
    max_age_hours: float = 26.0, bias_threshold: float = 0.03, max_cut: float = 0.6, min_scale: float = 0.30,
) -> RiskBrakeDecision:
    """Compute Manual v4 §5.3 BTC-anchored net-exposure brake scales."""
    anchor = _base_symbol(anchor_symbol) or "BTC"
    missing_symbols: tuple[str, ...] = ()
    if isinstance(consensus_data, Mapping) and isinstance(consensus_data.get("signals"), Mapping):
        signals_map = {_base_symbol(str(k)): dict(v) for k, v in consensus_data["signals"].items() if isinstance(v, Mapping)}
        missing_symbols = tuple(_base_symbol(str(s)) for s in (consensus_data.get("missing_symbols") or ()))
    elif isinstance(consensus_data, Mapping):
        signals_map = {_base_symbol(str(k)): dict(v) for k, v in consensus_data.items() if isinstance(v, Mapping)}
    elif isinstance(consensus_data, Sequence) and not isinstance(consensus_data, (str, bytes)):
        signals_map = {b: dict(r) for r in consensus_data if isinstance(r, Mapping) and (b := _base_symbol(str(r.get("display_symbol") or r.get("symbol") or "")))}
    else:
        raise TypeError(f"unsupported consensus_data type: {type(consensus_data).__name__}")

    item = signals_map.get(anchor)
    if item is None:
        missing = missing_symbols if anchor in missing_symbols else (*missing_symbols, anchor)
        return RiskBrakeDecision(anchor, "stale_or_warned", "unknown", None, 0.0, 1.0, 1.0, None, (), missing, f"anchor_missing:{anchor}")

    age, bias, warnings = _optional_float(item.get("snapshot_age_hours")), _optional_float(item.get("trust_adjusted_bias")), _extract_warnings(item)
    issues = [
        *(["invalid_snapshot_age"] if (age is None or age < 0.0) else ([f"stale_snapshot:{age:.2f}h>{float(max_age_hours):.2f}h"] if age > float(max_age_hours) else [])),
        *([f"warning:{','.join(warnings)}"] if warnings else []),
        *(["missing_trust_adjusted_bias"] if bias is None else []),
    ]
    if issues:
        return RiskBrakeDecision(anchor, "stale_or_warned", "unknown", bias, 0.0, 1.0, 1.0, age, warnings, missing_symbols, "; ".join(issues))

    assert bias is not None
    confidence = round(min(1.0, abs(bias) * 10.0), 12)
    scaled = round(max(float(min_scale), 1.0 - float(max_cut) * confidence), 12)
    if bias < -float(bias_threshold):
        return RiskBrakeDecision(anchor, "ok", "short", bias, confidence, scaled, 1.0, age, warnings, missing_symbols, f"bearish_consensus:bias={bias:.4f}")
    if bias > float(bias_threshold):
        return RiskBrakeDecision(anchor, "ok", "long", bias, confidence, 1.0, scaled, age, warnings, missing_symbols, f"bullish_consensus:bias={bias:.4f}")
    return RiskBrakeDecision(anchor, "ok", "neutral", bias, confidence, 1.0, 1.0, age, warnings, missing_symbols, f"neutral_consensus:bias={bias:.4f}")


def fetch_funding_arbitrage_candidates(
    *, client: Any = None, sort: str = "apr", order: str = "desc", exchanges: Sequence[str] | str | None = None,
    allowed_exchanges: Iterable[str] | str | None = None, min_leg_oi_usd: float = 1_000_000.0, confirm_non_coinglass_units: bool = False,
) -> dict[str, Any]:
    """Fetch & validate `/api/lsr/funding-rate/arbitrage` under Manual v4 §5.2 rules."""
    params: dict[str, Any] = {"sort": sort, "order": order}
    if exchanges and (ex_str := (exchanges.strip() if isinstance(exchanges, str) else ",".join(str(x).strip() for x in exchanges if str(x).strip()))):
        params["exchange_list"] = ex_str
    payload, meta = _resolve_client(client).get_json(FUNDING_ARBITRAGE_PATH, params=params, expect="success_true")
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object from {FUNDING_ARBITRAGE_PATH}, got {type(payload).__name__}")
    source = str(payload.get("source") or "").strip().lower()
    unit_verified = (source == "coinglass") or bool(confirm_non_coinglass_units)
    raw_items = payload.get("data") or []
    if not isinstance(raw_items, list):
        raise ValueError("arbitrage payload 'data' must be a list")

    allowed_set = (
        {str(x).strip().lower() for x in (allowed_exchanges.split(",") if isinstance(allowed_exchanges, str) else allowed_exchanges) if str(x).strip()}
        if allowed_exchanges is not None else None
    )
    oi_keys = ("open_interest_usd", "oi_usd", "openInterestUsd", "open_interest")
    _oi = lambda leg, top, s: next((_optional_float(leg[k]) for k in oi_keys if leg.get(k) is not None), _optional_float(top.get(f"{s}_oi_usd")))

    candidates: list[dict[str, Any]] = []
    filtered_exchange = filtered_oi = 0
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        buy = item.get("buy") if isinstance(item.get("buy"), Mapping) else {}
        sell = item.get("sell") if isinstance(item.get("sell"), Mapping) else {}
        buy_ex = str(buy.get("exchange") or buy.get("exchange_name") or buy.get("exchangeName") or "").strip()
        sell_ex = str(sell.get("exchange") or sell.get("exchange_name") or sell.get("exchangeName") or "").strip()
        if allowed_set is not None and (not buy_ex or not sell_ex or buy_ex.lower() not in allowed_set or sell_ex.lower() not in allowed_set):
            filtered_exchange += 1
            continue
        buy_oi, sell_oi = _oi(buy, item, "buy"), _oi(sell, item, "sell")
        min_oi = min(buy_oi, sell_oi) if (buy_oi is not None and sell_oi is not None) else None
        if float(min_leg_oi_usd) > 0.0 and (min_oi is None or min_oi < float(min_leg_oi_usd)):
            filtered_oi += 1
            continue
        # Manual v4 §5.2: read ONLY raw percent fields; NEVER read 100x *_pct fields or coerce None to 0.0.
        funding, fee, spread, apr = (_optional_float(item.get(k)) for k in ("funding", "fee", "spread", "apr"))
        buy_iv, sell_iv = buy.get("funding_rate_interval"), sell.get("funding_rate_interval")
        nb, ns = _normalize_interval(buy_iv), _normalize_interval(sell_iv)
        interval_matched = nb is not None and ns is not None and nb == ns
        cost_complete = fee is not None and spread is not None
        first_net = roundtrip_cost = breakeven = None
        if unit_verified and cost_complete and interval_matched and funding is not None:
            assert fee is not None and spread is not None
            first_net = round(funding - fee + spread, 12)
            roundtrip_cost = round(fee + max(0.0, -spread), 12)
            breakeven = round(roundtrip_cost / funding, 12) if funding > 0.0 else None
        base = _base_symbol(str(item.get("symbol") or ""))
        candidates.append({
            "symbol": base, "pair": f"{base}/USDT" if base else "", "source": source, "unit_verified": unit_verified,
            "funding": funding, "fee": fee, "spread": spread, "apr": apr, "buy_exchange": buy_ex, "sell_exchange": sell_ex,
            "buy_funding_rate": _optional_float(buy.get("funding_rate")), "sell_funding_rate": _optional_float(sell.get("funding_rate")),
            "buy_funding_rate_interval": buy_iv, "sell_funding_rate_interval": sell_iv, "interval_matched": interval_matched,
            "buy_oi_usd": buy_oi, "sell_oi_usd": sell_oi, "min_leg_oi_usd": min_oi,
            "cost_complete": cost_complete, "first_period_net_pct": first_net,
            "roundtrip_cost_pct": roundtrip_cost, "breakeven_periods": breakeven,
        })
    return {
        "source": source, "unit_verified": unit_verified, "total_raw": len(raw_items),
        "filtered_out_exchange": filtered_exchange, "filtered_out_oi": filtered_oi, "candidates": candidates, "meta": dict(meta or {}),
    }


def _clamp_bar_weights(
    pairs: Sequence[str], weights: Sequence[float], *, max_pos_net: float, max_neg_net: float, adverse_caps: Mapping[str, float]
) -> tuple[list[float], bool, int]:
    out = [float(w) for w in weights]
    adverse_hits = 0
    for idx, pair in enumerate(pairs) if adverse_caps else ():
        cap = adverse_caps.get(_canonical_pair(pair), adverse_caps.get(_base_symbol(pair)))
        if cap is not None and abs(out[idx]) > cap + 1e-12:
            out[idx] = math.copysign(cap, out[idx]) if cap > 0.0 else 0.0
            adverse_hits += 1
    pos_sum, neg_sum = sum(w for w in out if w > 0.0), sum(-w for w in out if w < 0.0)
    net = pos_sum - neg_sum
    if net > max_pos_net + 1e-12 and pos_sum > 0.0:
        scale = max(0.0, (max_pos_net + neg_sum) / pos_sum)
        return [w * scale if w > 0.0 else w for w in out], True, adverse_hits
    if net < -max_neg_net - 1e-12 and neg_sum > 0.0:
        scale = max(0.0, (max_neg_net + pos_sum) / neg_sum)
        return [w * scale if w < 0.0 else w for w in out], True, adverse_hits
    return out, False, adverse_hits


def apply_consensus_brake_to_signals(
    signals: Mapping[str, float] | pd.DataFrame, brake: RiskBrakeDecision | Mapping[str, Any] | None = None, *,
    base_net_cap: float = 1.0, max_net_long_scale: float | None = None, max_net_short_scale: float | None = None,
    adverse_funding_pairs: Iterable[str] | Mapping[str, float] | None = None, adverse_funding_cap: float = 0.0, weight_col: str | None = None,
) -> tuple[dict[str, float] | pd.DataFrame, dict[str, Any]]:
    """Clamp cross-sectional net exposure per bar proportionally on the offending side."""
    long_scale = float(max_net_long_scale if max_net_long_scale is not None else (brake["max_net_long_scale"] if brake is not None else 1.0))
    short_scale = float(max_net_short_scale if max_net_short_scale is not None else (brake["max_net_short_scale"] if brake is not None else 1.0))
    if base_net_cap < 0.0 or long_scale < 0.0 or short_scale < 0.0:
        raise ValueError("base_net_cap and net scales must be non-negative")
    max_pos, max_neg = float(base_net_cap) * long_scale, float(base_net_cap) * short_scale
    adv_key = lambda r: _canonical_pair(str(r)) if ("/" in str(r) or "_" in str(r)) else _base_symbol(str(r))
    adverse_caps = (
        {adv_key(k): abs(float(v)) for k, v in adverse_funding_pairs.items()} if isinstance(adverse_funding_pairs, Mapping)
        else ({adv_key(k): abs(float(adverse_funding_cap)) for k in adverse_funding_pairs} if adverse_funding_pairs is not None else {})
    )

    def _summary(b_nets: Sequence[float], a_nets: Sequence[float], clamped: int, adv_rows: int) -> dict[str, Any]:
        n = len(b_nets)
        return {"total_bars": n, "clamped_bars": clamped, "adverse_capped_rows": adv_rows,
                "before_avg_net": float(sum(b_nets) / n) if n else 0.0, "after_avg_net": float(sum(a_nets) / n) if n else 0.0,
                "before_max_abs_net": float(max((abs(x) for x in b_nets), default=0.0)),
                "after_max_abs_net": float(max((abs(x) for x in a_nets), default=0.0)),
                "max_pos_net_cap": max_pos, "max_neg_net_cap": max_neg}

    if isinstance(signals, Mapping):
        keys, vals = list(signals.keys()), [float(v) for v in signals.values()]
        adj, clamped, adv_hits = _clamp_bar_weights(keys, vals, max_pos_net=max_pos, max_neg_net=max_neg, adverse_caps=adverse_caps)
        return dict(zip(keys, adj)), _summary([sum(vals)], [sum(adj)], int(clamped), adv_hits)
    if not isinstance(signals, pd.DataFrame):
        raise TypeError(f"signals must be a dict or DataFrame, got {type(signals).__name__}")
    col = weight_col or ("target_weight" if "target_weight" in signals.columns else ("rp_target_weight" if "rp_target_weight" in signals.columns else ""))
    if not col or col not in signals.columns or "date" not in signals.columns or "pair" not in signals.columns:
        raise ValueError("signals DataFrame must contain date, pair, and target_weight/rp_target_weight")
    out = signals.copy()
    out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype("float64")
    clamped_bars = adv_total = 0
    before_nets, after_nets = [], []
    for _, idx in out.groupby("date", sort=True).groups.items():
        pairs, vals = out.loc[idx, "pair"].astype(str).tolist(), out.loc[idx, col].tolist()
        adj, clamped, adv_hits = _clamp_bar_weights(pairs, vals, max_pos_net=max_pos, max_neg_net=max_neg, adverse_caps=adverse_caps)
        out.loc[idx, col] = adj
        before_nets.append(float(sum(vals)))
        after_nets.append(float(sum(adj)))
        clamped_bars, adv_total = clamped_bars + int(clamped), adv_total + adv_hits
    if col == "rp_target_weight" and "rp_side" in out.columns:
        out.loc[out[col].abs() <= 1e-12, "rp_side"] = 0
    return out, _summary(before_nets, after_nets, clamped_bars, adv_total)
