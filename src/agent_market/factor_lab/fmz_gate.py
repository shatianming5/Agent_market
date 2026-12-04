"""Explicit-window portfolio gate on FMZ's cloud backtester (weight replay).

FMZ cannot evaluate the repo's factor DSL or read Coinglass / LSR data, so the frozen selection's target weights
are computed here (``factor_pnl.mining_window_signals``) and FMZ only executes them and keeps the account. The
source is sent with the request and never saved to an FMZ strategy.
``run_gate`` requires explicit ``(window_start, window_end)`` (never falling back to ``cfg.real_test3``) and
returns ``STATUS_FAILED`` if FMZ execution fails.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from . import factor_pnl, fmz_gate_strategy
from .fmz_basket import backtest as fmz
from .mining_state import MiningConfig, _effective_portfolio_gate_venue
from .rank_portfolio import RiskConfig, _coerce_utc_timestamp
from .timeframes import timeframe_minutes

STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
FMZ_EXCHANGES = {"okx": "Futures_OKX", "binance": "Futures_Binance"}
ENGINE_PERIODS = {1: "1m", 5: "5m", 15: "15m", 60: "1h"}  # engine period: the signal period, capped at 1h
PACK_PLACEHOLDER = "__FMZ_GATE_PACK__"
STRATEGY_FILE = Path(__file__).with_name("fmz_gate_strategy.py")
FINAL_STATS = "FINAL_STATS="
MAX_GAP_BARS = 1.5  # the equity curve must reach to within this many bars of the window end


def _ms(value: Any) -> int:
    return int(_coerce_utc_timestamp(value).timestamp() * 1000)


def build_pack(signals: pd.DataFrame, risk_cfg: RiskConfig, *, end: Any, min_notional_usd: float) -> Dict[str, Any]:
    """``{signal bar open ms: {coin: [target weight, stop_pct, liq_distance]}}`` for the bars where any of the
    three differs from the previous bar's, the rebalance bars (where the local ledger lets a stopped side back
    in), plus what the strategy needs to trade them.

    FMZ acts on a signal bar when the next bar opens, so bars whose next bar opens at or after ``end`` are left
    out (the local ledger books no P&L on them either).
    """
    bar_ms = timeframe_minutes(risk_cfg.timeframe) * 60_000
    end_ms = _ms(end)
    targets: Dict[str, Dict[str, List[float]]] = {}
    rebalances: List[str] = []
    prev: Dict[str, List[float]] = {}
    for date, g in signals.groupby("date", sort=True):
        ms = _ms(date)
        if ms + bar_ms >= end_ms:
            break
        if "rp_rebalance" not in g or g["rp_rebalance"].any():  # without the column the ledger latches no stop
            rebalances.append(str(ms))
        g = g[g["rp_target_weight"].abs() > 1e-12]
        cur = {str(p).split(":")[0].replace("/", "_"):  # 0 -> 0.02 / 999.0: as _side_returns
               [float(w), float(s) if float(s) > 0 else 0.02, float(q) if float(q) > 0 else 999.0]
               for p, w, s, q in zip(g["pair"], g["rp_target_weight"], g["rp_stop_pct"], g["rp_liq_distance"])}
        if cur != prev:  # the ledger reads stop and liquidation distance from every row, not only on weight changes
            targets[str(ms)] = cur
        prev = cur
    return {
        "bar_sec": bar_ms // 1000,
        "coins": sorted({c for t in targets.values() for c in t}),
        "targets": targets,
        "rebalances": rebalances,
        "risk": {
            "daily_loss_limit": float(risk_cfg.daily_loss_limit), "weekly_loss_limit": float(risk_cfg.weekly_loss_limit),
            "drawdown_safe_mode": float(risk_cfg.drawdown_safe_mode),
            "leverage": int(math.ceil(float(risk_cfg.leverage_cap))), "min_notional_usd": float(min_notional_usd),
            "stop_mode": str(risk_cfg.stop_mode or "stateful").strip().lower(),
        },
    }


def build_source(pack: Mapping[str, Any]) -> str:
    """The strategy file with the pack embedded (zlib + base64 JSON)."""
    raw = json.dumps(pack, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return STRATEGY_FILE.read_text(encoding="utf-8").replace(
        PACK_PLACEHOLDER, base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"))


def _validate_window(window_start: Any, window_end: Any, caller: str) -> Tuple[pd.Timestamp, pd.Timestamp]:
    if window_start in (None, "") or window_end in (None, ""):
        raise ValueError(f"{caller} requires explicit window_start and window_end (no cfg.real_test3 fallback)")
    s_ts = _coerce_utc_timestamp(window_start)
    e_ts = _coerce_utc_timestamp(window_end)
    if s_ts is None or e_ts is None or e_ts <= s_ts:
        raise ValueError(f"{caller} requires window_start < window_end, got {window_start!r} .. {window_end!r}")
    return s_ts, e_ts


def build_request(
    source: str,
    cfg: MiningConfig,
    risk_cfg: RiskConfig,
    *,
    window_start: Any,
    window_end: Any,
) -> Dict[str, Any]:
    s_ts, e_ts = _validate_window(window_start, window_end, "fmz_gate.build_request")
    venue = _effective_portfolio_gate_venue(cfg)
    if venue not in FMZ_EXCHANGES:
        raise ValueError(f"the FMZ gate supports venues {sorted(FMZ_EXCHANGES)}, got {venue!r}")
    minutes = timeframe_minutes(risk_cfg.timeframe)
    if minutes * 60 not in fmz_gate_strategy.PERIODS:  # the strategy has no FMZ bars to read such a bar from
        raise ValueError(f"the FMZ gate cannot replay {risk_cfg.timeframe!r} signal bars")
    # FMZ slippage is in price ticks, not a ratio, so the ledger's slippage rate rides on the fee
    fee_pct = round((float(risk_cfg.fee_rate) + float(risk_cfg.slippage)) * 100.0, 8)
    begin = s_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    end = e_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "begin": begin, "end": end, "period": ENGINE_PERIODS[min(minutes, 60)],
        "exchanges": [{"exchange": FMZ_EXCHANGES[venue], "pair": "BTC_USDT", "balance": float(cfg.capital_usd),
                       "fee_maker": fee_pct, "fee_taker": fee_pct}],
        "slippage": 0, "source": source, "language": "python",
    }


def judge(run: Mapping[str, Any], pack: Mapping[str, Any], thresholds: Mapping[str, Any], *, end: Any
          ) -> Tuple[List[str], Dict[str, Any], Optional[Dict[str, Any]]]:
    """Violations, result numbers and the strategy's FINAL_STATS of one finished backtest."""
    summary, pts, logs = run["summary"], run["curve_pts"], run["logs"]
    violations: List[str] = []
    if summary.get("status") != "done":
        violations.append(f"backtest status is {summary.get('status')!r}, not 'done'")
    if summary.get("errors"):
        lines = "; ".join(str(x)[:200] for x in (summary.get("error_lines") or [])[:3])
        violations.append(f"backtest reported {summary['errors']} error(s): {lines}")
    raw = next((t for t in reversed(logs) if t.startswith(FINAL_STATS)), None)
    if raw is None:
        return violations + ["no FINAL_STATS in the backtest log"], {}, None
    stats = json.loads(raw[len(FINAL_STATS):])
    if not stats.get("init_equity"):
        return violations + ["the strategy processed no signal bar"], {}, stats
    if stats.get("liquidations"):  # the local ledger ends the book there, and so did the strategy
        return violations + [f"{stats['liquidations']} position(s) moved past the local ledger's liquidation "
                             "distance; the replay ended there"], {}, stats
    init_eq, final_eq = float(stats["init_equity"]), float(stats["final_equity"])

    bar_sec, ts = int(pack["bar_sec"]), [p[0] // 1000 for p in pts]
    # one point per signal bar. FMZ can hand a bar over late, so the spacing is not fixed (seen: 2.5 h on one bar,
    # where FMZ's own 1h and 4h OKX BTC bars stopped for those hours, so most likely FMZ's data has no ticks there)
    breaks = sum(b // bar_sec - a // bar_sec != 1 for a, b in zip(ts, ts[1:]))
    if not ts or breaks:
        violations.append(f"equity curve skips or repeats a {bar_sec} s bar in {breaks} place(s)" if ts
                          else "the backtest recorded no equity curve")
    elif _ms(end) // 1000 - ts[-1] > MAX_GAP_BARS * bar_sec:
        violations.append("equity curve stops before the window end")
    elif len(ts) != stats.get("bars"):  # points missing at the start: the drawdown would be read from part of the run
        violations.append(f"equity curve has {len(ts)} points for the {stats.get('bars')} bars the strategy logged")
    if stats.get("missed_targets"):
        violations.append(f"{stats['missed_targets']} target(s) not executed: FMZ has no such contract or no bar")
    if stats.get("target_bars") != len(pack["targets"]):
        violations.append(f"{stats.get('target_bars')} of {len(pack['targets'])} target bars were replayed")

    ratio = final_eq / init_eq
    peak, max_dd = init_eq, 0.0
    for _, profit in pts:
        equity = init_eq + profit
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak * 100.0)
    trades = int(stats.get("trades", 0))
    if not ratio > thresholds["min_final_equity"]:
        violations.append(f"final_equity_ratio={ratio:.6f} <= {thresholds['min_final_equity']}")
    if not max_dd <= thresholds["max_drawdown_pct"]:
        violations.append(f"max_drawdown_pct={max_dd:.4f} > {thresholds['max_drawdown_pct']}")
    if trades < thresholds["min_trades"]:
        violations.append(f"trades={trades} < {thresholds['min_trades']}")
    return violations, {"final_equity_ratio": ratio, "max_drawdown_pct": max_dd, "trades": trades,
                        "max_bar_lag_sec": max((t % bar_sec for t in ts), default=0)}, stats


def _replay(
    cfg: MiningConfig,
    panel: pd.DataFrame,
    selected: Sequence[Any],
    thresholds: Mapping[str, Any],
    out_dir: Path,
    call: fmz.Call,
    sleep: Callable[[float], None],
    *,
    window_start: Any,
    window_end: Any,
) -> Tuple[List[str], Dict[str, Any]]:
    _validate_window(window_start, window_end, "fmz_gate._replay")
    from . import holdout_audit

    with holdout_audit._suppress_sub_looks():  # noqa: SLF001
        signals, errors, risk_cfg, warmup = factor_pnl.mining_window_signals(
            panel, selected, cfg, start=window_start, end=window_end
        )
    if errors:  # the local ledger counts such a factor as zero; here the frozen set must evaluate in full
        raise RuntimeError(f"factor(s) failed to evaluate on [{window_start}, {window_end}): "
                           + "; ".join(f"{e['name']} ({e['error'][:80]})" for e in errors))
    pack = build_pack(signals, risk_cfg, end=window_end, min_notional_usd=float(cfg.min_notional_usd))
    source = build_source(pack)
    request = build_request(source, cfg, risk_cfg, window_start=window_start, window_end=window_end)
    run = fmz.run_backtest(request, call, sleep)
    violations, numbers, stats = judge(run, pack, thresholds, end=window_end)
    exchange = request["exchanges"][0]
    result = {
        "task_id": run["task_id"], "exchange": exchange["exchange"], "period": request["period"],
        "fee_pct": exchange["fee_taker"], **numbers, "target_bars": len(pack["targets"]),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(), "elapsed_sec": run["wall_sec"],
        "curve": str(out_dir / "portfolio_gate_fmz_curve.json"),
        "signal_warmup": warmup,  # panel_covers_warmup False: the first bars were scored on too little history
    }
    Path(result["curve"]).write_text(json.dumps({"task_id": run["task_id"], "final_stats": stats,
                                                 "curve_pts": run["curve_pts"]}), encoding="utf-8")
    return violations, result


def run_gate(
    cfg: MiningConfig,
    panel: pd.DataFrame,
    selected: Sequence[Any],
    *,
    out_dir: Path,
    window_start: Any,
    window_end: Any,
    call: Optional[fmz.Call] = None,
    sleep: Callable[[float], None] = time.sleep,
    window_role: str = "window",
) -> Dict[str, Any]:
    """Replay the frozen selection's explicit-window target weights on FMZ and judge against thresholds."""
    _validate_window(window_start, window_end, "fmz_gate.run_gate")
    from . import holdout_audit

    if holdout_audit._should_record_look():  # noqa: SLF001
        holdout_audit.record_window_look(
            getattr(cfg, "tag", "fmz_gate"),
            window_start,
            window_end,
            source="fmz_gate.run_gate",
            fingerprint_payload={
                "n_selected": len(selected),
                "expressions": [
                    str(c["expression"] if isinstance(c, Mapping) else getattr(c, "expression", c))
                    for c in selected
                ],
                "out_dir": str(out_dir),
            },
            window_role=str(window_role),
            top_level=True,
        )
    thresholds = {
        "min_final_equity": float(cfg.portfolio_gate_min_final_equity),
        "max_drawdown_pct": float(cfg.portfolio_gate_max_drawdown_pct),
        "min_trades": int(cfg.portfolio_gate_min_trades),
    }
    try:
        violations, result = _replay(
            cfg,
            panel,
            selected,
            thresholds,
            Path(out_dir),
            call or fmz.call_tool,
            sleep,
            window_start=window_start,
            window_end=window_end,
        )
    except Exception as exc:  # noqa: BLE001 - no key file, HTTP error, busy slot, engine error: all fail closed
        message = f"{type(exc).__name__}: {exc}"[:300]
        return {"status": STATUS_FAILED, "reason": f"FMZ backtest failed: {message}", "violations": [message],
                "thresholds": thresholds}
    return {
        "status": STATUS_FAILED if violations else STATUS_PASSED,
        "reason": "; ".join(violations) or "FMZ backtest gate passed",
        "violations": violations,
        "thresholds": thresholds,
        "result": result,
    }
