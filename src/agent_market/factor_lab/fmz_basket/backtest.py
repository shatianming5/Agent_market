"""Run the basket strategy on FMZ's cloud backtester and judge the result.

One FMZ account runs one backtest at a time, so every run first waits for the slot. Sources are sent with the
request; nothing is saved to an FMZ strategy. Credentials are read from ~/.config/fmz/mcp.json at call time and
are never printed, logged or written to a result file.
"""
from __future__ import annotations

import calendar
import datetime as dt
import http.client
import json
import math
import statistics as st
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .pack import build_source

KEY_FILE = Path.home() / ".config" / "fmz" / "mcp.json"  # keys: mcp_url, secret_key
SLOT_POLL_SEC = 60
SLOT_MAX_WAIT_SEC = 2 * 3600
MAX_POLLS = 120  # 55 s long-polls: about 2 h for one backtest (a 90-day run takes about 1 min)
# The window the strategy's rules and thresholds were tuned on: every result on it is in-sample.
IN_SAMPLE_BEGIN, IN_SAMPLE_END = "2026-09-01T00:00:00Z", "2026-11-29T20:00:00Z"

# Strategy arguments of FMZ 554997 at their saved defaults.
DEFAULT_PARAMS = {
    "cg_api_key": "", "enable_longs": True, "enable_shorts": True, "exclude_alpha_long": True,
    "enable_maker_exec": True, "enable_native_stop": True, "hedge_btc": True, "max_total_slots": 10,
    "max_side_slots": 6, "max_per_sector": 2, "max_leverage": 20, "risk_per_trade": 0.016,
    "max_coin_exp_pct": 0.25, "max_gross_exp_pct": 2.20, "max_margin_util_pct": 0.42,
    "min_long_score": 0.60, "min_short_score": 0.54, "soft_dd_thresh": 0.040,
    "circuit_breaker_dd": 0.135, "coil_refresh_min": 30,
}
# The 4-group check: group -> (parameter overrides, taker fee %, slippage points).
# stress = 3x slippage and a higher taker fee; strict / loose = entry score lines +-0.03 with risk per trade x0.85 / x1.15.
GROUPS = {
    "std": ({}, 0.045, 2),
    "stress": ({}, 0.06, 6),
    "strict": ({"min_long_score": 0.63, "min_short_score": 0.57, "risk_per_trade": 0.0136}, 0.045, 2),
    "loose": ({"min_long_score": 0.57, "min_short_score": 0.51, "risk_per_trade": 0.0184}, 0.045, 2),
}

Call = Callable[[str, Mapping[str, Any]], Any]


def iso_to_sec(iso: str) -> int:
    return calendar.timegm(time.strptime(iso, "%Y-%m-%dT%H:%M:%SZ"))


def parse_reply(raw: str) -> Any:
    """MCP reply (plain JSON or SSE) -> tool payload; raises on a JSON-RPC or tool error."""
    body = raw
    for line in raw.splitlines():
        if line.startswith("data:"):
            body = line[5:].strip()
            break
    resp = json.loads(body)
    if resp.get("error"):
        raise RuntimeError(f"MCP error: {resp['error']}")
    result = resp.get("result") or {}
    text = result["content"][0]["text"]
    if result.get("isError"):
        raise RuntimeError(f"tool error: {text[:500]}")
    return json.loads(text) if text[:1] in "{[" else text


def call_tool(name: str, arguments: Mapping[str, Any]) -> Any:
    tok = json.loads(KEY_FILE.read_text())
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": name, "arguments": dict(arguments)}}).encode()
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
               "Authorization": f"Bearer {tok['secret_key']}"}
    for attempt in range(3):
        try:
            req = urllib.request.Request(tok["mcp_url"], data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=90) as r:
                return parse_reply(r.read().decode())
        except urllib.error.HTTPError as e:  # never echo the request: its URL and headers carry the credentials
            if e.code == 429 and attempt < 2:
                time.sleep(int(e.headers.get("Retry-After") or 30))
                continue
            raise RuntimeError(f"HTTP {e.code} on {name}") from None
        except (ValueError, OSError, http.client.HTTPException) as e:  # these messages quote the URL or a path taken from it
            raise RuntimeError(f"{type(e).__name__} on {name}") from None
    raise RuntimeError(f"HTTP 429 persisted on {name}")


def wait_for_free_slot(call: Call = call_tool, sleep: Callable[[float], None] = time.sleep) -> None:
    waited = 0
    while call("list_backtests", {}).get("backtests"):
        if waited >= SLOT_MAX_WAIT_SEC:
            raise RuntimeError(f"FMZ backtest slot still busy after {waited} s")
        sleep(SLOT_POLL_SEC)
        waited += SLOT_POLL_SEC


def check_integrity(pts: Sequence[Sequence[float]], logs: Sequence[str], end_sec: int) -> dict[str, Any]:
    """A run is valid only if equity was logged at least every 4h through the end and no mid-run EOF hit."""
    ts = [int(p[0]) // 1000 for p in pts]
    max_gap_h = max((b - a) for a, b in zip(ts, ts[1:])) / 3600 if len(ts) > 1 else None
    eof = [t for t in logs if "BT_EOF_IN" in t]
    # the post-loop LogProfit always lands at the end, so the gap test is what catches an early stop
    ok = bool(ts) and max_gap_h is not None and max_gap_h <= 4.5 and ts[-1] >= end_sec - 3600 and not eof
    return {"valid": ok, "max_gap_h": round(max_gap_h or 0, 2), "last_pt": ts[-1] if ts else None, "eof_logs": eof[:5]}


def compute_smoothness_metrics(pts: Sequence[Sequence[float]], init_eq: float = 10000.0) -> dict[str, Any]:
    """Equity-curve metrics from [[time ms, cumulative profit], ...]: fit of log equity to a straight line, daily
    Sharpe / Sortino, drawdown, share of the best days in the net, and six 15-day segments."""
    if len(pts) < 5:
        return {}
    t_sec = np.array([p[0] / 1000.0 for p in pts], dtype=float)
    eq = np.array([init_eq + float(p[1]) for p in pts], dtype=float)

    # resample onto a daily grid from the first day to the exact last timestamp
    t0 = int(t_sec[0] // 86400) * 86400
    t1 = int(t_sec[-1] // 86400) * 86400
    days = np.arange(t0, t1 + 86400, 86400, dtype=float)
    if t_sec[-1] > days[-1] + 60.0:
        days = np.append(days, float(t_sec[-1]))
    daily_eq = np.interp(days, t_sec, eq)
    daily_ret = np.diff(daily_eq) / daily_eq[:-1]
    daily_pnl = np.diff(daily_eq)

    x_idx = (days - days[0]) / 86400.0
    log_eq = np.log(np.maximum(1.0, daily_eq))
    slope, intercept = np.polyfit(x_idx, log_eq, 1)
    pred = slope * x_idx + intercept
    ss_res = float(np.sum((log_eq - pred) ** 2))
    ss_tot = float(np.sum((log_eq - np.mean(log_eq)) ** 2))
    r2_log = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    n_d = len(x_idx)
    se_slope = math.sqrt(ss_res / max(1, n_d - 2) / max(1e-12, float(np.sum((x_idx - np.mean(x_idx)) ** 2))))
    k_ratio = (slope / se_slope) / math.sqrt(n_d) if se_slope > 1e-12 else 0.0

    # daily Sharpe and Sortino, annualised over 365 days, risk-free rate 0
    mu_d = float(np.mean(daily_ret)) if len(daily_ret) else 0.0
    sd_d = float(np.std(daily_ret, ddof=1)) if len(daily_ret) > 1 else 0.0
    downside = np.minimum(0.0, daily_ret)
    dd_dev = float(math.sqrt(np.mean(downside ** 2))) if len(daily_ret) else 0.0
    sharpe = (mu_d / sd_d) * math.sqrt(365.0) if sd_d > 1e-12 else 0.0
    sortino = (mu_d / dd_dev) * math.sqrt(365.0) if dd_dev > 1e-12 else 0.0
    ann_vol_pct = sd_d * math.sqrt(365.0) * 100.0

    peaks_raw = np.maximum.accumulate(eq)
    mdd_usd = float(np.max(peaks_raw - eq))
    mdd_pct = float(np.max((peaks_raw - eq) / peaks_raw) * 100.0)

    peaks_d = np.maximum.accumulate(daily_eq)
    dd_pct_d = (peaks_d - daily_eq) / peaks_d * 100.0
    ulcer_idx = float(math.sqrt(np.mean(dd_pct_d ** 2)))
    tot_ret_pct = (eq[-1] / init_eq - 1.0) * 100.0
    upi_martin = tot_ret_pct / ulcer_idx if ulcer_idx > 1e-9 else 0.0

    max_uw_days, cur_uw = 0, 0
    for dval in dd_pct_d:
        if dval > 0.05:
            cur_uw += 1
            max_uw_days = max(max_uw_days, cur_uw)
        else:
            cur_uw = 0

    tot_pnl = float(eq[-1] - init_eq)
    sorted_dpnl = sorted([float(x) for x in daily_pnl], reverse=True)
    top3_sum = sum(sorted_dpnl[:3])
    top5_sum = sum(sorted_dpnl[:5])
    top3_conc_pct = (top3_sum / tot_pnl * 100.0) if tot_pnl > 0 else 999.0
    top5_conc_pct = (top5_sum / tot_pnl * 100.0) if tot_pnl > 0 else 999.0

    seg15 = []
    n_pts = len(daily_eq) - 1
    seg_starts = list(range(0, n_pts, 15))
    if len(seg_starts) > 6:
        seg_starts = seg_starts[:6]
    for idx_s, k in enumerate(seg_starts):
        e_idx = (len(daily_eq) - 1) if (idx_s == len(seg_starts) - 1) else min(len(daily_eq) - 1, k + 15)
        if e_idx <= k:
            continue
        s_dt = dt.datetime.fromtimestamp(days[k], tz=dt.timezone.utc).strftime("%m-%d")
        e_dt = dt.datetime.fromtimestamp(days[e_idx], tz=dt.timezone.utc).strftime("%m-%d")
        # drawdown inside the segment is measured on the raw points, not the daily grid
        raw_mask = (t_sec >= days[k] - 1.0) & (t_sec <= days[e_idx] + 1.0)
        sub_eq = eq[raw_mask] if np.any(raw_mask) else daily_eq[k:e_idx + 1]
        sub_pk = np.maximum.accumulate(sub_eq)
        sub_mdd_pct = float(np.max((sub_pk - sub_eq) / sub_pk) * 100.0)
        seg_ret_pct = (daily_eq[e_idx] / daily_eq[k] - 1.0) * 100.0
        seg_pnl = float(daily_eq[e_idx] - daily_eq[k])
        seg15.append({
            "window": f"{s_dt}~{e_dt}",
            "pnl_usd": round(seg_pnl, 2),
            "ret_pct": round(seg_ret_pct, 2),
            "mdd_pct": round(sub_mdd_pct, 2),
        })

    wk_rets = []
    for k in range(0, len(daily_eq) - 1, 7):
        e_idx = min(len(daily_eq) - 1, k + 7)
        if e_idx - k >= 4:
            wk_rets.append((daily_eq[e_idx] / daily_eq[k] - 1.0) * 100.0)
    wk_win_rate = sum(1 for r in wk_rets if r > 0) / max(1, len(wk_rets)) * 100.0
    wk_std = float(np.std(wk_rets, ddof=1)) if len(wk_rets) > 1 else 0.0
    wk_mean = float(np.mean(wk_rets)) if wk_rets else 0.0

    trough_i = int(np.argmax(peaks_raw - eq))
    peak_i = int(np.argmax(eq[:trough_i + 1]))
    dd_start = dt.datetime.fromtimestamp(t_sec[peak_i], tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    dd_end = dt.datetime.fromtimestamp(t_sec[trough_i], tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")

    return {
        "net_pnl": round(tot_pnl, 2),
        "tot_ret_pct": round(tot_ret_pct, 2),
        "mdd_usd": round(mdd_usd, 2),
        "mdd_pct": round(mdd_pct, 2),
        "pnl_over_mdd": round(tot_pnl / max(1.0, mdd_usd), 2),
        "r2_log_equity": round(r2_log, 4),
        "k_ratio": round(k_ratio, 3),
        "sharpe_ann": round(sharpe, 2),
        "sortino_ann": round(sortino, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "ulcer_index": round(ulcer_idx, 2),
        "upi_martin": round(upi_martin, 2),
        "max_underwater_days": max_uw_days,
        "top3_day_conc_pct": round(top3_conc_pct, 1),
        "top5_day_conc_pct": round(top5_conc_pct, 1),
        "weekly_win_rate_pct": round(wk_win_rate, 1),
        "weekly_mean_ret_pct": round(wk_mean, 2),
        "weekly_std_ret_pct": round(wk_std, 2),
        "worst_dd_window": f"{dd_start} -> {dd_end} (${eq[peak_i]:.0f} -> ${eq[trough_i]:.0f})",
        "segments_15d": seg15,
    }


def compute_daily_spread(pts: Sequence[Sequence[float]], begin_sec: int, end_sec: int) -> dict[str, Any]:
    """How evenly the net is spread over UTC days: profit per day is the last cumulative value seen that day."""
    n = math.ceil((end_sec - begin_sec) / 86400)
    last = {}
    for ms, v in pts:
        last[min(max(int((ms / 1000 - begin_sec) // 86400), 0), n - 1)] = float(v)
    cum, day = [], []
    for d in range(n):
        prev = cum[-1] if cum else 0.0
        cum.append(last.get(d, prev))
        day.append(cum[-1] - prev)
    net = cum[-1]
    pos = sorted((p for p in day if p > 0.005), reverse=True)
    neg = [p for p in day if p < -0.005]
    acc, n80 = 0.0, 0
    for p in pos:
        acc += p
        n80 += 1
        if acc >= 0.8 * sum(pos):
            break
    weeks = [cum[min(i + 6, n - 1)] - (cum[i - 1] if i else 0.0) for i in range(0, n, 7)]
    half = cum[n // 2 - 1] if n > 1 else 0.0
    return {
        "days": n, "net": round(net, 2), "days_up": len(pos), "days_down": len(neg), "days_flat": n - len(pos) - len(neg),
        "mean_per_day": round(net / n, 2), "median_per_day": round(st.median(day), 2), "stdev_per_day": round(st.pstdev(day), 2),
        "top3_days_sum": round(sum(pos[:3]), 2),
        "top3_days_share_pct": round(sum(pos[:3]) / net * 100.0, 1) if net > 0 else None,
        "net_without_top3_days": round(net - sum(pos[:3]), 2), "days_for_80pct_of_gains": n80,
        "first_half_net": round(half, 2), "second_half_net": round(net - half, 2),
        "weeks_up": sum(w > 0 for w in weeks), "weeks": len(weeks), "worst_week": round(min(weeks), 2),
    }


def run_backtest(request: Mapping[str, Any], call: Call = call_tool,
                 sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Wait for the slot, run one backtest to its end, read it in full and free the slot."""
    wait_for_free_slot(call, sleep)
    t0 = time.time()
    tid = call("run_backtest", request)["task_id"]
    try:
        for _ in range(MAX_POLLS):
            res = call("get_backtest", {"task_id": tid, "wait": 55, "detail": "logs"})
            if isinstance(res, dict) and res.get("status") not in ("running", "pending", "queued"):
                break
        else:
            raise RuntimeError(f"backtest {tid} still running after {MAX_POLLS} polls")
        full = call("get_backtest", {"task_id": tid, "wait": 0, "detail": "full"})
    finally:
        try:  # frees the single slot, also when the wait above failed
            call("stop_backtest", {"task_id": tid})
        except Exception:  # noqa: BLE001
            pass
    r = full.get("result") or {}
    pts = [[int(p[0]), float(p[1])] for p in sorted(r.get("ProfitLogs") or [], key=lambda x: x[0])]
    logs = [str(x[7]) for x in (r.get("RuntimeLogs") or []) if len(x) > 7]
    return {"task_id": tid, "wall_sec": round(time.time() - t0, 1), "summary": res, "curve_pts": pts, "logs": logs}


def run_group(pack_b64: str, group: str, begin: str, end: str, call: Call = call_tool,
              sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """One backtest of one group over [begin, end] (ISO UTC, e.g. 2026-09-01T00:00:00Z) -> result record."""
    overrides, fee_taker, slippage = GROUPS[group]
    request = {"begin": begin, "end": end, "period": "15m",
               "exchanges": [{"exchange": "Futures_Binance", "pair": "BTC_USDT", "balance": 10000,
                              "fee_maker": 0.02, "fee_taker": fee_taker}],
               "slippage": slippage, "net_delay": 200, "args": {},
               "source": build_source(pack_b64, {**DEFAULT_PARAMS, **overrides}), "language": "python"}
    run = run_backtest(request, call, sleep)
    res, pts, logs = run["summary"], run["curve_pts"], run["logs"]
    begin_sec, end_sec = iso_to_sec(begin), iso_to_sec(end)
    return {
        "group": group, "begin": begin, "end": end, "task_id": run["task_id"], "wall_sec": run["wall_sec"],
        "profit": res.get("profit"), "max_drawdown": res.get("max_drawdown"), "orders": res.get("orders"),
        "errors": res.get("errors"), "error_lines": (res.get("error_lines") or [])[:5],
        "integrity": check_integrity(pts, logs, end_sec),
        "final_stats": next((t for t in reversed(logs) if t.startswith("FINAL_STATS=")), None),
        "delist_settles": [t for t in logs if "DELIST_SETTLE" in t][:20],
        "smoothness": compute_smoothness_metrics(pts),
        "daily_spread": compute_daily_spread(pts, begin_sec, end_sec) if pts else {},
        "curve_pts": pts,
    }
