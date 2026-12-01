"""Dollar P&L ledger and per-factor dollar contribution for the rank factor portfolio.

``simulate_dollar_ledger`` replays ``run_research_backtest`` physics (fill at next open, exit at the
next-next open, ``rp_stop_pct`` stop, ``rp_liq_distance`` liquidation, ``AccountRiskController``) on a
dollar account and splits every bar into gross P&L, fee, slippage and funding. Positions follow the
research engine's constant-equity-fraction convention, so with ``min_notional_usd=0`` the end equity is
exactly ``capital_usd * run_research_backtest(...)["end_equity"]``.

``evaluate_factor_dollars`` runs the portfolio once, every factor standalone and every leave-one-out
portfolio (2M+1 ledgers; M=1 needs one) and labels each factor with a ``pnl_verdict``.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agent_market import paths as repo_paths

from .rank_portfolio import (
    DEFAULT_FUNDING_8H, DEFAULT_TAG, RISK_PROFILE_AGGRESSIVE, AccountRiskController, RiskConfig, SelectedFactor,
    _candidate_state_manifest, _coerce_utc_timestamp, _eval_expression_by_pair, _factor_score, factor_direction,
    _hold_spans, _load_funding_panel, _resolve_rank_pair_universe, _settlements, _warmup_start_for_rank_signals, _xs_z,
    add_risk_columns, panel_warmup_report,
    build_rank_signals, load_candidates, load_feature_panel, load_venue_ohlcv,
)
from .mining_state import _lean_gate_rank_kwargs
from .timeframes import manifest_matches_profile, normalize_timeframe

VAMPIRE_VERDICTS = frozenset({"fee_vampire", "loser"})  # pruned by `mine` on VAL3


def _side_returns(df: pd.DataFrame, *, use_stop: bool = True) -> pd.DataFrame:
    """Per-row long/short bar return with liquidation and optional stop rules."""
    by_pair = df.groupby("pair", sort=False)
    next_open, nn_open = by_pair["open"].shift(-1), by_pair["open"].shift(-2)
    next_high, next_low = by_pair["high"].shift(-1), by_pair["low"].shift(-1)
    ret = nn_open / next_open.clip(lower=1e-12) - 1.0
    entry = next_open.where(next_open > 0, df["close"])  # research: `next_open or close`, then close if <= 0
    entry = entry.where(entry > 0, df["close"])
    denom = np.maximum(entry, 1e-12)
    stop = df["rp_stop_pct"].astype(float).replace(0.0, 0.02)
    liq = df["rp_liq_distance"].astype(float).replace(0.0, 999.0)
    finite = np.isfinite(ret.to_numpy())
    out = pd.DataFrame(index=df.index)
    for side, adverse, raw in (("long", (entry - next_low) / denom, ret), ("short", (next_high - entry) / denom, -ret)):
        hit_liq = (adverse >= liq).to_numpy()
        hit_stop = (~hit_liq) & (adverse >= stop).to_numpy() if use_stop else np.zeros(len(df), dtype=bool)
        value = np.where(hit_liq, -liq, np.where(hit_stop, -stop, raw))
        out[f"{side}_ret"] = np.where(finite, value, np.nan)
        out[f"{side}_liq"] = hit_liq & finite
        out[f"{side}_stop"] = hit_stop & finite
    return out


def _worst_segment(pnl: np.ndarray) -> float:
    """Most negative sum over any contiguous run of bars."""
    if pnl.size == 0:
        return 0.0
    cum = np.concatenate([[0.0], np.cumsum(pnl)])
    return float((cum[1:] - np.maximum.accumulate(cum)[:-1]).min())


def simulate_dollar_ledger(
    signals: pd.DataFrame,
    cfg: RiskConfig,
    *,
    capital_usd: float = 10000.0,
    min_notional_usd: float = 10.0,
    funding_panel: Optional[Mapping[Tuple[str, pd.Timestamp], float]] = None,
) -> Dict[str, Any]:
    capital, min_notional = float(capital_usd), float(min_notional_usd)
    if not capital > 0:
        raise ValueError(f"capital_usd must be > 0, got {capital_usd}")
    if not min_notional >= 0:
        raise ValueError(f"min_notional_usd must be >= 0, got {min_notional_usd}")
    has_rebalance = "rp_rebalance" in signals.columns
    cols = ["date", "pair", "open", "high", "low", "close", "rp_target_weight", "rp_stop_pct", "rp_liq_distance"]
    if has_rebalance:
        cols.append("rp_rebalance")
    df = signals[cols].copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values(["pair", "date"]).reset_index(drop=True)
    use_stop = str(getattr(cfg, "stop_mode", "stateful") or "stateful").strip().lower() != "none"
    side = _side_returns(df, use_stop=use_stop)
    dates = np.sort(df["date"].unique())
    pairs = sorted(df["pair"].astype(str).unique())
    di = np.searchsorted(dates, df["date"].to_numpy())
    pi = np.searchsorted(np.asarray(pairs, dtype=object), df["pair"].astype(str).to_numpy())
    shape = (len(dates), len(pairs))

    def grid(values: Any, fill: Any) -> np.ndarray:
        out = np.full(shape, fill, dtype=np.asarray(values).dtype)
        out[di, pi] = values
        return out

    target = grid(df["rp_target_weight"].fillna(0.0).astype(float).to_numpy(), 0.0)
    rebal_grid = grid(df["rp_rebalance"].fillna(False).astype(bool).to_numpy(), False) if has_rebalance else None
    long_ret, short_ret = grid(side["long_ret"].to_numpy(), np.nan), grid(side["short_ret"].to_numpy(), np.nan)
    long_liq, short_liq = grid(side["long_liq"].to_numpy(), False), grid(side["short_liq"].to_numpy(), False)
    long_stop, short_stop = grid(side["long_stop"].to_numpy(), False), grid(side["short_stop"].to_numpy(), False)
    span_start, span_end = (grid(s.to_numpy(), pd.NaT) for s in _hold_spans(df))
    funding = funding_panel if funding_panel is not None else _load_funding_panel(pairs)
    norm_pairs = [p.upper().replace(" ", "") for p in pairs]
    fee_rate, slip_rate = float(cfg.fee_rate), float(cfg.slippage)

    controller = AccountRiskController(cfg)
    equity = capital
    prev = np.zeros(len(pairs))
    stopped_side = np.zeros(len(pairs), dtype=np.int8)
    totals = dict(gross=0.0, fee=0.0, slip=0.0, funding=0.0)
    pair_net = np.zeros(len(pairs))
    curve: List[float] = []
    bar_pnl: List[float] = []
    bar_dates: List[float | pd.Timestamp] = []
    trades = skips = liquidations = stop_exits = active_bars = wins = 0
    terminated_at: Any = None
    for t, raw_date in enumerate(dates):
        date = pd.Timestamp(raw_date)
        status = controller.update(date, equity / capital)
        w = target[t].copy()
        if rebal_grid is not None:
            stopped_side = np.where(rebal_grid[t], 0, stopped_side)
            latched = (~rebal_grid[t]) & (stopped_side != 0) & (np.sign(w) == stopped_side)
            w = np.where(latched, 0.0, w)
        if not status.allow_new_entries:
            w[:] = 0.0
        elif status.gross_cap is not None:
            gross_w = float(np.abs(w).sum())
            if gross_w > float(status.gross_cap) and gross_w > 0:
                w *= float(status.gross_cap) / gross_w
        if min_notional > 0:
            opening = (np.abs(prev) <= 1e-12) & (np.abs(w) > 1e-12) & (np.abs(w) * equity < min_notional)
            delta = np.abs(w - prev) * equity
            adjust = (np.abs(prev) > 1e-12) & (np.abs(w) > 1e-12) & (delta > 0) & (delta < min_notional)
            skips += int(opening.sum() + adjust.sum())
            w = np.where(opening, 0.0, np.where(adjust, prev, w))
        ret = np.where(w > 0, long_ret[t], short_ret[t])
        live = (np.abs(w) > 0) & np.isfinite(ret)
        gross = np.where(live, np.abs(w) * np.nan_to_num(ret) * equity, 0.0)
        liq = live & np.where(w > 0, long_liq[t], short_liq[t])
        hit_stop = live & np.where(w > 0, long_stop[t], short_stop[t])
        if liq.any():
            liquidations += int(liq.sum())
            terminated_at = date
        stop_exits += int(hit_stop.sum())
        fund = np.zeros(len(pairs))
        held = np.flatnonzero(np.abs(prev) >= 1e-9)
        for j in held:  # positive rate: longs pay, shorts receive
            for instant in _settlements(span_start[t - 1, j], span_end[t - 1, j]):
                fund[j] += prev[j] * equity * funding.get((norm_pairs[j], instant), DEFAULT_FUNDING_8H)
        turnover = (np.abs(w - prev) + np.where(hit_stop, np.abs(w), 0.0)) * equity
        fee, slip = turnover * fee_rate, turnover * slip_rate
        trades += int(((np.abs(prev) <= 1e-12) & (np.abs(w) > 1e-12)).sum())
        for key, vec in (("gross", gross), ("fee", fee), ("slip", slip), ("funding", fund)):
            totals[key] += float(vec.sum())
        pair_net += gross - fee - slip - fund
        new_equity = max(0.0, equity + float((gross - fee - slip - fund).sum()))
        if np.abs(w).sum() > 0 or held.size:
            active_bars += 1
            wins += int(new_equity > equity)
        bar_pnl.append(new_equity - equity)
        bar_dates.append(date)
        equity = new_equity
        curve.append(equity)
        controller.update(date, equity / capital)
        if rebal_grid is not None:
            stopped_side = np.where(hit_stop, np.sign(w).astype(np.int8), stopped_side)
        prev = np.where(hit_stop, 0.0, w)
        if terminated_at is not None:
            break

    eq = np.asarray([capital] + curve)
    high = np.maximum.accumulate(eq)
    dd = high - eq
    pnl = np.asarray(bar_pnl)
    if bar_dates and bar_dates[-1] - bar_dates[0] >= pd.Timedelta(days=7):
        worst_week = float(pd.Series(pnl, index=pd.DatetimeIndex(bar_dates)).rolling("7D").sum().min())
    else:
        worst_week = _worst_segment(pnl)
    friction = totals["fee"] + totals["slip"] + totals["funding"]
    net = equity - capital
    by_pair = sorted(zip(pairs, pair_net.tolist()), key=lambda kv: kv[1], reverse=True)
    positive = [v for _, v in by_pair if v > 0]
    return {
        "start_capital_usd": capital,
        "end_equity_usd": float(equity),
        "net_pnl_usd": float(net),
        "net_return_pct": float(net / capital * 100.0),
        "gross_pnl_usd": totals["gross"],
        "fee_usd": totals["fee"],
        "slippage_usd": totals["slip"],
        "funding_cost_usd": totals["funding"],
        "total_friction_usd": float(friction),
        "friction_eat_ratio": (
            float((totals["fee"] + totals["slip"] + max(0.0, totals["funding"])) / totals["gross"])
            if totals["gross"] > 0 else None
        ),
        # Non-zero only when an account wipe-out was floored at 0 (net then differs from gross - friction).
        "bankruptcy_truncation_usd": float(net - (totals["gross"] - friction)),
        "max_drawdown_usd": float(dd.max()),
        "max_drawdown_pct": float((dd / np.maximum(high, 1e-12)).max() * 100.0),
        "worst_bar_usd": float(pnl.min()) if pnl.size else 0.0,
        "worst_week_usd": worst_week,
        "trades": int(trades),
        "active_bars": int(active_bars),
        "win_bar_rate": float(wins / active_bars) if active_bars else 0.0,
        "min_notional_skips": int(skips),
        "stop_exits": int(stop_exits),
        "simulated_liquidations": int(liquidations),
        "liquidation_terminated_at": str(terminated_at) if terminated_at is not None else None,
        "periods": len(curve),
        "pair_net_pnl_usd": {p: float(v) for p, v in by_pair},
        "top_winning_pairs": [{"pair": p, "net_pnl_usd": float(v)} for p, v in by_pair[:3] if v > 0],
        "top_losing_pairs": [{"pair": p, "net_pnl_usd": float(v)} for p, v in reversed(by_pair[-3:]) if v < 0],
        "top1_positive_pair_share": float(positive[0] / sum(positive)) if positive else 0.0,
    }


def pnl_verdict(standalone_gross: float, standalone_net: float, marginal_net: float) -> str:
    sg, sn, m = float(standalone_gross), float(standalone_net), float(marginal_net)
    if sn > 0 and m > 0:
        return "core_earner"
    if m > 0:
        return "diversifier"
    if sn > 0:
        return "redundant"
    if sg > 0 and m < 0:
        return "fee_vampire"
    if sg <= 0:
        return "loser"
    return "inert"  # sg > 0, sn <= 0, m == 0 exactly: outside the five rules, never pruned


def factors_from_candidates(candidates: Sequence[Any]) -> List[SelectedFactor]:
    """Orient and weight candidates like ``select_factor_records``, without its gates or reordering."""
    scores = np.asarray([_factor_score(c) for c in candidates], dtype=np.float64)
    total = float(np.nansum(scores))
    weights = scores / total if total > 0 else np.full(scores.shape, 1.0 / max(len(scores), 1))
    return [
        SelectedFactor(
            name=f"f{i + 1:03d}", expression=c.expression, direction=factor_direction(c),
            weight=float(w), ensemble_score=float(s), neutralized_ic=float(getattr(c, "neutralized_ic", 0.0) or 0.0),
            oos_ic=float(getattr(c, "oos_ic", 0.0) or 0.0),
            residual_ic_ratio=float(getattr(c, "residual_ic_ratio", 0.0) or 0.0),
            sign_agree=int(getattr(c, "sign_agree", 0) or 0),
            primary_family=str(getattr(c, "primary_family", "") or ""),
            origin=str(getattr(c, "origin", "") or ""), selection_mode="as_given",
        )
        for i, (c, w, s) in enumerate(zip(candidates, weights, scores))
    ]


STANDALONE_KEYS = ("gross_pnl_usd", "net_pnl_usd", "fee_usd", "slippage_usd", "funding_cost_usd",
                   "total_friction_usd", "max_drawdown_usd", "trades", "min_notional_skips")


def _weighted_scores(panel: pd.DataFrame, factors: Sequence[SelectedFactor]
                     ) -> Tuple[List[pd.Series], List[Dict[str, str]]]:
    zs: List[pd.Series] = []
    errors: List[Dict[str, str]] = []
    for f in factors:  # an unevaluable factor contributes zero, as in compute_ensemble_scores
        try:
            raw = _eval_expression_by_pair(panel, f.expression) * float(f.direction)
            zs.append(_xs_z(raw, panel["date"]) * float(f.weight))
        except Exception as exc:  # noqa: BLE001
            errors.append({"name": f.name, "expression": f.expression, "error": str(exc)[:240]})
            zs.append(pd.Series(0.0, index=panel.index))
    return zs, errors


def _score_signals(panel: pd.DataFrame, venue: pd.DataFrame, score: pd.Series, cfg: RiskConfig,
                   trading_start: Optional[Any]) -> pd.DataFrame:
    frame = panel[["date", "__pair__"]].copy()
    frame["rp_score"] = score.replace([np.inf, -np.inf], np.nan)
    frame["rp_score_z"] = _xs_z(frame["rp_score"], frame["date"])
    return build_rank_signals(frame, venue, cfg, trading_start=trading_start)[0]


def portfolio_signals(
    feature_panel: pd.DataFrame,
    venue_panel: pd.DataFrame,
    factors: Sequence[SelectedFactor],
    cfg: RiskConfig,
    *,
    trading_start: Optional[Any] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """Rank signals of the composite score, as priced by ``evaluate_factor_dollars``' portfolio ledger,
    and the factors that failed to evaluate."""
    if not factors:
        raise ValueError("portfolio_signals needs at least one factor")
    panel = feature_panel.copy()
    panel["date"] = pd.to_datetime(panel["date"], utc=True)
    venue = add_risk_columns(venue_panel, timeframe=cfg.timeframe)
    zs, errors = _weighted_scores(panel, factors)
    return _score_signals(panel, venue, sum(zs[1:], zs[0]), cfg, trading_start), errors


def evaluate_factor_dollars(
    feature_panel: pd.DataFrame,
    venue_panel: pd.DataFrame,
    factors: Sequence[SelectedFactor],
    cfg: RiskConfig,
    *,
    capital_usd: float = 10000.0,
    min_notional_usd: float = 10.0,
    funding_panel: Optional[Mapping[Tuple[str, pd.Timestamp], float]] = None,
    trading_start: Optional[Any] = None,
) -> Dict[str, Any]:
    if not factors:
        raise ValueError("evaluate_factor_dollars needs at least one factor")
    panel = feature_panel.copy()
    panel["date"] = pd.to_datetime(panel["date"], utc=True)
    venue = add_risk_columns(venue_panel, timeframe=cfg.timeframe)  # once; build_rank_signals then reuses it
    funding = funding_panel if funding_panel is not None else _load_funding_panel(venue["__pair__"].unique())
    zs, errors = _weighted_scores(panel, factors)

    def run(score: pd.Series) -> Dict[str, Any]:
        signals = _score_signals(panel, venue, score, cfg, trading_start)
        return simulate_dollar_ledger(signals, cfg, capital_usd=capital_usd, min_notional_usd=min_notional_usd,
                                      funding_panel=funding)

    total = sum(zs[1:], zs[0])
    portfolio = run(total)
    rows = []
    for f, z in zip(factors, zs):
        alone = portfolio if len(factors) == 1 else run(z)
        without = None if len(factors) == 1 else run(total - z)
        marginal = portfolio["net_pnl_usd"] - (without["net_pnl_usd"] if without else 0.0)
        row = {"name": f.name, "expression": f.expression, "direction": f.direction, "weight": f.weight,
               **{f"standalone_{k}": alone[k] for k in STANDALONE_KEYS},
               "marginal_net_usd": float(marginal),
               "marginal_max_dd_delta_usd": float(portfolio["max_drawdown_usd"]
                                                  - (without["max_drawdown_usd"] if without else 0.0))}
        row["pnl_verdict"] = pnl_verdict(row["standalone_gross_pnl_usd"], row["standalone_net_pnl_usd"], marginal)
        rows.append(row)
    rows.sort(key=lambda r: r["marginal_net_usd"], reverse=True)
    return {
        "capital_usd": float(capital_usd), "min_notional_usd": float(min_notional_usd),
        "trading_start": str(trading_start) if trading_start is not None else None,
        "data_max_date": str(panel["date"].max()), "timeframe": cfg.timeframe,
        "n_factors": len(factors), "n_simulations": 1 if len(factors) == 1 else 2 * len(factors) + 1,
        "fee_rate": float(cfg.fee_rate), "slippage": float(cfg.slippage), "errors": errors,
        "portfolio": portfolio, "factors": rows,
    }


def _usd(value: Any) -> str:
    return "-" if value is None else f"{float(value):,.2f}"


def factor_pnl_md(report: Mapping[str, Any], title: str) -> str:
    p = report["portfolio"]
    ratio = p["friction_eat_ratio"]
    lines = [
        f"# 因子美元账单 `{title}`", "",
        f"- 交易起点 {report['trading_start']}，数据截止 {report['data_max_date']}，周期 {report['timeframe']}",
        f"- 本金 ${_usd(report['capital_usd'])}，最小下单名义 ${_usd(report['min_notional_usd'])}，"
        f"手续费率 {report['fee_rate']}，滑点 {report['slippage']}，模拟次数 {report['n_simulations']}",
        "", "## 组合账单", "", "| 项目 | 数值 |", "| --- | ---: |",
        f"| 期末权益 ($) | {_usd(p['end_equity_usd'])} |",
        f"| 净收益 ($) | {_usd(p['net_pnl_usd'])} ({p['net_return_pct']:.2f}%) |",
        f"| 毛收益 ($) | {_usd(p['gross_pnl_usd'])} |",
        f"| 手续费 ($) | {_usd(p['fee_usd'])} |",
        f"| 滑点 ($) | {_usd(p['slippage_usd'])} |",
        f"| 资金费 ($，正数为支出) | {_usd(p['funding_cost_usd'])} |",
        f"| 摩擦吃掉毛收益比例 | {'-' if ratio is None else f'{ratio:.1%}'} |",
        f"| 破产截断 ($) | {_usd(p['bankruptcy_truncation_usd'])} |",
        f"| 最大回撤 ($) | {_usd(p['max_drawdown_usd'])} ({p['max_drawdown_pct']:.2f}%) |",
        f"| 最差单根 K 线 ($) | {_usd(p['worst_bar_usd'])} |",
        f"| 最差一周 ($) | {_usd(p['worst_week_usd'])} |",
        f"| 开仓次数 / 持仓 K 线 / 盈利 K 线占比 | {p['trades']} / {p['active_bars']} / {p['win_bar_rate']:.1%} |",
        f"| 低于最小名义被跳过 / 模拟爆仓 | {p['min_notional_skips']} / {p['simulated_liquidations']} |",
        "", "## 单因子贡献（按边际净收益降序）", "",
        "| 因子 | 表达式 | 单独毛收益 | 单独净收益 | 单独摩擦 | 边际净收益 | 边际回撤变化 | 判定 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in report["factors"]:
        lines.append(f"| {r['name']} | `{r['expression']}` | {_usd(r['standalone_gross_pnl_usd'])} | "
                     f"{_usd(r['standalone_net_pnl_usd'])} | {_usd(r['standalone_total_friction_usd'])} | "
                     f"{_usd(r['marginal_net_usd'])} | {_usd(r['marginal_max_dd_delta_usd'])} | {r['pnl_verdict']} |")
    lines += ["", "## 币对集中度", "",
              "- 盈利前三：" + ("，".join(f"{x['pair']} ${_usd(x['net_pnl_usd'])}" for x in p["top_winning_pairs"]) or "无"),
              "- 亏损前三：" + ("，".join(f"{x['pair']} ${_usd(x['net_pnl_usd'])}" for x in p["top_losing_pairs"]) or "无"),
              f"- 第一盈利币对占全部盈利币对净收益的 {p['top1_positive_pair_share']:.1%}",
              "", "判定：core_earner 单独与边际都赚；diversifier 单独不赚但边际赚；redundant 单独赚但边际不赚；"
              "fee_vampire 毛收益为正、被摩擦吃成负且边际为负；loser 毛收益不为正且边际不为正；"
              "inert 毛收益为正、单独不赚、边际恰为 0。"]
    return "\n".join(lines) + "\n"


def write_factor_pnl(report: Mapping[str, Any], out_dir: Path, *, stem: str = "factor_pnl", title: str = "") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(factor_pnl_md(report, title or stem), encoding="utf-8")
    return path


def mining_risk_config(cfg: Any) -> RiskConfig:
    """mine's portfolio risk settings: ``_lean_gate_rank_kwargs`` on the aggressive profile, whose ``RP_*``
    environment overrides apply too."""
    kwargs = {k: v for k, v in _lean_gate_rank_kwargs(cfg).items() if k != "recompute_corr"}
    return RiskConfig.from_profile(RISK_PROFILE_AGGRESSIVE, timeframe=cfg.timeframe, **kwargs)


def _mining_window_inputs(panel: pd.DataFrame, candidates: Sequence[Any], cfg: Any, *, start: Any, end: Any
                          ) -> Tuple[pd.DataFrame, pd.DataFrame, List[SelectedFactor], RiskConfig, Dict[str, Any]]:
    """Rows of ``panel`` strictly before ``end`` with the rank-export warm-up before ``start``, mine's
    portfolio risk settings (``_lean_gate_rank_kwargs``) and the warm-up report, which says whether the
    panel reaches back that far."""
    risk_cfg = mining_risk_config(cfg)
    factors = factors_from_candidates(candidates)
    load_start, warmup = _warmup_start_for_rank_signals(str(start), risk_cfg, [f.expression for f in factors])
    dates = pd.to_datetime(panel["date"], utc=True)
    warmup = panel_warmup_report(warmup, load_start, dates)
    sub = panel.loc[(dates >= _coerce_utc_timestamp(load_start)) & (dates < _coerce_utc_timestamp(end))]
    venue = sub[["date", "__pair__", "open", "high", "low", "close", "volume"]]
    return sub, venue, factors, risk_cfg, warmup


def mining_window_dollars(panel: pd.DataFrame, candidates: Sequence[Any], cfg: Any, *, start: Any, end: Any
                          ) -> Dict[str, Any]:
    """Ledger for mine's frozen selection on rows of ``panel`` strictly before ``end``, trading from ``start``."""
    sub, venue, factors, risk_cfg, warmup = _mining_window_inputs(panel, candidates, cfg, start=start, end=end)
    report = evaluate_factor_dollars(sub, venue, factors, risk_cfg, capital_usd=float(cfg.capital_usd),
                                     min_notional_usd=float(cfg.min_notional_usd), trading_start=start)
    return {**report, "signal_warmup": warmup}


def mining_window_signals(panel: pd.DataFrame, candidates: Sequence[Any], cfg: Any, *, start: Any, end: Any
                          ) -> Tuple[pd.DataFrame, List[Dict[str, str]], RiskConfig, Dict[str, Any]]:
    """The target weights behind ``mining_window_dollars``' portfolio row (the FMZ gate replays them), the
    factors that failed to evaluate, the risk settings and the warm-up report."""
    sub, venue, factors, risk_cfg, warmup = _mining_window_inputs(panel, candidates, cfg, start=start, end=end)
    signals, errors = portfolio_signals(sub, venue, factors, risk_cfg, trading_start=start)
    return signals, errors, risk_cfg, warmup


def run_factor_pnl(
    *,
    tag: str = DEFAULT_TAG,
    expressions_file: Optional[str] = None,
    candidate_state: Optional[str] = None,
    capital_usd: float = 10000.0,
    min_notional_usd: float = 10.0,
    venue: str = "okx",
    timeframe: str = "1h",
    data_venue: str = "auto",
    pairs: Optional[str] = None,
    n: int = 30,
    risk_profile: str = RISK_PROFILE_AGGRESSIVE,
    start: Optional[str] = None,
    end: Optional[str] = None,
    fee_rate: Optional[float] = None,
    slippage: Optional[float] = None,
    out_dir: Optional[str] = None,
    **risk_overrides: Any,
) -> Dict[str, Any]:
    """CLI entry: the first ``n`` candidates as given (no selection gates), feature/venue resolution as rank-export."""
    tf = normalize_timeframe(timeframe)
    source = expressions_file or candidate_state
    feature_venue = str(data_venue or "auto").strip().lower()
    if feature_venue == "auto":
        venue_s = str(venue or "okx").strip().lower()
        feature_venue = "kucoin" if tf == "1h" and venue_s == "okx" else venue_s
    manifest = _candidate_state_manifest(source)
    if str(data_venue or "auto").strip().lower() == "auto" and manifest.get("data_venue"):
        feature_venue = str(manifest["data_venue"]).strip().lower()
    ok, reason = manifest_matches_profile(manifest, {"timeframe": tf})
    if not ok:
        raise ValueError(reason)
    candidates, cand_source = load_candidates(tag, candidate_state=source)
    factors = factors_from_candidates(candidates[: int(n)])
    pair_list, pair_report = _resolve_rank_pair_universe(tag=tag, candidate_state=source, timeframe=tf,
                                                         feature_venue=feature_venue, pairs=pairs)
    cfg = RiskConfig.from_profile(risk_profile, timeframe=tf, **risk_overrides)
    if fee_rate is not None:
        cfg.fee_rate = float(fee_rate)
    if slippage is not None:
        cfg.slippage = float(slippage)
    load_start, warmup = _warmup_start_for_rank_signals(start, cfg, [f.expression for f in factors])
    feature_panel = load_feature_panel(pairs=pair_list, timeframe=tf, data_venue=feature_venue, start=load_start,
                                       end=end)
    venue_panel = load_venue_ohlcv(venue=venue, timeframe=tf, pairs=pair_list, start=load_start, end=end)
    report = evaluate_factor_dollars(feature_panel, venue_panel, factors, cfg, capital_usd=capital_usd,
                                     min_notional_usd=min_notional_usd, trading_start=start)
    report.update(tag=tag, candidate_source=cand_source, venue=venue, data_venue=feature_venue,
                  pair_universe=pair_report, risk_config=asdict(cfg),
                  signal_warmup=panel_warmup_report(warmup, load_start, feature_panel["date"]))
    target = Path(out_dir) if out_dir else repo_paths.artifacts_root() / "factor_lab" / "factor_pnl" / tag
    report["output"] = str(write_factor_pnl(report, target, title=tag))
    return report
