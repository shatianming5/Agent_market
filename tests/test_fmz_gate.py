"""Offline checks of the mine FMZ portfolio gate: data pack, strategy file and verdict (no network)."""
from __future__ import annotations

import http.client
import io
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fmz_fake import FakeFmz, FakeRuntime, bars_from_panel, run_strategy

from agent_market.factor_lab import factor_pnl, fmz_gate, mining
from agent_market.factor_lab import fmz_gate_strategy as strat
from agent_market.factor_lab.fmz_basket import backtest
from agent_market.factor_lab.rank_portfolio import AccountRiskController, RiskConfig
from agent_market.factor_lab.rank_portfolio_signals import expression_lookback_bars

START, END = "2024-02-10", "2024-03-10"
H1, H4, DAY = 3600 * 1000, 4 * 3600 * 1000, 24 * 3600 * 1000
SELECTED = [SimpleNamespace(expression="sig", neutralized_ic=0.05, oos_ic=0.05, sign_agree=10)]
OK_CALLS = ["list_backtests", "run_backtest", "get_backtest", "get_backtest", "stop_backtest"]


def _market(n: int = 420, seed: int = 5) -> pd.DataFrame:
    """Ten 4h pairs whose drift ``sig`` ranks; bars are wide enough for a few stops to fire."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    rows = []
    for j in range(10):
        drift = (j - 4.5) * 0.0006
        close = 100 * (1 + 0.1 * j) * np.exp(np.cumsum(drift + rng.normal(0, 0.006, n)))
        open_ = np.concatenate([[close[0]], close[:-1]])
        rows.append(pd.DataFrame({
            "date": dates, "__pair__": "BTC/USDT" if j == 0 else f"T{j}/USDT", "open": open_, "close": close,
            "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.05, n)),
            "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.05, n)), "volume": 1000.0,
            "sig": drift + rng.normal(0, 0.0004, n),
        }))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return _market()


def _cfg(**overrides) -> mining.MiningConfig:
    base = dict(timeframe="4h", data_venue="okx", real_test3=(START, END), portfolio_gate_side_mode="both",
                portfolio_gate_score_threshold=0.5, portfolio_gate_min_trades=5)
    base.update(overrides)
    return mining.MiningConfig(**base)


def _run(panel: pd.DataFrame, out_dir: Path, fmz=None, selected=SELECTED, window_start: str = START, window_end: str = END, **cfg):
    fmz = fmz or FakeFmz(bars_from_panel(panel))
    return fmz_gate.run_gate(
        _cfg(**cfg), panel, selected, window_start=window_start, window_end=window_end,
        out_dir=out_dir, call=fmz, sleep=lambda s: None,
    ), fmz


def test_pack_holds_every_change_of_the_signals_the_local_ledger_prices(panel, monkeypatch) -> None:
    cfg, priced = _cfg(), []
    ledger = factor_pnl.simulate_dollar_ledger
    monkeypatch.setattr(factor_pnl, "simulate_dollar_ledger",
                        lambda signals, *a, **k: (priced.append(signals), ledger(signals, *a, **k))[1])
    factor_pnl.mining_window_dollars(panel, SELECTED, cfg, start=START, end=END)
    signals, errors, risk_cfg, _ = factor_pnl.mining_window_signals(panel, SELECTED, cfg, start=START, end=END)
    pd.testing.assert_frame_equal(signals, priced[0])  # the gate replays what holdout_factor_pnl's portfolio row prices
    assert errors == [] and risk_cfg.stop_mode == "stateful"

    pack = fmz_gate.build_pack(signals, risk_cfg, end=END, min_notional_usd=10.0)
    end_ms = int(pd.Timestamp(END, tz="UTC").timestamp() * 1000)
    held, changes, off_rebalance, rebalances = {}, 0, 0, []
    for date, g in signals.groupby("date", sort=True):
        ms = int(date.timestamp() * 1000)
        if ms + H4 >= end_ms:  # FMZ would act on this bar at or after the window end
            assert str(ms) not in pack["targets"] and str(ms) not in pack["rebalances"]
            continue
        rebalances += [str(ms)] * bool(g["rp_rebalance"].iloc[0])
        entry = pack["targets"].get(str(ms))
        if entry is not None:
            assert entry != held  # only bars where something changed
            held, changes = entry, changes + 1
            off_rebalance += not bool(g["rp_rebalance"].iloc[0])
        live = g[g["rp_target_weight"] != 0.0]
        # on every bar the strategy holds this row's own weight, stop and liquidation distance, as the ledger reads them
        assert held == {p.replace("/", "_"): [w, s, q] for p, w, s, q in
                        zip(live["pair"], live["rp_target_weight"], live["rp_stop_pct"], live["rp_liq_distance"])}
    assert changes == len(pack["targets"]) and 10 < changes < signals["date"].nunique() // 2
    assert off_rebalance >= 1  # a stop exit between two rebalances is a change too
    assert pack["rebalances"] == rebalances and len(rebalances) > changes  # most rebalance bars change nothing
    assert pack["bar_sec"] == 4 * 3600 and pack["coins"] == sorted({c for t in pack["targets"].values() for c in t})
    assert pack["risk"] == {"daily_loss_limit": 1.0, "weekly_loss_limit": 0.08, "drawdown_safe_mode": 0.2,
                            "leverage": 5, "min_notional_usd": 10.0, "stop_mode": "stateful"}


def test_warmup_reaches_back_over_the_longest_expression_window(panel, tmp_path) -> None:
    # 200 bars of 4h is more than the 30-day floor (180 bars)
    long = [SimpleNamespace(expression="roll_mean(sig, 200)", neutralized_ic=0.05, oos_ic=0.05, sign_agree=10)]
    late = "2024-02-20"  # 300 bars into the panel

    def first_live(selected, start):
        signals, errors, _, warmup = factor_pnl.mining_window_signals(panel, selected, _cfg(), start=start, end=END)
        assert errors == []
        return signals.loc[signals["rp_target_weight"] != 0.0, "date"].min(), warmup

    live, base = first_live(SELECTED, late)
    assert live == pd.Timestamp(late, tz="UTC") and base["warmup_bars"] == 180 and base["expression_lookback_bars"] == 0
    live, warmup = first_live(long, late)  # the window's first bar already has its score and its edge
    # the rolling edge (336h = 84 bars) reads the scores, so the expression's look-back comes on top of it
    assert live == pd.Timestamp(late, tz="UTC") and warmup["warmup_bars"] == 84 + 200 and warmup["panel_covers_warmup"]
    gate, _ = _run(panel, tmp_path, selected=long, window_start=late, window_end=END, real_test3=(late, END))
    assert gate["result"]["signal_warmup"] == warmup
    # from START the panel holds 240 earlier bars, fewer than the 284 needed: the gate result says so
    gate, _ = _run(panel, tmp_path, selected=long)
    short = gate["result"]["signal_warmup"]
    assert short["warmup_bars"] == 284 and short["panel_covers_warmup"] is False
    assert pd.Timestamp(short["panel_start"]) == panel["date"].min() > pd.Timestamp(short["load_start"])


@pytest.mark.parametrize("expression, bars", [
    ("sig", 0), ("z(sig) + zscore(sig)", 0), ("roll_mean(sig, 220)", 220), ("zscore(sig, 48) - ts_z(close, 96)", 96),
    ("roll_mean(ts_z(sig, 100), 50)", 150),  # nested windows add up
    ("shift(pct_change(close, 6), 2) * diff(sig)", 8), ("ema(sig, 20)", 277), ("impact_proxy(30)", 30),
    ("roll_mean(sig, int_window)", 0), ("roll_mean(sig,", 0),
    ("roll_mean(sig, 24*7)", 168), ("roll_mean(ts_z(sig, 2 * (6 + 6)), 24*7)", 192),  # constant arithmetic
    ("roll_mean(sig, '9'*3)", 0),  # numbers only
])
def test_expression_lookback_bars(expression: str, bars: int) -> None:
    assert expression_lookback_bars(expression) == bars


def test_an_absurd_window_is_reported_instead_of_overflowing_the_load_start() -> None:
    from agent_market.factor_lab.rank_portfolio_signals import _warmup_start_for_rank_signals

    cfg = RiskConfig.from_profile("aggressive", timeframe="4h")
    load_start, report = _warmup_start_for_rank_signals("2024-03-01", cfg, ["roll_mean(sig, 10**9)"])
    assert report["expression_lookback_bars"] == 10**9 and pd.Timestamp(load_start).year == 1924


def test_pack_follows_a_stop_or_liquidation_distance_that_moves_while_the_weights_stay() -> None:
    dates = pd.date_range("2024-02-10", periods=6, freq="4h", tz="UTC")
    signals = pd.DataFrame({"date": dates, "pair": "AAA/USDT:USDT", "rp_target_weight": 0.5,
                            "rp_stop_pct": [0.03, 0.03, 0.05, 0.05, 0.0, 0.05],
                            "rp_liq_distance": [0.19, 0.19, 0.19, 0.0, 0.19, 0.19],
                            "rp_rebalance": [True, False, False, True, False, False]})
    risk_cfg = RiskConfig.from_profile("aggressive", timeframe="4h")
    pack = fmz_gate.build_pack(signals, risk_cfg, end="2024-02-11", min_notional_usd=10.0)
    ms = [str(int(d.timestamp() * 1000)) for d in dates]
    assert pack["targets"] == {ms[0]: {"AAA_USDT": [0.5, 0.03, 0.19]}, ms[2]: {"AAA_USDT": [0.5, 0.05, 0.19]},
                               ms[3]: {"AAA_USDT": [0.5, 0.05, 999.0]}, ms[4]: {"AAA_USDT": [0.5, 0.02, 0.19]}}
    assert pack["rebalances"] == [ms[0], ms[3]]  # bar 5 is the last one: FMZ would act on it at the window end
    every_bar = fmz_gate.build_pack(signals.drop(columns="rp_rebalance"), risk_cfg, end="2024-02-11", min_notional_usd=10.0)
    assert every_bar["rebalances"] == ms[:5]  # no rp_rebalance column: the ledger keeps no stopped side out


def test_source_embeds_the_pack_and_compiles() -> None:
    pack = {"bar_sec": 14400, "coins": ["BTC_USDT"], "targets": {"1700000000000": {"BTC_USDT": [0.5, 0.02, 0.19]}},
            "rebalances": ["1700000000000"], "risk": {"stop_mode": "none"}}
    source = fmz_gate.build_source(pack)
    ns: dict = {}
    exec(compile(source, "fmz_gate_strategy", "exec"), ns)  # noqa: S102
    assert ns["load_pack"](ns["PACK_B64"]) == pack and callable(ns["main"])
    assert strat.PACK_B64 == fmz_gate.PACK_PLACEHOLDER  # the file in the repo carries no pack


def test_request_follows_the_mining_config(panel) -> None:
    risk_cfg = RiskConfig.from_profile("aggressive", timeframe="4h")
    req = fmz_gate.build_request(
        "SRC", _cfg(portfolio_gate_venue="binance", capital_usd=2500.0), risk_cfg,
        window_start=START, window_end=END,
    )
    assert req == {"begin": "2024-02-10T00:00:00Z", "end": "2024-03-10T00:00:00Z", "period": "1h", "slippage": 0,
                   "source": "SRC", "language": "python",
                   "exchanges": [{"exchange": "Futures_Binance", "pair": "BTC_USDT", "balance": 2500.0,
                                  "fee_maker": 0.07, "fee_taker": 0.07}]}  # (fee 0.0004 + slippage 0.0003) * 100
    for timeframe, period in (("15m", "15m"), ("1h", "1h"), ("1d", "1h")):
        cfg = RiskConfig.from_profile("aggressive", timeframe=timeframe)
        assert fmz_gate.build_request(
            "SRC", _cfg(timeframe=timeframe), cfg, window_start=START, window_end=END,
        )["period"] == period
    with pytest.raises(ValueError, match="explicit window_start and window_end"):
        fmz_gate.build_request("SRC", _cfg(), risk_cfg, window_start="", window_end="")


def test_controller_matches_account_risk_controller() -> None:
    cfg = RiskConfig.from_profile("aggressive", timeframe="4h")
    assert cfg.daily_loss_limit == pytest.approx(1.0)
    cfg.daily_loss_limit = 0.06  # Opt in explicitly to test daily_halt parity against fmz_gate_strategy.Controller
    repo = AccountRiskController(cfg)
    mine = strat.Controller(cfg.daily_loss_limit, cfg.weekly_loss_limit, cfg.drawdown_safe_mode)
    dates = pd.date_range("2026-03-01", periods=120, freq="4h", tz="UTC")
    equity = 10000.0 * np.cumprod(1.0 + np.random.default_rng(1).normal(-0.004, 0.02, len(dates)))
    modes = set()
    for d, e in zip(dates, equity):
        s = repo.update(d, e)
        mode, cap = mine.update(int(d.timestamp() * 1000), e)
        assert (mode, cap) == (s.mode, s.gross_cap if s.mode != "daily_halt" else 0.0)
        modes.add(mode)
    assert {"normal", "daily_halt", "weekly_safe"} <= modes
    assert strat.apply_status({"A": 1.0, "B": -1.0}, "weekly_safe", 1.0) == {"A": 0.5, "B": -0.5}
    assert strat.apply_status({"A": 0.4, "B": -0.4}, "weekly_safe", 1.0) == {"A": 0.4, "B": -0.4}
    assert strat.apply_status({"A": 0.4}, "daily_halt", 0.0) == {}


def test_stop_hit_measures_the_bar_extreme_against_the_position() -> None:
    bar = {"Open": 100.0, "High": 104.0, "Low": 97.0, "Close": 100.0}
    assert strat.stop_hit(1, bar, 0.03) and not strat.stop_hit(1, bar, 0.031)  # long: (open - low) / open
    assert strat.stop_hit(-1, bar, 0.04) and not strat.stop_hit(-1, bar, 0.041)  # short: (high - open) / open
    assert not strat.stop_hit(1, bar, 0.0) and not strat.stop_hit(1, bar, float("nan"))


def test_closed_bar_puts_a_day_together_from_its_1h_bars_and_drops_one_that_fmz_cuts_short() -> None:
    hours = [{"Time": DAY + i * H1, "Open": 100.0 + i, "High": 101.0 + i, "Low": 99.0 + i, "Close": 100.5 + i}
             for i in range(-2, 26) if i != 23]  # the day's last hour has no bar, as where FMZ's data has no ticks
    assert strat.closed_bar(hours, DAY, DAY) == {"Open": 100.0, "High": 123.0, "Low": 99.0, "Close": 122.5}
    assert strat.closed_bar(hours[3:], DAY, DAY) is None  # the list begins at 01:00: the day's open is not in it
    assert strat.closed_bar(hours, 3 * DAY, DAY) is None and strat.closed_bar([], DAY, DAY) is None
    assert strat.closed_bar(hours, DAY + 5 * H1, H1) == {k: v for k, v in hours[7].items() if k != "Time"}  # own period


def test_fake_serves_d1_bars_from_16_utc_and_shorter_bars_on_utc_multiples() -> None:
    rt = _replay("none", bar=DAY, feed=H1)[0]  # what was measured on FMZ, and why a daily pack is not read from D1 bars
    sym, h1 = "BTC_USDT.swap", rt.GetRecords("BTC_USDT.swap", 3600)
    assert len(h1) > 17 * 24 and h1 == rt.bars[sym][:len(h1)]  # the bars it holds, as they are
    assert {b["Time"] % H4 for b in rt.GetRecords(sym, 14400)} == {0}
    assert {b["Time"] % DAY for b in rt.GetRecords(sym, 86400)} == {16 * H1}
    with pytest.raises(AssertionError):  # it holds 1h bars: it has no 15m bars to give
        rt.GetRecords(sym, 900)


def _replay(stop_mode: str, liq: float = 999.0, bar: int = H4, feed: int = H4, late: int = 0) -> tuple:
    """18 flat signal bars of ``bar`` ms at 100 for BTC / AAA / BBB / CCC, opening at 00:00 UTC and held by the fake
    as ``feed`` ms bars; inside signal bar 11, half way through, AAA dips 5% and recovers. The backtest starts
    ``late`` ms after the first bar opens."""
    n = bar // feed
    t = [1_700_006_400_000 + i * bar for i in range(18)]
    flat = [{"Time": t[0] + i * feed, "Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0} for i in range(18 * n)]
    bars = {f"{c}_USDT.swap": [dict(b) for b in flat] for c in ("BTC", "AAA", "BBB", "CCC")}
    bars["AAA_USDT.swap"][11 * n + n // 2]["Low"] = 95.0
    pack = {
        "bar_sec": bar // 1000, "coins": ["AAA_USDT", "BBB_USDT", "CCC_USDT", "ZZZ_USDT"],
        "targets": {
            # no ZZZ on FMZ
            str(t[1]): {"AAA_USDT": [0.5, 0.03, liq], "BBB_USDT": [-0.25, 0.03, liq], "ZZZ_USDT": [0.1, 0.03, liq]},
            str(t[5]): {"AAA_USDT": [0.2, 0.03, liq], "BBB_USDT": [-0.25, 0.03, liq]},
            str(t[9]): {"AAA_USDT": [0.2, 0.06, liq], "CCC_USDT": [0.3, 0.03, liq]},
            str(t[10]): {"AAA_USDT": [0.2, 0.03, liq], "CCC_USDT": [0.3, 0.03, liq]},  # only AAA's stop moves
            str(t[14]): {"AAA_USDT": [0.3, 0.03, liq], "CCC_USDT": [0.3, 0.03, liq]},
        },
        "rebalances": [str(t[i]) for i in (1, 5, 9, 15)],
        "risk": {"daily_loss_limit": 0.06, "weekly_loss_limit": 0.08, "drawdown_safe_mode": 0.2, "leverage": 5,
                 "min_notional_usd": 10.0, "stop_mode": stop_mode},
    }
    rt = FakeRuntime(bars, t[0] + late, t[17], balance=10000.0)
    run_strategy(fmz_gate.build_source(pack), rt)
    orders = [((o["t"] - t[0]) // bar, o["sym"][:3], o["side"], o["qty"]) for o in rt.orders]
    return rt, t, orders, json.loads(rt.logs[-1][7][len("FINAL_STATS="):])


# a daily pack opens its bars at 00:00 UTC and FMZ's own D1 bar at 16:00 UTC: the day is replayed from FMZ's 1h bars.
# Started at 01:00, the newest 1h bar is not the day's first: the loop clock has to floor it to the day
@pytest.mark.parametrize("bar, feed, late", [(H4, H4, 0), (DAY, H1, 0), (DAY, H1, H1)],
                         ids=["4h", "1d", "1d-from-01:00"])
def test_strategy_follows_the_targets_on_a_fake_runtime(bar: int, feed: int, late: int) -> None:
    rt, t, orders, stats = _replay("stateful", bar=bar, feed=feed, late=late)
    # a signal bar is traded when the next bar opens; at 100 a contract of 0.01 coin is worth 1 USD
    assert orders == [
        (2, "BBB", "sell", 2500.0), (2, "AAA", "buy", 5000.0),
        (6, "AAA", "closebuy", 3000.0),
        (10, "BBB", "closesell", 2500.0), (10, "CCC", "buy", 3000.0),  # the reduction goes first
        # bar 11 fell 5% from its open: past the 3% stop that bar 10 brought (bar 9's 6% would have held), so
        # AAA is closed at bar 11's close and stays out through bar 14's new weight, which is no rebalance bar
        (12, "AAA", "closebuy", 2000.0),
        (16, "AAA", "buy", 3000.0),  # bar 15 is a rebalance bar: the stopped side is let back in
    ]
    assert all((o["t"] - t[0]) % bar == 30000 for o in rt.orders)
    assert rt.pos == {"AAA_USDT.swap": 3000.0, "BBB_USDT.swap": 0.0, "CCC_USDT.swap": 3000.0}
    assert stats == {"bars": 16, "target_bars": 5, "trades": 4, "stop_exits": 1, "liquidations": 0, "missed_targets": 1,
                     "init_equity": 10000.0, "final_equity": 10000.0,
                     "open_positions": {"AAA_USDT": 3000.0, "CCC_USDT": 3000.0}}
    assert [p[0] for p in rt.profits] == [t[i] + 30000 for i in range(1, 17)]  # LogProfit on every bar
    assert rt.leverage == {f"{c}_USDT.swap": 5 for c in ("AAA", "BBB", "CCC")}


def test_strategy_without_stops_keeps_the_position() -> None:
    _, _, orders, stats = _replay("none")
    assert (12, "AAA", "closebuy", 2000.0) not in orders and orders[-1] == (15, "AAA", "buy", 1000.0)
    assert (stats["trades"], stats["stop_exits"]) == (3, 0)


def test_strategy_ends_at_a_move_past_the_liquidation_distance_and_the_gate_fails_on_it() -> None:
    rt, _, orders, stats = _replay("none", liq=0.04)  # bar 11's 5% dip: the local ledger books a liquidation there
    assert (stats["liquidations"], stats["bars"], max(o[0] for o in orders)) == (1, 12, 10)
    run = {"summary": {"status": "done"}, "curve_pts": rt.profits, "logs": [rt.logs[-1][7]]}
    violations, numbers, _ = fmz_gate.judge(run, {}, {}, end=END)
    assert numbers == {} and violations == [
        "1 position(s) moved past the local ledger's liquidation distance; the replay ended there"]


def test_gate_passes_and_records_the_run(panel, tmp_path: Path) -> None:
    gate, fmz = _run(panel, tmp_path)
    assert gate["status"] == "passed" and gate["violations"] == [] and gate["reason"] == "FMZ backtest gate passed"
    assert gate["thresholds"] == {"min_final_equity": 1.0, "max_drawdown_pct": 25.0, "min_trades": 5}
    assert fmz.names() == OK_CALLS and "strategy_id" not in fmz.request  # source sent inline, nothing saved
    account = fmz.request["exchanges"][0]
    assert (account["exchange"], account["balance"], account["fee_taker"]) == ("Futures_OKX", 10000.0, 0.07)
    result = gate["result"]
    assert {k: result[k] for k in ("task_id", "exchange", "period", "fee_pct")} == {
        "task_id": "fake-1", "exchange": "Futures_OKX", "period": "1h", "fee_pct": 0.07}
    assert result["final_equity_ratio"] > 1.0 and 0.0 < result["max_drawdown_pct"] < 25.0
    assert len(result["source_sha256"]) == 64 and result["target_bars"] > 10
    saved = json.loads((tmp_path / "portfolio_gate_fmz_curve.json").read_text())
    assert saved["final_stats"]["target_bars"] == result["target_bars"] and saved["final_stats"]["stop_exits"] >= 1
    assert len(saved["curve_pts"]) == saved["final_stats"]["bars"] > 150
    # the strategy acts 30 s into each bar: one read per symbol and wake-up keeps FMZ's clock where it woke up
    assert {p[0] % 14_400_000 for p in saved["curve_pts"]} == {30_000} and result["max_bar_lag_sec"] == 30
    # the strategy counts entries from flat, like the local ledger's `trades`
    # Note: on the terminal bar t = T - 2 (2024-03-09 16:00), fmz_gate_strategy calls trade_to right before
    # Sleep hits EOFError (without booking its fee/PnL), whereas default fixed_contracts stops at horizon_live.
    local = factor_pnl.mining_window_dollars(panel, SELECTED, _cfg(), start=START, end=END)["portfolio"]
    sig_w, _, rcfg_w, _ = factor_pnl.mining_window_signals(panel, SELECTED, _cfg(), start=START, end=END)
    local_cw = factor_pnl.simulate_dollar_ledger(
        sig_w.loc[sig_w["date"] >= pd.Timestamp(START, tz="UTC")],
        rcfg_w,
        capital_usd=10_000.0,
        min_notional_usd=10.0,
        holding_mode="constant_weight",
    )
    assert result["trades"] == saved["final_stats"]["trades"] == local_cw["trades"]
    assert local["trades"] <= result["trades"] <= local["trades"] + 1


def _full(edit):
    return lambda reply: edit(reply) if "result" in reply else reply


def _logs(reply: dict, keep) -> dict:
    return {**reply, "result": {**reply["result"], "RuntimeLogs": [r for r in reply["result"]["RuntimeLogs"] if keep(r)]}}


def _pts(reply: dict, pick) -> dict:
    return {**reply, "result": {**reply["result"], "ProfitLogs": pick(reply["result"]["ProfitLogs"])}}


@pytest.mark.parametrize("edit, expect", [
    (lambda r: {**r, "status": "error"}, "backtest status is 'error'"),
    (lambda r: {**r, "errors": 2, "error_lines": ["Traceback: boom"]}, "backtest reported 2 error(s): Traceback: boom"),
    (_full(lambda r: _logs(r, lambda row: not row[7].startswith("FINAL_STATS="))), "no FINAL_STATS"),
    (_full(lambda r: _pts(r, lambda p: p[:60] + p[62:])), "equity curve skips or repeats a 14400 s bar in 1 place(s)"),
    (_full(lambda r: _pts(r, lambda p: p[150:])), "equity curve has "),
    (_full(lambda r: _pts(r, lambda p: p[:-2])), "equity curve stops before the window end"),
    (_full(lambda r: _pts(r, lambda p: [])), "recorded no equity curve"),
])
def test_gate_fails_on_an_incomplete_backtest(panel, tmp_path: Path, edit, expect: str) -> None:
    gate, fmz = _run(panel, tmp_path, FakeFmz(bars_from_panel(panel), edit=edit))
    assert gate["status"] == "failed" and expect in gate["reason"] and gate["violations"]
    assert fmz.names()[-1] == "stop_backtest"


def test_gate_accepts_a_point_that_fmz_logs_late_in_its_own_bar(panel, tmp_path: Path) -> None:
    late = _full(lambda r: _pts(r, lambda p: p[:60] + [[p[60][0] + 9_000_000, p[60][1]]] + p[61:]))  # 2.5 h into a 4h bar
    gate, _ = _run(panel, tmp_path, FakeFmz(bars_from_panel(panel), edit=late))
    assert gate["status"] == "passed" and gate["result"]["max_bar_lag_sec"] == 9030


@pytest.mark.parametrize("cfg, expect", [
    ({"portfolio_gate_min_final_equity": 50.0}, "final_equity_ratio="),
    ({"portfolio_gate_max_drawdown_pct": 0.0}, "max_drawdown_pct="),
    ({"portfolio_gate_min_trades": 10**6}, "trades="),
])
def test_gate_fails_each_threshold(panel, tmp_path: Path, cfg: dict, expect: str) -> None:
    gate, _ = _run(panel, tmp_path, **cfg)
    assert gate["status"] == "failed" and len(gate["violations"]) == 1 and gate["violations"][0].startswith(expect)


def test_gate_fails_when_fmz_lacks_a_coin_or_a_bar(panel, tmp_path: Path) -> None:
    bars = bars_from_panel(panel)
    gate, _ = _run(panel, tmp_path, FakeFmz({s: b for s, b in bars.items() if s != "T9_USDT.swap"}))
    assert gate["status"] == "failed" and "target(s) not executed" in gate["reason"]

    start_ms = int(pd.Timestamp(START, tz="UTC").timestamp() * 1000)
    holed = {s: [b for b in rows if not (s == "T9_USDT.swap" and start_ms <= b["Time"] < start_ms + 30 * H4)]
             for s, rows in bars.items()}
    gate, _ = _run(panel, tmp_path, FakeFmz(holed))
    assert gate["status"] == "failed" and "target(s) not executed" in gate["reason"]


def test_gate_fails_without_calling_fmz_when_a_factor_does_not_evaluate_or_the_venue_is_unknown(panel, tmp_path) -> None:
    broken = SELECTED + [SimpleNamespace(expression="no_such_column * 2", neutralized_ic=0.05, oos_ic=0.05, sign_agree=10)]
    # the local bill books such a factor as zero and goes on
    assert len(factor_pnl.mining_window_dollars(panel, broken, _cfg(), start=START, end=END)["errors"]) == 1
    gate, fmz = _run(panel, tmp_path, selected=broken)
    assert gate["status"] == "failed" and "f002" in gate["reason"] and "failed to evaluate" in gate["reason"]
    assert fmz.calls == [] and "result" not in gate

    gate, fmz = _run(panel, tmp_path, portfolio_gate_venue="bybit")
    assert gate["status"] == "failed" and "supports venues ['binance', 'okx'], got 'bybit'" in gate["reason"]
    assert fmz.calls == []


def test_gate_refuses_a_signal_period_the_strategy_cannot_read_without_calling_fmz(panel, tmp_path, monkeypatch) -> None:
    monkeypatch.delitem(strat.PERIODS, 4 * 3600)  # today the table holds every period timeframe_minutes accepts
    gate, fmz = _run(panel, tmp_path)
    assert gate["status"] == "failed" and "cannot replay '4h' signal bars" in gate["reason"] and fmz.calls == []


class _Broken(FakeFmz):
    def __init__(self, bars, fail: str) -> None:
        super().__init__(bars)
        self.fail = fail

    def __call__(self, name, arguments):
        if name == self.fail == "list_backtests":
            self.calls.append((name, dict(arguments)))
            return {"backtests": [{"task_id": "other"}]}  # the slot never frees
        if name == self.fail:
            self.calls.append((name, dict(arguments)))
            raise RuntimeError(f"HTTP 500 on {name}")
        return super().__call__(name, arguments)


def test_gate_fails_closed_when_fmz_cannot_be_used_and_still_frees_the_slot(panel, tmp_path: Path) -> None:
    bars = bars_from_panel(panel)
    gate, fmz = _run(panel, tmp_path, _Broken(bars, "list_backtests"))
    assert gate["status"] == "failed" and "FMZ backtest slot still busy" in gate["reason"]
    assert set(fmz.names()) == {"list_backtests"}

    gate, fmz = _run(panel, tmp_path, _Broken(bars, "run_backtest"))
    assert gate["status"] == "failed" and gate["violations"] == ["RuntimeError: HTTP 500 on run_backtest"]

    gate, fmz = _run(panel, tmp_path, _Broken(bars, "get_backtest"))
    assert gate["status"] == "failed" and "HTTP 500 on get_backtest" in gate["reason"]
    assert fmz.names() == ["list_backtests", "run_backtest", "get_backtest", "stop_backtest"]


def test_gate_reads_the_key_file_itself_and_keeps_credentials_out_of_the_result(panel, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(backtest, "KEY_FILE", tmp_path / "absent.json")
    gate = fmz_gate.run_gate(_cfg(), panel, SELECTED, window_start=START, window_end=END, out_dir=tmp_path)
    assert gate["status"] == "failed" and "FileNotFoundError" in gate["reason"]

    key_file = tmp_path / "mcp.json"
    key_file.write_text(json.dumps({"mcp_url": "https://fmz.invalid/mcp?access=FAKE-ACCESS", "secret_key": "FAKE-SECRET"}))
    monkeypatch.setattr(backtest, "KEY_FILE", key_file)

    real_urlopen = backtest.urllib.request.urlopen

    def refuse(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "denied", dict(req.header_items()), io.BytesIO())

    monkeypatch.setattr(backtest.urllib.request, "urlopen", refuse)
    gate = fmz_gate.run_gate(_cfg(), panel, SELECTED, window_start=START, window_end=END, out_dir=tmp_path)
    assert gate["status"] == "failed" and gate["violations"] == ["RuntimeError: HTTP 401 on list_backtests"]
    assert not any(s in json.dumps(gate) for s in ("FAKE-SECRET", "FAKE-ACCESS", "fmz.invalid", "Bearer", "Authorization"))

    def bad_path(req, timeout):  # what http.client raises for a URL with a space in it: the message quotes the URL
        raise http.client.InvalidURL(f"URL can't contain control characters. {req.selector!r} (found at least ' ')")

    monkeypatch.setattr(backtest.urllib.request, "urlopen", bad_path)
    for url, error in (("https://fmz.invalid/mcp?access=FAKE-ACCESS x", "InvalidURL"),
                       ("fmz.invalid/mcp?access=FAKE-ACCESS", "ValueError")):  # no scheme: Request() quotes the URL
        key_file.write_text(json.dumps({"mcp_url": url, "secret_key": "FAKE-SECRET"}))
        gate = fmz_gate.run_gate(_cfg(), panel, SELECTED, window_start=START, window_end=END, out_dir=tmp_path)
        assert gate["status"] == "failed" and gate["violations"] == [f"RuntimeError: {error} on list_backtests"]
        assert not any(s in json.dumps(gate) for s in ("FAKE-SECRET", "FAKE-ACCESS", "fmz.invalid"))

    monkeypatch.setattr(backtest.urllib.request, "urlopen", real_urlopen)  # file:// opens no socket
    key_file.write_text(json.dumps({"mcp_url": "file:///fmz.invalid/mcp?access=FAKE-ACCESS", "secret_key": "FAKE-SECRET"}))
    gate = fmz_gate.run_gate(_cfg(), panel, SELECTED, window_start=START, window_end=END, out_dir=tmp_path)  # urllib quotes the path and query it failed to open
    assert gate["status"] == "failed" and gate["violations"] == ["RuntimeError: URLError on list_backtests"]
    assert not any(s in json.dumps(gate) for s in ("FAKE-SECRET", "FAKE-ACCESS", "fmz.invalid"))
