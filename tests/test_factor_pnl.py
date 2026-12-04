"""Dollar ledger (factor_pnl): cash-flow identity, scaling, research-engine anchor, min notional, verdicts, CLI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent_market.factor_lab import factor_pnl
from agent_market.factor_lab.cli.parser import build_parser
from agent_market.factor_lab.rank_portfolio import RiskConfig, SelectedFactor, run_research_backtest

PAIRS = ("AAA/USDT", "BBB/USDT", "CCC/USDT")


def _signals(n: int = 240, seed: int = 3) -> pd.DataFrame:
    """Hand-built 1h signals with wide bars (stops fire) and weights that change every few bars."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    frames = []
    for pair in PAIRS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
        open_ = np.concatenate([[close[0]], close[:-1]])
        weights = np.repeat(rng.choice([-0.6, -0.2, 0.0, 0.3, 0.7], n // 6 + 1), 6)[:n]
        frames.append(pd.DataFrame({
            "date": dates, "pair": pair, "open": open_, "close": close,
            "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.025, n)),
            "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.025, n)),
            "rp_target_weight": weights, "rp_leverage": 2.0, "rp_stop_pct": 0.02, "rp_liq_distance": 0.15,
        }))
    return pd.concat(frames, ignore_index=True)


def test_cash_flow_identity_scales_with_capital_and_matches_research_engine() -> None:
    signals, cfg = _signals(), RiskConfig(timeframe="1h")
    small = factor_pnl.simulate_dollar_ledger(signals, cfg, capital_usd=10_000, min_notional_usd=0,
                                              holding_mode="constant_weight")
    big = factor_pnl.simulate_dollar_ledger(signals, cfg, capital_usd=100_000, min_notional_usd=0,
                                            holding_mode="constant_weight")
    research = run_research_backtest(signals, cfg)

    for led in (small, big):
        friction = led["fee_usd"] + led["slippage_usd"] + led["funding_cost_usd"]
        assert led["net_pnl_usd"] == pytest.approx(led["gross_pnl_usd"] - friction, abs=1e-6)
        assert led["bankruptcy_truncation_usd"] == pytest.approx(0.0, abs=1e-6)
        assert led["fee_usd"] > 0 and led["slippage_usd"] > 0 and led["funding_cost_usd"] != 0
    for key in ("net_pnl_usd", "gross_pnl_usd", "fee_usd", "slippage_usd", "funding_cost_usd", "max_drawdown_usd",
                "worst_bar_usd", "worst_week_usd"):
        assert big[key] == pytest.approx(10 * small[key], rel=1e-9, abs=1e-9), key
    # Same physics as run_research_backtest: end equity ratio and entry count agree.
    assert small["end_equity_usd"] / 10_000 == pytest.approx(research["end_equity"], rel=1e-9)
    assert small["trades"] == research["trades"] and small["periods"] == research["periods"]
    assert sum(small["pair_net_pnl_usd"].values()) == pytest.approx(small["net_pnl_usd"], abs=1e-6)


def test_min_notional_skips_small_opens_and_small_adjustments() -> None:
    n = 20
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    flat = {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "rp_leverage": 1.0, "rp_stop_pct": 0.02,
            "rp_liq_distance": 0.5}
    signals = pd.concat([
        pd.DataFrame({"date": dates, "pair": "AAA/USDT", "rp_target_weight": 0.0005, **flat}),  # $5 open
        pd.DataFrame({"date": dates, "pair": "BBB/USDT", "rp_target_weight": np.where(np.arange(n) % 2, 0.5004, 0.5),
                      **flat}),  # ~$4 adjustments
    ], ignore_index=True)
    led = factor_pnl.simulate_dollar_ledger(signals, RiskConfig(timeframe="1h"), capital_usd=10_000,
                                            min_notional_usd=10, holding_mode="constant_weight")
    assert led["min_notional_skips"] == n + n // 2 and led["trades"] == 1
    assert led["fee_usd"] == pytest.approx(5000 * 0.0004) and led["slippage_usd"] == pytest.approx(5000 * 0.0003)
    led_fc = factor_pnl.simulate_dollar_ledger(signals, RiskConfig(timeframe="1h"), capital_usd=10_000,
                                               min_notional_usd=10)
    assert led_fc["min_notional_skips"] == (n - 2) + (n - 2) // 2 and led_fc["trades"] == 1
    assert led_fc["fee_usd"] == pytest.approx(5000 * 0.0004)
    free = factor_pnl.simulate_dollar_ledger(signals, RiskConfig(timeframe="1h"), capital_usd=10_000,
                                             min_notional_usd=0, holding_mode="constant_weight")
    assert free["min_notional_skips"] == 0 and free["trades"] == 2 and free["fee_usd"] > led["fee_usd"]
    with pytest.raises(ValueError):
        factor_pnl.simulate_dollar_ledger(signals, RiskConfig(timeframe="1h"), capital_usd=0)


def test_verdict_rules_cover_every_sign_combination() -> None:
    v = factor_pnl.pnl_verdict
    assert v(1, 1, 1) == "core_earner" and v(1, -1, 1) == "diversifier" and v(1, 1, -1) == "redundant"
    assert v(1, -1, -1) == "fee_vampire" and v(-1, -1, -1) == "loser" and v(0, 0, 0) == "loser"
    assert v(-1, 1, -1) == "redundant" and v(1, -1, 0) == "inert"
    assert factor_pnl.VAMPIRE_VERDICTS == {"fee_vampire", "loser"}


def _good_churn_market(n: int = 150):
    """GOOD ranks a persistent per-pair drift; CHURN flips its book every bar and earns less than its fees.

    CHURN's top-2 / bottom-2 pairs (T0, T6 vs T1, T7) are drift-neutral, so its gross is pure churn edge.
    """
    tokens = [f"T{i}" for i in range(8)]
    drift = np.array([2, 2, 1, 1, -1, -1, -2, -2]) * 0.001
    churn = np.array([4, -4, 2, -2, 1, -1, 3, -3]) * 0.0002
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    sign = np.where(np.arange(n) % 2, -1.0, 1.0)
    rows = []
    for j, token in enumerate(tokens):
        r = drift[j] + churn[j] * sign
        close = 100 * np.cumprod(1 + r)
        open_ = np.concatenate([[100.0], close[:-1]])
        rows.append(pd.DataFrame({
            "date": dates, "__pair__": f"{token}/USDT", "open": open_, "close": close,
            "high": np.maximum(open_, close) * 1.0001, "low": np.minimum(open_, close) * 0.9999, "volume": 1000.0,
            "good_sig": drift[j], "churn_sig": churn[j] * np.roll(sign, -1),  # knows the sign of the next bar
        }))
    panel = pd.concat(rows, ignore_index=True)
    return panel, panel[["date", "__pair__", "open", "high", "low", "close", "volume"]]


def _factor(name: str, expression: str) -> SelectedFactor:
    return SelectedFactor(name=name, expression=expression, direction=1.0, weight=0.5, ensemble_score=1.0,
                          neutralized_ic=0.1, oos_ic=0.1, residual_ic_ratio=1.0, sign_agree=10, primary_family="x")


def test_churn_factor_is_a_fee_vampire_and_good_factor_is_core(tmp_path: Path) -> None:
    panel, venue = _good_churn_market()
    cfg = RiskConfig(timeframe="1h", top_k=2)
    factors = [_factor("good", "good_sig"), _factor("churn", "churn_sig")]
    report = factor_pnl.evaluate_factor_dollars(panel, venue, factors, cfg, capital_usd=10_000, min_notional_usd=10,
                                                funding_panel={})
    rows = {r["name"]: r for r in report["factors"]}
    assert report["n_simulations"] == 5 and [r["name"] for r in report["factors"]] == ["good", "churn"]
    churn, good = rows["churn"], rows["good"]
    assert churn["standalone_gross_pnl_usd"] > 0 > churn["standalone_net_pnl_usd"] and churn["marginal_net_usd"] < 0
    assert churn["pnl_verdict"] == "fee_vampire"
    assert good["standalone_net_pnl_usd"] > 0 and good["marginal_net_usd"] > 0 and good["pnl_verdict"] == "core_earner"
    path = factor_pnl.write_factor_pnl(report, tmp_path, title="unit")
    assert json.loads(path.read_text())["factors"][0]["name"] == "good"
    assert "fee_vampire" in (tmp_path / "factor_pnl.md").read_text()


def test_factor_pnl_cli_on_4h_expressions_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    panel, _ = _good_churn_market()
    panel["date"] = pd.date_range("2024-01-01", periods=150, freq="4h", tz="UTC").tolist() * 8
    data = tmp_path / "user_data" / "data" / "okx" / "futures"
    data.mkdir(parents=True)
    for pair, sub in panel.groupby("__pair__"):
        sub.drop(columns="__pair__").reset_index(drop=True).to_feather(
            data / f"{pair.split('/')[0]}_USDT_USDT-4h-futures.feather")
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(tmp_path / "user_data"))
    expressions = tmp_path / "expressions.json"
    expressions.write_text(json.dumps({"timeframe": "4h", "expressions": [
        {"expression": "good_sig", "oos_ic": 0.1, "neutralized_ic": 0.1, "sign_agree": 10},
        {"expression": "churn_sig", "oos_ic": 0.1, "neutralized_ic": 0.1, "sign_agree": 10}]}), encoding="utf-8")
    out = tmp_path / "out"
    args = build_parser().parse_args([
        "factor-pnl", "--expressions-file", str(expressions), "--timeframe", "4h", "--venue", "okx",
        "--pairs", ",".join(sorted(panel["__pair__"].unique())), "--start", "2024-01-10", "--end", "2024-01-25",
        "--side-mode", "both", "--rebalance-hours", "4", "--capital-usd", "5000", "--out-dir", str(out)])
    args.func(args)

    report = json.loads((out / "factor_pnl.json").read_text())
    assert (out / "factor_pnl.md").exists() and report["capital_usd"] == 5000 and report["timeframe"] == "4h"
    assert pd.Timestamp(report["data_max_date"]) < pd.Timestamp("2024-01-25", tz="UTC")
    assert {"net_pnl_usd", "fee_usd", "funding_cost_usd", "friction_eat_ratio", "worst_week_usd",
            "top1_positive_pair_share"} <= set(report["portfolio"])
    assert {r["expression"] for r in report["factors"]} == {"good_sig", "churn_sig"}
    assert all(r["pnl_verdict"] for r in report["factors"]) and "pnl_verdict" in capsys.readouterr().out


def test_tag_readers_of_an_agentic_checkpoint_take_the_gate_direction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       capsys) -> None:
    """The checkpoint keeps survivors from before the selection froze a direction; for an agentic survivor
    every --tag reader still takes the sign the gate freezes (the raw IC), and a legacy one keeps its rule."""
    from agent_market.factor_lab import mining
    from agent_market.factor_lab.rank_portfolio import factor_direction, load_candidates, rank_export, rank_sweep

    monkeypatch.setattr(mining, "LAB_STATE", tmp_path / "state")
    split = dict(raw_ic=0.3, neutralized_ic=-0.02, oos_ic=-0.02, sign_agree=10, residual_ic_ratio=1.0)
    mining.save_state("ftag", 1, [mining.CandidateRecord(expression="good_sig", origin="agent:hermes:loop1", **split),
                                  mining.CandidateRecord(expression="churn_sig", origin="seed", **split)], set())

    candidates, source = load_candidates("ftag")
    assert source == "checkpoint" and [factor_direction(c) for c in candidates] == [1.0, -1.0]

    panel, _ = _good_churn_market()
    data = tmp_path / "user_data" / "data" / "okx" / "futures"
    data.mkdir(parents=True)
    for pair, sub in panel.groupby("__pair__"):
        sub.drop(columns="__pair__").reset_index(drop=True).to_feather(
            data / f"{pair.split('/')[0]}_USDT_USDT-1h-futures.feather")
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(tmp_path / "user_data"))
    out = tmp_path / "out"
    args = build_parser().parse_args([
        "factor-pnl", "--tag", "ftag", "--timeframe", "1h", "--venue", "okx", "--data-venue", "okx",
        "--pairs", ",".join(sorted(panel["__pair__"].unique())), "--start", "2024-01-03",
        "--end", "2024-01-08", "--out-dir", str(out)])
    args.func(args)

    report = json.loads((out / "factor_pnl.json").read_text())
    assert {r["expression"]: r["direction"] for r in report["factors"]} == {"good_sig": 1.0, "churn_sig": -1.0}
    # The warm-up report, with whether the panel reaches back over it, travels with factor-pnl and rank-export.
    assert report["signal_warmup"]["panel_covers_warmup"] is False  # panel starts 01-01, warm-up asks for more
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    export = rank_export(tag="ftag", venue="okx", timeframe="1h", data_venue="okx", start="2024-01-03",
                         pairs=sorted(panel["__pair__"].unique()), recompute_corr=False)
    assert export["signal_warmup"] == report["signal_warmup"]
    sweep = rank_sweep(tag="ftag", venue="okx", timeframe="1h", data_venue="okx", start="2024-01-03", end="2024-03-01",
                       pairs=sorted(panel["__pair__"].unique()), gross_caps=(1.0,), top_ks=(1,), score_thresholds=(1.5,),
                       rebalance_hours_values=(8,))
    assert sweep["signal_warmup"]["panel_covers_warmup"] is False
    assert sweep["results"][0]["signal_warmup"] == sweep["signal_warmup"]


def test_funding_settles_once_per_8h_boundary_for_any_bar_size() -> None:
    ts = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
    assert factor_pnl._settlements(ts("2024-01-02 00:00"), ts("2024-01-02 00:15")) == [ts("2024-01-02")]  # 15m
    assert factor_pnl._settlements(ts("2024-01-01 23:45"), ts("2024-01-02 00:00")) == []
    assert factor_pnl._settlements(ts("2024-01-01 08:00"), ts("2024-01-01 12:00")) == [ts("2024-01-01 08:00")]  # 4h
    assert factor_pnl._settlements(ts("2024-01-01 04:00"), ts("2024-01-01 08:00")) == []
    assert factor_pnl._settlements(ts("2024-01-01"), ts("2024-01-02")) == [ts("2024-01-01"), ts("2024-01-01 08:00"),
                                                                           ts("2024-01-01 16:00")]  # 1d
    assert factor_pnl._settlements(pd.NaT, pd.NaT) == []


@pytest.mark.parametrize("freq, timeframe, n, first, last", [
    ("15min", "15m", 200, "2024-01-01 08:00", "2024-01-03 00:00"),  # bars to 01-03 01:45
    ("1D", "1d", 6, "2024-01-02", "2024-01-05 16:00"),  # the position entered at the last open pays nothing
])
def test_research_backtest_charges_each_settlement_once(monkeypatch: pytest.MonkeyPatch, freq, timeframe, n, first,
                                                        last) -> None:
    """A constant long pays every 8h settlement once on any bar size, at the panel's rate for that instant."""
    from agent_market.factor_lab import rank_portfolio

    dates = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    signals = pd.DataFrame({"date": dates, "pair": "AAA/USDT", "open": 100.0, "close": 100.0, "high": 100.0,
                            "low": 100.0, "rp_target_weight": 0.5, "rp_leverage": 1.0, "rp_stop_pct": 0.02,
                            "rp_liq_distance": 0.15})
    instants = pd.date_range(first, last, freq="8h", tz="UTC")  # held from the second bar's open
    panel = {("AAA/USDT", t): 0.0001 * (k + 1) for k, t in enumerate(instants)}
    monkeypatch.setattr(rank_portfolio, "_load_funding_panel", lambda pairs: panel)
    cfg = RiskConfig(timeframe=timeframe, fee_rate=0.0, slippage=0.0)

    research = run_research_backtest(signals, cfg)

    assert research["total_funding_cost"] == pytest.approx(0.5 * sum(panel.values()), rel=1e-12)
    ledger = factor_pnl.simulate_dollar_ledger(signals, cfg, capital_usd=10_000, min_notional_usd=0,
                                               funding_panel=panel, holding_mode="constant_weight")
    assert ledger["end_equity_usd"] / 10_000 == pytest.approx(research["end_equity"], rel=1e-9)


@pytest.mark.parametrize("dates, timeframe, weights, paid", [
    # 1d: the position set at a close is held over the next day and pays that day's three settlements; the one
    # entered at the last open (01-06) is never closed in the data: no price P&L is booked for it and no funding
    (pd.date_range("2024-01-01", periods=6, freq="1D", tz="UTC"), "1d", [0.5, -0.25, 1.0, 0.0, 0.5, 0.75],
     {0.5: ["2024-01-02", "2024-01-02 08:00", "2024-01-02 16:00"],
      -0.25: ["2024-01-03", "2024-01-03 08:00", "2024-01-03 16:00"],
      1.0: ["2024-01-04", "2024-01-04 08:00", "2024-01-04 16:00"]}),
    # 1h with no bars 11:00-19:00: the 09:00 position is held from 10:00 to 20:00 and pays 16:00; the -0.75 one is
    # entered at the last open (01-02 00:00, a settlement instant) and pays nothing
    (pd.date_range("2024-01-01 05:00", "2024-01-01 10:00", freq="1h", tz="UTC").append(
        pd.date_range("2024-01-01 20:00", "2024-01-02 00:00", freq="1h", tz="UTC")), "1h",
     [0.5, -0.5, 0.25, -0.25, 1.0, -1.0, 0.5, 0.5, 0.5, -0.75, 0.3],
     {0.25: ["2024-01-01 08:00"], 1.0: ["2024-01-01 16:00"]}),
])
def test_funding_is_paid_by_the_position_held_at_each_settlement(monkeypatch: pytest.MonkeyPatch, dates, timeframe,
                                                                 weights, paid) -> None:
    from agent_market.factor_lab import rank_portfolio

    signals = pd.DataFrame({"date": dates, "pair": "AAA/USDT", "open": 100.0, "close": 100.0, "high": 100.0,
                            "low": 100.0, "rp_target_weight": weights, "rp_leverage": 1.0, "rp_stop_pct": 0.02,
                            "rp_liq_distance": 0.15})
    instants = pd.date_range("2023-12-31", "2024-01-08", freq="8h", tz="UTC")
    panel = {("AAA/USDT", t): 2.0 ** -(20 + k) for k, t in enumerate(instants)}  # each settlement its own rate
    monkeypatch.setattr(rank_portfolio, "_load_funding_panel", lambda pairs: panel)
    cfg = RiskConfig(timeframe=timeframe, fee_rate=0.0, slippage=0.0)
    expected = sum(w * panel[("AAA/USDT", pd.Timestamp(t, tz="UTC"))] for w, ts in paid.items() for t in ts)

    assert run_research_backtest(signals, cfg)["total_funding_cost"] == pytest.approx(expected, rel=1e-12)
    ledger = factor_pnl.simulate_dollar_ledger(signals, cfg, capital_usd=10_000, min_notional_usd=0,
                                               funding_panel=panel, holding_mode="constant_weight")
    assert ledger["funding_cost_usd"] == pytest.approx(10_000 * expected, rel=1e-4)


@pytest.mark.parametrize("freq, start, n, expected", [
    ("1h", "2024-01-01 03:00", 60, (-0.000163, 0.9442989905070404, -1.4529489281633923, 9442.989905070413)),
    ("4h", "2024-01-01", 40, (0.0012129999999999997, 0.9182662567509299, 11.607680146554078, 9182.6625675093)),
])
def test_funding_on_gapless_1h_and_4h_is_unchanged(monkeypatch: pytest.MonkeyPatch, freq, start, n, expected) -> None:
    """Numbers from 1f088f3, before funding followed each position's hold span: on 1h / 4h bars without gaps
    the settlement at a bar's open was already charged to the position opened there."""
    from agent_market.factor_lab import rank_portfolio

    dates, k = pd.date_range(start, periods=n, freq=freq, tz="UTC"), np.arange(n)
    frames = []
    for j, pair in enumerate(("AAA/USDT", "BBB/USDT")):
        close = 100.0 + 2.0 * np.sin(k / 3.0 + j)
        open_ = np.concatenate([[close[0]], close[:-1]])
        frames.append(pd.DataFrame({
            "date": dates, "pair": pair, "open": open_, "close": close, "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999, "rp_target_weight": np.round(0.6 * np.sin(k / 4.0 + 2 * j), 2),
            "rp_leverage": 1.0, "rp_stop_pct": 0.05, "rp_liq_distance": 0.15}))
    signals = pd.concat(frames, ignore_index=True)
    panel = {(p, t): 1e-4 * (1 + i % 5) * (1 if p == "AAA/USDT" else -1) for p in ("AAA/USDT", "BBB/USDT")
             for i, t in enumerate(pd.date_range("2024-01-01", periods=60, freq="8h", tz="UTC"))}
    monkeypatch.setattr(rank_portfolio, "_load_funding_panel", lambda pairs: panel)
    cfg = RiskConfig(timeframe=freq, fee_rate=0.0005, slippage=0.0002)

    research = run_research_backtest(signals, cfg)
    ledger = factor_pnl.simulate_dollar_ledger(signals, cfg, capital_usd=10_000, min_notional_usd=0,
                                               funding_panel=panel, holding_mode="constant_weight")

    got = (research["total_funding_cost"], research["end_equity"], ledger["funding_cost_usd"], ledger["end_equity_usd"])
    assert got == pytest.approx(expected, rel=1e-12)


def test_stateful_vs_none_stop_and_hysteresis_hold_buffer() -> None:
    from agent_market.factor_lab import rank_portfolio

    # Part 1: Multi-bar (8h = 2 x 4h) stateful stop latches bar 2 to flat and charges exit fee,
    # whereas stop_mode="none" holds full bar-to-bar return without intra-bar stop.
    dates = pd.date_range("2026-01-01", periods=6, freq="4h", tz="UTC")
    # Bar 0 (rebalance=True, w=+1.0): fills at bar-1 open=100, dips to low=95 (breaches 3% stop), closes bar 1 -> bar 2 open=98.
    # Bar 1 (rebalance=False, w=+1.0): if NOT latched, would ride bar 2 open=98 -> bar 3 open=110 (+12.24% phantom gain!).
    opens = [100.0, 100.0, 98.0, 110.0, 110.0, 110.0]
    highs = [100.5, 101.0, 111.0, 110.5, 110.5, 110.5]
    lows = [99.5, 95.0, 97.5, 109.5, 109.5, 109.5]
    closes = [100.0, 98.0, 110.0, 110.0, 110.0, 110.0]
    sig = pd.DataFrame({
        "date": dates,
        "pair": "AAA/USDT",
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "rp_target_weight": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "rp_rebalance": [True, False, True, False, True, False],
        "rp_leverage": 1.0,
        "rp_stop_pct": 0.03,
        "rp_liq_distance": 0.90,
    })

    cfg_stateful = RiskConfig(timeframe="4h", stop_mode="stateful", fee_rate=0.0004, slippage=0.0003)
    led_stateful = factor_pnl.simulate_dollar_ledger(sig, cfg_stateful, capital_usd=10_000, min_notional_usd=0,
                                                     funding_panel={}, holding_mode="constant_weight")
    led_stateful_fc = factor_pnl.simulate_dollar_ledger(sig, cfg_stateful, capital_usd=10_000, min_notional_usd=0,
                                                        funding_panel={})
    res_stateful = run_research_backtest(sig, cfg_stateful)
    assert led_stateful["stop_exits"] == 1 and led_stateful_fc["stop_exits"] == 1
    assert res_stateful["stop_exits"] == 1
    assert led_stateful["trades"] == 1 and led_stateful_fc["trades"] == 1
    # Stopped out at -3% on bar 0 + entry (7 bps) + stop-exit (7 bps) = -314.00, and bar 1 stayed FLAT (0 gain from 98->110)!
    assert led_stateful["gross_pnl_usd"] == pytest.approx(-300.0, abs=1e-6)
    assert led_stateful_fc["gross_pnl_usd"] == pytest.approx(-300.0, abs=1e-6)
    assert led_stateful["fee_usd"] + led_stateful["slippage_usd"] == pytest.approx(14.0, abs=1e-6)
    assert led_stateful["end_equity_usd"] / 10_000 == pytest.approx(res_stateful["end_equity"], rel=1e-9)

    cfg_none = RiskConfig(timeframe="4h", stop_mode="none", fee_rate=0.0004, slippage=0.0003)
    led_none = factor_pnl.simulate_dollar_ledger(sig, cfg_none, capital_usd=10_000, min_notional_usd=0,
                                                 funding_panel={}, holding_mode="constant_weight")
    res_none = run_research_backtest(sig, cfg_none)
    assert led_none["stop_exits"] == 0
    assert res_none["stop_exits"] == 0
    assert led_none["end_equity_usd"] / 10_000 == pytest.approx(res_none["end_equity"], rel=1e-9)
    assert led_none["gross_pnl_usd"] > 900.0  # rode 100 -> 98 -> 110 without intra-bar stop

    # Part 2: Hysteresis hold buffer retains rank-drifting held pairs without churn
    h_dates = pd.date_range("2026-02-01", periods=10, freq="4h", tz="UTC")
    pairs6 = [f"C{i}/USDT" for i in range(6)]
    score_rows, venue_rows = [], []
    for d_idx, dt in enumerate(h_dates):
        # C0 & C1 start #1/#2 on d_idx=0, then swap slightly with C2 (#1..#3) while staying strongly positive
        base_scores = [2.0, 1.5, 0.8, -0.8, -1.5, -2.0] if d_idx == 0 else [1.6, 0.9, 1.8, -1.8, -0.9, -1.6]
        mean_s, std_s = float(np.mean(base_scores)), float(np.std(base_scores))
        for p_name, sc in zip(pairs6, base_scores):
            score_rows.append({"date": dt, "__pair__": p_name, "rp_score": sc, "rp_score_z": (sc - mean_s) / std_s})
            venue_rows.append({"date": dt, "__pair__": p_name, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0})
    sf = pd.DataFrame(score_rows)
    vf = pd.DataFrame(venue_rows)

    cfg_no_buf = RiskConfig.from_profile(
        "aggressive", timeframe="4h", rebalance_hours=4, side_mode="both", top_k=2, min_pairs_for_top_k=4,
        gross_cap=1.5, net_cap=1.5, single_pair_cap=0.5, edge_mode="off", min_abs_score_z=0.5, stop_mode="none",
    )
    cfg_hyst = RiskConfig.from_profile(
        "aggressive", timeframe="4h", rebalance_hours=4, side_mode="both", top_k=2, min_pairs_for_top_k=4,
        gross_cap=1.5, net_cap=1.5, single_pair_cap=0.5, edge_mode="off", min_abs_score_z=0.5,
        hold_score_threshold=0.2, hold_buffer_k=2, stop_mode="none",
    )
    sig_no_buf, _ = rank_portfolio.build_rank_signals(sf, vf, cfg_no_buf)
    sig_hyst, _ = rank_portfolio.build_rank_signals(sf, vf, cfg_hyst)
    led_no_buf = factor_pnl.simulate_dollar_ledger(sig_no_buf, cfg_no_buf, capital_usd=10_000, min_notional_usd=10, funding_panel={})
    led_hyst = factor_pnl.simulate_dollar_ledger(sig_hyst, cfg_hyst, capital_usd=10_000, min_notional_usd=10, funding_panel={})
    assert led_hyst["trades"] < led_no_buf["trades"]
    assert led_hyst["fee_usd"] < led_no_buf["fee_usd"]

    # Part 3: Stateful intra-bar stop clears held state so sub-entry-threshold rebalance does NOT re-enter via hysteresis
    vf_stop = vf.copy()
    vf_stop.loc[(vf_stop["__pair__"] == "C0/USDT") & (vf_stop["date"] == h_dates[1]), "low"] = 70.0  # -30% crash triggers stop
    sf_sub = sf.copy()
    # At rebalance bar h_dates[1], C0 has z=0.6 (above hold_score_threshold=0.2, below min_abs_score_z=1.0)
    sf_sub.loc[(sf_sub["__pair__"] == "C0/USDT") & (sf_sub["date"] == h_dates[1]), ["rp_score", "rp_score_z"]] = [0.6, 0.6]
    cfg_stateful_hyst = RiskConfig.from_profile(
        "aggressive", timeframe="4h", rebalance_hours=4, side_mode="long", top_k=1, min_pairs_for_top_k=4,
        gross_cap=1.0, net_cap=1.0, single_pair_cap=1.0, edge_mode="off", min_abs_score_z=1.0,
        hold_score_threshold=0.2, hold_buffer_k=2, stop_mode="stateful",
    )
    sig_sh, _ = rank_portfolio.build_rank_signals(sf_sub, vf_stop, cfg_stateful_hyst)
    c0_bar1 = sig_sh.loc[(sig_sh["pair"] == "C0/USDT") & (sig_sh["date"] == h_dates[1]), "rp_target_weight"].iloc[0]
    assert c0_bar1 == 0.0


def test_fixed_contracts_default_vs_constant_weight_variable_price_multi_rebalance() -> None:
    """Default simulate_dollar_ledger holds fixed contracts between weight changes, diverging cleanly from constant_weight."""
    dates = pd.date_range("2026-01-01", periods=10, freq="4h", tz="UTC")
    # AAA doubles on bar 2 open and holds steady; BBB drops 50% on bar 2 open.
    # Weights stay fixed at (+0.5, -0.5) on bars 0..3, then flip to (-0.5, +0.5) on bar 4..9.
    px_a = [100.0, 100.0, 200.0, 200.0, 220.0, 220.0, 240.0, 240.0, 240.0, 240.0]
    px_b = [100.0, 100.0, 50.0, 50.0, 40.0, 40.0, 45.0, 45.0, 45.0, 45.0]
    w_a = [0.5] * 4 + [-0.5] * 6
    w_b = [-0.5] * 4 + [0.5] * 6
    sig = pd.concat([
        pd.DataFrame({
            "date": dates, "pair": "AAA/USDT", "open": px_a, "high": px_a, "low": px_a, "close": px_a,
            "rp_target_weight": w_a, "rp_leverage": 1.0, "rp_stop_pct": 0.99, "rp_liq_distance": 0.99,
        }),
        pd.DataFrame({
            "date": dates, "pair": "BBB/USDT", "open": px_b, "high": px_b, "low": px_b, "close": px_b,
            "rp_target_weight": w_b, "rp_leverage": 1.0, "rp_stop_pct": 0.99, "rp_liq_distance": 0.99,
        }),
    ], ignore_index=True)
    cfg = RiskConfig(timeframe="4h", stop_mode="none", fee_rate=0.0004, slippage=0.0003)

    led_default = factor_pnl.simulate_dollar_ledger(sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={})
    led_fc = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={}, holding_mode="fixed_contracts",
    )
    led_cw = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={}, holding_mode="constant_weight",
    )

    assert led_default["net_pnl_usd"] == pytest.approx(led_fc["net_pnl_usd"], abs=1e-12)
    assert led_default["fee_usd"] == pytest.approx(led_fc["fee_usd"], abs=1e-12)
    # Between bar 0 and bar 4, weights do NOT change, so fixed_contracts incurs ZERO intra-interval rebalance fees on bars 1..3
    assert led_fc["fee_usd"] < led_cw["fee_usd"]
    assert abs(led_fc["net_pnl_usd"] - led_cw["net_pnl_usd"]) > 100.0
    # Hand-verified bar-0..7 fixed_contracts ledger (stops at t=8 where horizon_live is False):
    # Bar 0 opens +50 AAA @100 and -50 BBB @100 (turnover 10,000 -> fee+slip 7.0); holds fixed (+50,-50) across bars 0..3.
    assert led_fc["periods"] == 8
    with pytest.raises(ValueError, match="holding_mode"):
        factor_pnl.simulate_dollar_ledger(sig, cfg, holding_mode="invalid_mode")


def test_simulate_dollar_ledger_holding_mode_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Minor #1: AGENT_MARKET_HOLDING_MODE env fallback with fixed_contracts default and explicit override."""
    dates = pd.date_range("2026-01-01", periods=10, freq="4h", tz="UTC")
    px_a = [100.0, 100.0, 200.0, 200.0, 220.0, 220.0, 240.0, 240.0, 240.0, 240.0]
    px_b = [100.0, 100.0, 50.0, 50.0, 40.0, 40.0, 45.0, 45.0, 45.0, 45.0]
    w_a = [0.5] * 4 + [-0.5] * 6
    w_b = [-0.5] * 4 + [0.5] * 6
    sig = pd.concat([
        pd.DataFrame({
            "date": dates, "pair": "AAA/USDT", "open": px_a, "high": px_a, "low": px_a, "close": px_a,
            "rp_target_weight": w_a, "rp_leverage": 1.0, "rp_stop_pct": 0.99, "rp_liq_distance": 0.99,
        }),
        pd.DataFrame({
            "date": dates, "pair": "BBB/USDT", "open": px_b, "high": px_b, "low": px_b, "close": px_b,
            "rp_target_weight": w_b, "rp_leverage": 1.0, "rp_stop_pct": 0.99, "rp_liq_distance": 0.99,
        }),
    ], ignore_index=True)
    cfg = RiskConfig(timeframe="4h", stop_mode="none", fee_rate=0.0004, slippage=0.0003)

    ref_fc = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={}, holding_mode="fixed_contracts",
    )
    ref_cw = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={}, holding_mode="constant_weight",
    )
    assert ref_fc["holding_mode"] == "fixed_contracts"
    assert ref_cw["holding_mode"] == "constant_weight"
    assert abs(ref_fc["net_pnl_usd"] - ref_cw["net_pnl_usd"]) > 100.0

    # 1. Unset or blank AGENT_MARKET_HOLDING_MODE defaults to fixed_contracts
    monkeypatch.delenv("AGENT_MARKET_HOLDING_MODE", raising=False)
    unset_led = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={},
    )
    assert unset_led["holding_mode"] == "fixed_contracts"
    assert unset_led["net_pnl_usd"] == pytest.approx(ref_fc["net_pnl_usd"], abs=1e-12)
    assert unset_led["fee_usd"] == pytest.approx(ref_fc["fee_usd"], abs=1e-12)

    for blank_val in ("", "   "):
        monkeypatch.setenv("AGENT_MARKET_HOLDING_MODE", blank_val)
        blank_led = factor_pnl.simulate_dollar_ledger(
            sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={},
        )
        assert blank_led["holding_mode"] == "fixed_contracts"
        assert blank_led["net_pnl_usd"] == pytest.approx(ref_fc["net_pnl_usd"], abs=1e-12)
        assert blank_led["fee_usd"] == pytest.approx(ref_fc["fee_usd"], abs=1e-12)

    # 2. AGENT_MARKET_HOLDING_MODE=constant_weight switches default holding_mode=None to constant_weight
    for env_val in ("constant_weight", " Constant_Weight "):
        monkeypatch.setenv("AGENT_MARKET_HOLDING_MODE", env_val)
        env_cw = factor_pnl.simulate_dollar_ledger(
            sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={},
        )
        assert env_cw["holding_mode"] == "constant_weight"
        assert env_cw["net_pnl_usd"] == pytest.approx(ref_cw["net_pnl_usd"], abs=1e-12)
        assert env_cw["fee_usd"] == pytest.approx(ref_cw["fee_usd"], abs=1e-12)
        assert env_cw["end_equity_usd"] == pytest.approx(ref_cw["end_equity_usd"], abs=1e-12)

    # 3. Explicit holding_mode="fixed_contracts" overrides AGENT_MARKET_HOLDING_MODE=constant_weight
    monkeypatch.setenv("AGENT_MARKET_HOLDING_MODE", "constant_weight")
    override_fc = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={}, holding_mode="fixed_contracts",
    )
    assert override_fc["holding_mode"] == "fixed_contracts"
    assert override_fc["net_pnl_usd"] == pytest.approx(ref_fc["net_pnl_usd"], abs=1e-12)
    assert override_fc["fee_usd"] == pytest.approx(ref_fc["fee_usd"], abs=1e-12)
    assert override_fc["end_equity_usd"] == pytest.approx(ref_fc["end_equity_usd"], abs=1e-12)

    # 4. Invalid env var or invalid explicit holding_mode raises ValueError
    monkeypatch.setenv("AGENT_MARKET_HOLDING_MODE", "bogus_mode")
    with pytest.raises(ValueError, match="holding_mode"):
        factor_pnl.simulate_dollar_ledger(sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={})

    monkeypatch.setenv("AGENT_MARKET_HOLDING_MODE", "constant_weight")
    with pytest.raises(ValueError, match="holding_mode"):
        factor_pnl.simulate_dollar_ledger(
            sig, cfg, capital_usd=10_000.0, min_notional_usd=0.0, funding_panel={}, holding_mode="bogus_arg",
        )
