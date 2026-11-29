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
    small = factor_pnl.simulate_dollar_ledger(signals, cfg, capital_usd=10_000, min_notional_usd=0)
    big = factor_pnl.simulate_dollar_ledger(signals, cfg, capital_usd=100_000, min_notional_usd=0)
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
                                            min_notional_usd=10)
    assert led["min_notional_skips"] == n + n // 2 and led["trades"] == 1
    assert led["fee_usd"] == pytest.approx(5000 * 0.0004) and led["slippage_usd"] == pytest.approx(5000 * 0.0003)
    free = factor_pnl.simulate_dollar_ledger(signals, RiskConfig(timeframe="1h"), capital_usd=10_000,
                                             min_notional_usd=0)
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


def test_funding_settles_once_per_8h_boundary_for_any_bar_size() -> None:
    ts = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
    assert factor_pnl._settlements(ts("2024-01-01 23:45"), ts("2024-01-02 00:00")) == [ts("2024-01-02")]  # 15m
    assert factor_pnl._settlements(ts("2024-01-02 00:00"), ts("2024-01-02 00:15")) == []
    assert factor_pnl._settlements(ts("2024-01-01 04:00"), ts("2024-01-01 08:00")) == [ts("2024-01-01 08:00")]  # 4h
    assert factor_pnl._settlements(ts("2024-01-01"), ts("2024-01-02")) == [ts("2024-01-01 08:00"), ts("2024-01-01 16:00"),
                                                                           ts("2024-01-02")]  # 1d
    assert factor_pnl._settlements(None, ts("2024-01-02")) == []
