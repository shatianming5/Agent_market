"""One shared evaluator downstream: export -> load -> values, and live last bar == batch value."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from agent_market.factor_lab import live_evaluator, mining, mining_eval, rank_portfolio_signals
from agent_market.factor_lab import tensor_factor as tf
from agent_market.factor_lab.mining_state import CandidateRecord
from agent_market.factor_lab.rank_portfolio_models import SelectedFactor

PAIRS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT", "ADA/USDT:USDT"]
SOURCE = (
    "def lead(raw, ops, w):\n"
    "    r = ops.pct_change(raw['close'], 1)\n"
    "    return ops.xs_rank(ops.btc_lead_resid(r, raw['btc_idx'], w)) + 0.1 * ops.ts_z(raw['volume'], w)\n"
)
EXPR = tf.encode(SOURCE, "lead", {"w": 24})


def _factor(name: str, expression: str, direction: float = 1.0, weight: float = 1.0) -> SelectedFactor:
    return SelectedFactor(name, expression, direction, weight, ensemble_score=weight, neutralized_ic=0.05,
                          oos_ic=0.05, residual_ic_ratio=1.0, sign_agree=3, primary_family="test")


def _panel(n: int = 400, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    frames = []
    for j, pair in enumerate(PAIRS):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        f = pd.DataFrame({"date": dates, "__pair__": pair, "close": close, "volume": rng.lognormal(10, 1, n)})
        frames.append(f.iloc[3 * j:])  # ragged starts: the grid has NaN cells before each listing
    return pd.concat(frames, ignore_index=True)


def test_export_load_reproduces_mining_values(tmp_path) -> None:
    panel = _panel()
    mined = mining_eval._eval_factor_by_pair(panel, EXPR)  # noqa: SLF001 - mining-time values
    row = mining._candidate_export_row(CandidateRecord(expression=EXPR, origin="t", loop_found=1, oos_ic=0.05), 0)  # noqa: SLF001
    assert row["kind"] == "tensor" and row["function"] == "lead" and row["params"] == {"w": 24}
    assert row["source"] == SOURCE and tf.factor_expression(row) == EXPR
    path = tmp_path / "freqai_expressions_t.json"
    path.write_text(json.dumps({"expressions": [{**row, "direction": 1, "weight": 1.0}]}), encoding="utf-8")

    factors, _ = live_evaluator.load_live_selected_factors(expressions_file=path)
    loaded = rank_portfolio_signals._eval_expression_by_pair(panel, factors[0].expression)  # noqa: SLF001
    np.testing.assert_array_equal(loaded.to_numpy(), mined.to_numpy())
    assert mined.notna().sum() > 0.8 * len(panel)
    # Same function from the record itself, with the AST check re-run on load.
    np.testing.assert_array_equal(tf.factor_values(panel, row).to_numpy(), mined.to_numpy())


def test_tampered_export_is_rejected_on_load(tmp_path) -> None:
    bad = tf.encode("def lead(raw, ops, w):\n    import os\n    return raw['close']\n", "lead", {})
    scores, report = rank_portfolio_signals.compute_ensemble_scores(
        _panel(60), [_factor("bad", bad)])
    assert report["used_factor_count"] == 0 and "disallowed syntax" in report["errors"][0]["error"]


def test_live_last_bar_equals_batch_value() -> None:
    panel = _panel()
    factors = [_factor("lead", EXPR), _factor("dsl", "ts_z(volume, 20)", -1.0, 0.5)]
    batch, _ = rank_portfolio_signals.compute_ensemble_scores(panel, factors)
    for last in sorted(panel["date"].unique())[-3:]:
        live, report = rank_portfolio_signals.compute_ensemble_scores(panel[panel["date"] <= last], factors)
        assert report["used_factor_count"] == 2
        got = live[live["date"] == last].set_index("__pair__")["rp_score"]
        want = batch[batch["date"] == last].set_index("__pair__")["rp_score"]
        np.testing.assert_allclose(got.sort_index().to_numpy(), want.sort_index().to_numpy(), rtol=0, atol=1e-12)


def test_strategy_startup_candles_cover_the_tensor_lookback(tmp_path, monkeypatch) -> None:
    import importlib.util
    from pathlib import Path

    long_expr = tf.encode("def slow(raw, ops, s):\n    return ops.ewm(raw['close'], s)\n", "slow", {"s": 60})
    sf = tmp_path / "selected_factors.json"
    sf.write_text(json.dumps({"factors": [{"name": "slow", "expression": long_expr, "neutralized_ic": 0.05}]}))
    monkeypatch.setenv("RP_SELECTED_FACTORS_FILE", str(sf))
    monkeypatch.setenv("RP_SIGNAL_MODE", "live")
    path = Path(__file__).resolve().parents[1] / "user_data" / "strategies" / "ELRankPortfolioLeverageStrategy.py"
    spec = importlib.util.spec_from_file_location("startup_strat_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = tf.lookback_bars(long_expr)
    assert w > 240
    assert mod.ELRankPortfolioLeverageStrategy({}).startup_candle_count == w + 1
