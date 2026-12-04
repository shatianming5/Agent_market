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


def _strategy(tmp_path, monkeypatch, expression: str, *, timeframe: str | None = "1h"):
    import importlib.util
    from pathlib import Path

    sf = tmp_path / "selected_factors.json"
    sf.write_text(json.dumps({"factors": [{"name": "f", "expression": expression, "neutralized_ic": 0.05}]}))
    monkeypatch.setenv("RP_SELECTED_FACTORS_FILE", str(sf))
    monkeypatch.setenv("RP_SIGNAL_MODE", "live")
    if timeframe is not None:
        monkeypatch.setenv("RP_TIMEFRAME", timeframe)
    else:
        monkeypatch.delenv("RP_TIMEFRAME", raising=False)
    path = Path(__file__).resolve().parents[1] / "user_data" / "strategies" / "ELRankPortfolioLeverageStrategy.py"
    spec = importlib.util.spec_from_file_location("startup_strat_mod2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ELRankPortfolioLeverageStrategy({})


def test_strategy_default_timeframe_fallback_is_4h(tmp_path, monkeypatch) -> None:
    expr = tf.encode("def f(raw, ops, w):\n    return ops.ts_z(raw['close'], w)\n", "f", {"w": 12})
    strat = _strategy(tmp_path, monkeypatch, expr, timeframe=None)
    assert strat.timeframe == "4h"


def test_startup_candles_cover_derived_column_warmup_and_live_scores_are_nonzero(tmp_path, monkeypatch) -> None:
    """ts_z over rv_72, which live mode builds from the same candles: W + 72 bars, not W, before the first score."""
    from agent_market.factor_lab.rank_portfolio_models import RiskConfig

    expr = tf.encode("def f(raw, ops, w):\n    return ops.ts_z(raw['rv_72'], w)\n", "f", {"w": 210})
    assert rank_portfolio_signals.factor_warmup_bars(expr) == tf.lookback_bars(expr) + 72 == 209 + 72
    startup = _strategy(tmp_path, monkeypatch, expr).startup_candle_count
    assert startup >= 209 + 72 + 1 and startup >= 24 * 30 + 1  # 1h: the 30-day rp_volume_ratio window too

    rng = np.random.default_rng(3)
    dates = pd.date_range("2025-01-01", periods=startup, freq="1h", tz="UTC")
    ohlcv = {}
    for pair in ("BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT", "ADA/USDT:USDT"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, startup)))
        ohlcv[pair] = pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                                    "close": close, "volume": rng.lognormal(10, 1, startup)})
    risk_cfg = RiskConfig(gross_cap=2.0, net_cap=1.0, single_pair_cap=1.0, risk_per_trade=0.05, top_k=1,
                          min_pairs_for_top_k=4, low_pair_top_k=1, side_mode="both", min_abs_score_z=0.0,
                          rebalance_hours=1, timeframe="1h", edge_mode="off")
    factors = [_factor("f", expr)]

    def last_bar(rows: int) -> pd.DataFrame:
        signals, _ = live_evaluator.evaluate_live_rank_panel(
            {p: f.iloc[-rows:] for p, f in ohlcv.items()}, selected_factors=factors, risk_cfg=risk_cfg, timeframe="1h")
        return signals[signals["date"] == signals["date"].max()]

    covered = last_bar(startup)
    assert (covered["rp_score"].abs() > 0).all() and (covered["rp_target_weight"].abs() > 0).any()
    short = last_bar(240)  # the old fixed startup: rv_72 is still warming up inside the ts_z window
    assert (short["rp_score"].fillna(0.0) == 0).all()

    # feat_vwap_slope_40 chains two 40-bar rollings around a diff (80 bars); startup must match a 1000-bar window.
    vwap_expr = tf.encode("def g(raw, ops, w):\n    return ops.ts_z(raw['feat_vwap_slope_40'], w)\n", "g", {"w": 210})
    assert rank_portfolio_signals.factor_warmup_bars(vwap_expr) == 209 + 80
    long_dates = pd.date_range("2025-01-01", periods=1000, freq="1h", tz="UTC")
    long_ohlcv = {
        pair: pd.DataFrame({"date": long_dates, "open": (c := 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))),
                            "high": c * 1.01, "low": c * 0.99, "close": c, "volume": rng.lognormal(10, 1, 1000)})
        for pair in ("BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT", "ADA/USDT:USDT")
    }
    vwap_cfg = {"features": [{"name": "feat_vwap_slope_40", "type": "vwap_slope", "period": 40}]}
    vwap_startup = max(240, rank_portfolio_signals.factor_warmup_bars(vwap_expr) + 1)
    s_short, _ = live_evaluator.evaluate_live_rank_panel(
        {p: f.iloc[-vwap_startup:] for p, f in long_ohlcv.items()},
        selected_factors=[_factor("g", vwap_expr)], risk_cfg=risk_cfg, timeframe="1h", feature_cfg=vwap_cfg)
    s_full, _ = live_evaluator.evaluate_live_rank_panel(
        long_ohlcv, selected_factors=[_factor("g", vwap_expr)], risk_cfg=risk_cfg, timeframe="1h", feature_cfg=vwap_cfg)
    np.testing.assert_allclose(
        s_short[s_short["date"] == long_dates[-1]].sort_values("pair")["rp_score"].to_numpy(),
        s_full[s_full["date"] == long_dates[-1]].sort_values("pair")["rp_score"].to_numpy(),
        rtol=0, atol=1e-12,
    )


def test_validate_panel_scores_a_record_only_tensor_export() -> None:
    """An exported tensor record has kind/source/function/params and no `expression` string."""
    from agent_market.factor_lab import validation

    panel = _panel(600)
    panel["__lbl__"] = panel.groupby("__pair__")["close"].shift(-3) / panel["close"] - 1.0
    record = {"name": "lead", "kind": "tensor", "source": SOURCE, "function": "lead", "params": {"w": 24}}
    out = validation.validate_panel(panel, [record], real_test3=("2024-02-01", "2024-03-30"), base_feats=["volume"],
                                    n_random=1)
    assert out["n_factors"] == 1


def test_experiment_scripts_import() -> None:
    """exp1/exp2/exp3 and their shared panel module import cleanly (they run only under __main__)."""
    import importlib.util
    import sys
    from pathlib import Path

    exp_dir = Path(__file__).resolve().parents[1] / "scripts" / "experiments"
    sys.path.insert(0, str(exp_dir))
    try:
        for path in sorted(exp_dir.glob("*.py")):
            spec = importlib.util.spec_from_file_location(f"_exp_smoke_{path.stem}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if path.stem == "exp2_dual_track":
                from unittest.mock import patch
                from agent_market.factor_lab import agent_miner
                orig = agent_miner.render_tensor_prompt
                try:
                    agent_miner.render_tensor_prompt = lambda ctx, knowledge="": f"base:{knowledge}:"
                    with patch("agent_market.factor_lab.cli.main", side_effect=lambda: None):
                        mod.run_mine(["mine"])
                    out = agent_miner.render_tensor_prompt({"tag": "t"}, "- note\n")
                    assert out.startswith("base:- note\n:") and mod.EXTRA_PROMPT.strip() in out
                finally:
                    agent_miner.render_tensor_prompt = orig
    finally:
        sys.path.remove(str(exp_dir))
