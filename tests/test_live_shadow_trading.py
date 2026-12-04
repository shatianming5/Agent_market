from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from agent_market.factor_lab.live_evaluator import (
    evaluate_live_rank_panel,
    load_live_selected_factors,
)
from agent_market.factor_lab.rank_portfolio_models import RiskConfig
from agent_market.factor_lab.shadow_trading import (
    DEFAULT_SHADOW_CONFIG,
    ShadowSafetyError,
    _ShadowDataProvider,
    assert_zero_key_dry_run_config,
    reconcile_shadow_vs_backtest,
    run_shadow_step,
)
from agent_market.freqtrade_preflight import assert_raw_ohlcv


def _load_freqtrade_cli_module():
    cli_path = Path(__file__).resolve().parents[1] / "scripts" / "freqtrade_cli.py"
    spec = importlib.util.spec_from_file_location("test_freqtrade_cli_mod", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_strategy_mod():
    strat_path = Path(__file__).resolve().parents[1] / "user_data" / "strategies" / "ELRankPortfolioLeverageStrategy.py"
    spec = importlib.util.spec_from_file_location("test_el_rank_strat_mod", strat_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_strategy_cls():
    return _load_strategy_mod().ELRankPortfolioLeverageStrategy


def _make_synthetic_fixture(tmp_path: Path, *, timeframe: str = "1h", n_bars: int = 80):
    udir = tmp_path / "user_data"
    fut_dir = udir / "data" / "okx" / "futures"
    cg_dir = udir / "data" / "coinglass"
    lsr_dir = udir / "data" / "lsr"
    fund_dir = udir / "data" / "funding"
    for d in (fut_dir, cg_dir, lsr_dir, fund_dir):
        d.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2026-10-01 00:00:00", periods=n_bars, freq=timeframe, tz="UTC")
    dates_4h = pd.date_range("2026-10-01 00:00:00", periods=max(8, n_bars // 4 + 2), freq="4h", tz="UTC")
    pairs = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT"]
    rng = np.random.default_rng(7)

    for idx, pair in enumerate(pairs):
        sym = pair.split("/")[0]
        sanitized = pair.replace("/", "_")
        fut_token = f"{sanitized}_USDT"
        drift = (idx - 1.5) * 0.002
        steps = drift + rng.normal(0.0, 0.006, size=n_bars)
        close = 100.0 * np.exp(np.cumsum(steps))
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * 1.004
        low = np.minimum(open_, close) * 0.996
        vol = 1000.0 + idx * 250.0 + rng.uniform(0.0, 200.0, size=n_bars)
        ohlcv = pd.DataFrame(
            {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol}
        )
        ohlcv.to_feather(fut_dir / f"{fut_token}-{timeframe}-futures.feather")

        # Coinglass same-tf + 4h sidecars
        oi = 1e8 * (1.0 + (idx + 1) * 0.05 * np.sin(np.linspace(0.0, 6.0, n_bars)) + 0.01 * np.arange(n_bars))
        cg_same = pd.DataFrame(
            {
                "date": dates,
                "cg_oi_close": oi,
                "cg_funding_close": np.full(n_bars, 0.005 * (idx - 1)),
                "cg_liq_long_usd": np.full(n_bars, 50000.0 * (idx + 1)),
                "cg_liq_short_usd": np.full(n_bars, 20000.0),
            }
        )
        cg_same.to_feather(cg_dir / f"{sanitized}-{timeframe}-cg.feather")

        cg_4h = pd.DataFrame(
            {
                "date": dates_4h,
                "cg_oi_close": np.linspace(1e8, 1.2e8, len(dates_4h)),
                "cg_funding_close": np.full(len(dates_4h), 0.004),
                "cg_liq_long_usd": np.full(len(dates_4h), 80000.0 * (idx + 1)),
                "cg_liq_short_usd": np.full(len(dates_4h), 10000.0),
            }
        )
        cg_4h.to_feather(cg_dir / f"{sanitized}-4h-cg.feather")

        # LSR sidecar: make every pair simultaneously crowded on both sides if wrong-way so whichever pair wins gets damped
        lsr_df = pd.DataFrame(
            {
                "date": dates + pd.Timedelta(minutes=30),
                "symbol": sym,
                "pair": pair,
                "ratio": np.full(n_bars, 1.1),
                "ratio_30m": np.full(n_bars, 1.3 if idx >= 2 else 0.7),
                "delta_30m": np.full(n_bars, 0.05),
                "delta_4h": np.full(n_bars, 0.10),
                "whale_ratio": np.full(n_bars, 5.0 if idx >= 2 else 0.15),
                "whale_delta_30m": np.full(n_bars, 0.02),
                "whale_delta_4h": np.full(n_bars, 0.08),
                "long_profit_share": np.full(n_bars, 0.5),
                "short_profit_share": np.full(n_bars, 0.5),
                "whale_long_profit_share": np.full(n_bars, 0.90 if idx >= 2 else 0.40),
                "whale_short_profit_share": np.full(n_bars, 0.92 if idx < 2 else 0.40),
                "oi_mcap_ratio": np.full(n_bars, 0.04),
                "fresh_vs_stock_log_ratio": np.full(n_bars, 0.1),
                "ov_lag_seconds": np.zeros(n_bars),
            }
        )
        lsr_df.to_feather(lsr_dir / f"{sanitized}-lsr.feather")

        # Funding sidecar
        fund_dates = pd.date_range("2026-09-25 00:00:00", periods=40, freq="8h", tz="UTC")
        fund_df = pd.DataFrame(
            {
                "date": fund_dates,
                "funding_rate": 0.0001 * np.sin(np.arange(len(fund_dates)) + idx),
            }
        )
        fund_df.to_feather(fund_dir / f"{sym}_USDT-funding.feather")

    expr_path = udir / "freqai_expressions_shadow_test.json"
    expr_path.write_text(
        json.dumps(
            {
                "version": "shadow_unit_v1",
                "expressions": [
                    {"name": "cg_oi_mom", "expression": "cg_oi_chg_4", "val3_ic": -0.06, "_rt3_ref_do_not_use_for_selection": 0.99},
                    {"name": "ema_trend", "expression": "ema_gap_48", "val3_ic": 0.05},
                    {"name": "fund_rev", "expression": "funding_z_200", "val3_ic": -0.04},
                    {"name": "lsr_whale", "expression": "lsr_whale_ratio", "val3_ic": -0.03},
                ],
            }
        ),
        encoding="utf-8",
    )

    cfg_path = udir / "config_shadow.json"
    cfg_path.write_text(
        json.dumps(
            {
                "trading_mode": "futures",
                "margin_mode": "isolated",
                "dry_run": True,
                "dry_run_wallet": 10000,
                "timeframe": timeframe,
                "datadir": str(udir / "data" / "okx"),
                "user_data_dir": str(udir),
                "exchange": {
                    "name": "okx",
                    "key": "",
                    "secret": "",
                    "password": "",
                    "pair_whitelist": [f"{p}:USDT" for p in pairs],
                },
                "strategy": "ELRankPortfolioLeverageStrategy",
            }
        ),
        encoding="utf-8",
    )
    return {
        "udir": udir,
        "fut_dir": fut_dir,
        "cg_dir": cg_dir,
        "lsr_dir": lsr_dir,
        "fund_dir": fund_dir,
        "expr_path": expr_path,
        "cfg_path": cfg_path,
        "dates": dates,
        "pairs": pairs,
    }


def test_safety_gate_enforces_dry_run_and_zero_keys(tmp_path: Path) -> None:
    # Default repo shadow config must pass
    repo_cfg = assert_zero_key_dry_run_config(DEFAULT_SHADOW_CONFIG)
    assert repo_cfg["dry_run"] is True

    bad_live = tmp_path / "live.json"
    bad_live.write_text(json.dumps({"dry_run": False, "exchange": {"name": "okx", "key": "", "secret": ""}}), encoding="utf-8")
    with pytest.raises(ShadowSafetyError, match="dry_run=true"):
        assert_zero_key_dry_run_config(bad_live)

    bad_str = tmp_path / "str_dry.json"
    bad_str.write_text(json.dumps({"dry_run": "true", "exchange": {"name": "okx"}}), encoding="utf-8")
    with pytest.raises(ShadowSafetyError, match="boolean dry_run=true"):
        assert_zero_key_dry_run_config(bad_str)

    bad_key = tmp_path / "keyed.json"
    bad_key.write_text(
        json.dumps({"dry_run": True, "exchange": {"name": "okx", "key": "real_key_123", "secret": ""}}),
        encoding="utf-8",
    )
    with pytest.raises(ShadowSafetyError, match="exchange.key"):
        assert_zero_key_dry_run_config(bad_key)

    ok_cfg = tmp_path / "ok.json"
    ok_cfg.write_text(json.dumps({"dry_run": True, "exchange": {"name": "okx", "key": "", "secret": ""}}), encoding="utf-8")
    with pytest.raises(ShadowSafetyError, match="--live"):
        assert_zero_key_dry_run_config(ok_cfg, cli_args=["trade", "--live"])
    with pytest.raises(ShadowSafetyError, match="FREQTRADE__EXCHANGE__KEY"):
        assert_zero_key_dry_run_config(ok_cfg, environ={"FREQTRADE__EXCHANGE__KEY": "injected"})

    ft_cli = _load_freqtrade_cli_module()
    with pytest.raises(SystemExit, match="trade safety gate blocked execution"):
        ft_cli._preflight_safe_trade(["trade", "--config", str(bad_key)])  # noqa: SLF001


def test_live_fallback_takes_the_direction_rank_export_and_the_gate_use(tmp_path: Path) -> None:
    split = {"raw_ic": 0.3, "neutralized_ic": -0.02, "oos_ic": -0.02}
    expr_path = tmp_path / "freqai_expressions_live.json"
    expr_path.write_text(json.dumps({"expressions": [
        {"name": "agentic", "expression": "close", "origin": "agent:hermes:loop1", **split},
        {"name": "frozen", "expression": "open", "origin": "agent:hermes:loop1", "frozen_direction": -1.0, **split},
        {"name": "legacy", "expression": "volume", "origin": "seed", **split}]}), encoding="utf-8")

    factors, meta = load_live_selected_factors(expressions_file=expr_path)

    assert meta["mode"] == "ic_weighted_expressions"
    assert {f.name: f.direction for f in factors} == {"agentic": 1.0, "frozen": -1.0, "legacy": -1.0}


def test_live_evaluator_enriches_sidecars_without_contaminating_raw_ohlcv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=60)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(fx["udir"]))

    factors, meta = load_live_selected_factors(expressions_file=fx["expr_path"])
    assert meta["count"] == 4
    # Must use val3_ic (-0.06 -> direction -1.0), NOT _rt3_ref_do_not_use_for_selection (+0.99)
    cg_factor = next(f for f in factors if f.name == "cg_oi_mom")
    assert cg_factor.direction == -1.0

    ohlcv_by_pair = {
        p: pd.read_feather(fx["fut_dir"] / f"{p.replace('/', '_')}_USDT-1h-futures.feather")
        for p in fx["pairs"]
    }
    risk_cfg = RiskConfig(
        gross_cap=2.0,
        net_cap=1.0,
        single_pair_cap=1.0,
        top_k=1,
        min_pairs_for_top_k=4,
        low_pair_top_k=1,
        side_mode="both",
        min_abs_score_z=0.0,
        rebalance_hours=4,
        timeframe="1h",
    )
    brake_file = tmp_path / "brake.json"
    brake_file.write_text(
        json.dumps({"brake": {"max_net_long_scale": 0.4, "max_net_short_scale": 1.0}}),
        encoding="utf-8",
    )

    signals, report = evaluate_live_rank_panel(
        ohlcv_by_pair,
        selected_factors=factors,
        risk_cfg=risk_cfg,
        timeframe="1h",
        cg_dir=fx["cg_dir"],
        lsr_dir=fx["lsr_dir"],
        funding_dir=fx["fund_dir"],
        consensus_brake=brake_file,
    )

    assert report["scores"]["used_factor_count"] == 4
    assert report["lsr_crowding_damped_rows"] == 0
    assert report["consensus_brake"] is not None
    net_by_date = signals.groupby("date")["rp_target_weight"].sum()
    assert float(net_by_date.max()) <= 0.4 + 1e-9

    # Raw OHLCV feathers on disk remain strictly 6 columns
    assert_raw_ohlcv(fx["udir"])


def test_fallback_stoploss_from_open_matches_freqtrade_math() -> None:
    fn = _load_strategy_mod()._fallback_stoploss_from_open  # noqa: SLF001
    p0 = 100.0
    lev = 5.0
    open_stop = -0.20  # 20% leveraged loss => 4% price move against entry

    # Long: stop fixed at P0 * (1 - 0.04) = 96.0 across entry, adverse, and profitable moves
    for p_cur in (100.0, 98.0, 110.0):
        cur_profit = lev * (p_cur - p0) / p0
        sl = fn(open_stop, cur_profit, is_short=False, leverage=lev)
        assert sl > 0.0
        implied_stop_price = p_cur * (1.0 - sl / lev)
        assert implied_stop_price == pytest.approx(96.0, rel=1e-9)

    # Breached long stop (P = 95 < 96) clamps to 0.0
    assert fn(open_stop, lev * (95.0 - p0) / p0, is_short=False, leverage=lev) == 0.0
    # Zero-price singularity
    assert fn(open_stop, -lev, is_short=False, leverage=lev) == 1.0

    # Short: stop fixed at P0 * (1 + 0.04) = 104.0 across entry, adverse (+2%), and >=100% leveraged profit (-20% => +1.0)
    for p_cur in (100.0, 102.0, 80.0):
        cur_profit = lev * (p0 - p_cur) / p0
        sl = fn(open_stop, cur_profit, is_short=True, leverage=lev)
        assert sl > 0.0
        implied_stop_price = p_cur * (1.0 + sl / lev)
        assert implied_stop_price == pytest.approx(104.0, rel=1e-9)

    # Breached short stop (P = 105 > 104) clamps to 0.0
    assert fn(open_stop, lev * (p0 - 105.0) / p0, is_short=True, leverage=lev) == 0.0
    # Zero-price singularity on short (P <= 0 => current_profit >= lev)
    assert fn(open_stop, lev, is_short=True, leverage=lev) == 1.0


def test_strategy_auto_falls_back_from_stale_static_to_live_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=50)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(fx["udir"]))

    # Write a stale static signal feather covering only first 10 bars
    sig_dir = tmp_path / "stale_signals"
    sig_dir.mkdir(parents=True, exist_ok=True)
    stale_df = pd.DataFrame(
        {
            "date": fx["dates"][:10],
            "rp_score": np.zeros(10),
            "rp_score_z": np.zeros(10),
            "rp_rank": np.ones(10, dtype=int),
            "rp_side": np.ones(10, dtype=int),
            "rp_target_weight": np.full(10, 0.5),
            "rp_leverage": np.full(10, 2.0),
            "rp_kill_mode": ["normal"] * 10,
            "rp_rebalance": [True] * 10,
            "rp_exit_long": [False] * 10,
            "rp_exit_short": [False] * 10,
        }
    )
    stale_df.to_feather(sig_dir / "BTC_USDT_USDT.feather")

    StrategyCls = _load_strategy_cls()
    strat = StrategyCls(
        config={
            "dry_run": True,
            "dry_run_wallet": 10000,
            "timeframe": "1h",
            "factor_lab_shadow": {
                "signal_mode": "auto",
                "signal_dir": str(sig_dir),
                "expressions_file": str(fx["expr_path"]),
                "cg_dir": str(fx["cg_dir"]),
                "lsr_dir": str(fx["lsr_dir"]),
                "funding_dir": str(fx["fund_dir"]),
                "score_threshold": 0.0,
                "rebalance_minutes": 60,
            },
        }
    )
    strat.timeframe = "1h"
    strat.wallets = SimpleNamespace(get_total_stake_amount=lambda: 10000.0)

    ohlcv_by_pair = {
        p: pd.read_feather(fx["fut_dir"] / f"{p.replace('/', '_')}_USDT-1h-futures.feather")
        for p in fx["pairs"]
    }
    dp = _ShadowDataProvider(ohlcv_by_pair, "1h")
    strat.dp = dp

    # Full 50-bar feed exceeds stale 10-bar static feather -> auto-switches to live self-evaluation
    btc_df = ohlcv_by_pair["BTC/USDT"]
    out = strat.populate_indicators(btc_df, {"pair": "BTC/USDT:USDT"})
    out["enter_long"] = 0
    out["enter_short"] = 0
    out["enter_tag"] = ""
    out["exit_long"] = 0
    out["exit_short"] = 0
    out = strat.populate_entry_trend(out, {"pair": "BTC/USDT:USDT"})
    out = strat.populate_exit_trend(out, {"pair": "BTC/USDT:USDT"})
    dp.set_analyzed("BTC/USDT:USDT", out)

    assert strat._live_last_report is not None  # noqa: SLF001
    assert int((out.iloc[10:]["rp_score"] != 0.0).sum()) > 0
    lev = strat.leverage("BTC/USDT:USDT", fx["dates"][-1], float(btc_df["close"].iloc[-1]), 1.0, 5.0, "rp_short", "short")
    assert 1.0 <= lev <= 5.0


def test_shadow_step_incremental_idempotence_and_zero_drift_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=52)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(fx["udir"]))
    shadow_root = tmp_path / "shadow_artifacts"

    t_start = fx["dates"][40].isoformat()
    t_mid = fx["dates"][45].isoformat()
    t_end = fx["dates"][51].isoformat()

    monkeypatch.delenv("COINGLASS_API_KEY", raising=False)
    monkeypatch.setattr("agent_market.factor_lab.coinglass_client._read_dotenv", lambda _p: {})
    step1 = run_shadow_step(
        shadow_id="unit_shadow",
        ft_config=fx["cfg_path"],
        expressions_file=fx["expr_path"],
        cg_dir=fx["cg_dir"],
        lsr_dir=fx["lsr_dir"],
        funding_dir=fx["fund_dir"],
        trading_start=t_start,
        as_of=t_mid,
        rebalance_hours=2,
        side_mode="both",
        top_k=1,
        gross_cap=1.5,
        net_cap=1.5,
        single_pair_cap=1.0,
        score_threshold=0.0,
        refresh_lsr=True,
        refresh_consensus_brake=True,
        shadow_root=shadow_root,
    )
    assert step1["refresh"]["lsr"] == "skipped_missing_api_key"
    assert step1["refresh"]["consensus_brake"] == "skipped_missing_api_key"
    assert step1["new_bars_evaluated"] == 6
    assert step1["total_bars_tracked"] == 6

    # Re-running at the exact same as_of timestamp must be a pure idempotent no-op
    step_repeat = run_shadow_step(
        shadow_id="unit_shadow",
        ft_config=fx["cfg_path"],
        as_of=t_mid,
        shadow_root=shadow_root,
    )
    assert step_repeat["new_bars_evaluated"] == 0
    assert step_repeat["total_bars_tracked"] == 6
    assert step_repeat["shadow_ledger"]["end_equity_usd"] == pytest.approx(step1["shadow_ledger"]["end_equity_usd"])

    # Advance to end of window
    step2 = run_shadow_step(
        shadow_id="unit_shadow",
        ft_config=fx["cfg_path"],
        as_of=t_end,
        shadow_root=shadow_root,
    )
    assert step2["new_bars_evaluated"] == 6
    assert step2["total_bars_tracked"] == 12

    # Reconcile incremental bar-by-bar shadow run against independent full-window batch backtest
    rec = reconcile_shadow_vs_backtest("unit_shadow", tolerance_usd=0.01, shadow_root=shadow_root)
    assert rec["reconciled"] is True
    assert rec["drift"]["equity_drift_usd"] == pytest.approx(0.0, abs=1e-6)
    assert rec["drift"]["position_match_rate"] == pytest.approx(1.0)
    assert Path(rec["artifacts"]["markdown"]).exists()


def test_shadow_reconcile_detects_non_causal_full_sample_z_lookahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=32)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(fx["udir"]))

    # Overwrite pair closes with regime shift after bar 24 so full-sample z(close) leaks future mean/std
    for idx, pair in enumerate(fx["pairs"]):
        p_path = fx["fut_dir"] / f"{pair.replace('/', '_')}_USDT-1h-futures.feather"
        df = pd.read_feather(p_path)
        early = np.linspace(100.0, 102.0 + idx, 24)
        late = np.linspace(102.0 + idx, 102.0 + ((-1) ** idx) * 80.0, 8)
        close = np.r_[early, late]
        df["close"] = close
        df["open"] = close
        df["high"] = close * 1.002
        df["low"] = close * 0.998
        df.to_feather(p_path)

    leaky_expr = fx["udir"] / "leaky_expr.json"
    leaky_expr.write_text(
        json.dumps(
            {
                "version": "leaky_z",
                "expressions": [{"name": "leaky_full_z", "expression": "z(close)", "val3_ic": 0.08}],
            }
        ),
        encoding="utf-8",
    )
    shadow_root = tmp_path / "leaky_shadow"
    run_shadow_step(
        shadow_id="leaky_test",
        ft_config=fx["cfg_path"],
        expressions_file=leaky_expr,
        trading_start=fx["dates"][20].isoformat(),
        as_of=fx["dates"][-1].isoformat(),
        rebalance_hours=1,
        side_mode="both",
        top_k=1,
        gross_cap=1.0,
        net_cap=1.0,
        single_pair_cap=1.0,
        score_threshold=0.0,
        shadow_root=shadow_root,
    )
    rec = reconcile_shadow_vs_backtest("leaky_test", tolerance_usd=0.01, shadow_root=shadow_root)
    assert rec["drift"]["weight_max_abs_diff"] > 0.0 or not rec["reconciled"]


def test_shadow_step_holds_back_incomplete_leading_bar_and_preserves_overlays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=48)
    # Deliberately point AGENT_MARKET_USER_DATA_ROOT away from fx["udir"] on step2 to prove persisted dirs work
    other_udir = tmp_path / "empty_user_data"
    other_udir.mkdir()
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(other_udir))

    # Truncate ETH/SOL/DOGE by 1 bar so BTC is 1 bar ahead (partial cross-section on dates[-1])
    for p in ("ETH/USDT", "SOL/USDT", "DOGE/USDT"):
        p_path = fx["fut_dir"] / f"{p.replace('/', '_')}_USDT-1h-futures.feather"
        full_df = pd.read_feather(p_path)
        full_df.iloc[:-1].reset_index(drop=True).to_feather(p_path)

    brake_file = tmp_path / "step_brake.json"
    brake_file.write_text(
        json.dumps({"brake": {"max_net_long_scale": 0.35, "max_net_short_scale": 1.0}}),
        encoding="utf-8",
    )
    shadow_root = tmp_path / "partial_bar_shadow"

    step1 = run_shadow_step(
        shadow_id="partial_guard",
        ft_config=fx["cfg_path"],
        expressions_file=fx["expr_path"],
        cg_dir=fx["cg_dir"],
        lsr_dir=fx["lsr_dir"],
        funding_dir=fx["fund_dir"],
        trading_start=fx["dates"][40].isoformat(),
        rebalance_hours=1,
        side_mode="both",
        top_k=1,
        gross_cap=1.5,
        net_cap=1.0,
        single_pair_cap=1.0,
        score_threshold=0.0,
        consensus_brake_file=brake_file,
        shadow_root=shadow_root,
    )
    # Must stop at dates[-2] (7 complete bars: 40..46), NOT commit BTC's lone dates[-1]
    assert step1["latest_evaluated_bar"] == fx["dates"][-2].isoformat()
    assert step1["total_bars_tracked"] == 7

    # Now backfill the 48th bar on ETH/SOL/DOGE and call step2 WITHOUT repeating sidecar dirs or overlay flags
    btc_full = pd.read_feather(fx["fut_dir"] / "BTC_USDT_USDT-1h-futures.feather")
    for idx, p in enumerate(("ETH/USDT", "SOL/USDT", "DOGE/USDT"), start=1):
        p_path = fx["fut_dir"] / f"{p.replace('/', '_')}_USDT-1h-futures.feather"
        cur = pd.read_feather(p_path)
        tail = btc_full.iloc[[-1]].copy()
        tail["close"] = float(cur["close"].iloc[-1]) * (1.0 + 0.002 * idx)
        tail["open"] = float(cur["close"].iloc[-1])
        tail["high"] = max(float(tail["open"].iloc[0]), float(tail["close"].iloc[0])) * 1.001
        tail["low"] = min(float(tail["open"].iloc[0]), float(tail["close"].iloc[0])) * 0.999
        pd.concat([cur, tail], ignore_index=True).to_feather(p_path)

    step2 = run_shadow_step(
        shadow_id="partial_guard",
        ft_config=fx["cfg_path"],
        shadow_root=shadow_root,
    )
    assert step2["new_bars_evaluated"] == 1
    assert step2["latest_evaluated_bar"] == fx["dates"][-1].isoformat()
    assert step2["apply_lsr_crowding"] is False
    assert step2["consensus_brake_file"] == str(brake_file)
    assert step2["cg_dir"] == str(fx["cg_dir"])

    rec = reconcile_shadow_vs_backtest("partial_guard", tolerance_usd=0.01, shadow_root=shadow_root)
    assert rec["reconciled"] is True
    assert rec["drift"]["equity_drift_usd"] == pytest.approx(0.0, abs=1e-6)
    assert rec["drift"]["position_match_rate"] == pytest.approx(1.0)


def test_arm3_16coin_config_defaults_causal_brake_history_and_funding_snap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_market.factor_lab.rank_portfolio_models import snap_funding_timestamp

    # 1. Production 16-coin Arm 3 config & factor spec sanity
    prod_cfg = assert_zero_key_dry_run_config(DEFAULT_SHADOW_CONFIG)
    wl = prod_cfg["exchange"]["pair_whitelist"]
    assert len(wl) == 16
    scfg = prod_cfg["factor_lab_shadow"]
    assert scfg["rebalance_hours"] == 48
    assert scfg["rebalance_bars"] == 12
    assert scfg["basis"] == "lean_k2"
    assert scfg["weighting"] == "top_k_2"
    assert scfg["ewma_lambda"] == pytest.approx(0.0)
    assert scfg["horizon_mode"] == "mh_decay_roll_4h_12h_24h"
    assert scfg["score_threshold"] == pytest.approx(0.0)
    assert scfg["leverage_cap"] == pytest.approx(1.0)
    assert scfg["strict_sidecar_failclosed"] is True
    assert scfg["apply_lsr_crowding"] is False
    factors, meta = load_live_selected_factors(selected_factors_file=scfg["selected_factors_file"])
    assert len(factors) == 1
    assert factors[0].name == "vol_adj_trend_42"
    assert meta["count"] == 1

    # 2. Gate +1s funding timestamp snapping
    assert snap_funding_timestamp("2026-11-29T08:00:01Z") == pd.Timestamp("2026-11-29T08:00:00Z")
    assert snap_funding_timestamp("2026-11-29T15:59:58Z") == pd.Timestamp("2026-11-29T16:00:00Z")
    assert snap_funding_timestamp("2026-11-29T09:00:00Z") == pd.Timestamp("2026-11-29T09:00:00Z")

    # 3. Config-driven defaults + score_threshold/leverage_cap plumbing + causal brake history + --reset
    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=56)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(fx["udir"]))
    # Stamp funding rows with +1s Gate-style jitter and distinct rate so snapping is exercised
    for pair in fx["pairs"]:
        sym = pair.split("/")[0]
        pf = fx["fund_dir"] / f"{sym}_USDT-funding.feather"
        fdf = pd.read_feather(pf)
        fdf["date"] = pd.to_datetime(fdf["date"], utc=True) + pd.Timedelta(seconds=1)
        fdf["funding_rate"] = 0.0005
        fdf.to_feather(pf)

    brake_path = tmp_path / "causal_brake.json"
    cfg_obj = json.loads(fx["cfg_path"].read_text(encoding="utf-8"))
    cfg_obj["factor_lab_shadow"] = {
        "expressions_file": str(fx["expr_path"]),
        "cg_dir": str(fx["cg_dir"]),
        "lsr_dir": str(fx["lsr_dir"]),
        "funding_dir": str(fx["fund_dir"]),
        "rebalance_hours": 2,
        "side_mode": "both",
        "top_k": 1,
        "gross_cap": 1.2,
        "net_cap": 1.0,
        "single_pair_cap": 0.6,
        "leverage_cap": 3.0,
        "score_threshold": 1.1,
        "apply_lsr_crowding": False,
        "consensus_brake_file": str(brake_path),
    }
    fx["cfg_path"].write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

    shadow_root = tmp_path / "arm3_cfg_shadow"
    t_start = fx["dates"][42].isoformat()
    t_mid = fx["dates"][48].isoformat()
    t_end = fx["dates"][55].isoformat()

    # Step 1: no brake file yet -> unbraked, using purely config-driven factor_lab_shadow defaults
    s1 = run_shadow_step(
        shadow_id="cfg_driven",
        ft_config=fx["cfg_path"],
        trading_start=t_start,
        as_of=t_mid,
        shadow_root=shadow_root,
    )
    assert s1["risk_config"]["min_abs_score_z"] == pytest.approx(1.1)
    assert s1["risk_config"]["leverage_cap"] == pytest.approx(3.0)
    assert s1["apply_lsr_crowding"] is False

    # Write causal brake history entry AFTER t_mid close (t_mid + 1h + 5m) so bars <= t_mid stay unbraked,
    # while bars >= dates[49] (close = dates[49] + 1h >= dates[48] + 1h05m? dates[49]+1h = dates[50], so >= dates[49]) get braked!
    snap_after_mid = (fx["dates"][48] + pd.Timedelta(hours=1, minutes=5)).isoformat()
    brake_path.write_text(
        json.dumps(
            {
                "updated_at": snap_after_mid,
                "brake": {"max_net_long_scale": 0.35, "max_net_short_scale": 0.40},
                "history": [
                    {
                        "timestamp": snap_after_mid,
                        "brake": {"max_net_long_scale": 0.35, "max_net_short_scale": 0.40},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    s2 = run_shadow_step(
        shadow_id="cfg_driven",
        ft_config=fx["cfg_path"],
        as_of=t_end,
        shadow_root=shadow_root,
    )
    assert s2["new_bars_evaluated"] == 7

    rec = reconcile_shadow_vs_backtest("cfg_driven", tolerance_usd=0.01, shadow_root=shadow_root)
    assert rec["reconciled"] is True
    assert rec["drift"]["equity_drift_usd"] == pytest.approx(0.0, abs=1e-6)
    assert rec["drift"]["position_match_rate"] == pytest.approx(1.0)
    assert rec["batch_eval_report"]["consensus_brake"]["mode"] == "causal_history"

    # Mutating pair_whitelist without --reset must fail loudly, then succeed cleanly with reset=True
    cfg_obj["exchange"]["pair_whitelist"] = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    fx["cfg_path"].write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="--reset"):
        run_shadow_step(shadow_id="cfg_driven", ft_config=fx["cfg_path"], as_of=t_end, shadow_root=shadow_root)

    s_reset = run_shadow_step(
        shadow_id="cfg_driven",
        ft_config=fx["cfg_path"],
        trading_start=t_start,
        as_of=t_end,
        reset=True,
        shadow_root=shadow_root,
    )
    assert s_reset["pairs"] == ["BTC/USDT", "ETH/USDT"]

    # 4. download_okx_futures preserves older local history across narrow tail refreshes and drops confirm=="0"
    from agent_market.factor_lab import data as data_mod

    okx_tmp = tmp_path / "okx_preserve"
    okx_tmp.mkdir()
    early_dates = pd.date_range("2026-06-15 04:00:00", periods=4, freq="4h", tz="UTC")
    early_df = pd.DataFrame(
        {
            "date": early_dates,
            "open": [100.0, 101.0, 102.0, 103.0],
            "high": [101.0, 102.0, 103.0, 104.0],
            "low": [99.0, 100.0, 101.0, 102.0],
            "close": [100.5, 101.5, 102.5, 103.5],
            "volume": [10.0, 11.0, 12.0, 13.0],
        }
    )
    early_df.to_feather(okx_tmp / "BTC_USDT_USDT-4h-futures.feather")

    t_closed_ms = int(pd.Timestamp("2026-10-20 00:00:00Z").value // 1_000_000)
    t_unclosed_ms = int(pd.Timestamp("2026-10-20 04:00:00Z").value // 1_000_000)

    class _FakeOKXResp:
        status_code = 200
        def raise_for_status(self) -> None: pass
        def json(self) -> dict:
            return {
                "code": "0",
                "data": [
                    [str(t_unclosed_ms), "111", "112", "110", "111.5", "20", "0", "0", "0"],
                    [str(t_closed_ms), "110", "111", "109", "110.5", "19", "0", "0", "1"],
                ],
            }

    class _FakeOKXSession:
        headers: dict = {}
        calls: int = 0
        def get(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                return _FakeOKXResp()
            r = _FakeOKXResp()
            r.json = lambda: {"code": "0", "data": []}  # type: ignore[method-assign]
            return r

    monkeypatch.setattr("agent_market.factor_lab.data.requests.Session", _FakeOKXSession)
    counts = data_mod.download_okx_futures(
        start="2026-10-15",
        end="2026-10-21",
        pairs=["BTC/USDT"],
        timeframe="4h",
        sleep_s=0.0,
        data_dir=okx_tmp,
        prepare_auxiliary_files=False,
    )
    merged_okx = pd.read_feather(okx_tmp / "BTC_USDT_USDT-4h-futures.feather")
    assert counts["BTC/USDT"] == 5  # 4 preserved June rows + 1 confirmed Oct row (confirm=="0" dropped!)
    assert merged_okx["date"].min() == pd.Timestamp("2026-06-15 04:00:00Z")
    assert merged_okx["date"].max() == pd.Timestamp("2026-10-20 00:00:00Z")


def test_unilateral_lsr_crowding_permanently_closed_across_live_shadow_cli_and_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Major #1B: apply_lsr_crowding fails closed across live_evaluator, shadow_trading, CLI, and Freqtrade strategy;
    stale prev_state['apply_lsr_crowding']=True is ignored and cleared."""
    from scripts.factor_lab import build_parser

    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=48)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(fx["udir"]))
    factors, _ = load_live_selected_factors(expressions_file=fx["expr_path"])
    ohlcv_by_pair = {
        p: pd.read_feather(fx["fut_dir"] / f"{p.replace('/', '_')}_USDT-1h-futures.feather")
        for p in fx["pairs"]
    }
    rcfg = RiskConfig(
        gross_cap=1.0, net_cap=1.0, single_pair_cap=1.0,
        top_k=1, min_pairs_for_top_k=4, low_pair_top_k=1, side_mode="both",
        min_abs_score_z=0.0, rebalance_hours=4, timeframe="1h",
    )

    # 1. live_evaluator fails closed on apply_lsr_crowding=True
    with pytest.raises(ValueError, match="apply_lsr_crowding"):
        evaluate_live_rank_panel(
            ohlcv_by_pair, selected_factors=factors, risk_cfg=rcfg, timeframe="1h", apply_lsr_crowding=True,
        )

    # 2. CLI shadow-step no longer accepts --lsr-crowding-filter or --lsr-crowding-damp
    parser = build_parser()
    for dead_opt in (["--lsr-crowding-filter"], ["--lsr-crowding-damp", "0.5"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["shadow-step", *dead_opt])

    # 3. shadow_trading fails closed on Python arg apply_lsr_crowding=True
    shadow_root = tmp_path / "shadow_lsr_closed"
    with pytest.raises(ValueError, match="apply_lsr_crowding"):
        run_shadow_step(
            shadow_id="fail_arg", ft_config=fx["cfg_path"], expressions_file=fx["expr_path"],
            trading_start=fx["dates"][40].isoformat(), apply_lsr_crowding=True, shadow_root=shadow_root,
        )

    # 4. shadow_trading fails closed when shadow_cfg["apply_lsr_crowding"] is True
    bad_cfg = tmp_path / "bad_shadow_cfg.json"
    cfg_obj = json.loads(fx["cfg_path"].read_text(encoding="utf-8"))
    cfg_obj["factor_lab_shadow"] = {"expressions_file": str(fx["expr_path"]), "apply_lsr_crowding": True}
    bad_cfg.write_text(json.dumps(cfg_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="apply_lsr_crowding"):
        run_shadow_step(
            shadow_id="fail_cfg", ft_config=bad_cfg, trading_start=fx["dates"][40].isoformat(),
            shadow_root=shadow_root,
        )

    # 5. Stale prev_state["apply_lsr_crowding"]=True on disk is ignored and cleared to False
    run_shadow_step(
        shadow_id="stale_state", ft_config=fx["cfg_path"], expressions_file=fx["expr_path"],
        trading_start=fx["dates"][40].isoformat(), as_of=fx["dates"][45].isoformat(),
        rebalance_hours=2, score_threshold=0.0, shadow_root=shadow_root,
    )
    state_path = shadow_root / "stale_state" / "shadow_state.json"
    st = json.loads(state_path.read_text(encoding="utf-8"))
    st["apply_lsr_crowding"] = True
    state_path.write_text(json.dumps(st), encoding="utf-8")

    s_next = run_shadow_step(
        shadow_id="stale_state", ft_config=fx["cfg_path"], as_of=fx["dates"][47].isoformat(),
        shadow_root=shadow_root,
    )
    assert s_next["apply_lsr_crowding"] is False
    st_after = json.loads(state_path.read_text(encoding="utf-8"))
    assert st_after["apply_lsr_crowding"] is False

    # 6. ELRankPortfolioLeverageStrategy fails closed on shadow_cfg["apply_lsr_crowding"]=True and ignores RP_* env vars
    StrategyCls = _load_strategy_cls()
    dp = _ShadowDataProvider(ohlcv_by_pair, "1h")
    strat_env = StrategyCls({"dry_run": True, "dry_run_wallet": 10000, "timeframe": "1h", "factor_lab_shadow": {
        "signal_mode": "live", "timeframe": "1h",
        "expressions_file": str(fx["expr_path"]), "rebalance_hours": 2, "score_threshold": 0.0,
        "apply_lsr_crowding": False,
    }})
    strat_env.timeframe = "1h"
    strat_env.dp = dp
    with monkeypatch.context() as m:
        m.setenv("RP_LSR_CROWDING_FILTER", "1")
        ind_ok = strat_env.populate_indicators(ohlcv_by_pair["BTC/USDT"], {"pair": "BTC/USDT:USDT"})
        assert not ind_ok.empty

    strat_cfg = StrategyCls({"dry_run": True, "dry_run_wallet": 10000, "timeframe": "1h", "factor_lab_shadow": {
        "signal_mode": "live", "timeframe": "1h",
        "expressions_file": str(fx["expr_path"]), "rebalance_hours": 2, "score_threshold": 0.0,
        "apply_lsr_crowding": True,
    }})
    strat_cfg.timeframe = "1h"
    strat_cfg.dp = dp
    with pytest.raises(ValueError, match="apply_lsr_crowding"):
        strat_cfg.populate_indicators(ohlcv_by_pair["BTC/USDT"], {"pair": "BTC/USDT:USDT"})


def test_shadow_unified_profile_and_7pct_daily_drawdown_non_daily_halt_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production shadow config + shadow_trading default ('unified') + RiskConfig() default
    do NOT halt on a -7% single-day drawdown and keep shadow/ledger/strategy aligned."""
    from agent_market.factor_lab import factor_pnl
    from agent_market.factor_lab.cli.parser import build_parser

    # 1. Production config explicitly sets factor_lab_shadow.risk_profile == "unified"
    prod_cfg = assert_zero_key_dry_run_config(DEFAULT_SHADOW_CONFIG)
    assert prod_cfg["factor_lab_shadow"]["risk_profile"] == "unified"

    # 2. Default RiskConfig() and CLI shadow-step default align with unified profile
    bare_cfg = RiskConfig()
    assert bare_cfg.profile == "unified"
    assert build_parser().parse_args(["shadow-step"]).risk_profile == "unified"

    # 3. End-to-end deterministic 4h synthetic panel with a -7% single-day drawdown (10000 -> ~9293 on 2026-01-05)
    udir = tmp_path / "user_data"
    fut_dir = udir / "data" / "okx" / "futures"
    fund_dir = udir / "data" / "funding"
    fut_dir.mkdir(parents=True, exist_ok=True)
    fund_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(udir))
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))

    dates = pd.date_range("2026-01-01 00:00:00", periods=36, freq="4h", tz="UTC")
    closes = {p: np.full(len(dates), 100.0, dtype=float) for p in ("BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT")}
    opens = {p: np.full(len(dates), 100.0, dtype=float) for p in closes}

    closes["BTC/USDT"][24], closes["ETH/USDT"][24] = 105.0, 102.0
    closes["SOL/USDT"][24], closes["DOGE/USDT"][24] = 98.0, 95.0
    closes["BTC/USDT"][25] = closes["ETH/USDT"][25] = 88.0
    opens["BTC/USDT"][26] = opens["ETH/USDT"][26] = 88.0
    closes["BTC/USDT"][26:] = 87.8
    closes["ETH/USDT"][26:] = 87.9
    closes["SOL/USDT"][26:] = 102.0
    closes["DOGE/USDT"][26:] = 101.0
    for p in closes:
        opens[p][27:] = closes[p][26]

    ohlcv_by_pair: dict[str, pd.DataFrame] = {}
    for pair, c in closes.items():
        o = opens[pair]
        df = pd.DataFrame({
            "date": dates,
            "open": o,
            "high": np.maximum(o, c) * 1.001,
            "low": np.minimum(o, c) * 0.999,
            "close": c,
            "volume": np.full(len(dates), 1000.0),
        })
        ohlcv_by_pair[pair] = df
        df.to_feather(fut_dir / f"{pair.replace('/', '_')}_USDT-4h-futures.feather")
        sym = pair.split("/")[0]
        pd.DataFrame({"date": dates[::2], "funding_rate": np.zeros(len(dates[::2]))}).to_feather(
            fund_dir / f"{sym}_USDT-funding.feather"
        )

    expr_path = udir / "expr_7pct.json"
    expr_path.write_text(json.dumps({
        "expressions": [{"name": "ret1", "expression": "pct_change(close, 1)", "oos_ic": 0.05, "neutralized_ic": 0.05}]
    }), encoding="utf-8")

    def _write_cfg(path: Path, *, include_risk_profile: bool) -> None:
        shadow_block: dict[str, object] = {
            "expressions_file": str(expr_path),
            "basis": "raw",
            "weighting": "top_k_2",
            "ewma_lambda": 0.0,
            "horizon_mode": "single_4h",
            "rebalance_hours": 8,
            "rebalance_bars": 2,
            "rebalance_anchor": "utc_epoch",
            "side_mode": "both",
            "top_k": 1,
            "gross_cap": 1.0,
            "net_cap": 1.0,
            "single_pair_cap": 0.5,
            "leverage_cap": 1.0,
            "score_threshold": 0.0,
            "strict_sidecar_failclosed": True,
            "apply_lsr_crowding": False,
        }
        if include_risk_profile:
            shadow_block["risk_profile"] = "unified"
        path.write_text(json.dumps({
            "trading_mode": "futures",
            "margin_mode": "isolated",
            "dry_run": True,
            "dry_run_wallet": 10000,
            "timeframe": "4h",
            "datadir": str(udir / "data" / "okx"),
            "user_data_dir": str(udir),
            "exchange": {
                "name": "okx", "key": "", "secret": "", "password": "",
                "pair_whitelist": [f"{p}:USDT" for p in closes],
            },
            "strategy": "ELRankPortfolioLeverageStrategy",
            "factor_lab_shadow": shadow_block,
        }), encoding="utf-8")

    t_start = dates[24].isoformat()
    t_end = dates[-1].isoformat()
    shadow_root = tmp_path / "shadow_7pct"
    zero_funding = {(p, pd.Timestamp(d)): 0.0 for p in closes for d in dates}

    summaries = {}
    for label, include_rp in (("explicit_unified", True), ("default_profile", False)):
        cfg_p = udir / f"cfg_{label}.json"
        _write_cfg(cfg_p, include_risk_profile=include_rp)
        st = run_shadow_step(
            shadow_id=f"dd7_{label}",
            ft_config=cfg_p,
            trading_start=t_start,
            as_of=t_end,
            min_notional_usd=0.0,
            reset=True,
            shadow_root=shadow_root,
        )
        assert st["risk_config"]["profile"] == "unified"
        rec = reconcile_shadow_vs_backtest(f"dd7_{label}", tolerance_usd=1e-6, shadow_root=shadow_root)
        assert rec["reconciled"] is True
        assert rec["drift"]["weight_max_abs_diff"] <= 1e-9
        assert rec["drift"]["position_match_rate"] == pytest.approx(1.0)
        assert rec["drift"]["equity_drift_usd"] == pytest.approx(0.0, abs=1e-6)
        summaries[label] = st

    # Confirm the explicit-unified and omitted-profile shadow runs are identical
    sig_u = pd.read_feather(shadow_root / "dd7_explicit_unified" / "shadow_signals.feather")
    sig_d = pd.read_feather(shadow_root / "dd7_default_profile" / "shadow_signals.feather")
    pd.testing.assert_frame_equal(sig_u, sig_d)

    # Confirm simulate_dollar_ledger with bare default RiskConfig() matches and does not halt at -7%
    bare_ledger_cfg = RiskConfig(timeframe="4h")
    led_bare = factor_pnl.simulate_dollar_ledger(
        sig_u, bare_ledger_cfg, capital_usd=10000.0, min_notional_usd=0.0, funding_panel=zero_funding,
    )
    assert led_bare["liquidation_terminated_at"] is None
    assert led_bare["end_equity_usd"] == pytest.approx(summaries["explicit_unified"]["shadow_ledger"]["end_equity_usd"], abs=1e-6)
    assert 6.5 <= led_bare["max_drawdown_pct"] < 8.0
    assert led_bare["trades"] == 4

    # Verify post-drawdown rebalance bar (dates[26], 2026-01-05T08:00Z) still enters new positions (no daily_halt)
    bar26 = sig_u.loc[sig_u["date"] == dates[26]].set_index("pair")
    assert (bar26["rp_kill_mode"] == "normal").all()
    assert bar26.loc["SOL/USDT", "rp_target_weight"] == pytest.approx(0.25)
    assert bar26.loc["DOGE/USDT", "rp_target_weight"] == pytest.approx(0.25)
    assert bar26.loc["ETH/USDT", "rp_target_weight"] == pytest.approx(-0.25)
    assert bar26.loc["BTC/USDT", "rp_target_weight"] == pytest.approx(-0.25)
    orders_lines = [
        json.loads(line)
        for line in (shadow_root / "dd7_explicit_unified" / "shadow_orders.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bar26_pairs = {o["pair"] for o in orders_lines if o["bar_date"] == dates[26].isoformat()}
    assert bar26_pairs == {"BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT"}

    # Verify ELRankPortfolioLeverageStrategy matches weights and entry trends with zero daily_halt
    StrategyCls = _load_strategy_cls()
    cfg_obj = json.loads((udir / "cfg_explicit_unified.json").read_text(encoding="utf-8"))
    cfg_obj["factor_lab_shadow"]["trading_start"] = t_start
    cfg_obj["factor_lab_shadow"]["signal_mode"] = "live"
    strat = StrategyCls(config=cfg_obj)
    strat.timeframe = "4h"
    strat.dp = _ShadowDataProvider(ohlcv_by_pair, "4h")
    strat.wallets = SimpleNamespace(get_total_stake_amount=lambda: 9300.0)
    for pair, expected_w, expected_col in (
        ("SOL/USDT", 0.25, "enter_long"),
        ("DOGE/USDT", 0.25, "enter_long"),
        ("ETH/USDT", -0.25, "enter_short"),
        ("BTC/USDT", -0.25, "enter_short"),
    ):
        ind = strat.populate_indicators(ohlcv_by_pair[pair], {"pair": f"{pair}:USDT"})
        ind["enter_long"] = 0
        ind["enter_short"] = 0
        ind["enter_tag"] = ""
        ind = strat.populate_entry_trend(ind, {"pair": f"{pair}:USDT"})
        row26 = ind.loc[ind["date"] == dates[26]].iloc[0]
        assert float(row26["rp_target_weight"]) == pytest.approx(expected_w, abs=1e-9)
        assert str(row26["rp_kill_mode"]) == "normal"
        assert int(row26[expected_col]) == 1


def test_shadow_step_and_reconcile_pin_fixed_contracts_against_holding_mode_env_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AGENT_MARKET_HOLDING_MODE env var is ignored by run_shadow_step and reconcile_shadow_vs_backtest."""
    from agent_market.factor_lab import factor_pnl
    from agent_market.factor_lab.shadow_trading import _load_shadow_funding_panel

    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=56)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(fx["udir"]))
    shadow_root = tmp_path / "shadow_holding_mode_isolation"

    common_kwargs = dict(
        ft_config=fx["cfg_path"],
        expressions_file=fx["expr_path"],
        cg_dir=fx["cg_dir"],
        lsr_dir=fx["lsr_dir"],
        funding_dir=fx["fund_dir"],
        trading_start=fx["dates"][40].isoformat(),
        as_of=fx["dates"][55].isoformat(),
        rebalance_hours=4,
        side_mode="both",
        top_k=1,
        gross_cap=1.5,
        net_cap=1.5,
        single_pair_cap=1.0,
        score_threshold=0.0,
        min_notional_usd=0.0,
        shadow_root=shadow_root,
    )

    monkeypatch.delenv("AGENT_MARKET_HOLDING_MODE", raising=False)
    st_unset = run_shadow_step(shadow_id="unset_env", **common_kwargs)
    rec_unset = reconcile_shadow_vs_backtest("unset_env", tolerance_usd=1e-6, shadow_root=shadow_root)
    assert st_unset["shadow_ledger"]["holding_mode"] == "fixed_contracts"
    assert rec_unset["reconciled"] is True

    monkeypatch.setenv("AGENT_MARKET_HOLDING_MODE", "constant_weight")
    st_env = run_shadow_step(shadow_id="env_cw", **common_kwargs)
    rec_env = reconcile_shadow_vs_backtest("env_cw", tolerance_usd=1e-6, shadow_root=shadow_root)
    assert st_env["shadow_ledger"]["holding_mode"] == "fixed_contracts"
    assert st_env["shadow_ledger"]["end_equity_usd"] == pytest.approx(st_unset["shadow_ledger"]["end_equity_usd"], abs=1e-12)
    assert st_env["shadow_ledger"]["net_pnl_usd"] == pytest.approx(st_unset["shadow_ledger"]["net_pnl_usd"], abs=1e-12)
    assert st_env["shadow_ledger"]["fee_usd"] == pytest.approx(st_unset["shadow_ledger"]["fee_usd"], abs=1e-12)
    assert rec_env["reconciled"] is True
    assert rec_env["shadow"]["end_equity_usd"] == pytest.approx(rec_unset["shadow"]["end_equity_usd"], abs=1e-12)
    assert rec_env["expected_backtest"]["end_equity_usd"] == pytest.approx(
        rec_unset["expected_backtest"]["end_equity_usd"], abs=1e-12,
    )
    assert rec_env["drift"]["equity_drift_usd"] == pytest.approx(0.0, abs=1e-6)

    # Non-vacuity: explicit holding_mode="constant_weight" on the same signals diverges measurably
    sig_env = pd.read_feather(shadow_root / "env_cw" / "shadow_signals.feather")
    risk_dict = dict(st_env["risk_config"])
    risk_dict["exclude_pairs"] = tuple(risk_dict.get("exclude_pairs") or ())
    risk_cfg = RiskConfig(**risk_dict)
    funding_map = _load_shadow_funding_panel(sorted(sig_env["pair"].astype(str).unique()), funding_dir=fx["fund_dir"])
    led_explicit_cw = factor_pnl.simulate_dollar_ledger(
        sig_env, risk_cfg, capital_usd=float(st_env["capital_usd"]), min_notional_usd=0.0,
        funding_panel=funding_map, holding_mode="constant_weight",
    )
    assert led_explicit_cw["holding_mode"] == "constant_weight"
    assert abs(led_explicit_cw["fee_usd"] - st_env["shadow_ledger"]["fee_usd"]) > 1e-3


def test_shadow_resume_and_reconcile_handle_pre_s4_saved_risk_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _make_synthetic_fixture(tmp_path, timeframe="1h", n_bars=56)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(fx["udir"]))
    shadow_root = tmp_path / "shadow_legacy_state_compat"

    run_shadow_step(
        shadow_id="pre_s4_unified",
        ft_config=fx["cfg_path"],
        expressions_file=fx["expr_path"],
        cg_dir=fx["cg_dir"],
        lsr_dir=fx["lsr_dir"],
        funding_dir=fx["fund_dir"],
        trading_start=fx["dates"][40].isoformat(),
        as_of=fx["dates"][48].isoformat(),
        rebalance_hours=4,
        shadow_root=shadow_root,
    )
    state_path = shadow_root / "pre_s4_unified" / "shadow_state.json"
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    saved["risk_config"].update(
        {
            "stop_mode": "none",
            "risk_per_trade": 0.0,
            "edge_mode": "off",
            "edge_lookback_hours": 168,
            "pair_edge_leverage": False,
            "regime_mode": "off",
        }
    )
    state_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")

    resumed = run_shadow_step(
        shadow_id="pre_s4_unified",
        ft_config=fx["cfg_path"],
        as_of=fx["dates"][55].isoformat(),
        shadow_root=shadow_root,
    )
    assert resumed["new_bars_evaluated"] == 7

    saved2 = json.loads(state_path.read_text(encoding="utf-8"))
    saved2["risk_config"]["stop_mode"] = "none"
    saved2["risk_config"]["edge_mode"] = "off"
    state_path.write_text(json.dumps(saved2, indent=2), encoding="utf-8")
    rec = reconcile_shadow_vs_backtest("pre_s4_unified", tolerance_usd=1e-6, shadow_root=shadow_root)
    assert rec["reconciled"] is True

    # Retired Arm1 ("aggressive" / legacy weighting / LSR crowding) states fail closed unless --reset is passed
    saved_arm1 = json.loads(state_path.read_text(encoding="utf-8"))
    saved_arm1["risk_config"]["profile"] = "aggressive"
    saved_arm1["risk_config"]["stop_mode"] = "stateful"
    state_path.write_text(json.dumps(saved_arm1, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported legacy shadow risk profile"):
        run_shadow_step(shadow_id="pre_s4_unified", ft_config=fx["cfg_path"], shadow_root=shadow_root)
    with pytest.raises(ValueError, match="unsupported legacy shadow risk profile"):
        reconcile_shadow_vs_backtest("pre_s4_unified", shadow_root=shadow_root)
