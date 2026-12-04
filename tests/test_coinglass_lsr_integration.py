"""End-to-end integration tests across Coinglass 3-layer stack, CLI, and factor_pnl dollar ledger."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agent_market.factor_lab import (
    coinglass_history,
    consensus_overlay,
    factor_pnl,
    lsr_collector,
    rank_portfolio,
)
from agent_market.factor_lab.cli import build_parser
from agent_market.factor_lab.coinglass_client import CoinglassClient


class _FakeGatewaySession:
    def __init__(self, routes: dict[str, tuple[int, object, dict[str, str]]]):
        self.routes = routes
        self.calls: list[tuple[str, dict, dict]] = []

    def get(self, url, *, params=None, headers=None, timeout=20.0, allow_redirects=False, verify=True):
        assert allow_redirects is False and verify is True
        assert "X-API-Key" in (headers or {}) and "CG-API-KEY" not in (headers or {})
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        self.calls.append((path, dict(params or {}), dict(headers or {})))
        status, payload, hdrs = self.routes[path]

        class _Resp:
            status_code = status

            def __init__(self):
                self.headers = hdrs
                self.text = json.dumps(payload) if payload is not None else ""

            def json(self):
                return payload

        return _Resp()


def test_three_layers_wire_through_real_coinglass_client_and_cli(tmp_path: Path, monkeypatch) -> None:
    ud_root = tmp_path / "user_data"
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(ud_root))
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))

    # 1. Verify CLI parser registers all new subcommands & options cleanly
    parser = build_parser()
    a1 = parser.parse_args(["data", "coinglass", "--timeframe", "4h", "--exchange", "Binance", "--pairs", "BTC/USDT,ETH/USDT"])
    assert a1.source == "coinglass" and a1.timeframe == "4h" and a1.exchange == "Binance"
    a2 = parser.parse_args(["features", "cg", "lsr", "--timeframe", "1h"])
    assert a2.kinds == ["cg", "lsr"]
    a3 = parser.parse_args(["lsr-collect", "--pairs", "BTC/USDT,ETH/USDT"])
    assert a3.mode == "trader"
    a4 = parser.parse_args(["lsr-ranking", "--sort", "delta_30m_abs", "--limit", "20"])
    assert a4.limit == 20
    a5 = parser.parse_args(["consensus-brake", "--symbols", "BTC,ETH", "--with-funding-arb"])
    assert a5.with_funding_arb is True

    # 2. Verify Layer 2 + Layer 3 run directly through Layer 1's CoinglassClient
    base_ts = int(pd.Timestamp("2026-01-10T12:00:00Z").timestamp())
    fake_session = _FakeGatewaySession({
        "/api/lsr/signals": (
            200,
            {
                "success": True,
                "updated_at": base_ts,
                "data": [
                    {
                        "symbol": "BTCUSDT",
                        "found": True,
                        "ratio": 0.21,
                        "ratio_30m": 2.35,
                        "delta_30m": 0.008,
                        "delta_4h": -0.001,
                        "whale_ratio": 0.20,
                        "whale_delta_30m": 0.01,
                        "long_notional": 460_000_000.0,
                        "short_notional": 2_190_000_000.0,
                        "long_traders": 790,
                        "short_traders": 1515,
                        "ov_long_traders": 790,
                        "ov_short_traders": 1515,
                        "ov_long_profit_traders": 70,
                        "ov_short_profit_traders": 1445,
                        "ov_long_whales": 300,
                        "ov_short_whales": 466,
                        "ov_long_profit_whales": 25,
                        "ov_short_profit_whales": 443,
                        "ov_update_time": (base_ts - 3600) * 1000,
                    }
                ],
            },
            {"x-rate-limit-remaining-user": "9"},
        ),
        "/api/lsr/consensus/v1/signals": (
            200,
            [
                {
                    "symbol": "BTCUSDT",
                    "display_symbol": "BTC",
                    "snapshot_age_hours": 4.0,
                    "trust_adjusted_bias": -0.06,
                    "confidence": 0.6,
                    "decision": "short",
                    "warning": [],
                }
            ],
            {"x-rate-limit-remaining-user": "8"},
        ),
        "/api/lsr/funding-rate/arbitrage": (
            200,
            {
                "success": True,
                "source": "coinglass",
                "data": [
                    {
                        "symbol": "BTC",
                        "funding": 0.05,
                        "funding_pct": 5.0,
                        "fee": 0.02,
                        "spread": 0.01,
                        "apr": 109.5,
                        "buy": {"exchange": "OKX", "open_interest_usd": 5_000_000.0, "funding_rate": -0.04, "funding_rate_interval": 8},
                        "sell": {"exchange": "Binance", "open_interest_usd": 8_000_000.0, "funding_rate": 0.01, "funding_rate_interval": 8},
                    }
                ],
            },
            {"x-rate-limit-remaining-user": "7"},
        ),
    })
    client = CoinglassClient(api_key="test_placeholder_key", session=fake_session)
    snap_res = lsr_collector.collect_lsr_batch_snapshot(["BTC/USDT"], client=client)
    assert snap_res["saved_pairs"] == ["BTC/USDT"]
    cons = consensus_overlay.fetch_consensus_signals(["BTC", "HYPE"], client=client)
    assert cons["missing_symbols"] == ["HYPE"]
    brake = consensus_overlay.compute_macro_risk_brake(cons)
    assert brake.direction == "short" and brake.max_net_long_scale < 1.0
    arb = consensus_overlay.fetch_funding_arbitrage_candidates(client=client, allowed_exchanges=["OKX", "Binance"])
    assert len(arb["candidates"]) == 1 and abs(arb["candidates"][0]["funding"] - 0.05) < 1e-12


def test_coinglass_features_on_futures_feathers_feed_factor_pnl_and_consensus_brake(tmp_path: Path, monkeypatch) -> None:
    ud_root = tmp_path / "user_data"
    fut_dir = ud_root / "data" / "okx" / "futures"
    cg_dir = ud_root / "data" / "coinglass"
    lsr_dir = ud_root / "data" / "lsr"
    fut_dir.mkdir(parents=True)
    cg_dir.mkdir(parents=True)
    lsr_dir.mkdir(parents=True)
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(ud_root))
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))

    dates = pd.date_range("2026-01-01T00:00:00Z", periods=80, freq="1h")
    rng = np.random.default_rng(42)
    pairs = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "SUI/USDT"]  # includes non-DEFAULT_PAIRS SUI/USDT
    for idx, pair in enumerate(pairs):
        sanitized = pair.replace("/", "_")
        # Create realistic liquidation-flush rebound dynamics where cg_liq_imbalance predicts next-bar rebound
        liq_long = np.where((np.arange(80) + idx * 3) % 10 == 0, 5_000_000.0, 50_000.0)
        liq_short = np.full(80, 50_000.0)
        imb = (liq_long - liq_short) / (liq_long + liq_short + 1.0)
        # Signal on bar t trades next_open (open[t+1]=close[t]) -> nn_open (open[t+2]=close[t+1]), i.e. rets[t+1]
        rets = np.zeros(80)
        rets[1:] = 0.018 * imb[:-1] + rng.normal(0.0, 0.001, size=79)
        close = (100.0 + idx * 20.0) * np.exp(np.cumsum(rets))
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) * 1.005
        low = np.minimum(open_, close) * 0.995
        vol = np.full(80, 10_000.0)
        df_fut = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol})
        df_fut.to_feather(fut_dir / f"{sanitized}_USDT-1h-futures.feather")

        df_cg = pd.DataFrame({
            "date": dates,
            "cg_oi_open": 1e8, "cg_oi_high": 1.01e8, "cg_oi_low": 0.99e8,
            "cg_oi_close": 1e8 * (1.0 - 0.02 * imb),
            "cg_funding_open": 0.001, "cg_funding_high": 0.002, "cg_funding_low": -0.001, "cg_funding_close": -0.002 * imb,
            "cg_liq_long_usd": liq_long, "cg_liq_short_usd": liq_short,
        })
        df_cg.to_feather(cg_dir / f"{sanitized}-1h-cg.feather")
        pd.DataFrame({
            "date": dates, "ratio": 0.25, "ratio_30m": 1.3, "fresh_vs_stock_log_ratio": 1.65,
            "delta_30m": 0.01, "delta_4h": -0.01, "whale_ratio": 0.22, "whale_delta_30m": 0.01, "short_profit_share": 0.9,
        }).to_feather(lsr_dir / f"{sanitized}-lsr.feather")

    merged = coinglass_history.merge_coinglass_features(pairs="auto", data_dir=fut_dir, cg_dir=cg_dir, timeframe="1h")
    assert set(merged.keys()) == set(pairs)
    assert all(v.startswith("+") for v in merged.values())

    merged_lsr = lsr_collector.merge_lsr_features(pairs="auto", data_dir=fut_dir, lsr_dir=lsr_dir, timeframe="1h")
    assert set(merged_lsr.keys()) == set(pairs)
    assert all(v == "+8 cols" for v in merged_lsr.values())
    restored_lsr = lsr_collector.restore_lsr_backup(pairs="auto", data_dir=fut_dir, timeframe="1h")
    assert restored_lsr == {p: "restored" for p in pairs}
    lsr_collector.merge_lsr_features(pairs="auto", data_dir=fut_dir, lsr_dir=lsr_dir, timeframe="1h")

    panel = rank_portfolio.load_feature_panel(pairs=pairs, timeframe="1h", data_venue="okx", data_dir=fut_dir)
    venue_panel = rank_portfolio.load_venue_ohlcv(venue="okx", timeframe="1h", pairs=pairs)
    assert "cg_liq_imbalance" in panel.columns

    selected = [
        rank_portfolio.SelectedFactor(
            name="liq_rebound", expression="cg_liq_imbalance", direction=1.0, weight=1.0,
            ensemble_score=0.08, neutralized_ic=0.08, oos_ic=0.08, residual_ic_ratio=1.0,
            sign_agree=10, primary_family="coinglass",
        )
    ]
    risk_cfg = rank_portfolio.RiskConfig(
        timeframe="1h", top_k=1, min_pairs_for_top_k=2, low_pair_top_k=1,
        gross_cap=2.0, net_cap=2.0, single_pair_cap=1.0, side_mode="long",
        rebalance_hours=1, basis="raw", horizon_mode="single_4h",
    )
    bill = factor_pnl.evaluate_factor_dollars(
        panel, venue_panel, selected, risk_cfg, capital_usd=10000.0, min_notional_usd=10.0,
    )
    assert bill["portfolio"]["net_pnl_usd"] > 0.0
    assert bill["factors"][0]["pnl_verdict"] == "core_earner"

    # Also verify Layer 3 brake clamps signals DataFrame cleanly before simulate_dollar_ledger
    scores, _ = rank_portfolio.compute_ensemble_scores(panel, selected)
    signals, _ = rank_portfolio.build_rank_signals(
        scores, rank_portfolio.add_risk_columns(venue_panel, timeframe="1h"), risk_cfg
    )
    braked_signals, summary = consensus_overlay.apply_consensus_brake_to_signals(
        signals, base_net_cap=2.0, max_net_long_scale=0.3
    )
    assert summary["after_max_abs_net"] <= 0.6 + 1e-9
    ledger_braked = factor_pnl.simulate_dollar_ledger(braked_signals, risk_cfg, capital_usd=10000.0)
    assert abs(
        ledger_braked["net_pnl_usd"]
        - (ledger_braked["gross_pnl_usd"] - ledger_braked["fee_usd"] - ledger_braked["slippage_usd"] - ledger_braked["funding_cost_usd"])
    ) < 1e-6
