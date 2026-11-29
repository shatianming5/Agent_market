"""Unit tests for Layer 3 KOL consensus risk brake & funding arbitrage overlay."""
from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from agent_market.factor_lab.consensus_overlay import (
    CONSENSUS_SIGNALS_PATH,
    FUNDING_ARBITRAGE_PATH,
    apply_consensus_brake_to_signals,
    compute_macro_risk_brake,
    fetch_consensus_signals,
    fetch_funding_arbitrage_candidates,
)


class FakeCoinglassClient:
    """Deterministic fake client recording calls with zero network activity."""

    def __init__(self, responses: dict[str, tuple[Any, dict[str, str]]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def get_json(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        expect: str = "any_json",
        if_none_match: str | None = None,
    ) -> tuple[Any, dict[str, str]]:
        self.calls.append(
            {
                "path": path,
                "params": params,
                "expect": expect,
                "if_none_match": if_none_match,
            }
        )
        if path not in self.responses:
            raise AssertionError(f"unexpected path: {path}")
        return self.responses[path]


def test_fetch_consensus_signals_detects_silent_skip_without_neutral_fabrication() -> None:
    payload = [
        {"symbol": "BTCUSDT", "display_symbol": "BTC", "trust_adjusted_bias": -0.08, "snapshot_age_hours": 3.5, "warning": []},
        {"symbol": "ETHUSDT", "display_symbol": "ETH", "trust_adjusted_bias": -0.04, "snapshot_age_hours": 3.5, "warning": []},
        {"symbol": "SOLUSDT", "display_symbol": "SOL", "trust_adjusted_bias": 0.02, "snapshot_age_hours": 3.5, "warning": []},
    ]
    client = FakeCoinglassClient({CONSENSUS_SIGNALS_PATH: (payload, {"etag": "v1"})})

    result = fetch_consensus_signals(["BTC", "ETH", "SOL", "HYPE"], client=client)

    assert client.calls == [
        {
            "path": "/api/lsr/consensus/v1/signals",
            "params": {"symbols": "BTC,ETH,SOL,HYPE"},
            "expect": "any_json",
            "if_none_match": None,
        }
    ]
    assert result["returned_symbols"] == ["BTC", "ETH", "SOL"]
    assert result["missing_symbols"] == ["HYPE"]
    assert "HYPE" not in result["signals"]

    # Anchor on skipped HYPE must NOT fabricate a "neutral" signal.
    hype_brake = compute_macro_risk_brake(result, anchor_symbol="HYPE")
    assert hype_brake.status == "stale_or_warned"
    assert hype_brake.direction == "unknown"
    assert hype_brake.max_net_long_scale == 1.0
    assert hype_brake.max_net_short_scale == 1.0
    assert "HYPE" in hype_brake.missing_symbols


def test_compute_macro_risk_brake_neutral_bearish_bullish_stale_and_warned() -> None:
    # 1. Neutral bias (-0.0238 in [-0.03, 0.03] -> 1.0 / 1.0)
    neutral = compute_macro_risk_brake(
        [{"symbol": "BTCUSDT", "display_symbol": "BTC", "trust_adjusted_bias": -0.0238, "snapshot_age_hours": 4.0, "warning": []}]
    )
    assert neutral.status == "ok"
    assert neutral.direction == "neutral"
    assert neutral.max_net_long_scale == 1.0
    assert neutral.max_net_short_scale == 1.0

    # 2. Strong bearish bias (-0.08 -> confidence = 0.8 -> max_net_long_scale = 1 - 0.6*0.8 = 0.52)
    bearish = compute_macro_risk_brake(
        [{"symbol": "BTCUSDT", "display_symbol": "BTC", "trust_adjusted_bias": -0.08, "snapshot_age_hours": 6.0, "warning": []}]
    )
    assert bearish.status == "ok"
    assert bearish.direction == "short"
    assert bearish.confidence == pytest.approx(0.8)
    assert bearish.max_net_long_scale == pytest.approx(0.52)
    assert bearish.max_net_short_scale == 1.0
    assert bearish["max_net_long_scale"] == pytest.approx(0.52)

    # 3. Strong bullish bias (+0.20 -> confidence capped at 1.0 -> max_net_short_scale = max(0.30, 0.40) = 0.40)
    bullish = compute_macro_risk_brake(
        [{"symbol": "BTCUSDT", "display_symbol": "BTC", "trust_adjusted_bias": 0.20, "snapshot_age_hours": 2.0, "warning": []}]
    )
    assert bullish.status == "ok"
    assert bullish.direction == "long"
    assert bullish.confidence == pytest.approx(1.0)
    assert bullish.max_net_long_scale == 1.0
    assert bullish.max_net_short_scale == pytest.approx(0.40)

    # 4. Stale snapshot (age=30h > 26h -> fallback 1.0/1.0 with status="stale_or_warned")
    stale = compute_macro_risk_brake(
        [{"symbol": "BTCUSDT", "display_symbol": "BTC", "trust_adjusted_bias": -0.09, "snapshot_age_hours": 30.0, "warning": []}]
    )
    assert stale.status == "stale_or_warned"
    assert stale.max_net_long_scale == 1.0
    assert stale.max_net_short_scale == 1.0
    assert "stale_snapshot" in stale.reason

    # 5. Non-empty warning list -> fallback 1.0/1.0 with status="stale_or_warned"
    warned = compute_macro_risk_brake(
        [{"symbol": "BTCUSDT", "display_symbol": "BTC", "trust_adjusted_bias": -0.09, "snapshot_age_hours": 5.0, "warning": ["low_kol_quorum"]}]
    )
    assert warned.status == "stale_or_warned"
    assert warned.max_net_long_scale == 1.0
    assert warned.max_net_short_scale == 1.0
    assert warned.warnings == ("low_kol_quorum",)
    assert "warning:low_kol_quorum" in warned.reason


def test_fetch_funding_arbitrage_candidates_units_null_costs_venues_oi_and_intervals() -> None:
    arb_payload = {
        "success": True,
        "source": "coinglass",
        "data": [
            {
                # Valid liquid candidate with 100x *_pct trap fields present
                "symbol": "BLUR",
                "funding": 0.0928,
                "funding_pct": 9.28,
                "fee": 0.08,
                "fee_pct": 8.0,
                "spread": -0.02,
                "spread_pct": -2.0,
                "apr": 101.6,
                "buy": {
                    "exchange": "Binance",
                    "open_interest_usd": 4_500_000.0,
                    "funding_rate": -0.0528,
                    "funding_rate_pct": -5.28,
                    "funding_rate_interval": "8h",
                },
                "sell": {
                    "exchange": "OKX",
                    "open_interest_usd": 3_200_000.0,
                    "funding_rate": 0.04,
                    "funding_rate_pct": 4.0,
                    "funding_rate_interval": 8,
                },
            },
            {
                # Missing fee/spread -> must preserve None and set cost_complete=False (NEVER coerce to 0.0)
                "symbol": "ARB",
                "funding": 0.05,
                "funding_pct": 5.0,
                "fee": None,
                "spread": None,
                "apr": 54.7,
                "buy": {"exchange": "OKX", "open_interest_usd": 8_000_000.0, "funding_rate": -0.02, "funding_rate_interval": "8h"},
                "sell": {"exchange": "Bybit", "open_interest_usd": 7_500_000.0, "funding_rate": 0.03, "funding_rate_interval": "8h"},
            },
            {
                # Mismatched intervals (1h vs 4h) -> interval_matched=False, no net yield computed
                "symbol": "TIA",
                "funding": 0.12,
                "fee": 0.06,
                "spread": -0.01,
                "apr": 131.4,
                "buy": {"exchange": "Binance", "open_interest_usd": 5_000_000.0, "funding_rate": -0.08, "funding_rate_interval": "1h"},
                "sell": {"exchange": "Bybit", "open_interest_usd": 2_500_000.0, "funding_rate": 0.04, "funding_rate_interval": "4h"},
            },
            {
                # Illiquid exchange leg (Hotcoin / WhiteBIT) -> filtered out by allowed_exchanges
                "symbol": "MEME",
                "funding": 0.45,
                "fee": 0.10,
                "spread": -0.05,
                "apr": 492.0,
                "buy": {"exchange": "Hotcoin", "open_interest_usd": 5_000_000.0, "funding_rate": -0.30, "funding_rate_interval": "8h"},
                "sell": {"exchange": "WhiteBIT", "open_interest_usd": 5_000_000.0, "funding_rate": 0.15, "funding_rate_interval": "8h"},
            },
            {
                # Tiny leg OI (< 1_000_000 USD) -> filtered out by min_leg_oi_usd
                "symbol": "TINY",
                "funding": 0.30,
                "fee": 0.08,
                "spread": -0.02,
                "apr": 328.0,
                "buy": {"exchange": "OKX", "open_interest_usd": 2_000_000.0, "funding_rate": -0.20, "funding_rate_interval": "8h"},
                "sell": {"exchange": "Binance", "open_interest_usd": 450_000.0, "funding_rate": 0.10, "funding_rate_interval": "8h"},
            },
        ],
    }
    client = FakeCoinglassClient({FUNDING_ARBITRAGE_PATH: (arb_payload, {})})

    res = fetch_funding_arbitrage_candidates(
        client=client,
        allowed_exchanges={"OKX", "Binance", "Bybit"},
        min_leg_oi_usd=1_000_000.0,
    )

    assert client.calls[0]["expect"] == "success_true"
    assert res["unit_verified"] is True
    assert res["filtered_out_exchange"] == 1
    assert res["filtered_out_oi"] == 1
    by_sym = {row["symbol"]: row for row in res["candidates"]}
    assert set(by_sym) == {"BLUR", "ARB", "TIA"}

    blur = by_sym["BLUR"]
    assert blur["funding"] == pytest.approx(0.0928)
    assert blur["funding"] != pytest.approx(9.28)
    assert blur["buy_funding_rate"] == pytest.approx(-0.0528)
    assert blur["cost_complete"] is True
    assert blur["interval_matched"] is True
    assert blur["first_period_net_pct"] == pytest.approx(0.0928 - 0.08 - 0.02)
    assert blur["roundtrip_cost_pct"] == pytest.approx(0.10)
    assert blur["breakeven_periods"] == pytest.approx(0.10 / 0.0928)

    arb = by_sym["ARB"]
    assert arb["fee"] is None
    assert arb["spread"] is None
    assert arb["cost_complete"] is False
    assert arb["first_period_net_pct"] is None

    tia = by_sym["TIA"]
    assert tia["interval_matched"] is False
    assert tia["first_period_net_pct"] is None

    # Unverified source must set unit_verified=False and refuse net yield computation
    unknown_src_client = FakeCoinglassClient({FUNDING_ARBITRAGE_PATH: ({**arb_payload, "source": "unknown_proxy"}, {})})
    unverified = fetch_funding_arbitrage_candidates(client=unknown_src_client, allowed_exchanges={"OKX", "Binance", "Bybit"})
    assert unverified["unit_verified"] is False
    assert unverified["candidates"][0]["unit_verified"] is False
    assert unverified["candidates"][0]["first_period_net_pct"] is None


def test_apply_consensus_brake_to_signals_dict_and_multi_bar_dataframe() -> None:
    bearish_brake = compute_macro_risk_brake(
        [{"symbol": "BTCUSDT", "display_symbol": "BTC", "trust_adjusted_bias": -0.08, "snapshot_age_hours": 3.0, "warning": []}]
    )
    # Dict weights: pos_sum=1.0, neg_sum=0.2 -> net=0.8 > 0.52; longs scaled so pos_sum'=0.72, shorts untouched (-0.2)
    raw_weights = {"BTC/USDT": 0.6, "ETH/USDT": 0.4, "SOL/USDT": -0.2, "BLUR/USDT": 0.3}
    adj_weights, summary = apply_consensus_brake_to_signals(
        raw_weights,
        bearish_brake,
        base_net_cap=1.0,
        adverse_funding_pairs={"BLUR"},
        adverse_funding_cap=0.0,
    )
    assert adj_weights["BLUR/USDT"] == 0.0
    assert adj_weights["SOL/USDT"] == pytest.approx(-0.2)
    assert sum(adj_weights.values()) == pytest.approx(0.52)
    assert summary["clamped_bars"] == 1
    assert summary["adverse_capped_rows"] == 1
    assert summary["before_avg_net"] == pytest.approx(1.1)
    assert summary["after_avg_net"] == pytest.approx(0.52)

    # Multi-bar signals DataFrame: bar 1 exceeds net cap (clamped), bar 2 within cap (untouched), bar 3 net short (untouched by bearish brake)
    signals_df = pd.DataFrame(
        [
            {"date": "2026-11-01T00:00:00Z", "pair": "BTC/USDT", "target_weight": 0.60},
            {"date": "2026-11-01T00:00:00Z", "pair": "ETH/USDT", "target_weight": 0.40},
            {"date": "2026-11-01T00:00:00Z", "pair": "SOL/USDT", "target_weight": -0.10},
            {"date": "2026-11-01T08:00:00Z", "pair": "BTC/USDT", "target_weight": 0.30},
            {"date": "2026-11-01T08:00:00Z", "pair": "SOL/USDT", "target_weight": -0.10},
            {"date": "2026-11-01T16:00:00Z", "pair": "BTC/USDT", "target_weight": -0.70},
            {"date": "2026-11-01T16:00:00Z", "pair": "ETH/USDT", "target_weight": 0.10},
        ]
    )
    adj_df, df_summary = apply_consensus_brake_to_signals(signals_df, bearish_brake, base_net_cap=1.0)

    bar_nets = adj_df.groupby("date", sort=True)["target_weight"].sum().to_dict()
    assert bar_nets["2026-11-01T00:00:00Z"] == pytest.approx(0.52)
    assert bar_nets["2026-11-01T08:00:00Z"] == pytest.approx(0.20)
    assert bar_nets["2026-11-01T16:00:00Z"] == pytest.approx(-0.60)
    assert df_summary["total_bars"] == 3
    assert df_summary["clamped_bars"] == 1
    assert df_summary["before_avg_net"] == pytest.approx((0.90 + 0.20 - 0.60) / 3.0)
    assert df_summary["after_avg_net"] == pytest.approx((0.52 + 0.20 - 0.60) / 3.0)
    # Original DataFrame must remain unmutated
    assert signals_df.groupby("date", sort=True)["target_weight"].sum().iloc[0] == pytest.approx(0.90)

    # Bullish brake on rank_portfolio schema (`rp_target_weight` + `rp_side`) clamps only excessive short side
    bullish_brake = compute_macro_risk_brake(
        [{"symbol": "BTCUSDT", "display_symbol": "BTC", "trust_adjusted_bias": 0.08, "snapshot_age_hours": 2.0, "warning": []}]
    )
    rp_df = pd.DataFrame(
        [
            {"date": "2026-11-02T00:00:00Z", "pair": "BTC/USDT", "rp_target_weight": -0.60, "rp_side": -1},
            {"date": "2026-11-02T00:00:00Z", "pair": "ETH/USDT", "rp_target_weight": -0.40, "rp_side": -1},
            {"date": "2026-11-02T00:00:00Z", "pair": "SOL/USDT", "rp_target_weight": 0.20, "rp_side": 1},
            {"date": "2026-11-02T00:00:00Z", "pair": "BLUR/USDT", "rp_target_weight": -0.25, "rp_side": -1},
        ]
    )
    adj_rp, rp_summary = apply_consensus_brake_to_signals(
        rp_df, bullish_brake, base_net_cap=1.0, adverse_funding_pairs={"BLUR/USDT": 0.0}
    )
    assert adj_rp.loc[adj_rp["pair"] == "BLUR/USDT", "rp_side"].iloc[0] == 0
    assert adj_rp.loc[adj_rp["pair"] == "SOL/USDT", "rp_target_weight"].iloc[0] == pytest.approx(0.20)
    assert adj_rp["rp_target_weight"].sum() == pytest.approx(-0.52)
    assert rp_summary["clamped_bars"] == 1

