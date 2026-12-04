from __future__ import annotations

import pytest

from agent_market.factor_lab.mining import MiningConfig
from agent_market.factor_lab.rank_portfolio import RiskConfig
from agent_market.factor_lab.timeframes import (
    lane_manifest,
    normalize_lane,
    parse_label_horizons,
    primary_label_horizon,
)


def test_lane_defaults_select_intraday_horizons() -> None:
    lane = normalize_lane("auto", timeframe="15m")
    horizons = parse_label_horizons(None, default=lane.label_horizons)

    assert lane.lane == "15m_intraday"
    assert horizons == (1, 2, 4)
    assert primary_label_horizon(horizons, default=lane.label_horizons) == 1


def test_one_minute_ohlcv_only_manifest_blocks_formal_promotion() -> None:
    manifest = lane_manifest(
        lane="1m_micro",
        timeframe="1m",
        data_venue="okx",
        label_horizons=(1, 3, 5, 15),
        fee_bps=8.0,
        slippage_bps=3.0,
        embargo_bars=30,
        micro_data_quality="ohlcv_only",
    )

    assert manifest["promotion_eligible"] is False
    assert manifest["cost_model"]["round_trip_cost"] == pytest.approx(0.0022)


def test_rank_config_converts_rebalance_minutes_to_intraday_bars() -> None:
    cfg = RiskConfig.from_profile(
        "unified",
        timeframe="15m",
        rebalance_minutes=60,
    )

    assert cfg.timeframe == "15m"
    assert cfg.rebalance_minutes == 60
    assert cfg.rebalance_bars == 4
    assert cfg.rebalance_hours == 4


def test_mining_and_unified_risk_inherit_intraday_timeframe() -> None:
    lane = normalize_lane("auto", timeframe="5m")
    mcfg = MiningConfig(timeframe="5m", data_venue="okx")
    rcfg = RiskConfig.from_profile("unified", timeframe="5m", rebalance_minutes=60)

    assert lane.lane == "5m_micro"
    assert mcfg.timeframe == "5m"
    assert mcfg.data_venue == "okx"
    assert rcfg.timeframe == "5m"
    assert rcfg.rebalance_bars == 12
    assert rcfg.rebalance_hours == 12
    assert rcfg.weighting == "top_k_2"


def test_lane_sets_default_timeframe_when_normalized_by_lane_name() -> None:
    lane = normalize_lane("15m_intraday")

    assert lane.timeframe == "15m"
    assert lane.lane == "15m_intraday"

