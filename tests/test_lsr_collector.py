"""Unit tests for Layer 2 LSR batch collector, causal merger, denoised ranking & crowding filter."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agent_market.factor_lab.lsr_collector import (
    LSR_COLS,
    apply_lsr_crowding_filter,
    collect_lsr_batch_snapshot,
    fetch_filtered_lsr_ranking,
    merge_lsr_features,
    parse_lsr_signal_row,
)


class _FakeCoinglassClient:
    """Offline stub matching `CoinglassClient.get_json(...) -> tuple[Any, dict[str, str]]`."""

    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def get_json(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        expect: str = "success_true",
        if_none_match: str | None = None,
    ) -> tuple[Any, dict[str, str]]:
        call = {
            "path": path,
            "params": dict(params or {}),
            "expect": expect,
            "if_none_match": if_none_match,
        }
        self.calls.append(call)
        return self._handler(call)


def _sample_btc_signal_row(
    *,
    updated_at: int = 1_775_000_000,
    ov_lag_sec: int = 17_208,
    ratio: float = 0.2117,
    ratio_30m: float = 2.3645,
    delta_30m: float | None = 0.0078,
) -> dict[str, Any]:
    return {
        "symbol": "BTCUSDT",
        "found": True,
        "ratio": ratio,
        "ratio_30m": ratio_30m,
        "delta_30m": delta_30m,
        "delta_4h": -0.0150,
        "long_notional": 42_340_000.0,
        "short_notional": 200_000_000.0,
        "long_traders": 410,
        "short_traders": 620,
        "oi_mcap_ratio": 0.0185,
        "whale_ratio": 0.19,
        "whale_long_qty": 190.0,
        "whale_short_qty": 1000.0,
        "whale_ratio_30m_ago": 0.21,
        "whale_delta_30m": -0.02,
        "whale_delta_4h": -0.05,
        "ov_long_traders": 400,
        "ov_long_profit_traders": 88,
        "ov_short_traders": 600,
        "ov_short_profit_traders": 528,
        "ov_long_whales": 20,
        "ov_long_profit_whales": 3,
        "ov_short_whales": 50,
        "ov_short_profit_whales": 46,
        "updated_at": updated_at,
        "calculated_at": updated_at - 12,
        "whale_snapshot_ts": updated_at - 30,
        "ov_update_time": (updated_at - ov_lag_sec) * 1000,
        "whale_update_time": (updated_at - 45) * 1000,
    }


def test_parse_lsr_signal_row_cohort_math_nulls_and_timestamp_units() -> None:
    assert parse_lsr_signal_row({"symbol": "INVALIDCOINUSDT", "found": False}) is None

    # Exact Manual v4 §3 & §3.4 semantics:
    # ratio=0.2117 (stock), ratio_30m=2.3645 (recent 30m cohort),
    # ratio_30m_ago_implied = 0.2117 - 0.0078 = 0.2039, ov_lag ~4.78h (17,208s).
    row = _sample_btc_signal_row(updated_at=1_775_000_000, ov_lag_sec=17_208)
    parsed = parse_lsr_signal_row(row)
    assert parsed is not None
    assert parsed["pair"] == "BTC/USDT"
    assert parsed["symbol"] == "BTCUSDT"
    assert parsed["ratio"] == pytest.approx(0.2117)
    assert parsed["ratio_30m"] == pytest.approx(2.3645)
    assert parsed["ratio_30m_ago_implied"] == pytest.approx(0.2039)
    assert parsed["fresh_vs_stock_log_ratio"] == pytest.approx(
        math.log((2.3645 + 1e-6) / (0.2117 + 1e-6))
    )
    assert parsed["long_profit_share"] == pytest.approx(88 / 400)
    assert parsed["short_profit_share"] == pytest.approx(528 / 600)
    assert parsed["whale_short_profit_share"] == pytest.approx(46 / 50)
    assert parsed["whale_long_profit_share"] == pytest.approx(3 / 20)

    # Seconds vs milliseconds conversion check
    assert parsed["date"] == pd.Timestamp(1_775_000_000, unit="s", tz="UTC")
    assert parsed["updated_at"] == pd.Timestamp(1_775_000_000, unit="s", tz="UTC")
    assert parsed["ov_update_time"] == pd.Timestamp(1_775_000_000 - 17_208, unit="s", tz="UTC")
    assert parsed["ov_lag_seconds"] == pytest.approx(17_208.0)
    assert parsed["ov_lag_seconds"] / 3600.0 == pytest.approx(4.78, abs=1e-3)

    # null delta_30m means missing data, NOT 0.0 -> ratio_30m_ago_implied must be NaN
    row_null_delta = _sample_btc_signal_row(delta_30m=None)
    parsed_null = parse_lsr_signal_row(row_null_delta)
    assert parsed_null is not None
    assert np.isnan(parsed_null["delta_30m"])
    assert np.isnan(parsed_null["ratio_30m_ago_implied"])


def test_collect_batch_found_false_idempotent_dedupe_and_causal_merge(tmp_path: Path) -> None:
    lsr_dir = tmp_path / "lsr"
    data_dir = tmp_path / "kucoin"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Build 1h OHLCV bars from 00:00 UTC to 28:00 UTC on 2026-04-01..02
    bars = pd.date_range("2026-04-01 00:00:00", periods=30, freq="1h", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "date": bars,
            "open": np.linspace(80_000.0, 81_000.0, len(bars)),
            "high": np.linspace(80_100.0, 81_100.0, len(bars)),
            "low": np.linspace(79_900.0, 80_900.0, len(bars)),
            "close": np.linspace(80_050.0, 81_050.0, len(bars)),
            "volume": np.full(len(bars), 125.0),
        }
    )
    btc_ohlcv_path = data_dir / "BTC_USDT-1h.feather"
    ohlcv.to_feather(btc_ohlcv_path)

    ts_1150 = int(pd.Timestamp("2026-04-01 11:50:00", tz="UTC").timestamp())
    ts_1305 = int(pd.Timestamp("2026-04-01 13:05:00", tz="UTC").timestamp())

    batches = [
        # Run 1: snapshot at 13:05 UTC + INVALIDCOINUSDT found=false
        {
            "success": True,
            "updated_at": ts_1305,
            "data": [
                _sample_btc_signal_row(updated_at=ts_1305, ratio=0.55, ratio_30m=1.80),
                {"symbol": "INVALIDCOINUSDT", "found": False},
            ],
        },
        # Run 2 (out-of-order + duplicate 13:05 updated): adds 11:50 UTC & overwrites 13:05 UTC
        {
            "success": True,
            "updated_at": ts_1305,
            "data": [
                _sample_btc_signal_row(updated_at=ts_1150, ratio=0.31, ratio_30m=0.85),
                _sample_btc_signal_row(updated_at=ts_1305, ratio=0.62, ratio_30m=2.10),
                {"symbol": "INVALIDCOINUSDT", "found": False},
            ],
        },
    ]
    idx = {"i": 0}

    def _handler(call: dict[str, Any]) -> tuple[Any, dict[str, str]]:
        assert call["path"] == "/api/lsr/signals"
        assert call["params"] == {"symbols": "BTC,INVALIDCOIN", "mode": "trader"}
        assert call["expect"] == "success_true"
        out = batches[idx["i"]]
        idx["i"] += 1
        return out, {}

    client = _FakeCoinglassClient(_handler)
    with pytest.raises(ValueError, match="chunk_size"):
        collect_lsr_batch_snapshot(["BTC/USDT"], lsr_dir=lsr_dir, client=client, chunk_size=11)
    res1 = collect_lsr_batch_snapshot(["BTC/USDT", "INVALIDCOIN"], lsr_dir=lsr_dir, client=client)
    assert res1["saved_pairs"] == ["BTC/USDT"]
    assert res1["missing_symbols"] == ["INVALIDCOINUSDT"]
    assert res1["rows_by_pair"] == {"BTC/USDT": 1}
    assert not (lsr_dir / "INVALIDCOIN_USDT-lsr.feather").exists()

    res2 = collect_lsr_batch_snapshot("BTC,INVALIDCOIN/USDT", lsr_dir=lsr_dir, client=client)
    assert res2["saved_pairs"] == ["BTC/USDT"]
    assert res2["missing_symbols"] == ["INVALIDCOINUSDT"]
    assert res2["rows_by_pair"] == {"BTC/USDT": 2}

    stored = pd.read_feather(lsr_dir / "BTC_USDT-lsr.feather")
    assert len(stored) == 2
    assert list(stored["date"]) == [
        pd.Timestamp("2026-04-01 11:50:00", tz="UTC"),
        pd.Timestamp("2026-04-01 13:05:00", tz="UTC"),
    ]
    # Duplicate 13:05 kept latest value (0.62)
    assert stored.loc[1, "ratio"] == pytest.approx(0.62)

    merge_res = merge_lsr_features(
        ["BTC/USDT", "ETH/USDT"],
        data_dir=data_dir,
        lsr_dir=lsr_dir,
        timeframe="1h",
        max_staleness_hours=12.0,
    )
    assert merge_res == {"BTC/USDT": f"+{len(LSR_COLS)} cols", "ETH/USDT": "missing"}
    assert (data_dir / "BTC_USDT-1h.feather.pre_lsr.bak").exists()

    merged = pd.read_feather(btc_ohlcv_path).set_index("date")
    for col in LSR_COLS:
        assert col in merged.columns

    # Bar 10:00..11:00 -> before 11:50 snapshot -> NaN
    assert np.isnan(merged.loc[pd.Timestamp("2026-04-01 10:00:00", tz="UTC"), "lsr_ratio"])
    # Bar 11:00..12:00 (closes 12:00) -> sees 11:50 snapshot (0.31), NOT 13:05!
    assert merged.loc[pd.Timestamp("2026-04-01 11:00:00", tz="UTC"), "lsr_ratio"] == pytest.approx(0.31)
    # Bar 12:00..13:00 (closes 13:00) -> future 13:05 snapshot MUST remain invisible -> sees 11:50 (0.31)!
    assert merged.loc[pd.Timestamp("2026-04-01 12:00:00", tz="UTC"), "lsr_ratio"] == pytest.approx(0.31)
    # Bar 13:00..14:00 (closes 14:00 >= 13:05) -> now sees 13:05 snapshot (0.62)!
    assert merged.loc[pd.Timestamp("2026-04-01 13:00:00", tz="UTC"), "lsr_ratio"] == pytest.approx(0.62)
    # Bar 2026-04-02 01:00..02:00 (closes 02:00; 02:00 - 13:05 = 12h55m > 12h staleness) -> NaN!
    assert np.isnan(merged.loc[pd.Timestamp("2026-04-02 01:00:00", tz="UTC"), "lsr_ratio"])
    # Bar 2026-04-02 00:00..01:00 (closes 01:00; 01:00 - 13:05 = 11h55m <= 12h) -> still valid (0.62)
    assert merged.loc[pd.Timestamp("2026-04-02 00:00:00", tz="UTC"), "lsr_ratio"] == pytest.approx(0.62)

    # Strict per-pair isolation + idempotent re-merge: SOL/USDT has no snapshot at 11:50, only at 15:10 UTC
    sol_ohlcv_path = data_dir / "SOL_USDT-1h.feather"
    ohlcv.to_feather(sol_ohlcv_path)
    ts_1510 = int(pd.Timestamp("2026-04-01 15:10:00", tz="UTC").timestamp())
    sol_client = _FakeCoinglassClient(
        lambda _: (
            {
                "success": True,
                "data": [{**_sample_btc_signal_row(updated_at=ts_1510, ratio=3.25, ratio_30m=4.10), "symbol": "SOLUSDT"}],
            },
            {},
        )
    )
    collect_lsr_batch_snapshot(["SOL/USDT"], lsr_dir=lsr_dir, client=sol_client, chunk_size=1)
    merge_res2 = merge_lsr_features(["BTC/USDT", "SOL/USDT"], data_dir=data_dir, lsr_dir=lsr_dir, timeframe="1h")
    assert merge_res2 == {"BTC/USDT": f"+{len(LSR_COLS)} cols", "SOL/USDT": f"+{len(LSR_COLS)} cols"}
    sol_merged = pd.read_feather(sol_ohlcv_path).set_index("date")
    # SOL at 13:00..14:00 must NOT bleed BTC's 13:05 ratio; SOL only becomes visible on 15:00..16:00 bar!
    assert np.isnan(sol_merged.loc[pd.Timestamp("2026-04-01 13:00:00", tz="UTC"), "lsr_ratio"])
    assert sol_merged.loc[pd.Timestamp("2026-04-01 15:00:00", tz="UTC"), "lsr_ratio"] == pytest.approx(3.25)
    # Backup preserved original pre-LSR schema (without LSR_COLS)
    bak_cols = set(pd.read_feather(data_dir / "BTC_USDT-1h.feather.pre_lsr.bak").columns)
    assert bak_cols.isdisjoint(LSR_COLS)


def test_fetch_filtered_lsr_ranking_pagination_etag_limit_and_noise_filters() -> None:
    with pytest.raises(ValueError, match="limit"):
        fetch_filtered_lsr_ranking(limit=51, client=_FakeCoinglassClient(lambda _: ({}, {})))
    with pytest.raises(ValueError, match="limit"):
        fetch_filtered_lsr_ranking(limit=0, client=_FakeCoinglassClient(lambda _: ({}, {})))

    pages = {
        0: {
            "success": True,
            "updated_at": 1_775_000_000,
            "has_more": True,
            "next_offset": 3,
            "data": [
                # Liquid crypto major -> KEEP
                _sample_btc_signal_row(),
                # IBKRUSDT ($22.6k total notional + equity perp oi_mcap=0) -> DROP
                {
                    **_sample_btc_signal_row(),
                    "symbol": "IBKRUSDT",
                    "long_notional": 18_100.0,
                    "short_notional": 4_500.0,
                    "long_traders": 6,
                    "short_traders": 3,
                    "oi_mcap_ratio": 0.0,
                },
                # SONYUSDT ($6.2M long, $25.5k short tiny denominator + oi_mcap=0) -> DROP
                {
                    **_sample_btc_signal_row(),
                    "symbol": "SONYUSDT",
                    "long_notional": 6_200_000.0,
                    "short_notional": 25_500.0,
                    "long_traders": 95,
                    "short_traders": 12,
                    "oi_mcap_ratio": 0.0,
                },
            ],
        },
        3: {
            "success": True,
            "updated_at": 1_775_000_000,
            "has_more": False,
            "next_offset": None,
            "data": [
                # RIVNUSDT passes notional & traders, but oi_mcap_ratio <= 0 -> DROP
                {
                    **_sample_btc_signal_row(),
                    "symbol": "RIVNUSDT",
                    "long_notional": 4_000_000.0,
                    "short_notional": 3_500_000.0,
                    "long_traders": 60,
                    "short_traders": 50,
                    "oi_mcap_ratio": 0.0,
                },
                # ETHUSDT liquid crypto major -> KEEP
                {
                    **_sample_btc_signal_row(),
                    "symbol": "ETHUSDT",
                    "long_notional": 35_000_000.0,
                    "short_notional": 28_000_000.0,
                    "long_traders": 310,
                    "short_traders": 290,
                    "oi_mcap_ratio": 0.024,
                },
            ],
        },
    }

    def _handler(call: dict[str, Any]) -> tuple[Any, dict[str, str]]:
        assert "all" not in call["params"]
        if call["if_none_match"] == 'W/"rank-v1"':
            return None, {"ETag": 'W/"rank-v1"', ":status": "304"}
        off = call["params"]["offset"]
        return pages[off], {"ETag": 'W/"rank-v1"'}

    client = _FakeCoinglassClient(_handler)
    res = fetch_filtered_lsr_ranking(mode="trader", sort="ratio", order="desc", limit=3, client=client)
    assert res["status"] == "ok"
    assert res["etag"] == 'W/"rank-v1"'
    assert res["pages_fetched"] == 2
    assert res["raw_count"] == 5
    assert res["filtered_out_count"] == 3
    assert [r["symbol"] for r in res["rows"]] == ["BTCUSDT", "ETHUSDT"]
    assert [c["params"]["offset"] for c in client.calls] == [0, 3]

    # 304 Not Modified short-circuit on matching ETag
    res_304 = fetch_filtered_lsr_ranking(limit=50, if_none_match='W/"rank-v1"', client=client)
    assert res_304["status"] == "not_modified"
    assert res_304["etag"] == 'W/"rank-v1"'
    assert res_304["pages_fetched"] == 0
    assert res_304["rows"] == []


def test_apply_lsr_crowding_filter_damping_and_fresh_cohort_exemption() -> None:
    weights = {
        "BTC/USDT": 0.40,   # Long fighting profitable whale short wall, NO fresh 30m support -> damped
        "ETH/USDT": 0.40,   # Long fighting whale short wall, BUT fresh ratio_30m >= 1.0 -> EXEMPT!
        "SOL/USDT": -0.30,  # Short aligned WITH whale short wall -> untouched
        "DOGE/USDT": -0.20, # Short fighting profitable whale long wall + ratio_30m > 1.0 -> damped
        "XRP/USDT": -0.20,  # Short fighting whale long wall, BUT fresh ratio_30m <= 1.0 -> EXEMPT!
    }
    snapshots = {
        "BTCUSDT": {
            "whale_ratio": 0.18,
            "whale_short_profit_share": 0.92,
            "whale_long_profit_share": 0.08,
            "ratio_30m": 0.72,
        },
        "ETH/USDT": {
            "whale_ratio": 0.18,
            "whale_short_profit_share": 0.92,
            "whale_long_profit_share": 0.08,
            "ratio_30m": 1.00,  # boundary >= 1.0 exempts long
        },
        "SOL": {
            "whale_ratio": 0.15,
            "whale_short_profit_share": 0.95,
            "whale_long_profit_share": 0.05,
            "ratio_30m": 0.60,
        },
        "DOGE/USDT": {
            "whale_ratio": 4.80,
            "whale_long_profit_share": 0.90,
            "whale_short_profit_share": 0.10,
            "ratio_30m": 1.45,
        },
        "XRP/USDT": {
            "whale_ratio": 4.80,
            "whale_long_profit_share": 0.90,
            "whale_short_profit_share": 0.10,
            "ratio_30m": 0.95,  # fresh 30m selling supports short -> exempt
        },
    }

    adjusted = apply_lsr_crowding_filter(weights, snapshots, damp_factor=0.5)
    assert adjusted["BTC/USDT"] == pytest.approx(0.20)
    assert adjusted["ETH/USDT"] == pytest.approx(0.40)
    assert adjusted["SOL/USDT"] == pytest.approx(-0.30)
    assert adjusted["DOGE/USDT"] == pytest.approx(-0.10)
    assert adjusted["XRP/USDT"] == pytest.approx(-0.20)
