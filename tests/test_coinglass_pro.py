"""Offline tests for the Coinglass Pro 4h downloader, its causal live merge and LSR cost-cushion fields."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agent_market.factor_lab.coinglass_history import (
    CG_CB_PREMIUM_COLS,
    CG_PRO_COLS,
    CG_RAW_COLS,
    download_coinglass_pro_history,
)
from agent_market.factor_lab.live_evaluator import enrich_pair_ohlcv_in_memory
from agent_market.factor_lab.lsr_collector import collect_lsr_batch_snapshot, parse_lsr_signal_row

H4_MS = 4 * 3_600_000
T0 = pd.Timestamp("2026-01-01T00:00:00Z")
T0_MS = int(T0.value // 1_000_000)


class _StubClient:
    def __init__(self, n_bars: int) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sleeps: list[float] = []
        self._sleep_fn = self.sleeps.append
        self.n = n_bars

    def get_json(self, path: str, params: dict[str, Any] | None = None, *, expect: str = "code_zero", **_: Any):
        assert expect == "code_zero"
        self.calls.append((path, dict(params or {})))
        ts = [T0_MS + i * H4_MS for i in range(self.n)]
        if path == "/api/coinbase-premium-index":
            return {"code": "0", "data": [{"time": t // 1000, "premium": i, "premium_rate": i / 100} for i, t in enumerate(ts)]}, {}
        fields = {
            "/api/futures/taker-buy-sell-volume/history": ("taker_buy_volume_usd", "taker_sell_volume_usd"),
            "/api/futures/top-long-short-position-ratio/history": ("top_position_long_percent", "top_position_short_percent", "top_position_long_short_ratio"),
            "/api/futures/top-long-short-account-ratio/history": ("top_account_long_short_ratio",),
            "/api/futures/global-long-short-account-ratio/history": ("global_account_long_short_ratio",),
            "/api/futures/open-interest/aggregated-history": ("open", "high", "low", "close"),
            "/api/futures/liquidation/aggregated-history": ("aggregated_long_liquidation_usd", "aggregated_short_liquidation_usd"),
            "/api/futures/orderbook/aggregated-ask-bids-history": ("aggregated_bids_usd", "aggregated_asks_usd"),
        }[path]
        return {"code": "0", "data": [{"time": t, **{f: str(100 * i + k) for k, f in enumerate(fields)}} for i, t in enumerate(ts)]}, {}


def test_download_pro_params_columns_seconds_premium_and_pacing(tmp_path: Path) -> None:
    client = _StubClient(n_bars=5)
    counts = download_coinglass_pro_history(
        ["OP/USDT"], start="2026-01-01", end="2026-01-01T16:00:00Z", out_dir=tmp_path, client=client, sleep_s=6.3,
    )
    assert counts == {"OP/USDT": 5, "coinbase_premium": 5}
    assert len(client.calls) == 8 and client.sleeps == [6.3] * 8
    params = dict(client.calls)
    assert params["/api/futures/taker-buy-sell-volume/history"]["exchange"] == "Binance"
    assert params["/api/futures/taker-buy-sell-volume/history"]["symbol"] == "OPUSDT"
    assert params["/api/futures/open-interest/aggregated-history"]["symbol"] == "OP"
    assert "exchange" not in params["/api/futures/open-interest/aggregated-history"]
    assert params["/api/futures/orderbook/aggregated-ask-bids-history"]["exchange_list"] == "Binance,OKX,Bybit"
    assert all(p["interval"] == "4h" and p["limit"] == 4500 for _, p in client.calls)

    pro = pd.read_feather(tmp_path / "OP_USDT-4h-cgpro.feather")
    assert list(pro.columns) == ["date", *CG_PRO_COLS]
    assert pro["date"].iloc[0] == T0 and pro["date"].is_monotonic_increasing
    assert pro["cg_agg_oi_close"].tolist() == pytest.approx([3, 103, 203, 303, 403])
    prem = pd.read_feather(tmp_path / "coinbase_premium-4h.feather")
    assert list(prem.columns) == ["date", *CG_CB_PREMIUM_COLS]
    assert prem["date"].tolist() == pro["date"].tolist()  # seconds were converted to ms


def _ohlcv(n: int) -> pd.DataFrame:
    dates = pd.date_range(T0, periods=n, freq="4h", tz="UTC")
    close = np.linspace(100.0, 120.0, n)
    return pd.DataFrame({"date": dates, "open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 10.0})


def test_enrich_merges_pro_columns_causally_and_ignores_missing_dir(tmp_path: Path) -> None:
    n = 12
    cg_dir, pro_dir = tmp_path / "coinglass", tmp_path / "coinglass_pro"
    cg_dir.mkdir()
    dates = pd.date_range(T0, periods=n, freq="4h", tz="UTC")
    cg = pd.DataFrame({"date": dates, **{c: np.arange(n, dtype="float64") + j for j, c in enumerate(CG_RAW_COLS[1:])}})
    cg.to_feather(cg_dir / "BTC_USDT-4h-cg.feather")

    kw = dict(timeframe="4h", feature_cfg={"features": []}, cg_dir=cg_dir, lsr_dir=tmp_path / "none", funding_dir=tmp_path / "none")
    without = enrich_pair_ohlcv_in_memory(_ohlcv(n), "BTC/USDT", **kw)
    assert not set(CG_PRO_COLS) & set(without.columns)
    assert without["cg_oi_high"].tolist() == pytest.approx(cg["cg_oi_high"].tolist())

    pro_dir.mkdir()
    pro = pd.DataFrame({"date": dates, **{c: np.arange(n, dtype="float64") * 10 + j for j, c in enumerate(CG_PRO_COLS)}})
    pro.to_feather(pro_dir / "BTC_USDT-4h-cgpro.feather")
    prem = pd.DataFrame({"date": dates, "cg_cb_premium": np.arange(n, dtype="float64"), "cg_cb_premium_rate": 0.1})
    prem.to_feather(pro_dir / "coinbase_premium-4h.feather")
    base = enrich_pair_ohlcv_in_memory(_ohlcv(n), "BTC/USDT", **kw)
    pd.testing.assert_frame_equal(base[without.columns], without)
    # Same-tf alignment: the bar opened at `date` carries the Coinglass bar opened at `date` (known at its close).
    expected = pro[CG_PRO_COLS].copy()
    taker = ["cg_taker_buy_usd", "cg_taker_sell_usd"]  # stored in base coin, priced at the bar's close
    expected[taker] = expected[taker].mul(_ohlcv(n)["close"].to_numpy(), axis=0)
    np.testing.assert_allclose(base[CG_PRO_COLS].to_numpy(), expected.to_numpy())
    assert base["cg_cb_premium"].tolist() == pytest.approx(prem["cg_cb_premium"].tolist())

    t = dates[6]
    pro.loc[pro["date"] > t, CG_PRO_COLS] *= 7.0
    prem.loc[prem["date"] > t, "cg_cb_premium"] = -999.0
    pro.to_feather(pro_dir / "BTC_USDT-4h-cgpro.feather")
    prem.to_feather(pro_dir / "coinbase_premium-4h.feather")
    altered = enrich_pair_ohlcv_in_memory(_ohlcv(n), "BTC/USDT", **kw)
    upto = base["date"] <= t
    pd.testing.assert_frame_equal(altered[upto], base[upto])
    assert not np.allclose(altered.loc[~upto, CG_PRO_COLS].to_numpy(), base.loc[~upto, CG_PRO_COLS].to_numpy())

    # Rows after the last OHLCV bar never leak in: truncating OHLCV keeps earlier rows identical.
    short = enrich_pair_ohlcv_in_memory(_ohlcv(n).iloc[:7], "BTC/USDT", **kw)
    pd.testing.assert_frame_equal(short[base.columns], altered[upto].reset_index(drop=True)[base.columns])


def test_lsr_avg_entry_fields_and_old_snapshot_still_loads(tmp_path: Path) -> None:
    row = {"symbol": "BTCUSDT", "found": True, "ratio": 1.2, "updated_at": 1_775_000_000,
           "long_avg_entry": 66264.97, "short_avg_entry": 65094.1, "whale_long_avg_entry": 66645.25, "whale_short_avg_entry": None}
    parsed = parse_lsr_signal_row(row)
    assert parsed["long_avg_entry"] == pytest.approx(66264.97)
    assert parsed["short_avg_entry"] == pytest.approx(65094.1)
    assert parsed["whale_long_avg_entry"] == pytest.approx(66645.25)
    assert np.isnan(parsed["whale_short_avg_entry"])  # null is missing, not 0

    old_row = {k: v for k, v in parse_lsr_signal_row({**row, "updated_at": 1_774_990_000}).items() if "avg_entry" not in k}
    pd.DataFrame([old_row]).to_feather(tmp_path / "BTC_USDT-lsr.feather")
    client = type("C", (), {"get_json": lambda self, *a, **k: ({"success": True, "data": [row]}, {})})()
    collect_lsr_batch_snapshot("BTC/USDT", lsr_dir=tmp_path, client=client)
    out = pd.read_feather(tmp_path / "BTC_USDT-lsr.feather")
    assert len(out) == 2 and out["date"].is_monotonic_increasing
    assert np.isnan(out["long_avg_entry"].iloc[0]) and out["long_avg_entry"].iloc[1] == pytest.approx(66264.97)
