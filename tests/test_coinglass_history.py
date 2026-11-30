"""Offline unit tests for CoinglassClient, history downloader, and zero-lookahead merger."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from agent_market.factor_lab.coinglass_client import (
    DEFAULT_COINGLASS_BASE_URL,
    CoinglassClient,
    CoinglassPermissionError,
    redact_secrets,
)
from agent_market.factor_lab.coinglass_history import (
    CG_COLS,
    CG_MTF4H_COLS,
    CG_RAW_COLS,
    download_coinglass_history,
    merge_coinglass_features,
    restore_coinglass_backup,
)
from agent_market.factor_lab.mining import _eval_factor_by_pair
from agent_market.freqai.expression_engine import safe_eval_expression


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        *,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.headers = headers or {}
        self.text = text

    def json(self) -> Any:
        if isinstance(self._json_data, Exception):
            raise self._json_data
        return self._json_data


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append({"url": url, **kwargs})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_client_enforces_https_headers_and_dotenv_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COINGLASS_API_KEY", raising=False)
    monkeypatch.delenv("COINGLASS_BASE_URL", raising=False)

    empty_env = tmp_path / "missing.env"
    with pytest.raises(RuntimeError, match="Missing COINGLASS_API_KEY"):
        CoinglassClient(env_path=empty_env)

    with pytest.raises(ValueError, match="https://"):
        CoinglassClient(api_key="test_placeholder_key", base_url="http://vip2.coinglass.site")

    dotenv_file = tmp_path / ".env"
    fake_key = "cg_FAKE_UNITTEST_KEY_123456"
    dotenv_file.write_text(
        f'export COINGLASS_API_KEY="{fake_key}"\nCOINGLASS_BASE_URL=https://vip2.coinglass.site/\n',
        encoding="utf-8",
    )

    sess = _FakeSession([
        _FakeResponse(200, {"code": "0", "data": {"plan": "standard", "used": 12}}, headers={"ETag": '"v1"'}),
    ])
    client = CoinglassClient(session=sess, env_path=dotenv_file)
    assert client.base_url == DEFAULT_COINGLASS_BASE_URL
    assert fake_key not in repr(client)

    acct = client.account_status()
    assert acct == {"plan": "standard", "used": 12}
    assert len(sess.calls) == 1
    call = sess.calls[0]
    assert call["url"] == "https://vip2.coinglass.site/api/gateway/account"
    assert fake_key not in call["url"]
    assert call["params"] is None
    assert call["headers"]["X-API-Key"] == fake_key
    assert "CG-API-KEY" not in call["headers"]
    assert call["headers"]["Accept"] == "application/json"
    assert call["headers"]["Accept-Encoding"] == "gzip"
    assert call["allow_redirects"] is False
    assert call["verify"] is True

    with pytest.raises(ValueError, match="cross-host|non-HTTPS"):
        client.get_json("https://evil.example.com/api/gateway/account")


def test_client_permission_40300_retries_304_expect_modes_and_redaction() -> None:
    fake_key = "cg_FAKE_UNITTEST_KEY_999999"
    other_token = "cg_FAKE_OTHER_TOKEN_ABCDEF12"
    sleeps: list[float] = []

    sess = _FakeSession([
        # 1) HTTP 200 with int code 40300 -> CoinglassPermissionError
        _FakeResponse(200, {"code": 40300, "msg": "upgrade plan"}),
        # 2) 429 Retry-After clamped to 0.05 -> 429 clamped to 30.0 -> 200 success_true
        _FakeResponse(429, {"msg": "rate limit"}, headers={"Retry-After": "0.001"}),
        _FakeResponse(429, None, headers={"Retry-After": "999"}, text="gateway busy"),
        _FakeResponse(200, {"success": True, "items": [1, 2]}),
        # 3) 304 Not Modified with If-None-Match
        _FakeResponse(304, None, headers={"ETag": '"abc"'}),
        # 4) any_json accepting list
        _FakeResponse(200, [{"symbol": "BTCUSDT"}]),
        # 5) 401 must NOT retry and must redact secrets
        _FakeResponse(401, None, text=f"unauthorized key={fake_key} leak={other_token}"),
        # 6) network exception must redact secrets
        RuntimeError(f"proxy error for {fake_key} and {other_token}"),
    ])
    client = CoinglassClient(api_key=fake_key, session=sess, max_retries=2, sleep_fn=sleeps.append)

    with pytest.raises(CoinglassPermissionError, match="40300"):
        client.get_json("/api/futures/liquidation/history")

    payload, _ = client.get_json("/api/lsr/top", expect="success_true")
    assert payload == {"success": True, "items": [1, 2]}
    assert sleeps == [0.05, 30.0]

    not_mod, hdrs = client.get_json("/api/lsr/top", expect="any_json", if_none_match='"abc"')
    assert not_mod is None
    assert hdrs["etag"] == '"abc"'
    assert sess.calls[4]["headers"]["If-None-Match"] == '"abc"'

    arr, _ = client.get_json("/api/lsr/list", expect="any_json")
    assert arr == [{"symbol": "BTCUSDT"}]

    calls_before_401 = len(sess.calls)
    with pytest.raises(RuntimeError) as exc_401:
        client.get_json("/api/gateway/account")
    assert len(sess.calls) == calls_before_401 + 1  # zero retries on 401
    assert fake_key not in str(exc_401.value)
    assert other_token not in str(exc_401.value)
    assert "[REDACTED]" in str(exc_401.value)

    with pytest.raises(RuntimeError) as exc_net:
        client.get_json("/api/gateway/account")
    assert fake_key not in str(exc_net.value)
    assert other_token not in str(exc_net.value)
    assert redact_secrets(f"token={other_token}") == "token=[REDACTED]"


class _StubHistoryClient:
    def __init__(self, dataset: dict[str, list[dict[str, Any]]]) -> None:
        self.dataset = dataset
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._sleep_fn = lambda _s: None

    def get_json(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        expect: str = "code_zero",
        if_none_match: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        assert expect == "code_zero"
        p = dict(params or {})
        self.calls.append((path, p))
        rows = list(self.dataset.get(path, []))
        if "start_time" in p:
            rows = [r for r in rows if int(r["time"]) >= int(p["start_time"])]
        if "end_time" in p:
            rows = [r for r in rows if int(r["time"]) <= int(p["end_time"])]
        rows = rows[: int(p.get("limit", 1000))]
        return {"code": "0", "data": rows}, {}


def test_download_coinglass_history_pagination_and_incremental_dedupe(tmp_path: Path) -> None:
    t0 = int(pd.Timestamp("2026-01-01T00:00:00Z").value // 1_000_000)
    h_ms = 3_600_000
    ts = [t0 + i * h_ms for i in range(4)]

    batch1 = _StubHistoryClient({
        "/api/futures/open-interest/history": [
            {"time": ts[i], "open": f"{1000 + i * 10}.5", "high": "1100.0", "low": "990.0", "close": f"{1005 + i * 10}.25"}
            for i in range(3)
        ],
        "/api/futures/funding-rate/history": [
            {"time": ts[i], "open": "0.0040", "high": "0.0050", "low": "0.0030", "close": f"0.004{i}"}
            for i in range(3)
        ],
        "/api/futures/liquidation/history": [
            {"time": ts[i], "long_liquidation_usd": f"{100 * (i + 1)}.2", "short_liquidation_usd": f"{50 * (i + 1)}.1"}
            for i in range(3)
        ],
    })
    counts1 = download_coinglass_history(
        ["BTC/USDT"],
        timeframe="1h",
        exchange="Binance",
        start="2026-01-01T00:00:00Z",
        end="2026-01-01T02:00:00Z",
        cg_dir=tmp_path,
        client=batch1,
        limit=2,
        sleep_s=0.0,
    )
    assert counts1 == {"BTC/USDT": 3}
    assert all(call[1]["symbol"] == "BTCUSDT" for call in batch1.calls)
    assert all("start_time" in call[1] and "end_time" in call[1] for call in batch1.calls)
    # limit=2 over 3 hourly bars requires 2 paginated windows per endpoint (6 calls total)
    assert len(batch1.calls) == 6

    out_file = tmp_path / "BTC_USDT-1h-cg.feather"
    df1 = pd.read_feather(out_file)
    assert list(df1.columns) == CG_RAW_COLS
    assert len(df1) == 3
    assert df1["cg_oi_close"].tolist() == pytest.approx([1005.25, 1015.25, 1025.25])

    # Incremental second run updates bar ts[2] and appends bar ts[3]; preserves ts[0..1].
    batch2 = _StubHistoryClient({
        "/api/futures/open-interest/history": [
            {"time": ts[2], "open": "1020.5", "high": "1120.0", "low": "990.0", "close": "9999.00"},
            {"time": ts[3], "open": "1030.5", "high": "1130.0", "low": "995.0", "close": "1035.25"},
        ],
        "/api/futures/funding-rate/history": [
            {"time": ts[2], "open": "0.0040", "high": "0.0050", "low": "0.0030", "close": "0.0099"},
            {"time": ts[3], "open": "0.0040", "high": "0.0050", "low": "0.0030", "close": "0.0043"},
        ],
        "/api/futures/liquidation/history": [
            {"time": ts[2], "long_liquidation_usd": "777.0", "short_liquidation_usd": "111.0"},
            {"time": ts[3], "long_liquidation_usd": "400.2", "short_liquidation_usd": "200.1"},
        ],
    })
    counts2 = download_coinglass_history(
        "BTC/USDT",
        timeframe="1h",
        start="2026-01-01T00:00:00Z",
        end="2026-01-01T03:00:00Z",
        cg_dir=tmp_path,
        client=batch2,
        limit=10,
        sleep_s=0.0,
    )
    assert counts2 == {"BTC/USDT": 4}
    df2 = pd.read_feather(out_file)
    assert len(df2) == 4
    assert df2["date"].is_monotonic_increasing
    assert df2["cg_oi_close"].tolist() == pytest.approx([1005.25, 1015.25, 9999.0, 1035.25])
    assert df2["cg_liq_long_usd"].iloc[2] == pytest.approx(777.0)


def test_merge_coinglass_features_strict_mtf4h_causality_and_factor_eval(tmp_path: Path) -> None:
    ohlcv_dir = tmp_path / "ohlcv"
    cg_dir = tmp_path / "cg"
    ohlcv_dir.mkdir()
    cg_dir.mkdir()

    dates_1h = pd.date_range("2026-01-01T00:00:00Z", periods=16, freq="1h", tz="UTC")
    for pair_idx, sanitized in enumerate(("BTC_USDT", "ETH_USDT")):
        base_px = 50_000.0 if pair_idx == 0 else 3_000.0
        closes = base_px + np.arange(16, dtype=float) * (100.0 if pair_idx == 0 else -15.0)
        ohlcv = pd.DataFrame({
            "date": dates_1h,
            "open": closes - 10.0,
            "high": closes + 20.0,
            "low": closes - 20.0,
            "close": closes,
            "volume": 1000.0 + np.arange(16, dtype=float) * 25.0,
        })
        ohlcv.to_feather(ohlcv_dir / f"{sanitized}-1h.feather")

        # Include one extra future 1h CG bar at 16:00 UTC (> max OHLCV 15:00) that must be dropped.
        dates_cg1 = pd.date_range("2026-01-01T00:00:00Z", periods=17, freq="1h", tz="UTC")
        oi_vals = (1_000_000.0 * (pair_idx + 1)) + np.arange(17, dtype=float) * 20_000.0
        oi_vals[-1] = 999_999_999.0  # future unclosed bar trap
        cg1 = pd.DataFrame({
            "date": dates_cg1,
            "cg_oi_open": oi_vals,
            "cg_oi_high": oi_vals * 1.01,
            "cg_oi_low": oi_vals * 0.99,
            "cg_oi_close": oi_vals,
            "cg_funding_open": 0.005,
            "cg_funding_high": 0.006,
            "cg_funding_low": 0.004,
            "cg_funding_close": 0.005 + np.arange(17, dtype=float) * 0.0002,
            "cg_liq_long_usd": 10_000.0 + np.arange(17, dtype=float) * 500.0,
            "cg_liq_short_usd": 8_000.0 + np.arange(17, dtype=float) * 200.0,
        })
        cg1.to_feather(cg_dir / f"{sanitized}-1h-cg.feather")

        # 4h CG bars at 00:00, 04:00, 08:00 (MASSIVE SPIKE closing at 12:00), and 12:00 (closes at 16:00 -> unclosed!)
        dates_cg4 = pd.to_datetime([
            "2026-01-01T00:00:00Z",
            "2026-01-01T04:00:00Z",
            "2026-01-01T08:00:00Z",
            "2026-01-01T12:00:00Z",
        ], utc=True)
        cg4 = pd.DataFrame({
            "date": dates_cg4,
            "cg_oi_open": [1_000_000.0, 1_010_000.0, 1_020_000.0, 800_000.0],
            "cg_oi_high": [1_010_000.0, 1_020_000.0, 1_020_000.0, 850_000.0],
            "cg_oi_low": [990_000.0, 1_000_000.0, 790_000.0, 790_000.0],
            "cg_oi_close": [1_000_000.0, 1_010_000.0, 808_000.0, 50_000.0],
            "cg_funding_open": [0.001, 0.002, 0.002, -0.020],
            "cg_funding_high": [0.002, 0.003, 0.003, 0.999],
            "cg_funding_low": [0.001, 0.001, -0.030, -0.020],
            "cg_funding_close": [0.001, 0.002, -0.025, 0.999],
            "cg_liq_long_usd": [100.0, 100.0, 50_000_000.0, 0.0],
            "cg_liq_short_usd": [100.0, 100.0, 0.0, 99_000_000.0],
        })
        cg4.to_feather(cg_dir / f"{sanitized}-4h-cg.feather")

    res = merge_coinglass_features(pairs="auto", data_dir=ohlcv_dir, cg_dir=cg_dir, timeframe="1h")
    assert res == {"BTC/USDT": f"+{len(CG_COLS) + len(CG_MTF4H_COLS)} cols", "ETH/USDT": f"+{len(CG_COLS) + len(CG_MTF4H_COLS)} cols"}

    btc = pd.read_feather(ohlcv_dir / "BTC_USDT-1h.feather")
    eth = pd.read_feather(ohlcv_dir / "ETH_USDT-1h.feather")
    for col in (*CG_COLS, *CG_MTF4H_COLS):
        assert col in btc.columns
        assert not np.isinf(btc[col].to_numpy(dtype=float)).any()

    # Future 16:00 1h bar must never leak into 15:00
    assert btc["cg_oi_usd"].max() < 2_000_000.0
    # Per-pair isolation: ETH row 0 must have NaN cg_oi_chg_1 (never shifted from BTC row 15!)
    assert np.isnan(eth.loc[0, "cg_oi_chg_1"])
    assert np.isnan(eth.loc[3, "cg_oi_chg_4"])

    # STRICT 4h -> 1h CAUSALITY CHECK:
    # 00:00..03:00: no closed 4h bar yet -> NaN
    assert btc.loc[0:3, "cg4h_liq_imbalance"].isna().all()
    # 08:00, 09:00, 10:00, 11:00: ONLY see 04:00..08:00 calm bar (imbalance == 0.0, funding == 0.002), NOT 08:00 spike!
    by_hour = btc.set_index("date")
    for hr in ("08:00", "09:00", "10:00", "11:00"):
        ts_h = pd.Timestamp(f"2026-01-01T{hr}:00Z")
        assert by_hour.loc[ts_h, "cg4h_liq_imbalance"] == pytest.approx(0.0)
        assert by_hour.loc[ts_h, "cg4h_funding_close"] == pytest.approx(0.002)

    # Starting at 12:00 UTC (when 08:00..12:00 4h bar closes), the spike BECOMES visible!
    # And 12:00..16:00 unclosed 4h bar (funding 0.999, short spike -1.0) does NOT leak onto 12:00..15:00!
    expected_spike_imb = 50_000_000.0 / 50_000_001.0
    for hr in ("12:00", "13:00", "14:00", "15:00"):
        ts_h = pd.Timestamp(f"2026-01-01T{hr}:00Z")
        assert by_hour.loc[ts_h, "cg4h_liq_imbalance"] == pytest.approx(expected_spike_imb)
        assert by_hour.loc[ts_h, "cg4h_funding_close"] == pytest.approx(-0.025)
        assert by_hour.loc[ts_h, "cg4h_oi_chg_1"] == pytest.approx((808_000.0 - 1_010_000.0) / 1_010_000.0)

    # Factor expression evaluation via expression engine & multi-pair _eval_factor_by_pair
    btc["__pair__"] = "BTC/USDT"
    eth["__pair__"] = "ETH/USDT"
    big = pd.concat([btc, eth], ignore_index=True)
    expr = "cg_liq_imbalance * -cg_oi_chg_4"
    factor_vals = _eval_factor_by_pair(big, expr)
    direct_btc = safe_eval_expression(expr, btc)
    assert len(factor_vals) == len(big)
    assert not np.isinf(factor_vals.to_numpy(dtype=float)).any()
    assert factor_vals.iloc[4:16].notna().all()
    np.testing.assert_allclose(factor_vals.iloc[4:16].to_numpy(), direct_btc.iloc[4:16].to_numpy())

    # Backup idempotency & restore helper
    bak_path = ohlcv_dir / "BTC_USDT-1h.feather.pre_cg.bak"
    assert bak_path.exists()
    merge_coinglass_features(pairs=["BTC/USDT"], data_dir=ohlcv_dir, cg_dir=cg_dir, timeframe="1h")
    assert all(c not in pd.read_feather(bak_path).columns for c in CG_COLS)

    restored = restore_coinglass_backup(pairs=["BTC/USDT"], data_dir=ohlcv_dir, timeframe="1h")
    assert restored == {"BTC/USDT": "restored"}
    restored_df = pd.read_feather(ohlcv_dir / "BTC_USDT-1h.feather")
    assert all(c not in restored_df.columns for c in (*CG_COLS, *CG_MTF4H_COLS))
