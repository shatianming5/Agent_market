"""Offline tests for the FMZ altcoin basket port (FMZ 554997): pack builder, source build, raw pull, FMZ client,
integrity check and metrics. No network: HTTP is mocked and no real credential is read.

The byte-identity checks need the original raw folders and sources, which are not in the repository. They look
under $FMZ_BASKET_HANDOFF_DIR (default: <repo>/handoff) and skip when the files are not there.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import urllib.error
import zlib
from pathlib import Path

import pytest

from agent_market.factor_lab.cli.parser import build_parser
from agent_market.factor_lab.fmz_basket import backtest, pack, raw_pull

H4 = 14_400_000
T0 = 1_788_220_800_000  # 2026-09-01T00:00:00Z
HANDOFF = Path(os.environ.get("FMZ_BASKET_HANDOFF_DIR") or Path(__file__).resolve().parents[1] / "handoff")
ORIGINAL_PACK_SHA256 = "852abca4cf1d3c006be63e4a6f6ed974e914b74a6f24a2706950a536e4dde404"
FMZ_SAVED_SOURCE_SHA256 = "069b64286cb3f9568768549f01db1266167681fed475b6a6312e2c6814da7f22"
STRATEGY_FILE_SHA256 = "bd326c6f891585f79c462aeac6d54fdca6e8f38e0237fd713dc522e2ac62c4d7"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root: Path, folder: str, name: str, data) -> None:
    (root / folder).mkdir(parents=True, exist_ok=True)
    (root / folder / name).write_text(json.dumps({"code": "0", "data": data}))


def _px(n: int, traded: int | None = None) -> list[dict]:
    return [{"time": T0 + i * H4, "open": 100.0, "high": 110.0, "low": 90.0, "close": 100.0,
             "volume_usd": 1000.0 if (traded is None or i < traded) else 0.0} for i in range(n)]


def _oi(n: int, step_at: int | None = None, after: float = 1000.0) -> list[dict]:
    return [{"time": T0 + i * H4, "close": after if (step_at is not None and i >= step_at) else 1000.0} for i in range(n)]


@pytest.fixture()
def raw_root(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    # AAA: open interest +20% from bar 20 with negative funding -> long entries
    _write(root, "raw_bt", "px_AAA.json", _px(30))
    _write(root, "cg_v7", "oi_AAA.json", [])  # empty file: the next folder is read
    _write(root, "raw_bt", "oi_AAA.json", _oi(30, 20, 1200.0))
    _write(root, "raw_bt", "fu_AAA.json", [{"time": T0, "close": -0.01}])
    # BBB: open interest -5% at bar 20, only in the folder that is read first
    _write(root, "raw_bt", "px_BBB.json", _px(30))
    _write(root, "cg_extra", "oi_BBB.json", _oi(30, 20, 950.0))
    _write(root, "raw_bt", "oi_BBB.json", _oi(30))
    # DEAD: stops trading after bar 19, exchange delivery date is later
    _write(root, "cg_delisted", "px_DEAD.json", _px(25, traded=20))
    _write(root, "cg_delisted", "oi_DEAD.json", _oi(25))
    # FEW: under 15 bars -> listed in meta, no series
    _write(root, "cg_mainboard", "px_FEW.json", _px(10))
    _write(root, "cg_mainboard", "oi_FEW.json", _oi(10))
    _write(root, "raw_bt", "px_币安.json", _px(30))  # non-ASCII symbols are not in the basket
    _write(root, "cg_v7", "cb_premium.json", [{"time": T0 // 1000, "premium_rate": 0.08}])
    (root / "bn_www_exinfo.json").write_text(json.dumps({"symbols": [
        {"baseAsset": "AAA", "quoteAsset": "USDT", "contractType": "PERPETUAL", "underlyingType": "COIN", "status": "TRADING",
         "deliveryDate": 4133404800000, "onboardDate": 1700000000000, "underlyingSubType": ["AI"]},
        {"baseAsset": "DEAD", "quoteAsset": "USDT", "contractType": "PERPETUAL", "underlyingType": "COIN", "status": "SETTLING",
         "deliveryDate": T0 + 40 * H4, "onboardDate": 1700000000000, "underlyingSubType": ["Meme", "Alpha"]},
        {"baseAsset": "AAA", "quoteAsset": "USDC", "contractType": "PERPETUAL", "underlyingType": "COIN", "status": "TRADING"},
    ]}))
    return root


def _unpack(pack_b64: str) -> dict:
    return json.loads(zlib.decompress(base64.b64decode(pack_b64)))


def test_build_pack_from_synthetic_raw_folders(raw_root: Path) -> None:
    pack_b64, counts = pack.build_pack(raw_root, raw_root / "bn_www_exinfo.json", T0 // 1000)
    payload = _unpack(pack_b64)

    assert counts == {"coins": 4, "tradable": 4, "delisted": 1, "long_bars": 10, "short_bars": 0}
    assert payload["meta"] == {
        "AAA": [1, 0, 1700000000, "AI", 0],
        "BBB": [1, 0, 0, "Other", 0],  # not in exchangeInfo
        "DEAD": [1, 1, 1700000000, "Meme", (T0 + 20 * H4) // 1000],  # delivery clamped to the last traded bar's close
        "FEW": [1, 0, 0, "Other", 0],
    }
    assert payload["mac"] == [[(T0 + H4) // 1000, 1820]]  # 0.28 * 0.65: Coinbase premium only
    # every value is stamped with the time its 4h bar closes
    assert payload["b4"] == {"BBB": [[(T0 + 21 * H4) // 1000, -500, 0, 0, 0]]}
    assert payload["sent"] == {}
    assert list(payload["lent"]) == ["AAA"]
    assert payload["lent"]["AAA"][0] == [(T0 + 21 * H4) // 1000, 3, 2, 2000, 2000, 2000, 2000, 500, 500, 99900, 99900, 0,
                                         -1, -1, -1, -100, 0, 400, 0, 1, 6, 0]
    assert pack.build_pack(raw_root, raw_root / "bn_www_exinfo.json", T0 // 1000)[0] == pack_b64


def test_exinfo_meta_drops_coin_delisted_before_window(raw_root: Path) -> None:
    meta = pack.load_exinfo_meta(raw_root / "bn_www_exinfo.json", (T0 + 41 * H4) // 1000)
    assert meta["DEAD"]["pure_coin"] == 0 and meta["DEAD"]["delivery_sec"] == (T0 + 40 * H4) // 1000
    assert meta["AAA"] == {"pure_coin": 1, "is_alpha": 0, "onboard_sec": 1700000000, "sector": "AI", "delivery_sec": 0}


def test_strategy_file_is_unchanged() -> None:
    # byte-exact on purpose: with the original pack this file must give the source saved on FMZ
    assert _sha256(pack.STRATEGY_FILE.read_bytes()) == STRATEGY_FILE_SHA256


def test_build_source_injects_pack_and_parameters() -> None:
    plain = pack.build_source("PACKDATA")
    assert plain.endswith('BT_CG_V8_B64 = "PACKDATA"\n') and pack.PACK_PLACEHOLDER not in plain
    assert "FMZ_BT_DATA_END = {" in plain

    params = {"min_long_score": 0.63, "enable_longs": True, "cg_api_key": ""}
    built = pack.build_source("PACKDATA", params)
    header = pack.PARAM_ANCHOR + "\nmin_long_score = 0.63\nenable_longs = True\ncg_api_key = ''\n"
    assert header in built
    assert built.replace(header, pack.PARAM_ANCHOR + "\n") == plain
    compile(built, "strategy_with_pack.py", "exec")


def test_check_integrity() -> None:
    end_sec = T0 // 1000 + 86400
    full = [[T0 + i * H4, float(i)] for i in range(7)]  # one point every 4h up to the end
    assert backtest.check_integrity(full, ["ok"], end_sec) == {"valid": True, "max_gap_h": 4.0, "last_pt": end_sec, "eof_logs": []}
    # stopped early: only the closing point lands at the end, so the gap shows it
    early = full[:3] + [full[-1]]
    assert backtest.check_integrity(early, [], end_sec)["valid"] is False
    assert backtest.check_integrity(early, [], end_sec)["max_gap_h"] == 16.0
    assert backtest.check_integrity(full[:-1], [], end_sec)["valid"] is False  # last point 4h before the end
    eof = backtest.check_integrity(full, ["x", "BT_EOF_IN _safe_ticker"], end_sec)
    assert eof["valid"] is False and eof["eof_logs"] == ["BT_EOF_IN _safe_ticker"]
    assert backtest.check_integrity([], [], end_sec)["valid"] is False


def test_smoothness_metrics_on_known_curves() -> None:
    day = 86_400_000
    steady = backtest.compute_smoothness_metrics([[T0 + i * day, 100.0 * i] for i in range(11)])
    assert steady["net_pnl"] == 1000.0 and steady["tot_ret_pct"] == 10.0
    assert steady["mdd_usd"] == 0.0 and steady["max_underwater_days"] == 0
    assert steady["top3_day_conc_pct"] == 30.0 and steady["top5_day_conc_pct"] == 50.0
    assert steady["r2_log_equity"] > 0.99 and steady["weekly_win_rate_pct"] == 100.0

    dip = backtest.compute_smoothness_metrics([[T0 + i * day, v] for i, v in enumerate([0, 500, 400, 200, 300, 600])])
    assert dip["net_pnl"] == 600.0 and dip["mdd_usd"] == 300.0
    assert dip["mdd_pct"] == round(300.0 / 10500.0 * 100.0, 2)
    assert dip["max_underwater_days"] == 3
    assert dip["worst_dd_window"] == "2026-09-02 00:00 -> 2026-09-04 00:00 ($10500 -> $10200)"
    assert backtest.compute_smoothness_metrics([[T0, 0.0]]) == {}


def test_daily_spread() -> None:
    begin = T0 // 1000
    hour = 3_600_000
    # day 0: +100, day 1: -50, day 2: no point, day 3: +200 (the closing point at the window end counts for day 3)
    pts = [[T0 + 2 * hour, 30.0], [T0 + 20 * hour, 100.0], [T0 + 30 * hour, 50.0], [T0 + 80 * hour, 120.0], [T0 + 96 * hour, 250.0]]
    assert backtest.compute_daily_spread(pts, begin, begin + 4 * 86400) == {
        "days": 4, "net": 250.0, "days_up": 2, "days_down": 1, "days_flat": 1,
        "mean_per_day": 62.5, "median_per_day": 50.0, "stdev_per_day": 96.01,
        "top3_days_sum": 300.0, "top3_days_share_pct": 120.0, "net_without_top3_days": -50.0, "days_for_80pct_of_gains": 2,
        "first_half_net": 50.0, "second_half_net": 200.0, "weeks_up": 1, "weeks": 1, "worst_week": 250.0,
    }


class _Reply:
    def __init__(self, text: str) -> None:
        self._text = text

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self) -> bytes:
        return self._text.encode()


def _rpc(payload, is_error: bool = False) -> str:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": text}], "isError": is_error}})


def test_parse_reply_sse_plain_and_errors() -> None:
    assert backtest.parse_reply("event: message\ndata: " + _rpc({"task_id": "t1"}) + "\n\n") == {"task_id": "t1"}
    assert backtest.parse_reply(_rpc("stopped")) == "stopped"
    with pytest.raises(RuntimeError, match="tool error: no such task"):
        backtest.parse_reply(_rpc("no such task", is_error=True))
    with pytest.raises(RuntimeError, match="MCP error"):
        backtest.parse_reply(json.dumps({"jsonrpc": "2.0", "id": 1, "error": {"code": -32600, "message": "bad"}}))


def test_call_tool_sends_bearer_and_keeps_credentials_out_of_errors(tmp_path: Path, monkeypatch) -> None:
    key_file = tmp_path / "mcp.json"
    key_file.write_text(json.dumps({"mcp_url": "https://fmz.invalid/mcp?access=FAKE-ACCESS", "secret_key": "FAKE-SECRET"}))
    monkeypatch.setattr(backtest, "KEY_FILE", key_file)
    slept, seen = [], []
    monkeypatch.setattr(backtest.time, "sleep", slept.append)
    replies = [urllib.error.HTTPError("https://fmz.invalid/mcp?access=FAKE-ACCESS", 429, "busy", {"Retry-After": "7"}, io.BytesIO()),
               _Reply("data: " + _rpc({"backtests": []}))]

    def fake_urlopen(req, timeout):
        seen.append(req)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(backtest.urllib.request, "urlopen", fake_urlopen)
    assert backtest.call_tool("list_backtests", {}) == {"backtests": []}
    assert slept == [7] and len(seen) == 2  # one retry after the 429, waiting what the server asked
    assert seen[0].full_url == "https://fmz.invalid/mcp?access=FAKE-ACCESS"
    assert seen[0].get_header("Authorization") == "Bearer FAKE-SECRET"
    assert json.loads(seen[0].data) == {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                        "params": {"name": "list_backtests", "arguments": {}}}

    replies.append(urllib.error.HTTPError("https://fmz.invalid/mcp?access=FAKE-ACCESS", 500, "boom", {}, io.BytesIO()))
    with pytest.raises(RuntimeError) as err:
        backtest.call_tool("run_backtest", {"source": "x"})
    assert str(err.value) == "HTTP 500 on run_backtest"
    assert err.value.__cause__ is None and err.value.__suppress_context__  # the HTTPError carries the URL


class _FakeFmz:
    """Stands in for call_tool: the slot is busy once, the backtest takes two polls."""

    def __init__(self, end_sec: int, fail_poll: bool = False) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.busy = [{"backtests": [{"task_id": "other"}]}, {"backtests": []}]
        self.polls = [{"status": "running"}, {"status": "done", "profit": 12.5, "max_drawdown": 3.0, "orders": 4, "errors": 0}]
        self.fail_poll = fail_poll
        self.end_ms = end_sec * 1000

    def __call__(self, name: str, arguments: dict):
        self.calls.append((name, dict(arguments)))
        if name == "list_backtests":
            return self.busy.pop(0)
        if name == "run_backtest":
            return {"task_id": "t-1"}
        if name == "stop_backtest":
            return "stopped"
        if arguments["detail"] == "logs":
            if self.fail_poll:
                raise RuntimeError("HTTP 500 on get_backtest")
            return self.polls.pop(0)
        pts = [[self.end_ms - (6 - i) * H4, float(i)] for i in range(7)]
        logs = [[0, 0, 0, 0, 0, 0, 0, "DELIST_SETTLE DEAD"], [0, 0, 0, 0, 0, 0, 0, 'FINAL_STATS={"n":1}'], [0, 0]]
        return {"result": {"ProfitLogs": list(reversed(pts)), "RuntimeLogs": logs}}


def test_run_group_waits_for_the_slot_and_frees_it() -> None:
    begin, end = "2026-09-01T00:00:00Z", "2026-09-02T00:00:00Z"
    fmz, slept = _FakeFmz(backtest.iso_to_sec(end)), []
    rec = backtest.run_group("PACKDATA", "strict", begin, end, call=fmz, sleep=slept.append)

    names = [n for n, _ in fmz.calls]
    assert names == ["list_backtests", "list_backtests", "run_backtest", "get_backtest", "get_backtest", "get_backtest", "stop_backtest"]
    assert slept == [backtest.SLOT_POLL_SEC]
    request = fmz.calls[2][1]
    assert (request["begin"], request["end"], request["period"], request["slippage"], request["args"]) == (begin, end, "15m", 2, {})
    assert request["exchanges"] == [{"exchange": "Futures_Binance", "pair": "BTC_USDT", "balance": 10000,
                                     "fee_maker": 0.02, "fee_taker": 0.045}]
    assert "\nmin_long_score = 0.63\n" in request["source"] and "\nrisk_per_trade = 0.0136\n" in request["source"]
    assert request["source"].endswith('BT_CG_V8_B64 = "PACKDATA"\n')
    assert fmz.calls[-1][1] == {"task_id": "t-1"}
    assert rec["group"] == "strict" and rec["task_id"] == "t-1" and rec["profit"] == 12.5 and rec["orders"] == 4
    assert rec["integrity"]["valid"] is True
    assert rec["final_stats"] == 'FINAL_STATS={"n":1}' and rec["delist_settles"] == ["DELIST_SETTLE DEAD"]
    assert [p[1] for p in rec["curve_pts"]] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # sorted by time
    assert rec["smoothness"]["net_pnl"] == 6.0 and rec["daily_spread"]["net"] == 6.0


def test_run_group_frees_the_slot_when_polling_fails() -> None:
    fmz = _FakeFmz(0, fail_poll=True)
    with pytest.raises(RuntimeError, match="HTTP 500 on get_backtest"):
        backtest.run_group("PACKDATA", "std", "2026-09-01T00:00:00Z", "2026-09-02T00:00:00Z", call=fmz, sleep=lambda s: None)
    assert fmz.calls[-1] == ("stop_backtest", {"task_id": "t-1"})


def test_groups_are_the_four_group_protocol() -> None:
    assert list(backtest.GROUPS) == ["std", "stress", "strict", "loose"]
    assert backtest.GROUPS["stress"] == ({}, 0.06, 6)
    for over, _, _ in backtest.GROUPS.values():
        assert set(over) <= set(backtest.DEFAULT_PARAMS)
    assert backtest.iso_to_sec(backtest.IN_SAMPLE_END) == 1795982400


class _FakeCoinglass:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict | None]] = []

    def get_json(self, path: str, params: dict | None = None):
        self.calls.append((path, params))
        if path.endswith("fear-greed-history"):
            return {"code": "0", "data": {"time_list": list(range(10)), "data_list": [50] * 10}}, {}
        if params.get("symbol") == "GONE":
            return {"code": "0", "data": []}, {}
        # one row at the chunk start and one before the window, which must be dropped
        bar = {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}
        return {"code": "0", "data": [{"time": params["start_time"], **bar}, {"time": T0 - H4, **bar}]}, {}

    def redact_secrets(self, text: str) -> str:
        return text


def test_pull_raw_mirrors_the_reference_root(tmp_path: Path, monkeypatch) -> None:
    like, out = tmp_path / "like", tmp_path / "out"
    for folder, name in [("raw_bt", "px_AAA.json"), ("cg_v7", "oi_AAA.json"), ("cg_v7", "fu_AAA.json"), ("cg_v7", "oi_GONE.json"),
                         ("cg_v7", "fear_greed.json"), ("cg_v7", "px_币安.json")]:
        _write(like, folder, name, [])
    start, end = T0, T0 + 1500 * H4  # 1500 4h bars: two Coinglass requests of at most 1200 bars
    monkeypatch.setattr(raw_pull, "fetch_binance_px", lambda sym, s, e: [{"time": s, "open": 1.0, "high": 1.0, "low": 1.0,
                                                                         "close": 1.0, "volume_usd": 5.0}])
    assert raw_pull.pull_raw(like, out, start, end, dry_run=True)["tasks"] == 5 and not out.exists()

    client, slept = _FakeCoinglass(), []
    stat = raw_pull.pull_raw(like, out, start, end, client=client, sleep=slept.append)
    assert (stat["ok"], stat["cached"], stat["empty"], stat["failed"]) == (4, 0, 1, 0)
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.json")) == [
        "cg_v7/fear_greed.json", "cg_v7/fu_AAA.json", "cg_v7/oi_AAA.json", "raw_bt/px_AAA.json"]
    assert (out / "pull_misses.txt").read_text() == "cg_v7/oi_GONE.json: empty\n"
    oi_calls = [p for path, p in client.calls if p and p.get("symbol") == "AAA" and "open-interest" in path]
    assert [(p["start_time"], p["end_time"], p["interval"], p["limit"]) for p in oi_calls] == [
        (start, start + 1200 * H4, "4h", 1200), (start + 1200 * H4, end, "4h", 1200)]
    fu_calls = [p for path, p in client.calls if p and "funding-rate" in path]
    assert [(p["start_time"], p["end_time"], p["interval"]) for p in fu_calls] == [(start, end, "8h")]
    assert [x["time"] for x in json.loads((out / "cg_v7" / "oi_AAA.json").read_text())["data"]] == [start, start + 1200 * H4]
    assert slept.count(raw_pull.PACE_SEC) == len(client.calls) == 6  # every gateway request is paced

    again = raw_pull.pull_raw(like, out, start, end, client=client, sleep=slept.append)
    assert again["cached"] == 4 and len(client.calls) == 8  # only the coin that came back empty is asked for again


def test_pull_raw_keeps_rows_stamped_in_seconds_and_paces_failed_requests(tmp_path: Path) -> None:
    like, out = tmp_path / "like", tmp_path / "out"
    _write(like, "cg_v7", "cb_premium.json", [])
    _write(like, "cg_v7", "oi_BOOM.json", [])

    class Client(_FakeCoinglass):
        def get_json(self, path: str, params: dict | None = None):
            self.calls.append((path, params))
            if params.get("symbol") == "BOOM":
                raise RuntimeError("gateway error")
            # coinbase-premium-index: one row at the window start and one before it, both stamped in seconds
            return {"code": "0", "data": [{"time": T0 // 1000, "premium_rate": 0.01},
                                          {"time": (T0 - H4) // 1000, "premium_rate": 0.02}]}, {}

    client, slept = Client(), []
    stat = raw_pull.pull_raw(like, out, T0, T0 + 10 * H4, client=client, sleep=slept.append)
    assert (stat["ok"], stat["empty"], stat["failed"]) == (1, 0, 1)
    assert [x["time"] for x in json.loads((out / "cg_v7" / "cb_premium.json").read_text())["data"]] == [T0 // 1000]
    assert slept.count(raw_pull.PACE_SEC) == len(client.calls) == 2  # the failed request is paced as well


def test_pull_raw_rejects_an_empty_or_unknown_reference(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no raw files"):
        raw_pull.list_tasks(tmp_path)
    _write(tmp_path, "cg_v7", "zz_AAA.json", [])
    with pytest.raises(ValueError, match=r"no endpoint known for raw kinds \['zz'\]"):
        raw_pull.list_tasks(tmp_path)


def test_cli_build_writes_pack_and_source(raw_root: Path, tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "built"
    args = build_parser().parse_args(["fmz-basket", "build", "--raw-root", str(raw_root), "--out-dir", str(out_dir)])
    args.func(args)
    printed = json.loads(capsys.readouterr().out)
    pack_b64 = (out_dir / "pack.b64").read_text()
    source = (out_dir / "strategy_with_pack.py").read_bytes()
    assert printed["coins"] == 4 and printed["pack_sha256"] == _sha256(pack_b64.encode()) and printed["source_sha256"] == _sha256(source)
    assert source == pack.build_source(pack_b64).encode("utf-8")
    assert _unpack(pack_b64)["b4"] == {"BBB": [[(T0 + 21 * H4) // 1000, -500, 0, 0, 0]]}


def test_cli_backtest_runs_the_chosen_groups(tmp_path: Path, monkeypatch, capsys) -> None:
    (tmp_path / "pack.b64").write_text("PACKDATA\n")
    ran = []

    def fake_run_group(pack_b64, group, begin, end):
        ran.append((pack_b64, group, begin, end))
        return {"group": group, "integrity": {"valid": group != "stress"}, "profit": 1.0, "max_drawdown": 0.5, "orders": 2,
                "errors": 0, "smoothness": {}, "daily_spread": {}, "wall_sec": 1.0}

    monkeypatch.setattr(backtest, "run_group", fake_run_group)
    parser = build_parser()
    out = tmp_path / "res.json"
    args = parser.parse_args(["fmz-basket", "backtest", "--pack", str(tmp_path / "pack.b64"), "--groups", "std,stress", "--out", str(out)])
    assert (args.begin, args.end) == (backtest.IN_SAMPLE_BEGIN, backtest.IN_SAMPLE_END)
    with pytest.raises(SystemExit, match=r"integrity check failed for \['stress'\]"):
        args.func(args)
    assert ran == [("PACKDATA", "std", args.begin, args.end), ("PACKDATA", "stress", args.begin, args.end)]
    assert list(json.loads(out.read_text())) == ["std", "stress"]
    capsys.readouterr()
    args = parser.parse_args(["fmz-basket", "backtest", "--pack", str(tmp_path / "pack.b64"), "--groups", "std,nope"])
    with pytest.raises(SystemExit, match="unknown groups"):
        args.func(args)
    args = parser.parse_args(["fmz-basket", "backtest", "--pack", str(tmp_path / "pack.b64"), "--end", backtest.IN_SAMPLE_BEGIN])
    with pytest.raises(SystemExit, match="must be after --begin"):
        args.func(args)


def _original(rel: str) -> Path:
    path = HANDOFF / rel
    if not path.exists():
        pytest.skip(f"original file not on this machine: {rel}")
    return path


def _original_pack() -> str:
    v11 = _original("fmz-554997/scratch/fmz_strategy_v11_source.py").read_text(encoding="utf-8")
    return v11.rsplit('BT_CG_V8_B64 = "', 1)[1].rstrip().rstrip('"')


def test_pack_builder_reproduces_the_original_pack(tmp_path: Path) -> None:
    for name in ("cg_v7", "cg_mainboard", "cg_extra", "cg_delisted"):
        (tmp_path / name).symlink_to(_original(f"fmz-554997/scratch/{name}"), target_is_directory=True)
    (tmp_path / "raw_bt").symlink_to(_original("fmz-554997/lsr/scan/raw/bt"), target_is_directory=True)
    original = _original_pack()
    rebuilt, counts = pack.build_pack(tmp_path, _original("fmz-554997/lsr/newcoins/pub/bn_www_exinfo.json"),
                                      backtest.iso_to_sec(backtest.IN_SAMPLE_BEGIN))
    assert _sha256(original.encode()) == ORIGINAL_PACK_SHA256
    assert rebuilt == original
    assert counts == {"coins": 81, "tradable": 79, "delisted": 8, "long_bars": 303, "short_bars": 366}


def test_built_source_is_the_source_saved_on_fmz() -> None:
    saved = _original("fmz-v11fix-2026-11-30/fmz_strategy_v11_1_source.py").read_bytes()
    assert _sha256(saved) == FMZ_SAVED_SOURCE_SHA256
    assert pack.build_source(_original_pack()).encode("utf-8") == saved


def test_metrics_reproduce_the_stored_backtest_results() -> None:
    stored = json.loads(_original("fmz-v11fix-2026-11-30/fmz_bt_results_v11_1.json").read_text())
    assert len(stored) == 4
    for rec in stored.values():
        assert backtest.compute_smoothness_metrics(rec["curve_pts"]) == rec["smoothness"]
        spread = backtest.compute_daily_spread(rec["curve_pts"], backtest.iso_to_sec(backtest.IN_SAMPLE_BEGIN),
                                               backtest.iso_to_sec(backtest.IN_SAMPLE_END))
        assert spread["days"] == 90 and abs(spread["net"] - rec["profit"]) < 0.02
    # the standard group as the original daily-spread script printed it (in-sample window)
    std = backtest.compute_daily_spread(stored["v11_1_std"]["curve_pts"], backtest.iso_to_sec(backtest.IN_SAMPLE_BEGIN),
                                        backtest.iso_to_sec(backtest.IN_SAMPLE_END))
    assert (std["days_up"], std["days_down"], std["days_flat"], std["top3_days_share_pct"], std["days_for_80pct_of_gains"],
            std["first_half_net"], std["second_half_net"], std["weeks_up"], std["worst_week"]) == (
        40, 35, 15, 67.9, 16, 1831.08, 1228.85, 9, -360.76)
