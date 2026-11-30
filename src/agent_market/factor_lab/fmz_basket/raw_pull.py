"""Pull the basket's raw data for another time window.

Every {kind}_{sym}.json under a reference raw root is fetched again for [start, end) into the same sub-folder of
the output root, with the same name and the same {"code", "data"} shape, so pack.build_pack() reads either root.
Coinglass series come through CoinglassClient (key from .env, never printed); 4h prices from Binance klines.
Resumable: a file that already exists and is not empty is skipped.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from agent_market.factor_lab.coinglass_client import CoinglassClient

from .pack import RAW_FOLDERS

H4, H8 = 14_400_000, 28_800_000
LIMIT = 1200  # bars per Coinglass request
PACE_SEC = 6.2  # the gateway allows 10 requests per 60 s per user; the client also honours Retry-After on 429
EX3 = {"exchange_list": "Binance,OKX,Bybit"}
# kind -> (path, params builder, bar ms)
KINDS = {
    "oi": ("/api/futures/open-interest/aggregated-history", lambda s: {"symbol": s}, H4),
    "gl": ("/api/futures/global-long-short-account-ratio/history", lambda s: {"exchange": "Binance", "symbol": s + "USDT"}, H4),
    "fu": ("/api/futures/funding-rate/oi-weight-history", lambda s: {"symbol": s}, H8),
    "top": ("/api/futures/top-long-short-position-ratio/history", lambda s: {"exchange": "Binance", "symbol": s + "USDT"}, H4),
    "topa": ("/api/futures/top-long-short-account-ratio/history", lambda s: {"exchange": "Binance", "symbol": s + "USDT"}, H4),
    "tk": ("/api/futures/aggregated-taker-buy-sell-volume/history", lambda s: {**EX3, "symbol": s}, H4),
    "sptk": ("/api/spot/aggregated-taker-buy-sell-volume/history", lambda s: {**EX3, "symbol": s}, H4),
    "lq": ("/api/futures/liquidation/aggregated-history", lambda s: {**EX3, "symbol": s}, H4),
    "ob": ("/api/futures/orderbook/aggregated-ask-bids-history", lambda s: {**EX3, "symbol": s}, H4),
    "cb": ("/api/coinbase-premium-index", lambda s: {}, H4),
}


def list_tasks(like_root: Path) -> list[tuple[str, str, str, str]]:
    """(folder, kind, sym, file name) for every raw file of the reference root."""
    out = []
    for folder in RAW_FOLDERS:
        for p in sorted((like_root / folder).glob("*.json")):
            kind, sym = p.stem.split("_", 1)
            if sym.isascii():
                out.append((folder, kind, sym, p.name))
    if not out:
        raise ValueError(f"no raw files under {like_root} (expected sub-folders {', '.join(RAW_FOLDERS)})")
    unknown = {k for _, k, _, _ in out} - set(KINDS) - {"px", "fear"}
    if unknown:
        raise ValueError(f"no endpoint known for raw kinds {sorted(unknown)}")
    return out


def fetch_binance_px(sym: str, start_ms: int, end_ms: int) -> list[dict]:
    rows, cur = [], start_ms
    while cur < end_ms:
        url = f"https://www.binance.com/fapi/v1/klines?symbol={sym}USDT&interval=4h&startTime={cur}&endTime={end_ms - 1}&limit=1500"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
            arr = json.loads(r.read())
        rows += [{"time": int(k[0]), "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
                  "volume_usd": float(k[7])} for k in arr]
        if len(arr) < 1500:
            break
        cur = int(arr[-1][0]) + H4
    return rows


def fetch_coinglass(client: Any, kind: str, sym: str, start_ms: int, end_ms: int,
                    sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    path, mk, bar = KINDS[kind]
    rows, cur = {}, start_ms
    while cur < end_ms:
        w_end = min(end_ms, cur + LIMIT * bar)
        try:
            payload, _ = client.get_json(path, {**mk(sym), "interval": "8h" if bar == H8 else "4h", "limit": LIMIT,
                                                "start_time": cur, "end_time": w_end})
        finally:
            sleep(PACE_SEC)  # after a failed request too, so a run of errors stays under the gateway limit
        for x in payload.get("data") or []:
            t = int(x.get("time") or 0)  # coinbase-premium-index stamps rows in seconds, every other endpoint in ms
            if start_ms <= (t if t > 10**11 else t * 1000) < end_ms:
                rows[t] = x
        cur = w_end
    return [rows[t] for t in sorted(rows)]


def pull_raw(like_root: Path, out_root: Path, start_ms: int, end_ms: int, *, dry_run: bool = False,
             client: Any = None, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    todo = list_tasks(Path(like_root))
    by_kind: dict[str, int] = {}
    for _, k, _, _ in todo:
        by_kind[k] = by_kind.get(k, 0) + 1
    print(f"tasks {len(todo)} by kind {by_kind}", flush=True)
    stat = {"ok": 0, "cached": 0, "empty": 0, "failed": 0}
    if dry_run:
        return {"tasks": len(todo), "by_kind": by_kind, **stat}
    client = client or CoinglassClient(max_retries=6)
    misses = []
    for i, (folder, kind, sym, name) in enumerate(todo, 1):
        out = Path(out_root) / folder / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size > 80:
            stat["cached"] += 1
            continue
        try:
            if kind == "px":
                obj = {"code": "0", "data": fetch_binance_px(sym, start_ms, end_ms)}
                sleep(0.3)
            elif kind == "fear":  # full-history endpoint, no window; stored as returned
                try:
                    obj, _ = client.get_json("/api/index/fear-greed-history")
                finally:
                    sleep(PACE_SEC)
            else:
                obj = {"code": "0", "data": fetch_coinglass(client, kind, sym, start_ms, end_ms, sleep)}
            if obj.get("data"):
                out.write_text(json.dumps(obj, separators=(",", ":")))
                stat["ok"] += 1
            else:  # no file written: the coin has no data in the window (not listed yet, or the endpoint lacks it)
                stat["empty"] += 1
                misses.append(f"{folder}/{name}: empty")
        except Exception as e:  # noqa: BLE001 - keep going; the summary lists every miss
            stat["failed"] += 1
            misses.append(f"{folder}/{name}: {type(e).__name__}: {client.redact_secrets(str(e))[:160]}")
        if i % 20 == 0 or i == len(todo):
            print(f"[{i}/{len(todo)}] {stat} last={folder}/{name}", flush=True)
    (Path(out_root) / "pull_misses.txt").write_text("\n".join(misses) + "\n")
    return {"tasks": len(todo), "by_kind": by_kind, **stat, "misses_file": str(Path(out_root) / "pull_misses.txt")}
