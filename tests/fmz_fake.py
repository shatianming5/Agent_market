"""Local stand-in for FMZ's cloud backtester, for offline tests of the mine FMZ gate.

``FakeRuntime`` gives a strategy source the FMZ globals it uses (``exchange``, ``Log``, ``LogProfit``, ``Sleep``,
``EnableLog``, ``PERIOD_*``) on a set of OHLC bars, which it serves in the period asked for, opening where FMZ's
bars do; ``FakeFmz`` answers the four MCP tools by running the request's source on it.
"""
from __future__ import annotations

import bisect
import calendar
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

import pandas as pd

CT_VAL = 0.01  # every fake contract: 0.01 coin, whole contracts only
PERIODS = {"PERIOD_M1": 60, "PERIOD_M5": 300, "PERIOD_M15": 900, "PERIOD_H1": 3600, "PERIOD_H4": 14400,
           "PERIOD_D1": 86400}
# measured on FMZ: its D1 bar opens at 16:00 UTC (midnight UTC+8); its 1h and 4h bars on UTC multiples of the period
D1_OPEN_MS = 16 * 3600 * 1000


def bars_from_panel(panel: pd.DataFrame) -> Dict[str, List[Dict[str, float]]]:
    """``{"BTC_USDT.swap": [{"Time", "Open", "High", "Low", "Close"}, ...]}`` from a date / __pair__ OHLC panel."""
    out: Dict[str, List[Dict[str, float]]] = {}
    for pair, g in panel.sort_values("date").groupby("__pair__"):
        ms = (pd.to_datetime(g["date"], utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
        out[str(pair).replace("/", "_") + ".swap"] = [
            {"Time": int(t), "Open": float(o), "High": float(h), "Low": float(lo), "Close": float(c)}
            for t, o, h, lo, c in zip(ms, g["open"], g["high"], g["low"], g["close"])]
    return out


class FakeRuntime:
    """A futures account on fixed bars; a market order fills at the open of the bar that is forming."""

    def __init__(self, bars: Mapping[str, List[Dict[str, float]]], begin_ms: int, end_ms: int, balance: float,
                 fee_pct: float = 0.0) -> None:
        self.bars = bars
        self.times = {s: [b["Time"] for b in rows] for s, rows in bars.items()}
        self.series: Dict[tuple, tuple] = {}  # (symbol, period) -> _series
        self.now, self.end = int(begin_ms), int(end_ms)
        self.asked: set = set()  # symbols whose bars were read since the last Sleep
        self.cash, self.fee = float(balance), float(fee_pct) / 100.0
        self.pos: Dict[str, float] = {}
        self.orders: List[Dict[str, Any]] = []
        self.logs: List[List[Any]] = []  # FMZ RuntimeLogs rows: time at index 1, text at index 7
        self.profits: List[List[float]] = []
        self.leverage: Dict[str, int] = {}

    def _seen(self, sym: str) -> List[Dict[str, float]]:
        return self.bars[sym][:bisect.bisect_right(self.times[sym], self.now)]

    def _px(self, sym: str) -> float:
        return self._seen(sym)[-1]["Open"]

    # FMZ globals
    def Log(self, *parts: Any) -> None:
        self.logs.append([len(self.logs), self.now, 0, 0, 0, 0, 0, " ".join(str(p) for p in parts)])

    def LogProfit(self, value: float, *_: Any) -> None:
        self.profits.append([self.now, float(value)])

    def Sleep(self, ms: float) -> None:
        self.asked.clear()
        self.now += int(ms)
        if self.now >= self.end:
            raise EOFError

    def EnableLog(self, _on: bool) -> None:
        pass

    # exchange
    def SetContractType(self, _kind: str) -> None:
        pass

    def GetMarkets(self) -> Dict[str, Dict[str, float]]:
        return {s: {"CtVal": CT_VAL, "AmountPrecision": 0, "MinQty": 1.0} for s in self.bars}

    def SetMarginLevel(self, sym: str, leverage: int) -> None:
        self.leverage[sym] = leverage

    def _series(self, sym: str, period: int) -> tuple:
        """``sym``'s bars put into bars of ``period`` seconds that open where FMZ's do, and when each first shows."""
        if (sym, period) not in self.series:
            step, shift = period * 1000, D1_OPEN_MS if period == PERIODS["PERIOD_D1"] else 0
            held = self.times[sym]  # coarser bars would come back under the finer period's name
            # shortcut: fails a series whose every gap is wider than the period, compare with the bar length if a test needs one
            assert len(held) < 2 or min(b - a for a, b in zip(held, held[1:])) <= step, (sym, period)
            shown: List[int] = []
            rows: List[Dict[str, float]] = []
            for b in self.bars[sym]:
                t = (b["Time"] - shift) // step * step + shift
                if rows and rows[-1]["Time"] == t:
                    rows[-1].update(High=max(rows[-1]["High"], b["High"]), Low=min(rows[-1]["Low"], b["Low"]),
                                    Close=b["Close"])
                else:
                    shown.append(b["Time"])
                    rows.append(dict(b, Time=t))
            self.series[sym, period] = (shown, rows)
        return self.series[sym, period]

    def GetRecords(self, sym: str, period: int) -> List[Dict[str, float]]:
        """Every bar so far (how far back FMZ's own list reaches at the start of a backtest is not measured)."""
        if sym in self.asked:  # measured on FMZ: a second read of a symbol before the next Sleep waits for its next tick
            self.now += 20 * 60_000
        self.asked.add(sym)
        shown, rows = self._series(sym, period)
        return rows[:bisect.bisect_right(shown, self.now)]

    def GetTicker(self, sym: str) -> Dict[str, float]:
        return {"Time": self.now, "Last": self._px(sym)}

    def GetAccount(self) -> Dict[str, float]:
        return {"Equity": self.cash + sum(q * CT_VAL * self._px(s) for s, q in self.pos.items())}

    def CreateOrder(self, sym: str, side: str, _price: float, qty: float) -> int:
        px, sign = self._px(sym), 1.0 if side in ("buy", "closesell") else -1.0
        notional = qty * CT_VAL * px
        self.cash -= sign * notional + notional * self.fee
        self.pos[sym] = self.pos.get(sym, 0.0) + sign * qty
        self.orders.append({"t": self.now, "sym": sym, "side": side, "qty": qty, "px": px})
        return len(self.orders)

    def GetOrder(self, oid: int) -> Dict[str, float]:
        o = self.orders[oid - 1]
        return {"DealAmount": o["qty"], "AvgPrice": o["px"], "Price": o["px"]}


def run_strategy(source: str, rt: FakeRuntime) -> None:
    """Execute a strategy source the way FMZ does: FMZ names as globals, then ``main()``."""
    ns: Dict[str, Any] = {"exchange": rt, "Log": rt.Log, "LogProfit": rt.LogProfit, "Sleep": rt.Sleep,
                          "EnableLog": rt.EnableLog, "UnixNano": lambda: rt.now * 1_000_000,
                          "__name__": "fmz_strategy", **PERIODS}
    exec(compile(source, "fmz_strategy", "exec"), ns)  # noqa: S102 - the repo's own strategy file
    ns["main"]()


def _sec(iso: str) -> int:
    return calendar.timegm(time.strptime(iso, "%Y-%m-%dT%H:%M:%SZ"))


class FakeFmz:
    """``call(name, arguments)`` for list_backtests / run_backtest / get_backtest / stop_backtest.

    ``edit`` may rewrite every get_backtest reply, which is how a test fakes an engine-side fault.
    """

    def __init__(self, bars: Mapping[str, List[Dict[str, float]]],
                 edit: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> None:
        self.bars, self.edit = bars, edit
        self.calls: List[tuple] = []
        self.request: Dict[str, Any] = {}
        self.rt: Optional[FakeRuntime] = None
        self.errors: List[str] = []

    def names(self) -> List[str]:
        return [name for name, _ in self.calls]

    def __call__(self, name: str, arguments: Mapping[str, Any]) -> Any:
        self.calls.append((name, dict(arguments)))
        if name == "list_backtests":
            return {"backtests": []}
        if name == "stop_backtest":
            return "stopped"
        if name == "run_backtest":
            self.request = dict(arguments)
            account = arguments["exchanges"][0]
            self.rt = FakeRuntime(self.bars, _sec(arguments["begin"]) * 1000, _sec(arguments["end"]) * 1000,
                                  account["balance"], account["fee_taker"])
            try:
                run_strategy(arguments["source"], self.rt)
            except Exception as exc:  # noqa: BLE001 - FMZ reports a strategy error, it does not raise
                self.errors.append(repr(exc))
            return {"task_id": "fake-1"}
        assert name == "get_backtest" and self.rt is not None
        reply: Dict[str, Any] = {"status": "done", "errors": len(self.errors), "error_lines": list(self.errors),
                                 "orders": 0}
        if arguments["detail"] == "full":
            reply["result"] = {"ProfitLogs": [list(p) for p in self.rt.profits],
                               "RuntimeLogs": [list(row) for row in self.rt.logs]}
        return self.edit(reply) if self.edit else reply
