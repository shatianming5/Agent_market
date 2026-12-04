"""FMZ strategy of the explicit-window portfolio gate: replays target weights computed in the repo.

``fmz_gate.build_source`` puts the data pack into ``PACK_B64`` and sends this file to FMZ's backtester with the
request; it is never saved as an FMZ strategy. Everything above ``main()`` is plain Python and is tested locally;
``main()`` needs the FMZ runtime.

After each signal bar closes, in this order: ``LogProfit``; liquidation and stop check on that bar; new targets
when the pack has the bar; a stopped side is let back in when the bar is a rebalance bar; account risk; market
rebalance to target weight x equity, smallest target first (exits before entries). Signal bars open on UTC
multiples of their period, as the pack's keys do.
"""
import base64
import datetime
import json
import time
import zlib

PACK_B64 = "__FMZ_GATE_PACK__"
CLOCK = "BTC_USDT.swap"  # the backtest's own pair; its bars time the loop
# signal bar seconds -> the FMZ bars it is read from; the gate refuses a period that is not here. A daily bar is put
# together from 1h bars: the pack's opens at 00:00 UTC, FMZ's own D1 bar at 16:00 UTC (midnight UTC+8). FMZ's 1h and
# 4h bars were measured to open on UTC multiples of their period
PERIODS = {60: "PERIOD_M1", 300: "PERIOD_M5", 900: "PERIOD_M15", 3600: "PERIOD_H1", 14400: "PERIOD_H4",
           86400: "PERIOD_H1"}


def load_pack(b64):
    return json.loads(zlib.decompress(base64.b64decode(b64)).decode("utf-8"))


class Controller:
    """AccountRiskController without realized-P&L pauses (the ledger never passes realized_pnl)."""

    def __init__(self, daily_loss, weekly_loss, drawdown_safe):
        self.daily_loss, self.weekly_loss, self.drawdown_safe = daily_loss, weekly_loss, drawdown_safe
        self.day = self.week = None
        self.day_eq = self.week_eq = self.high = 0.0

    def update(self, t_ms, equity):
        g = time.gmtime(t_ms / 1000)
        equity = max(equity, 1e-12)
        day, week = (g.tm_year, g.tm_yday), datetime.date(g.tm_year, g.tm_mon, g.tm_mday).isocalendar()[:2]
        if day != self.day:
            self.day, self.day_eq = day, equity
        if week != self.week:
            self.week, self.week_eq = week, equity
        self.high = max(self.high, equity)
        if self.daily_loss < 1.0 and (self.day_eq - equity) / self.day_eq >= self.daily_loss:
            return "daily_halt", 0.0
        if (self.week_eq - equity) / self.week_eq >= self.weekly_loss:
            return "weekly_safe", 1.0
        if (self.high - equity) / self.high >= self.drawdown_safe:
            return "drawdown_safe", 1.0
        return "normal", None


def apply_status(w, status, cap):
    if status == "daily_halt":
        return {}
    gross = sum(abs(v) for v in w.values())
    return {c: v * cap / gross for c, v in w.items()} if cap is not None and gross > cap else dict(w)


def stop_hit(side, bar, pct):
    """True when the closed bar moved against the position by ``pct`` (stop or liquidation distance) or more from
    its own open."""
    o = float(bar["Open"])
    if o <= 0 or not pct > 0:
        return False
    return ((o - float(bar["Low"])) / o if side > 0 else (float(bar["High"]) - o) / o) >= pct


def closed_bar(rows, sig, bar_ms):
    """The signal bar that opened at ``sig``, put together from the FMZ bars inside it (the bar itself, or the 1h
    bars of a day). None when ``rows`` hold none of them, or begin after ``sig``: FMZ's list then cuts the bar short."""
    part = [r for r in rows if sig <= r["Time"] < sig + bar_ms]
    if not part or rows[0]["Time"] > sig:
        return None
    return {"Open": part[0]["Open"], "High": max(float(r["High"]) for r in part),
            "Low": min(float(r["Low"]) for r in part), "Close": part[-1]["Close"]}


def main():  # FMZ runtime only: exchange, Log, LogProfit, Sleep, UnixNano, EnableLog, PERIOD_*
    pack = load_pack(PACK_B64)
    bar_ms, risk, plan, rebalances = int(pack["bar_sec"]) * 1000, pack["risk"], pack["targets"], set(pack["rebalances"])
    period = eval(PERIODS[int(pack["bar_sec"])])
    use_stops, min_notional = risk["stop_mode"] != "none", float(risk["min_notional_usd"])
    EnableLog(False)  # keep engine order logs out of the runtime log
    exchange.SetContractType("swap")
    markets = exchange.GetMarkets()
    mk = {c: markets[c + ".swap"] for c in pack["coins"] if c + ".swap" in markets}
    for c in mk:
        exchange.SetMarginLevel(c + ".swap", int(risk["leverage"]))
    ctrl = Controller(float(risk["daily_loss_limit"]), float(risk["weekly_loss_limit"]),
                      float(risk["drawdown_safe_mode"]))
    # coin -> [weight, stop_pct, liq_distance]; coin -> stopped side; coin -> traded weight
    targets, latched, applied = {}, {}, {}
    pos = {c: 0.0 for c in mk}  # signed contracts
    missing = set()  # coins of the current targets that could not be traded
    st = {"bars": 0, "target_bars": 0, "trades": 0, "stop_exits": 0, "liquidations": 0, "missed_targets": 0}
    init_eq = eq = t0 = last_sig = None

    def fill(c, side, qty):
        oid = exchange.CreateOrder(c + ".swap", side, -1, qty)
        o = exchange.GetOrder(oid) if oid else None
        if not o or not o.get("DealAmount"):
            raise RuntimeError("order not filled %s %s %s" % (c, side, qty))
        pos[c] += (1.0 if side in ("buy", "closesell") else -1.0) * float(o["DealAmount"])
        if abs(pos[c]) < 1e-12:
            pos[c] = 0.0

    def trade_to(c, w, px, equity):
        ct, prec, minq = float(mk[c]["CtVal"]), int(mk[c]["AmountPrecision"]), float(mk[c]["MinQty"])
        target = round(w * equity / (px * ct), prec)
        cur = pos[c]
        if abs(target - cur) * ct * px < min_notional and w != 0.0:
            return False
        if cur and (target == 0.0 or (cur > 0) != (target > 0) or abs(target) < abs(cur)):
            closing = abs(cur) if (target == 0.0 or (cur > 0) != (target > 0)) else abs(cur) - abs(target)
            fill(c, "closebuy" if cur > 0 else "closesell", round(closing, prec))
        if target and abs(target) - abs(pos[c]) >= minq:
            st["trades"] += not cur  # an entry from flat, as the local ledger counts `trades`
            fill(c, "buy" if target > 0 else "sell", round(abs(target) - abs(pos[c]), prec))
        return True

    def miss(c):
        if c not in missing:
            missing.add(c)
            st["missed_targets"] += 1

    try:
        while True:
            # every coin on every bar, from the first one: FMZ then has the closed bar ready when a coin is traded.
            # One market call per symbol and wake-up: a second one moves FMZ's clock on to that symbol's next tick,
            # which can be more than an hour away
            clock = exchange.GetRecords(CLOCK, period)
            recs = {c: (clock if c + ".swap" == CLOCK else exchange.GetRecords(c + ".swap", period)) or [] for c in mk}
            forming = clock[-1]["Time"] // bar_ms * bar_ms  # open of the signal bar FMZ's newest bar is in
            t0 = forming if t0 is None else t0
            sig = forming - bar_ms
            if sig >= t0 and sig != last_sig:  # a late wake-up must not process the same bar twice
                last_sig = sig
                eq = float(exchange.GetAccount()["Equity"])
                init_eq = eq if init_eq is None else init_eq
                LogProfit(round(eq - init_eq, 2), "&")  # "&": chart point only, no line in the capped runtime log
                st["bars"] += 1
                new = plan.get(str(sig))
                bars = {c: b for c, b in ((c, closed_bar(recs[c], sig, bar_ms)) for c in mk) if b}  # just closed
                for c in [c for c, q in pos.items() if q and c in bars]:
                    _, stop_pct, liq = targets.get(c, [0.0, 0.0, 0.0])
                    if stop_hit(pos[c], bars[c], liq):  # the local ledger books a liquidation and ends the book
                        st["liquidations"] += 1
                    elif use_stops and stop_hit(pos[c], bars[c], stop_pct):
                        latched[c] = 1 if pos[c] > 0 else -1
                        fill(c, "closebuy" if pos[c] > 0 else "closesell", abs(pos[c]))
                        applied.pop(c, None)
                        st["stop_exits"] += 1
                if st["liquidations"]:
                    break
                if new is not None:
                    targets, missing = new, set()
                    st["target_bars"] += 1
                if str(sig) in rebalances:  # as the ledger: a stopped side stays out until the next rebalance bar
                    latched = {}
                status, cap = ctrl.update(sig, eq)
                want = apply_status({c: v[0] for c, v in targets.items()
                                     if latched.get(c) != (1 if v[0] > 0 else -1)}, status, cap)
                for c in sorted(set(want) | set(applied), key=lambda c: abs(want.get(c, 0.0))):  # exits first
                    w = want.get(c, 0.0)
                    if abs(w - applied.get(c, 0.0)) <= 1e-12:
                        continue
                    if c not in bars:  # FMZ has no such contract, or no bar for it here
                        miss(c)
                    elif trade_to(c, w, float(bars[c]["Close"]), eq):
                        applied[c] = w
                applied = {c: w for c, w in applied.items() if w}
            Sleep(max(1000, forming + bar_ms + 30000 - int(UnixNano() / 1000000)))
    except EOFError:
        pass
    Log("FINAL_STATS=" + json.dumps(dict(st, init_equity=init_eq, final_equity=eq,
                                         open_positions={c: q for c, q in pos.items() if q})))
