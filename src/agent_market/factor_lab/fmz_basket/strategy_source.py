#!python3
"""backtest
start: 2026-09-01 00:00:00
end: 2026-11-29 20:00:00
period: 15m
basePeriod: 5m
exchanges: [{"eid":"Futures_Binance","currency":"BTC_USDT","balance":10000,"fee":[0.02,0.05]}]
btSlipPoint: 2
"""
import base64
import bisect
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import gzip
import json
import math
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

CG_GATEWAY = "https://vip2.coinglass.site"

# Consolidated v11 De-Overfit internal constants (pruning 30 redundant/dead parameters -> 20 clean ARGS_SPEC params)
enable_smooth_engine = True
enable_p2_short_sl = True
enable_v8_tiers = True
use_tight_mtf_sl = True
use_deriv_exit = True
enable_pyramid = False
enable_rotation = False
enable_fractal_cisd = False
enable_p3_heatmap = False
max_long_slots = int(globals().get("max_side_slots", 6))
max_short_slots = int(globals().get("max_side_slots", 6))
max_lev_long = int(globals().get("max_leverage", 20))
max_lev_short = int(globals().get("max_leverage", 20))
_base_r = float(globals().get("risk_per_trade", 0.016))
risk_long_lo = round(0.85 * _base_r, 5)
risk_long_hi = round(1.15 * _base_r, 5)
risk_short_lo = round(0.85 * _base_r, 5)
risk_short_hi = round(1.15 * _base_r, 5)
max_coin_exp_long_pct = float(globals().get("max_coin_exp_pct", 0.25))
max_coin_exp_short_pct = float(globals().get("max_coin_exp_pct", 0.25))
max_side_sl_risk_pct = 0.105
max_crash20_loss_pct = 0.26
min_short_gl_ratio = 1.75
long_partial_tp_pct = 0.09
runner_chandelier_dd = 0.080
min_listing_days = 7
min_oi_usd = 2000000
min_vol24_usd = 500000
max_mcap_usd = 800000000
max_spread_pct = 0.0025
max_entry_funding = 0.028
max_entry_sigma = 0.135
min_oi_mcap = 0.35
max_lsr_ratio = 0.58
bt_cg_override = ""
BN_PUBLIC_EXINFO = "https://www.binance.com/fapi/v1/exchangeInfo"
PEER_EXCHANGES = ("OKX", "Bybit", "Bitget", "Gate")
PRIORITY_SECTORS = ["Meme", "AI", "Gaming", "DeFi", "Layer-2", "Layer-1", "Infrastructure", "NFT", "Metaverse", "RWA", "PoW", "Storage", "Payment"]
MEGA_EXCLUDED = {"BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "TRX", "AVAX", "LINK", "DOT", "TON", "USDC", "FDUSD", "USDE", "BTCDOM", "DEFI"}
MAJOR_KOL_W = {"BTCUSDT": 0.45, "ETHUSDT": 0.25, "SOLUSDT": 0.15, "BNBUSDT": 0.15}
URGENT_REASONS = frozenset({"SL", "BE_STOP", "CB_HALT", "DERIV", "SQZ_ABORT", "TRAIL", "RUNNER_TRAIL"})
_NATIVE_SL_SUPPORTED = True


class WindowLimiter:
    """Non-blocking sliding-window limiter (Pro limit: 10 req/60s; capped at 8 req/62s -> 0 Sleep in stepper)."""

    def __init__(self, max_calls=8, window_sec=62.0):
        self.max_calls = max_calls
        self.window_sec = window_sec
        self.stamps = []

    def can_spend(self, n=1):
        now = time.monotonic()
        self.stamps = [t for t in self.stamps if now - t < self.window_sec]
        return (len(self.stamps) + n) <= self.max_calls

    def acquire(self):
        now = time.monotonic()
        self.stamps = [t for t in self.stamps if now - t < self.window_sec]
        if len(self.stamps) >= self.max_calls:
            wait_s = self.window_sec - (now - self.stamps[0]) + 0.3
            if wait_s > 0:
                Sleep(int(wait_s * 1000))
            now = time.monotonic()
            self.stamps = [t for t in self.stamps if now - t < self.window_sec]
        self.stamps.append(time.monotonic())


CG_LIMITER = WindowLimiter(8, 62.0)
LSR_LIMITER = WindowLimiter(8, 62.0)
LIVE_EXINFO_CACHE = {"ts": 0, "meta": {}}
LIVE_MACRO_STATE = {"macro_regime": 0.0, "ts": 0}


def clamp_val(val, lo, hi):
    return min(hi, max(lo, val))


# FMZ's own Binance-swap klines for these delisted coins end before the pack's delivery time
# (per-coin probe backtests 2026-11-30: last H4 bar open, unix sec). Backtest only.
# shortcut: fixed table for these 8 coins; a delisted coin added to the pack later needs its own FMZ probe
FMZ_BT_DATA_END = {"STG": 1790236800, "PROMPT": 1791172800, "1000000BOB": 1791187200, "PUMPBTC": 1791187200, "EPIC": 1791446400, "VELODROME": 1791446400, "MITO": 1791460800, "PTB": 1791460800}


def _is_eof(e):  # backtest only: live keeps v11's swallow-and-return-None behaviour
    return IsVirtual() and (isinstance(e, EOFError) or "EOF" in repr(e) or "EOF" in str(e))


def _safe_ticker(swap):
    try:
        return exchange.GetTicker(swap)
    except BaseException as e:
        if _is_eof(e):  # engine is out of data: end the run visibly instead of continuing on a dead clock
            Log("BT_EOF_IN GetTicker", swap)
            raise
        return None


def _safe_records(swap, period):
    try:
        return exchange.GetRecords(swap, period)
    except BaseException as e:
        if _is_eof(e):
            Log("BT_EOF_IN GetRecords", swap)
            raise
        return None


def fval(d, k, default=0.0):
    v = d.get(k) if isinstance(d, dict) else None
    return float(v) if v is not None else default


def norm_ms(ts_raw):
    t = int(ts_raw)
    return t * 1000 if t < 10_000_000_000 else t


def _dec_step(prec):
    p = max(0, int(prec))
    return Decimal(1) if p == 0 else (Decimal(10) ** (-p))


def round_price(px, price_prec):
    return round(float(px), max(0, int(price_prec)))


def round_qty(raw_qty, prec):
    q = float(raw_qty)
    if not math.isfinite(q) or q <= 0.0:
        return 0.0
    return float(Decimal(str(q)).quantize(_dec_step(prec), rounding=ROUND_DOWN))


def sub_qty(total_q, part_q, prec):
    diff = Decimal(str(float(total_q))) - Decimal(str(float(part_q)))
    return 0.0 if diff <= 0 else float(diff.quantize(_dec_step(prec), rounding=ROUND_HALF_UP))


def _fmt_num(val, prec):
    s = format(Decimal(str(float(val))).quantize(_dec_step(prec), rounding=ROUND_HALF_UP), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def _bn_symbol(sym):
    s = str(sym).upper()
    if s.endswith("_USDT.SWAP"):
        return s[:-10] + "USDT"
    if s.endswith("_USDT"):
        return s[:-5] + "USDT"
    return s if s.endswith("USDT") else (s + "USDT")


def _swap_symbol(sym):
    s = str(sym)
    if s.endswith("_USDT.swap"):
        return s
    base = s[:-4] if s.upper().endswith("USDT") else s
    return base.rstrip("_") + "_USDT.swap"


def _resolve_price_prec(m, ref_px):
    if m.get("PricePrecision") is not None:
        return max(0, int(m["PricePrecision"]))
    tick = float(m.get("TickSize") or 0.0)
    if tick > 0.0:
        return max(0, int(round(-math.log10(tick))))
    px = abs(float(ref_px or 0.0))
    return 8 if px < 0.01 else (6 if px < 1.0 else (4 if px < 100.0 else 2))


def check_spread_ok(tk):
    if not tk or tk["Last"] <= 0:
        return False
    bid, ask, last = float(tk.get("Buy") or 0), float(tk.get("Sell") or 0), float(tk["Last"])
    if bid > 0 and ask >= bid:
        return ((ask - bid) / last) <= float(max_spread_pct)
    return True


# ==============================================================================
# P4: DUAL-LAYER EXCHANGE-NATIVE STOP_MARKET + MAKER-FIRST BBO EXECUTION ENGINE
# ==============================================================================

def _get_order_safe(oid, is_bt):
    info = exchange.GetOrder(oid)
    if info is None and not is_bt:
        info = _C(exchange.GetOrder, oid)
    return info or {}


def _mkt_fill_px(swap, oid, fallback_px, is_bt):
    info = _get_order_safe(oid, is_bt)
    avg_px = float(info.get("AvgPrice") or info.get("Price") or 0.0)
    if avg_px > 0.0:
        return avg_px
    if fallback_px > 0.0:
        return fallback_px
    tk = _safe_ticker(swap) or {}
    return float(tk.get("Last") or 0.0)


def smart_order(mkts, swap, action, qty, comment="", urgent=False, is_bt=False, use_maker=False):
    """Maker-first Buy1/Sell1 execution on favorable-selection orders with race-safe cancel + dust-free market sweep."""
    m = (mkts or {}).get(swap) or {}
    amt_prec = int(m["AmountPrecision"]) if m.get("AmountPrecision") is not None else 0
    min_qty = float(m.get("MinQty") or 0.0)
    req_q = round_qty(qty, amt_prec)
    if req_q <= 0.0 or (min_qty > 0.0 and req_q < min_qty):
        return False, 0.0, 0.0

    last_px = 0.0
    if (not urgent) and use_maker and (not is_bt):
        tk = _safe_ticker(swap) or {}
        bid, ask, last_px = float(tk.get("Buy") or 0.0), float(tk.get("Sell") or 0.0), float(tk.get("Last") or 0.0)
        price_prec = _resolve_price_prec(m, last_px or ask or bid)
        is_buy = action in ("buy", "closesell")
        limit_px = round_price(bid if is_buy else ask, price_prec) if (bid > 0.0 and ask > bid) else 0.0
        if limit_px > 0.0 and ((limit_px < ask) if is_buy else (limit_px > bid)):
            oid = exchange.CreateOrder(swap, action, limit_px, req_q, comment)
            if oid:
                Sleep(1200)
                oinfo = _get_order_safe(oid, is_bt)
                if int(oinfo.get("Status", -1)) == ORDER_STATE_CLOSED:
                    return True, req_q, float(oinfo.get("AvgPrice") or limit_px)

                filled_q = round_qty(float(oinfo.get("DealAmount") or 0.0), amt_prec)
                maker_px = float(oinfo.get("AvgPrice") or limit_px)
                exchange.CancelOrder(oid)
                oinfo2 = _get_order_safe(oid, is_bt)
                if int(oinfo2.get("Status", -1)) == ORDER_STATE_CLOSED:
                    return True, req_q, float(oinfo2.get("AvgPrice") or maker_px)
                filled2 = round_qty(float(oinfo2.get("DealAmount") or 0.0), amt_prec)
                if filled2 >= filled_q:
                    filled_q = filled2
                    if float(oinfo2.get("AvgPrice") or 0.0) > 0.0:
                        maker_px = float(oinfo2["AvgPrice"])

                rem_q = sub_qty(req_q, filled_q, amt_prec)
                if rem_q <= 0.0:
                    return True, req_q, maker_px
                if min_qty > 0.0 and rem_q < min_qty:
                    return (True, filled_q, maker_px) if filled_q > 0.0 else (False, 0.0, 0.0)

                oid_s = exchange.CreateOrder(swap, action, -1, rem_q, comment)
                if not oid_s:
                    return (True, filled_q, maker_px) if filled_q > 0.0 else (False, 0.0, 0.0)
                sweep_px = _mkt_fill_px(swap, oid_s, ask if is_buy else bid, is_bt)
                avg_px = ((filled_q * maker_px + rem_q * sweep_px) / req_q) if filled_q > 0.0 else sweep_px
                return True, req_q, avg_px

    oid_m = exchange.CreateOrder(swap, action, -1, req_q, comment)
    return (True, req_q, _mkt_fill_px(swap, oid_m, last_px, is_bt)) if oid_m else (False, 0.0, 0.0)


def _disable_native_sl(reason):
    global _NATIVE_SL_SUPPORTED
    if _NATIVE_SL_SUPPORTED:
        _NATIVE_SL_SUPPORTED = False
        Log("提示：当前账户不支持原生 /fapi/v1/order STOP_MARKET，已自动降级为轮询软止损:", str(reason))


def cancel_native_stop(sym, p, is_bt):
    if is_bt or (not enable_native_stop) or not isinstance(p, dict):
        return None
    oid = p.pop("native_sl_oid", None)
    p.pop("native_sl_px", None)
    p.pop("native_sl_qty", None)
    if oid and _NATIVE_SL_SUPPORTED:
        try:
            exchange.IO("api", "DELETE", "/fapi/v1/order", f"symbol={_bn_symbol(sym)}&orderId={oid}")
        except Exception:
            pass
    return None


def sync_native_stop(mkts, sym, p, is_bt):
    """Outer MARK_PRICE STOP_MARKET disaster backstop: strictly outside soft SL/BE and inside 0.95/lev liq bound."""
    if is_bt or (not enable_native_stop) or (not _NATIVE_SL_SUPPORTED) or not isinstance(p, dict):
        return None
    m = (mkts or {}).get(_swap_symbol(sym)) or {}
    entry_px = float(p.get("entry_px") or 0.0)
    price_prec = _resolve_price_prec(m, entry_px)
    amt_prec = int(m["AmountPrecision"]) if m.get("AmountPrecision") is not None else 0
    min_qty = float(m.get("MinQty") or 0.0)

    eff_be = bool(p.get("be_locked") or p.get("pyramid_done") or p.get("partial_done"))
    coin_sl, lev = float(p.get("coin_sl") or 0.065), int(p.get("lev") or 0)
    if eff_be:
        hard_sl_dist = 0.004  # Strictly outside +0.55%..+1.0% soft BE_STOP
    elif lev > 0:
        max_hard = 0.95 / lev
        hard_sl_dist = min(coin_sl + 0.010, max_hard) if max_hard > coin_sl + 0.001 else (coin_sl + 0.002)
    else:
        hard_sl_dist = coin_sl + 0.010

    is_long = str(p.get("side") or "LONG") == "LONG"
    stop_px = round_price(entry_px * (1.0 - hard_sl_dist if is_long else 1.0 + hard_sl_dist), price_prec)
    qty_val = round_qty(p.get("qty") or 0.0, amt_prec)
    if stop_px <= 0.0 or qty_val <= 0.0 or (min_qty > 0.0 and qty_val < min_qty):
        cancel_native_stop(sym, p, is_bt)
        return None
    if p.get("native_sl_oid") and p.get("native_sl_px") == stop_px and p.get("native_sl_qty") == qty_val:
        return p["native_sl_oid"]
    if p.get("native_sl_oid"):
        cancel_native_stop(sym, p, is_bt)

    close_side = "SELL" if is_long else "BUY"
    params = (
        f"type=STOP_MARKET&workingType=MARK_PRICE&reduceOnly=true&symbol={_bn_symbol(sym)}&side={close_side}"
        f"&stopPrice={_fmt_num(stop_px, price_prec)}&quantity={_fmt_num(qty_val, amt_prec)}"
    )
    try:
        res = exchange.IO("api", "POST", "/fapi/v1/order", params)
    except Exception as exc:
        return None if "-2021" in str(exc) else _disable_native_sl(exc)

    oid = (res.get("orderId") or res.get("algoId")) if isinstance(res, dict) else None
    if oid is None:
        return None if (isinstance(res, dict) and int(res.get("code", 0) or 0) == -2021) else _disable_native_sl(res)
    p["native_sl_oid"], p["native_sl_px"], p["native_sl_qty"] = str(oid), stop_px, qty_val
    return str(oid)


def reconcile_live_positions(positions, mkts, is_bt, long_cd=None, short_cd=None, now_sec=0):
    """Self-heal `positions` and refresh post-SL cooldown if an exchange-native STOP_MARKET fired during a network gap."""
    if is_bt or not positions:
        return False
    raw_pos = exchange.GetPositions()
    if raw_pos is None:
        raw_pos = _C(exchange.GetPositions)
    if raw_pos is None:
        return False
    live_amt = {}
    for pos in raw_pos:
        amt = float(pos.get("Amount") or 0.0)
        s_raw = str(pos.get("Symbol") or "")
        sym = s_raw[:-10] if s_raw.endswith("_USDT.swap") else (s_raw[:-4] if s_raw.upper().endswith("USDT") else s_raw)
        if amt <= 0.0 or not sym or sym == "BTC":
            continue
        ptype = pos.get("Type")
        if ptype in (PD_LONG, PD_SHORT):
            side = "LONG" if ptype == PD_LONG else "SHORT"
            live_amt[(sym, side)] = live_amt.get((sym, side), 0.0) + amt

    changed = False
    for sym in list(positions.keys()):
        p = positions[sym]
        m = (mkts or {}).get(_swap_symbol(sym)) or {}
        amt_prec = int(m["AmountPrecision"]) if m.get("AmountPrecision") is not None else 0
        min_qty = float(m.get("MinQty") or 0.0)
        ex_q = round_qty(live_amt.get((sym, p["side"]), 0.0), amt_prec)
        if ex_q <= 0.0 or (min_qty > 0.0 and ex_q < min_qty):
            cancel_native_stop(sym, p, is_bt=False)
            if enable_smooth_engine and now_sec > 0 and not (p.get("be_locked") or p.get("partial_done") or p.get("pyramid_done")):
                if p.get("side") == "LONG" and isinstance(long_cd, dict):
                    long_cd[sym] = max(long_cd.get(sym, 0), now_sec + 72 * 3600)
                elif p.get("side") == "SHORT" and isinstance(short_cd, dict):
                    short_cd[sym] = max(short_cd.get(sym, 0), now_sec + 48 * 3600)
            del positions[sym]
            changed = True
            Log(f"实盘原生保护对账：{sym} 已被交易所原生单平仓，自动清理本地槽位")
        elif ex_q != round_qty(p.get("qty") or 0.0, amt_prec):
            p["qty"] = ex_q
            changed = True
    return changed


# ==============================================================================
# COINGLASS PRO + LSR PRO HTTP & P3 HEATMAP / CROSS-EX FUNDING ARBITRAGE
# ==============================================================================

def fetch_binance_coin_meta(now_sec):
    if LIVE_EXINFO_CACHE["meta"] and (now_sec - LIVE_EXINFO_CACHE["ts"]) < 21600:
        return LIVE_EXINFO_CACHE["meta"]
    try:
        req = urllib.request.Request(BN_PUBLIC_EXINFO, headers={"Accept-Encoding": "gzip", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = gzip.decompress(r.read()) if r.headers.get("Content-Encoding") == "gzip" else r.read()
            ex = json.loads(raw.decode("utf-8"))
        meta = {}
        for s in ex.get("symbols", []):
            if s.get("quoteAsset") != "USDT" or s.get("contractType") in ("CURRENT_QUARTER", "NEXT_QUARTER"):
                continue
            sym = str(s.get("baseAsset") or "")
            pure = 1 if (s.get("contractType") == "PERPETUAL" and s.get("underlyingType") == "COIN" and s.get("status") == "TRADING") else 0
            raw_subs = s.get("underlyingSubType") or []
            is_alpha = 1 if "Alpha" in raw_subs else 0
            onboard_sec = int(s.get("onboardDate") or 0) // 1000
            subs = [x for x in raw_subs if x not in ("Crypto", "Alpha")]
            sec = next((p for p in PRIORITY_SECTORS if p in subs), subs[0] if subs else "Other")
            meta[sym] = (pure, is_alpha, onboard_sec, sec)
        if meta:
            LIVE_EXINFO_CACHE["meta"] = meta
            LIVE_EXINFO_CACHE["ts"] = now_sec
    except Exception as e:
        Log("提示：币安公开合约元数据刷新失败，沿用缓存:", str(e))
    return LIVE_EXINFO_CACHE["meta"]


def http_get_cg(path, api_key):
    limiter = LSR_LIMITER if path.startswith("/api/lsr/") else CG_LIMITER
    for attempt in range(2):
        limiter.acquire()
        req = urllib.request.Request(
            CG_GATEWAY + path,
            headers={"X-API-Key": api_key, "Accept-Encoding": "gzip", "User-Agent": "FMZ-Quant-Bot/8.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                obj = json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt == 0:
                ra = int(e.headers.get("Retry-After") or 15)
                Sleep(ra * 1000)
                continue
            Log(f"HTTP 异常 {e.code} ({path}):", str(e))
            return None
        except Exception as e:
            Log(f"网络请求失败 ({path}):", str(e))
            return None

        if path.startswith("/api/lsr/consensus/"):
            if isinstance(obj, dict) and (obj.get("success") is False or obj.get("error") or str(obj.get("code", "")) == "40300"):
                return None
            return obj
        if path.startswith("/api/lsr/"):
            return obj if (isinstance(obj, dict) and obj.get("success") is True and str(obj.get("code", "0")) != "40300") else None
        return obj if (isinstance(obj, dict) and str(obj.get("code")) == "0") else None
    return None


def _cg_data(path, api_key):
    return (http_get_cg(path, api_key) or {}).get("data") or []


def _imb_rows(rows, kp, kn, ap="", an=""):
    p = sum(fval(x, kp) or (fval(x, ap) if ap else 0.0) for x in rows)
    n = sum(fval(x, kn) or (fval(x, an) if an else 0.0) for x in rows)
    return (p - n) / (p + n) if (p + n) > 0 else 0.0


def parse_cross_ex_funding_spread(fr_rows):
    """P3: 8h-normalized Binance vs OKX/Bybit/Bitget/Gate funding spread bonus."""
    out = {}
    for item in (fr_rows or []):
        sym = str((item or {}).get("symbol") or "").upper().removesuffix("USDT") if isinstance(item, dict) else ""
        if not sym:
            continue
        bn_r8, peer_map = None, {}
        for ex_row in (item.get("stablecoin_margin_list") or []):
            if not isinstance(ex_row, dict) or ex_row.get("funding_rate") is None:
                continue
            ex = str(ex_row.get("exchange") or "")
            if ex != "Binance" and ex not in PEER_EXCHANGES:
                continue
            r8 = float(ex_row["funding_rate"]) * (8.0 / max(1.0, float(ex_row.get("funding_rate_interval") or 8)))
            if ex == "Binance" and bn_r8 is None:
                bn_r8 = r8
            elif ex in PEER_EXCHANGES and ex not in peer_map:
                peer_map[ex] = r8
        if bn_r8 is None or not peer_map:
            continue
        spread_8h = bn_r8 - (sum(peer_map.values()) / len(peer_map))
        l_bon = clamp_val(0.015 + 0.030 * ((-spread_8h - 0.012) / 0.048), 0.015, 0.045) if spread_8h <= -0.012 else 0.0
        s_bon = clamp_val(0.015 + 0.030 * ((spread_8h - 0.012) / 0.048), 0.015, 0.045) if spread_8h >= 0.012 else 0.0
        out[sym] = {"spread_8h": round(spread_8h, 6), "long_arb_bonus": round(l_bon, 4), "short_arb_bonus": round(s_bon, 4)}
    return out


def compact_hm_snapshot(hm_data):
    """Compress 24h model1 heatmap to latest-3-column aggregated pool so 15m triggers need 0 HTTP calls."""
    d = hm_data.get("data") if (isinstance(hm_data, dict) and "y_axis" not in hm_data and isinstance(hm_data.get("data"), dict)) else hm_data
    if not isinstance(d, dict) or not d.get("y_axis") or not d.get("liquidation_leverage_data"):
        return None
    rows = [r for r in d["liquidation_leverage_data"] if isinstance(r, (list, tuple)) and len(r) >= 3]
    if not rows:
        return None
    mx, by_y = max(int(r[0]) for r in rows), {}
    for r in rows:
        if (mx - 2) <= int(r[0]) <= mx:
            by_y[int(r[1])] = round(by_y.get(int(r[1]), 0.0) + float(r[2] or 0.0), 2)
    return {"y_axis": d["y_axis"], "liquidation_leverage_data": [[mx, yi, u] for yi, u in sorted(by_y.items())], "price_candlesticks": (d.get("price_candlesticks") or [])[-1:]}


def eval_liquidation_heatmap(hm_data, cur_px, side, raw_sl, is_alpha=0):
    """P3: Evaluate 24h liquidation magnet bonus & push SL +0.45% past >=18% retail stop-hunt clusters (respecting P1/P2 bounds)."""
    base_sl = float(raw_sl)
    side_u = str(side or "LONG").upper()
    d = hm_data.get("data") if (isinstance(hm_data, dict) and "y_axis" not in hm_data and isinstance(hm_data.get("data"), dict)) else hm_data
    y_axis = (d.get("y_axis") if isinstance(d, dict) else None) or []
    candles = (d.get("price_candlesticks") if isinstance(d, dict) else None) or []
    liq_rows = [r for r in ((d.get("liquidation_leverage_data") if isinstance(d, dict) else None) or []) if isinstance(r, (list, tuple)) and len(r) >= 3]
    px = float(cur_px or 0.0) or (float(candles[-1][4]) if candles and len(candles[-1]) > 4 else 0.0)
    if px <= 0.0 or base_sl <= 0.0 or not y_axis or not liq_rows:
        return {"hm_bonus": 0.0, "adj_sl": round(base_sl, 4), "buffered": False}

    n_y, y_px_arr = len(y_axis), [float(v) for v in y_axis]
    max_x = max(int(r[0]) for r in liq_rows)
    by_y = {}
    for r in liq_rows:
        if (max_x - 2) <= int(r[0]) <= max_x and 0 <= int(r[1]) < n_y:
            yi = int(r[1])
            by_y[yi] = by_y.get(yi, 0.0) + float(r[2] or 0.0)

    above_usd = sum(u for yi, u in by_y.items() if px < y_px_arr[yi] <= px * 1.10)
    below_usd = sum(u for yi, u in by_y.items() if px * 0.90 <= y_px_arr[yi] < px)
    magnet_imb = (above_usd - below_usd) / (above_usd + below_usd + 1000.0)
    hm_bonus = clamp_val((0.045 if side_u == "LONG" else -0.045) * magnet_imb, -0.045, 0.045)

    band_lo, band_hi, side_pool = (
        (px * (1.0 - base_sl * 1.08), px * (1.0 - base_sl * 0.72), below_usd)
        if side_u == "LONG"
        else (px * (1.0 + base_sl * 0.72), px * (1.0 + base_sl * 1.08), above_usd)
    )
    max_sl_cap = 0.092 if side_u == "LONG" else (0.090 if int(is_alpha) == 1 else 0.086)
    adj_sl = base_sl
    if side_pool > 0.0:
        in_band = {yi: u for yi, u in by_y.items() if band_lo <= y_px_arr[yi] <= band_hi}
        best_dist = -1.0
        for yi, b_u in in_band.items():
            if b_u < in_band.get(yi - 1, 0.0) or b_u < in_band.get(yi + 1, 0.0):
                continue
            yp = y_px_arr[yi]
            c_u = sum(in_band.get(j, 0.0) for j in (yi - 1, yi, yi + 1) if 0 <= j < n_y and abs(y_px_arr[j] - yp) <= 0.0035 * px)
            if c_u >= 0.18 * side_pool:
                best_dist = max(best_dist, abs(yp - px) / px)
        if best_dist >= 0.0:
            adj_sl = clamp_val(best_dist + 0.0045, base_sl, max(base_sl, min(max_sl_cap, base_sl + 0.010)))
    return {"hm_bonus": round(hm_bonus, 4), "adj_sl": round(adj_sl, 4), "buffered": round(adj_sl, 4) > round(base_sl, 4)}


# ==============================================================================
# P2 + P1: ASYMMETRIC ANTI-WICK SL + STRICT CAUSAL 3x..20x TIER & SIZING ENGINE
# ==============================================================================

def compute_recent_upper_wick_ratio(closed_1h, closed_15m):
    max_uw = 0.0
    for bars, lookback in ((closed_1h, 6), (closed_15m, 12)):
        if not bars:
            continue
        for b in bars[-lookback:]:
            op, hi, cl = float(b["Open"]), float(b["High"]), float(b["Close"])
            if cl > 0 and hi > max(op, cl):
                max_uw = max(max_uw, (hi - max(op, cl)) / cl)
    return round(clamp_val(max_uw, 0.0, 0.085), 4)


def compute_v8_structural_sl(side, sigma_day, box_w_3h, atr_1h, struct_dist, is_alpha, upper_wick_ratio=0.0):
    sig = clamp_val(sigma_day, 0.04, 0.24)
    if not use_tight_mtf_sl:
        if side == "LONG":
            return round(clamp_val(1.40 * sig, 0.080, 0.135), 4)
        return 0.100 if (is_alpha == 1 or sig >= 0.13) else (0.085 if sig < 0.09 else 0.095)

    atr1 = clamp_val(atr_1h if atr_1h is not None else 0.28 * sig, 0.005, 0.060)
    box3 = clamp_val(box_w_3h if box_w_3h is not None else 0.52 * sig, 0.010, 0.120)
    if side == "LONG":
        anc = max(struct_dist, 0.75 * box3) if struct_dist is not None else box3
        raw_sl = 0.60 * (anc + 1.35 * atr1 + 0.0065) + 0.40 * (0.82 * sig)
        return round(clamp_val(raw_sl, 0.042, 0.092 if enable_p2_short_sl else 0.095), 4)

    if not enable_p2_short_sl:
        anc_s = max(struct_dist, 0.70 * box3) if struct_dist is not None else 0.85 * box3
        raw_sl_s = 0.62 * (anc_s + 1.10 * atr1 + 0.0050) + 0.38 * (0.68 * sig) + (0.006 if is_alpha == 1 else 0.0)
        return round(clamp_val(raw_sl_s, 0.038, 0.080), 4)

    wick = clamp_val(float(upper_wick_ratio or 0.0), 0.0, 0.085)
    anc_s = max(float(struct_dist), 0.70 * box3) if struct_dist is not None else 0.85 * box3
    dyn_pad = (
        0.42 * max(0.0, anc_s - 0.026)
        + 0.70 * max(0.0, atr1 - 0.012)
        + 0.55 * max(0.0, wick - 0.014)
        + 0.18 * max(0.0, sig - 0.080)
    )
    if int(is_alpha) == 1:
        return round(clamp_val(0.064 + dyn_pad, 0.064, 0.088), 4)
    return round(clamp_val(0.048 + dyn_pad, 0.048, 0.084), 4)


def eval_macro_tide_mult(side, macro_val):
    """Symmetric, cliff-free linear macro alignment scaling (zero hard bans, zero special-case exemptions)."""
    align = clamp_val(float(macro_val), -1.0, 1.0) * (1.0 if side == "LONG" else -1.0)
    return clamp_val(1.0 + 0.50 * align, 0.45, 1.15)


def compute_v8_leverage_and_size(side, score, min_sc, sigma_day, coin_sl, mtf_cnt, is_alpha, fund_pct, cur_eq, acct_dd, macro_val=0.0, spot_tk_12h=None):
    """Strict causal sizing: continuous macro tilt + realized volatility parity + `lev * coin_sl <= 0.85` (zero cliffs)."""
    mac_mult = eval_macro_tide_mult(side, macro_val)
    sig = clamp_val(sigma_day, 0.04, 0.24)
    adverse_carry = (side == "LONG" and fund_pct > 0.020) or (side == "SHORT" and fund_pct < -0.025)

    if not enable_v8_tiers:
        ap_sc = 0.68 if side == "LONG" else 0.62
        a_sc = 0.63 if side == "LONG" else 0.55
        b_sc = 0.58 if side == "LONG" else 0.50
        if is_alpha == 1 or adverse_carry or sig > 0.115 or coin_sl > 0.088:
            tier = "C"
        elif mtf_cnt >= 4 and score >= ap_sc and sig <= 0.082 and coin_sl <= 0.052:
            tier = "A+"
        elif mtf_cnt >= 3 and score >= a_sc and sig <= 0.102 and coin_sl <= 0.072:
            tier = "A"
        elif mtf_cnt >= 2 and score >= b_sc:
            tier = "B"
        else:
            tier = "C"
        if tier == "A+":
            raw_lev = int(clamp_val(round(15.0 + 5.0 * (0.65 * clamp_val((0.052 - coin_sl) / 0.010, 0.0, 1.0) + 0.35 * clamp_val((score - ap_sc) / 0.12, 0.0, 1.0))), 15, 20))
        elif tier == "A":
            raw_lev = int(clamp_val(round(10.0 + 4.0 * (0.55 * clamp_val((0.072 - coin_sl) / 0.024, 0.0, 1.0) + 0.45 * clamp_val((score - a_sc) / 0.18, 0.0, 1.0))), 10, 14))
        elif tier == "B":
            raw_lev = int(clamp_val(round(6.0 + 3.0 * (0.50 * clamp_val((0.088 - coin_sl) / 0.030, 0.0, 1.0) + 0.50 * clamp_val((score - b_sc) / 0.18, 0.0, 1.0))), 6, 9))
        else:
            raw_lev = int(clamp_val(round(3.0 + 3.0 * clamp_val(0.6 * clamp_val((0.145 - sig) / 0.075, 0.0, 1.0) - (0.25 if is_alpha == 1 else 0.0), 0.0, 1.0)), 3, 6))
        sdd_lev_cap = 5
        cap_l = {"A+": float(max_coin_exp_long_pct), "A": min(float(max_coin_exp_long_pct), 0.34), "B": min(float(max_coin_exp_long_pct), 0.26), "C": min(float(max_coin_exp_long_pct), 0.20)}
        cap_s = {"A+": float(max_coin_exp_short_pct), "A": min(float(max_coin_exp_short_pct), 0.26), "B": min(float(max_coin_exp_short_pct), 0.22), "C": min(float(max_coin_exp_short_pct), 0.17)}
    else:
        ap_sc, a_sc, b_sc = (0.68, 0.63, 0.58) if side == "LONG" else (0.62, 0.55, 0.50)
        if adverse_carry or coin_sl > 0.088:
            tier = "C"
        elif is_alpha == 1:
            tier = "B" if (side == "SHORT" and score >= 0.64 and mtf_cnt >= 4 and coin_sl <= 0.082) else "C"
        elif mtf_cnt >= 4 and score >= ap_sc and sig <= 0.082 and coin_sl <= 0.052:
            tier = "A+"
        elif mtf_cnt >= 3 and score >= a_sc and sig <= 0.104 and coin_sl <= 0.072:
            tier = "A"
        elif mtf_cnt >= 2 and score >= b_sc and sig <= 0.125:
            tier = "B"
        else:
            tier = "C"
        if tier == "A+":
            raw_lev = int(clamp_val(round(15.0 + 5.0 * (0.65 * clamp_val((0.052 - coin_sl) / 0.010, 0.0, 1.0) + 0.35 * clamp_val((score - ap_sc) / 0.12, 0.0, 1.0))), 15, 20))
        elif tier == "A":
            raw_lev = int(clamp_val(round(10.0 + 4.0 * (0.55 * clamp_val((0.072 - coin_sl) / 0.024, 0.0, 1.0) + 0.45 * clamp_val((score - a_sc) / 0.18, 0.0, 1.0))), 10, 14))
        elif tier == "B":
            raw_lev = int(clamp_val(round(7.0 + 3.0 * (0.50 * clamp_val((0.088 - coin_sl) / 0.030, 0.0, 1.0) + 0.50 * clamp_val((score - b_sc) / 0.18, 0.0, 1.0))), 7, 10))
        else:
            raw_lev = int(clamp_val(round(3.0 + 3.0 * clamp_val(0.60 * clamp_val((0.145 - sig) / 0.075, 0.0, 1.0) - (0.20 if is_alpha == 1 else 0.0), 0.0, 1.0)), 3, 6))
        sdd_lev_cap = 12  # Preserve free margin buffer during drawdown while smooth taper scales notional!
        if enable_smooth_engine:
            cap_sym = {"A+": float(max_coin_exp_long_pct), "A": min(float(max_coin_exp_long_pct), 0.22), "B": min(float(max_coin_exp_long_pct), 0.18), "C": min(float(max_coin_exp_long_pct), 0.14)}
            cap_l = cap_s = cap_sym
        else:
            cap_l = {"A+": float(max_coin_exp_long_pct), "A": min(float(max_coin_exp_long_pct), 0.35), "B": min(float(max_coin_exp_long_pct), 0.26), "C": min(float(max_coin_exp_long_pct), 0.20)}
            cap_s = {"A+": float(max_coin_exp_short_pct), "A": min(float(max_coin_exp_short_pct), 0.26), "B": min(float(max_coin_exp_short_pct), 0.23), "C": min(float(max_coin_exp_short_pct), 0.17)}

    max_iso_lev = max(1, int(math.floor((0.85 + 1e-12) / max(1e-4, coin_sl))))
    user_cap = int(max_lev_long if side == "LONG" else max_lev_short)
    eff_sdd_th = float(soft_dd_thresh) if enable_smooth_engine else (0.12 if enable_v8_tiers else float(soft_dd_thresh))
    in_soft_dd = (eff_sdd_th > 0 and acct_dd >= eff_sdd_th)
    lev = max(min(3, user_cap, max_iso_lev), min(raw_lev, max_iso_lev, user_cap))
    if in_soft_dd:
        lev = min(lev, sdd_lev_cap)

    if not in_soft_dd:
        dd_mult = 1.0
    elif enable_smooth_engine:
        dd_mult = clamp_val(1.0 - 4.0 * (acct_dd - eff_sdd_th), 0.50, 1.0)
    elif enable_v8_tiers:
        dd_mult = clamp_val(1.0 - 4.0 * (acct_dd - eff_sdd_th), 0.60, 1.0)
    else:
        dd_mult = 0.55
    vol_parity = clamp_val(0.080 / max(0.050, sig), 0.65, 1.15)
    norm_s = clamp_val((score - min_sc) / max(1e-6, 1.0 - min_sc), 0.0, 1.0)
    r_lo, r_hi = (float(risk_long_lo), float(risk_long_hi)) if side == "LONG" else (float(risk_short_lo), float(risk_short_hi))
    cap_map = cap_l if side == "LONG" else cap_s
    eff_risk = (r_lo + (r_hi - r_lo) * norm_s) * dd_mult * mac_mult * vol_parity
    eff_cap = cap_map[tier] * dd_mult * min(1.05, mac_mult)
    notional = math.floor((min(cur_eq * eff_cap, (cur_eq * eff_risk) / coin_sl) + 1e-9) * 100.0) / 100.0
    if notional < 350.0:
        return None
    return {"tier": tier, "lev": int(lev), "coin_sl": coin_sl, "notional": notional}


def score_long_mtf(gcode, mtf_4h_cnt, dq48, dq24, dq12, macro_dq, pos_7d, gl_pct7d, dgl48, dgl24, div_best, taker_12h, taker_4h, spot_tk_12h, fund_pct, dfu24, sigma_day, ema3_vs_9, dp24_now, macro_reg, extra_bonus=0.0):
    if fund_pct > float(max_entry_funding) or sigma_day > float(max_entry_sigma):
        return None
    if spot_tk_12h is not None and spot_tk_12h >= 0 and spot_tk_12h < 0.68:
        return None
    spot_adj = (clamp_val((spot_tk_12h - 1.0) / 0.35, -0.5, 1.0) * 0.05) if (spot_tk_12h is not None and spot_tk_12h > 0) else 0.0
    mac_val = clamp_val(float(macro_reg), -1.0, 1.0)
    mac_boost = 0.05 * max(0.0, mac_val)
    eff_min = float(min_long_score) + (0.06 * ((-mac_val - 0.20) / 0.80) if mac_val < -0.20 else 0.0)

    s_t1 = (
        0.35 * clamp_val((macro_dq - 0.04) / 0.34, 0.0, 1.0)
        + 0.35 * (1.0 - clamp_val(abs(pos_7d - 0.68) / 0.34, 0.0, 1.0))
        + 0.30 * clamp_val((0.68 - gl_pct7d) / 0.55, 0.0, 1.0)
    )
    eff_dq = max(dq48, dq24 * 1.15, dq12 * 1.30)
    eff_drop = max((-dgl48) if dgl48 < 9.0 else 0.0, (-dgl24 * 1.2) if dgl24 < 9.0 else 0.0)
    s_t2 = (
        0.30 * clamp_val((eff_dq - 0.13) / 0.32, 0.0, 1.0)
        + 0.30 * clamp_val((div_best + 0.02) / 0.30, 0.0, 1.0)
        + 0.25 * clamp_val((0.012 - fund_pct) / 0.040, 0.0, 1.0)
        + 0.15 * clamp_val((0.003 - dfu24) / 0.012, 0.0, 1.0)
    )
    tk12_term = (1.0 - clamp_val(abs(taker_12h - 0.96) / 0.26, 0.0, 1.0)) if (taker_12h is not None and taker_12h > 0) else 0.50
    tk4_term = clamp_val((taker_4h - 0.85) / 0.30, 0.0, 1.0) if (taker_4h is not None and taker_4h > 0) else 0.50
    s_t3 = 0.45 * clamp_val((0.135 - sigma_day) / 0.075, 0.0, 1.0) + 0.35 * tk12_term + 0.20 * tk4_term
    s_t4 = (
        0.55 * (1.0 - clamp_val(abs(ema3_vs_9 - 0.010) / 0.026, 0.0, 1.0))
        + 0.45 * (1.0 - clamp_val(abs(dp24_now - 0.030) / 0.11, 0.0, 1.0))
    )
    score = round(clamp_val(0.28 * s_t1 + 0.32 * s_t2 + 0.22 * s_t3 + 0.18 * s_t4 + 0.04 * clamp_val(eff_drop / 0.25, 0.0, 1.0) + spot_adj + mac_boost + extra_bonus, 0.0, 1.0), 4)
    if score < eff_min:
        return None
    gtag = "L8_1+2" if gcode == 3 else ("L8_1" if gcode == 1 else "L8_2")
    return {"score": score, "min_sc": eff_min, "gate": gtag, "mtf_base": int(mtf_4h_cnt)}


def score_short_mtf(mtf_4h_cnt, gl_now, gl_pct7d, pos_7d, dgl_best, dq_best, dp24, div_worst, taker_4h, tk_accel, spot_tk_12h, sliq_sh_12h, lliq_sh_12h, fund_pct, sigma_day, ema3_vs_9, oi_usd, vol24_usd, is_alpha, macro_reg, extra_bonus=0.0):
    if oi_usd < float(min_oi_usd) or vol24_usd < float(min_vol24_usd) or gl_now < float(min_short_gl_ratio) or fund_pct <= -0.035 or sigma_day > 0.175:
        return None
    if spot_tk_12h is not None and spot_tk_12h > 1.38:
        return None
    spot_adj = (clamp_val((1.0 - spot_tk_12h) / 0.35, -0.5, 1.0) * 0.05) if (spot_tk_12h is not None and spot_tk_12h > 0) else 0.0
    mac_val = clamp_val(float(macro_reg), -1.0, 1.0)
    mac_boost = 0.05 * max(0.0, -mac_val)
    eff_min = float(min_short_score) + (0.06 * ((mac_val - 0.20) / 0.80) if mac_val > 0.20 else 0.0)

    s_t1 = (
        0.40 * clamp_val((gl_now - 1.75) / 1.85, 0.0, 1.0)
        + 0.35 * clamp_val((gl_pct7d - 0.55) / 0.45, 0.0, 1.0)
        + 0.25 * (1.0 - clamp_val(abs(pos_7d - 0.42) / 0.34, 0.0, 1.0))
    )
    s_t2 = (
        0.35 * clamp_val((dgl_best - 0.08) / 0.22, 0.0, 1.0)
        + 0.30 * clamp_val((dq_best - 0.08) / 0.26, 0.0, 1.0)
        + 0.20 * clamp_val((-div_worst - 0.02) / 0.24, 0.0, 1.0)
        + 0.15 * clamp_val((fund_pct + 0.01) / 0.035, 0.0, 1.0)
    )
    tks_term = clamp_val((1.06 - taker_4h) / 0.28, 0.0, 1.0) if (taker_4h is not None and taker_4h > 0) else 0.50
    tka_term = clamp_val((-tk_accel + 0.04) / 0.22, 0.0, 1.0) if (taker_4h is not None and taker_4h > 0) else 0.50
    liq_term = clamp_val(1.0 - (sliq_sh_12h + 0.4 * max(0.0, lliq_sh_12h or 0.0)) / 0.70, 0.0, 1.0) if (sliq_sh_12h is not None and sliq_sh_12h >= 0) else 0.50
    s_t3 = 0.40 * tks_term + 0.25 * tka_term + 0.35 * liq_term
    s_t4 = (
        0.55 * (1.0 - clamp_val(abs(dp24 + 0.015) / 0.09, 0.0, 1.0))
        + 0.45 * clamp_val((0.010 - ema3_vs_9) / 0.035, 0.0, 1.0)
    )
    alpha_bonus = 0.04 if (is_alpha == 1 and oi_usd >= 5_000_000.0) else 0.0
    score = round(clamp_val(0.30 * s_t1 + 0.32 * s_t2 + 0.20 * s_t3 + 0.18 * s_t4 + alpha_bonus + spot_adj + mac_boost + extra_bonus, 0.0, 1.0), 4)
    if score < eff_min:
        return None
    return {"score": score, "min_sc": eff_min, "gate": "S8_ALP" if is_alpha == 1 else "S8_MB", "mtf_base": int(mtf_4h_cnt)}


# ==============================================================================
# P5: CAUSAL 15m-4H FRACTAL (C2 SWEEP + CISD + XC2 + SD) + 1h/15m TRIGGER ENGINE
# ==============================================================================

def detect_htf_c2_sweep(closed_4h, now_ms, side):
    """Zero-lookahead HTF 4H C2 sweep & reclaim in C3 (phase=1) or C4 (phase=2) (openSourceFractal.pine)."""
    c4 = [b for b in (closed_4h or []) if int(b["Time"]) + 14400000 <= now_ms]
    if len(c4) < 2 or not (0 <= now_ms - (int(c4[-1]["Time"]) + 14400000) < 14400000):
        return None
    is_l = side == "LONG"

    def _pair(c1, c2):
        if int(c2["Time"]) - int(c1["Time"]) != 14400000:
            return None
        h1, l1 = float(c1["High"]), float(c1["Low"])
        h2, l2, cl2 = float(c2["High"]), float(c2["Low"]), float(c2["Close"])
        if is_l and l2 < l1 < cl2:
            return {"c1_level": l1, "extreme": l2, "eq_c2": 0.5 * (h2 + l2)}
        if (not is_l) and cl2 < h1 < h2:
            return {"c1_level": h1, "extreme": h2, "eq_c2": 0.5 * (h2 + l2)}
        return None

    p1 = _pair(c4[-2], c4[-1])
    if p1:
        return {"side": side, "phase": 1, "c2_open_ms": int(c4[-1]["Time"]), "eq_c3": None, **p1}
    p2 = _pair(c4[-3], c4[-2]) if (len(c4) >= 3 and int(c4[-1]["Time"]) - int(c4[-2]["Time"]) == 14400000) else None
    if p2:
        c3_h, c3_l, c3_c = float(c4[-1]["High"]), float(c4[-1]["Low"]), float(c4[-1]["Close"])
        valid_c3 = (c3_l >= p2["extreme"] and c3_c >= p2["eq_c2"]) if is_l else (c3_h <= p2["extreme"] and c3_c <= p2["eq_c2"])
        if valid_c3:
            return {"side": side, "phase": 2, "c2_open_ms": int(c4[-2]["Time"]), "eq_c3": 0.5 * (c3_h + c3_l), **p2}
    return None


def eval_fractal_c2_cisd_15m(closed_4h, closed_15m, px_now, now_ms, side):
    """Causal 15m CISD confirmation + XC2 invalidation + -2/-2.5 SD anti-chase gate."""
    htf = detect_htf_c2_sweep(closed_4h, now_ms, side)
    if not htf or px_now <= 0:
        return None
    c15 = closed_15m or []
    c2_t0 = htf["c2_open_ms"]
    c2_ix = [k for k, b in enumerate(c15) if c2_t0 <= int(b["Time"]) < c2_t0 + 14400000]
    if len(c15) < 4 or not c2_ix:
        return None
    is_bull = side == "LONG"
    ext_15 = min(float(c15[k]["Low"]) for k in c2_ix) if is_bull else max(float(c15[k]["High"]) for k in c2_ix)
    c2_ext = min(htf["extreme"], ext_15) if is_bull else max(htf["extreme"], ext_15)
    if (is_bull and c2_ext >= htf["c1_level"]) or ((not is_bull) and c2_ext <= htf["c1_level"]):
        return None
    sw = max(k for k in c2_ix if (float(c15[k]["Low"]) <= ext_15 + 1e-12 if is_bull else float(c15[k]["High"]) >= ext_15 - 1e-12))

    def _ohlc(k):
        return float(c15[k]["Open"]), float(c15[k]["High"]), float(c15[k]["Low"]), float(c15[k]["Close"])

    o0, h0, l0, cl0 = _ohlc(sw)
    cisd_lvl = None
    if sw >= 1:
        o1, _, _, cl1 = _ohlc(sw - 1)
        if (is_bull and cl0 <= o0 and cl1 >= o1 and not (cl0 == o0 and cl1 == o1)) or ((not is_bull) and cl0 >= o0 and cl1 <= o1 and not (cl0 == o0 and cl1 == o1)):
            cisd_lvl = o0
        else:
            for i in range(2, min(10, sw) + 1):
                oi, hi, li, cli = _ohlc(sw - i)
                op, _, _, clp = _ohlc(sw - i + 1)
                if (is_bull and li < l0) or ((not is_bull) and hi > h0):
                    break
                if (is_bull and cli >= oi and clp < op) or ((not is_bull) and cli <= oi and clp > op):
                    lvl = op
                    for j in range(i - 1, -1, -1):
                        oj, _, _, clj = _ohlc(sw - j)
                        if (is_bull and clj < oj and oj > lvl) or ((not is_bull) and clj > oj and oj < lvl):
                            lvl = oj
                    cisd_lvl = ((h0 if cl0 > o0 else o0) if lvl < o0 else lvl) if is_bull else ((l0 if cl0 < o0 else o0) if lvl > o0 else lvl)
                    break
    if cisd_lvl is None:
        return None
    post = c15[sw + 1:]
    xc2 = (px_now < c2_ext or any(float(b["Low"]) < c2_ext for b in post)) if is_bull else (px_now > c2_ext or any(float(b["High"]) > c2_ext for b in post))
    p_rng = (cisd_lvl - c2_ext) if is_bull else (c2_ext - cisd_lvl)
    if xc2 or p_rng <= 0:
        return None
    if htf["phase"] == 2 and htf["eq_c3"] is not None:
        c4_t0 = c2_t0 + 28800000
        pre_ok = any((float(b["Close"]) > cisd_lvl if is_bull else float(b["Close"]) < cisd_lvl) for b in post if int(b["Time"]) < c4_t0)
        c4_b = [b for b in post if int(b["Time"]) >= c4_t0]
        if (not pre_ok) and c4_b:
            c4_o = float(c4_b[0]["Open"])
            if any((float(b["Close"]) < min(c4_o, htf["eq_c3"]) if is_bull else float(b["Close"]) > max(c4_o, htf["eq_c3"])) for b in c4_b):
                return None
    sgn = 1.0 if is_bull else -1.0
    sd25_px = cisd_lvl + sgn * 2.5 * p_rng
    lc = float(c15[-1]["Close"])
    conf_cnt = sum(1 for b in post if (float(b["Close"]) > cisd_lvl if is_bull else float(b["Close"]) < cisd_lvl))
    if not (1 <= conf_cnt <= 3):
        return None
    if not ((cisd_lvl < lc <= sd25_px and cisd_lvl < px_now <= sd25_px) if is_bull else (sd25_px > 0 and sd25_px <= lc < cisd_lvl and sd25_px <= px_now < cisd_lvl)):
        return None
    return {"phase": htf["phase"], "s_dist": max(0.008, abs(px_now - c2_ext) / px_now), "tag": f"FRAC_C2P{htf['phase']}"}


def get_4h_anchors_and_closed(swap, now_ms):
    recs = _safe_records(swap, PERIOD_H4)
    if not recs or len(recs) < 14:
        return None, None, []
    cur_4h = (now_ms // 14400000) * 14400000
    t24 = cur_4h - 24 * 3600 * 1000
    t48 = cur_4h - 48 * 3600 * 1000
    c24 = c48 = None
    for b in reversed(recs):
        bt = int(b["Time"])
        if c24 is None and bt <= t24:
            c24 = float(b["Open"]) if bt == t24 else float(b["Close"])
        if c48 is None and bt <= t48:
            c48 = float(b["Open"]) if bt == t48 else float(b["Close"])
            break
    closed_4h = [b for b in recs if int(b["Time"]) + 14400000 <= now_ms]
    return c24, c48, closed_4h


def eval_1h_structure_and_atr(swap, now_ms, side):
    recs1h = _safe_records(swap, PERIOD_H1)
    if not recs1h or len(recs1h) < 16:
        return True, 0, None, []
    closed = [b for b in recs1h if int(b["Time"]) + 3600000 <= now_ms]
    if len(closed) < 15:
        return True, 0, None, []
    sub = closed[-30:]
    e8 = e21 = float(sub[0]["Close"])
    for b in sub[1:]:
        cl = float(b["Close"])
        e8 = (2.0 / 9.0) * cl + (7.0 / 9.0) * e8
        e21 = (2.0 / 22.0) * cl + (20.0 / 22.0) * e21
    last_c = float(sub[-1]["Close"])
    trs = []
    for k in range(max(1, len(sub) - 14), len(sub)):
        hi, lo, pc = float(sub[k]["High"]), float(sub[k]["Low"]), float(sub[k - 1]["Close"])
        if pc > 0:
            trs.append(max(hi - lo, abs(hi - pc), abs(lo - pc)) / pc)
    atr_1h = (sum(trs) / len(trs)) if trs else None
    if side == "LONG":
        if e21 > 0 and last_c < e21 * 0.965 and e8 < e21 * 0.985:
            return False, 0, atr_1h, sub
        aligned = 1 if (last_c >= e8 and e8 >= e21 * 0.996) else 0
        return True, aligned, atr_1h, sub
    if e21 > 0 and last_c > e21 * 1.035 and e8 > e21 * 1.015:
        return False, 0, atr_1h, sub
    aligned = 1 if (last_c <= e8 and e8 <= e21 * 1.004) else 0
    return True, aligned, atr_1h, sub


def check_mtf_1h_15m_trigger(swap, now_ms, side, c24, c48, closed_4h, gate_code=1, smt_legs=0, spot_tk_12h=None):
    """Dual-mode complementary OR trigger: 15m 3h coil breakout OR Coinglass+SMT-verified 15m-4H Fractal C2+CISD."""
    tk = _safe_ticker(swap)
    if not check_spread_ok(tk):
        return False, 0.0, None, None, None, 0, 0.0, 0.0, ""
    px_now = float(tk["Last"])

    if side == "LONG":
        l1_ok = bool(c48 and c48 > 0 and (-0.12 <= (px_now / c48 - 1.0) <= 0.24))
        l2_ok = bool(c24 and c24 > 0 and (-0.10 <= (px_now / c24 - 1.0) <= 0.22))
        if (gate_code == 1 and not l1_ok) or (gate_code == 2 and not l2_ok) or (gate_code == 3 and not (l1_ok or l2_ok)):
            return False, px_now, None, None, None, 0, 0.0, 0.0, ""
    else:
        if (c24 and c24 > 0 and (px_now / c24 - 1.0) > 0.055) or (c48 and c48 > 0 and (px_now / c48 - 1.0) > 0.095):
            return False, px_now, None, None, None, 0, 0.0, 0.0, ""

    h1_ok, h1_aligned, atr_1h, closed_1h = eval_1h_structure_and_atr(swap, now_ms, side)
    if not h1_ok:
        return False, px_now, None, atr_1h, None, 0, 0.0, 0.0, ""

    recs15 = _safe_records(swap, PERIOD_M15)
    if not recs15 or len(recs15) < 15:
        return False, px_now, None, atr_1h, None, h1_aligned, 0.0, 0.0, ""
    closed = [b for b in recs15 if int(b["Time"]) + 900000 <= now_ms]
    if len(closed) < 13:
        return False, px_now, None, atr_1h, None, h1_aligned, 0.0, 0.0, ""

    uw_ratio = compute_recent_upper_wick_ratio(closed_1h, closed)
    last_b = closed[-1]
    prior_box = closed[-13:-1]
    box_high = max(float(b["High"]) for b in prior_box)
    box_low = min(float(b["Low"]) for b in prior_box)
    box_c_hi = max(float(b["Close"]) for b in prior_box)
    box_c_lo = min(float(b["Close"]) for b in prior_box)
    avg_vol = sum(float(b["Volume"]) for b in prior_box) / len(prior_box)
    last_c, last_o, last_v = float(last_b["Close"]), float(last_b["Open"]), float(last_b["Volume"])
    if last_o <= 0 or px_now <= 0 or box_c_hi <= 0 or box_c_lo <= 0:
        return False, px_now, None, atr_1h, None, h1_aligned, uw_ratio, 0.0, ""

    box_w_3h = max(0.008, (box_high - box_low) / px_now)
    vol_ok = (avg_vol <= 0) or (last_v >= 1.05 * avg_vol)
    v_mult = (last_v / avg_vol) if avg_vol > 0 else 1.0

    brk_hit, brk_s_dist, brk_tag = False, None, ""
    if side == "LONG":
        bar_jump = last_c / last_o - 1.0
        broke_out = (last_c >= box_c_hi and last_c > last_o and px_now >= box_c_hi * 0.997) or (px_now > box_high and last_c >= last_o)
        if broke_out and vol_ok and bar_jump <= 0.08:
            brk_hit, brk_s_dist, brk_tag = True, max(0.008, (px_now - box_low) / px_now), f"BRK15m({v_mult:.1f}x)"
    else:
        bar_drop = 1.0 - last_c / last_o
        broke_down = (last_c <= box_c_lo) and (last_c < last_o) and (px_now <= box_c_lo * 1.003)
        if broke_down and vol_ok and (0.0 < bar_drop <= 0.07):
            brk_hit, brk_s_dist, brk_tag = True, max(0.008, (box_high - px_now) / px_now), f"SHRT15m({v_mult:.1f}x)"

    frac_res = None
    if enable_fractal_cisd and closed_4h and smt_legs >= 2:
        # Strict Derivatives SMT >= 2 legs required for standalone Fractal C2+CISD (confirming Canto Lab's EMH finding!)
        frac_cand = eval_fractal_c2_cisd_15m(closed_4h, closed, px_now, now_ms, side)
        if frac_cand and ((last_c > last_o and last_v >= 0.85 * avg_vol) if side == "LONG" else (last_c < last_o and last_v >= 0.85 * avg_vol)):
            frac_res = frac_cand

    if not brk_hit and not frac_res:
        return False, px_now, box_w_3h, atr_1h, None, h1_aligned, uw_ratio, 0.0, ""

    if brk_hit and frac_res:
        s_dist = min(brk_s_dist, frac_res["s_dist"])
        tag = f"{brk_tag}+{frac_res['tag']}"
        frac_bonus = 0.020
        h1_out = min(2, h1_aligned + 1)
    elif brk_hit:
        s_dist, tag = brk_s_dist, brk_tag
        frac_bonus = 0.015 if (enable_fractal_cisd and smt_legs >= 2) else 0.0
        h1_out = h1_aligned
    else:
        s_dist, tag = frac_res["s_dist"], f"{frac_res['tag']}({v_mult:.1f}x)"
        frac_bonus = 0.015
        h1_out = max(1, h1_aligned)

    return True, px_now, box_w_3h, atr_1h, s_dist, h1_out, uw_ratio, round(frac_bonus, 4), tag


def is_15m_trend_broken(swap, now_ms, side):
    recs15 = _safe_records(swap, PERIOD_M15)
    if not recs15 or len(recs15) < 26:
        return False
    closed = [b for b in recs15 if int(b["Time"]) + 900000 <= now_ms]
    if len(closed) < 24:
        return False
    sma_6h = sum(float(b["Close"]) for b in closed[-24:]) / 24.0
    last_c = float(closed[-1]["Close"])
    return (last_c < sma_6h * 0.995) if side == "LONG" else (last_c > sma_6h * 1.005)


# ==============================================================================
# CROSS-MARGIN LIQUIDATION-IMMUNITY BUDGET + MACRO-AWARE 5x BTC RESIDUAL HEDGE
# ==============================================================================

def _eff_sl_for_budget(p):
    """Contradiction #9 fix: be_locked / pyramided / partial-TP positions carry 1.5% gap-slippage risk in SL budget."""
    if enable_v8_tiers and (p.get("be_locked") or p.get("pyramid_done") or p.get("partial_done")):
        return 0.015
    return float(p["coin_sl"])


def get_portfolio_totals(positions, exclude_sym=None):
    n_long = n_short = 0
    long_u = short_u = alt_margin = long_sl_u = short_sl_u = hedge_long_u = 0.0
    for k, p in positions.items():
        if k == exclude_sym:
            continue
        n_val = p["qty"] * p["ct_val"] * p["last_px"]
        alt_margin += n_val / max(1, int(p["lev"]))
        eff_sl = _eff_sl_for_budget(p)
        if p["side"] == "SHORT":
            n_short += 1
            short_u += n_val
            short_sl_u += n_val * eff_sl
        else:
            n_long += 1
            long_u += n_val
            long_sl_u += n_val * eff_sl
            # Contradiction #10 fix: avoid over-hedging house-money add-on slice while keeping 100% long_u in crash_floor
            hedge_long_u += n_val * (0.85 if (enable_pyramid and p.get("pyramid_done") and p.get("be_locked")) else 1.0)
    return n_long, n_short, long_u, short_u, alt_margin, long_sl_u, short_sl_u, hedge_long_u


def _macro_hedge_db_beta(macro_val):
    if enable_smooth_engine:
        if macro_val >= 0.14:
            return 0.72, 0.28
        if macro_val <= -0.12:
            return 0.16, 0.68
        return 0.42, 0.45
    if macro_val >= 0.12:
        return 0.35, 0.55
    if macro_val <= -0.12:
        return 0.15, 0.75
    return 0.25, 0.65


def _stressed_crash20_loss(long_u, short_u, btc_short_u):
    down_unif = 0.20 * (long_u - short_u - btc_short_u)
    down_stress = 0.20 * long_u - 0.15 * short_u - 0.12 * btc_short_u
    up_unif = 0.20 * (short_u + btc_short_u - long_u)
    up_stress = 0.20 * short_u + 0.12 * btc_short_u - 0.15 * long_u
    return max(0.0, down_unif, down_stress, up_unif, up_stress)


def compute_target_btc_short(long_u, short_u, alt_margin, cur_eq, macro_val, hedge_long_u=None):
    btc_lev = 5
    if not hedge_btc or cur_eq <= 0:
        return 0.0, btc_lev
    db_pct, h_beta = _macro_hedge_db_beta(macro_val)
    eff_lu = long_u if hedge_long_u is None else hedge_long_u
    net_alt = eff_lu - short_u
    deadband = db_pct * cur_eq
    crash_floor = max(0.0, (0.20 * long_u - 0.15 * short_u - float(max_crash20_loss_pct) * cur_eq) / 0.12)
    excess = h_beta * (net_alt - deadband) if net_alt > deadband else 0.0
    raw_target = max(excess, crash_floor)
    if raw_target <= 0.0:
        return 0.0, btc_lev
    avail_margin = max(0.0, float(max_margin_util_pct) * cur_eq - alt_margin)
    return max(0.0, min(raw_target, avail_margin * btc_lev)), btc_lev


def sync_residual_btc_hedge(positions, mkts, cur_eq, macro_val, is_bt):
    btc_swap = "BTC_USDT.swap"
    btc_m = mkts.get(btc_swap) or {}
    ct_val = float(btc_m.get("CtVal") or 1.0)
    prec = int(btc_m.get("AmountPrecision") or 3)
    min_qty = float(btc_m.get("MinQty") or 0.001)

    tk = exchange.GetTicker(btc_swap)
    if not tk or tk["Last"] <= 0:
        return
    btc_px = float(tk["Last"])

    _, _, long_u, short_u, alt_margin, _, _, hedge_long_u = get_portfolio_totals(positions)
    target_usdt, btc_lev = compute_target_btc_short(long_u, short_u, alt_margin, cur_eq, macro_val, hedge_long_u)

    cur_qty = 0.0
    for pos in (exchange.GetPositions(btc_swap) or []):
        if pos["Type"] == PD_SHORT:
            cur_qty += float(pos["Amount"])
    cur_usdt = cur_qty * ct_val * btc_px
    diff_usdt = target_usdt - cur_usdt
    rebal_band = max(450.0, 0.055 * cur_eq) if enable_smooth_engine else max(250.0, 0.03 * cur_eq)

    if target_usdt == 0.0 and cur_qty > 0:
        smart_order(mkts, btc_swap, "closesell", cur_qty, "净敞口内生抵消_平BTC对冲", urgent=False, is_bt=is_bt, use_maker=bool(enable_maker_exec))
        return
    if abs(diff_usdt) < rebal_band:
        return
    delta_qty = round_qty(abs(diff_usdt) / btc_px / ct_val, prec)
    if delta_qty < min_qty:
        return
    if cur_qty == 0:
        try:
            exchange.SetMarginLevel(btc_swap, btc_lev)
        except Exception:
            exchange.SetMarginLevel(btc_lev)
    if diff_usdt > 0:
        smart_order(mkts, btc_swap, "sell", delta_qty, f"宏观残差BTC对冲 ${target_usdt:.0f}", urgent=False, is_bt=is_bt, use_maker=bool(enable_maker_exec))
    else:
        close_q = min(cur_qty, delta_qty)
        if close_q >= min_qty:
            smart_order(mkts, btc_swap, "closesell", close_q, f"减残差BTC对冲 ${target_usdt:.0f}", urgent=False, is_bt=is_bt, use_maker=bool(enable_maker_exec))


def side_sector_allowed(positions, side, sec, exclude_sym=None):
    cap = int(max_per_sector) + (1 if sec == "Other" else 0)
    cnt = sum(1 for k, p in positions.items() if k != exclude_sym and p["side"] == side and p["sector"] == sec)
    return cnt < cap


def clip_v8_notional_to_budget(positions, side, raw_notional, lev, coin_sl, cur_eq, acct_dd, macro_val, exclude_sym=None, add_to_sym=None):
    """Enforce configured gross cap, <=42% IM, same-side SL risk cap (1.5% gap risk once be_locked), and crash20 loss cap."""
    is_add = (add_to_sym is not None and add_to_sym in positions)
    if cur_eq <= 0 or raw_notional <= 0 or coin_sl <= 0 or (float(circuit_breaker_dd) > 0 and acct_dd >= float(circuit_breaker_dd)):
        return 0.0
    n_l, n_s, long_u, short_u, alt_m, long_sl_u, short_sl_u, hedge_lu = get_portfolio_totals(positions, exclude_sym=exclude_sym)
    if not is_add:
        if (n_l + n_s) >= int(max_total_slots):
            return 0.0
        if (side == "LONG" and n_l >= int(max_long_slots)) or (side == "SHORT" and n_s >= int(max_short_slots)):
            return 0.0
        eff_lev = max(1, min(int(lev), int(math.floor((0.85 + 1e-12) / coin_sl))))
        min_ord = 350.0
    else:
        eff_lev = max(1, int(positions[add_to_sym]["lev"]))  # Contradiction #4 fix: reuse open p["lev"]
        min_ord = 150.0

    add_cur_n = add_cur_sl = 0.0
    if is_add:
        ap = positions[add_to_sym]
        add_cur_n = ap["qty"] * ap["ct_val"] * ap["last_px"]
        add_cur_sl = add_cur_n * _eff_sl_for_budget(ap)

    gap_r = 0.015
    cur_side_sl = (long_sl_u if side == "LONG" else short_sl_u) - (add_cur_sl if is_add else 0.0)
    rem_gross = float(max_gross_exp_pct) * cur_eq - (long_u + short_u)
    m_cap = float(max_margin_util_pct) * cur_eq
    sl_cap = float(max_side_sl_risk_pct) * cur_eq
    cr_cap = float(max_crash20_loss_pct) * cur_eq
    rem_sl_notional = (sl_cap - cur_side_sl - (add_cur_n * gap_r if is_add else 0.0)) / (gap_r if is_add else coin_sl)
    hi = math.floor((min(raw_notional, rem_gross, rem_sl_notional) + 1e-9) * 100.0) / 100.0
    if hi < min_ord:
        return 0.0

    def fits(cand_n):
        nl = long_u + (cand_n if side == "LONG" else 0.0)
        ns = short_u + (cand_n if side == "SHORT" else 0.0)
        nhl = hedge_lu + (cand_n * (0.85 if is_add else 1.0) if side == "LONG" else 0.0)
        nm = alt_m + cand_n / eff_lev
        new_sl = cur_side_sl + ((add_cur_n + cand_n) * gap_r if is_add else cand_n * coin_sl)
        if new_sl > sl_cap + 1e-9:
            return False
        btc_t, btc_l = compute_target_btc_short(nl, ns, nm, cur_eq, macro_val, nhl)
        if (nm + btc_t / max(1, btc_l)) > m_cap + 1e-9:
            return False
        return _stressed_crash20_loss(nl, ns, btc_t) <= cr_cap + 1e-9

    if fits(hi):
        return hi
    if not fits(min_ord):
        return 0.0
    lo = min_ord
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        if fits(mid):
            lo = mid
        else:
            hi = mid
    best = math.floor((lo + 1e-9) * 100.0) / 100.0
    return best if (best >= min_ord and fits(best)) else 0.0


# ==============================================================================
# FULL LIVE COINGLASS PRO + LSR PRO + P3 4-PHASE NON-BLOCKING FUSION ENGINE
# ==============================================================================

def refresh_live_macro_state(now_sec, api_key):
    cur_4h_ms = (now_sec // 14400) * 14400 * 1000
    cb = [x for x in _cg_data("/api/coinbase-premium-index?interval=4h&limit=8", api_key) if "time" in x and norm_ms(x["time"]) < cur_4h_ms]
    cb_now = fval(cb[-1], "premium_rate") if cb else 0.0
    cb_chg = cb_now - (fval(cb[-7 if len(cb) >= 7 else 0], "premium_rate") if cb else 0.0)
    s_cb = clamp_val(0.65 * (cb_now / 0.08) + 0.35 * (cb_chg / 0.06), -1.0, 1.0)

    fg_d = (http_get_cg("/api/index/fear-greed-history", api_key) or {}).get("data") or {}
    fg = float((fg_d.get("data_list") or [50.0])[-1]) if isinstance(fg_d, dict) else 50.0
    s_fg = clamp_val((fg - 50.0) / 35.0, -1.0, 1.0)

    sp_b = [x for x in _cg_data("/api/spot/aggregated-taker-buy-sell-volume/history?exchange_list=Binance,OKX,Bybit&symbol=BTC&interval=4h&limit=8", api_key) if int(x.get("time", 0)) < cur_4h_ms]
    sp_e = [x for x in _cg_data("/api/spot/aggregated-taker-buy-sell-volume/history?exchange_list=Binance,OKX,Bybit&symbol=ETH&interval=4h&limit=8", api_key) if int(x.get("time", 0)) < cur_4h_ms]
    cvd_b = 0.60 * _imb_rows(sp_b[-6:], "aggregated_buy_volume_usd", "aggregated_sell_volume_usd") + 0.40 * _imb_rows(sp_b[-2:], "aggregated_buy_volume_usd", "aggregated_sell_volume_usd")
    cvd_e = 0.60 * _imb_rows(sp_e[-6:], "aggregated_buy_volume_usd", "aggregated_sell_volume_usd") + 0.40 * _imb_rows(sp_e[-2:], "aggregated_buy_volume_usd", "aggregated_sell_volume_usd")
    s_spot = clamp_val((0.65 * cvd_b + 0.35 * cvd_e) / 0.09, -1.0, 1.0)

    ob_b = [x for x in _cg_data("/api/futures/orderbook/aggregated-ask-bids-history?exchange_list=Binance,OKX,Bybit&symbol=BTC&interval=4h&limit=8", api_key) if int(x.get("time", 0)) < cur_4h_ms]
    ob_e = [x for x in _cg_data("/api/futures/orderbook/aggregated-ask-bids-history?exchange_list=Binance,OKX,Bybit&symbol=ETH&interval=4h&limit=8", api_key) if int(x.get("time", 0)) < cur_4h_ms]
    s_ob = clamp_val((0.65 * _imb_rows(ob_b[-4:], "aggregated_bids_usd", "aggregated_asks_usd", "bids_usd", "asks_usd") + 0.35 * _imb_rows(ob_e[-4:], "aggregated_bids_usd", "aggregated_asks_usd", "bids_usd", "asks_usd")) / 0.18, -1.0, 1.0)

    tp_b = [x for x in _cg_data("/api/futures/top-long-short-position-ratio/history?exchange=Binance&symbol=BTCUSDT&interval=4h&limit=4", api_key) if int(x.get("time", 0)) < cur_4h_ms]
    ta_b = [x for x in _cg_data("/api/futures/top-long-short-account-ratio/history?exchange=Binance&symbol=BTCUSDT&interval=4h&limit=4", api_key) if int(x.get("time", 0)) < cur_4h_ms]
    wc_b = (float(tp_b[-1]["top_position_long_short_ratio"]) / float(ta_b[-1]["top_account_long_short_ratio"]) - 1.0) if (tp_b and ta_b and float(ta_b[-1].get("top_account_long_short_ratio") or 0) > 0) else 0.0
    s_wc = clamp_val(wc_b / 0.25, -1.0, 1.0)

    reg = round(clamp_val(0.28 * s_cb + 0.30 * s_spot + 0.18 * s_ob + 0.14 * s_wc + 0.10 * s_fg, -1.0, 1.0), 4)
    LIVE_MACRO_STATE.update({"macro_regime": reg, "cb_prem": cb_now, "fg_index": fg, "btc_spot_cvd": round(cvd_b, 4), "ts": now_sec})
    return dict(LIVE_MACRO_STATE)


def extract_cm_mtf_features(row):
    dp = {h: fval(row, f"price_change_percent_{h}") / 100.0 for h in ("5m", "15m", "30m", "1h", "4h", "12h", "24h")}
    doi_q = {h: (1.0 + fval(row, f"open_interest_change_percent_{h}") / 100.0) / max(0.25, 1.0 + dp[h]) - 1.0 for h in ("5m", "15m", "30m", "1h", "4h", "24h")}
    oiv = {h: fval(row, f"oi_vol_ratio_change_percent_{h}") / 100.0 for h in ("1h", "4h", "24h")}
    tlsr = {h: (fval(row, f"long_short_ratio_{h}", 1.0) or 1.0) for h in ("5m", "15m", "30m", "1h", "4h", "12h", "24h")}
    fa1h, fa4h = tlsr["1h"] / max(0.2, tlsr["24h"]) - 1.0, tlsr["4h"] / max(0.2, tlsr["24h"]) - 1.0
    f_micro = (0.30 * tlsr["5m"] + 0.35 * tlsr["15m"] + 0.35 * tlsr["30m"]) / max(0.2, tlsr["12h"]) - 1.0
    sliq_sh = {h: fval(row, f"short_liquidation_usd_{h}") / (fval(row, f"short_liquidation_usd_{h}") + fval(row, f"long_liquidation_usd_{h}") + 1000.0) for h in ("1h", "4h", "12h", "24h")}
    lliq_sh = {h: fval(row, f"long_liquidation_usd_{h}") / (fval(row, f"short_liquidation_usd_{h}") + fval(row, f"long_liquidation_usd_{h}") + 1000.0) for h in ("1h", "4h", "12h", "24h")}
    liq_sk = {h: sliq_sh[h] - lliq_sh[h] for h in ("1h", "4h", "12h", "24h")}
    f_oi, f_vol = fval(row, "avg_funding_rate_by_oi"), fval(row, "avg_funding_rate_by_vol")
    oi_imp = 0.45 * doi_q["1h"] + 0.25 * doi_q["30m"] + 0.20 * doi_q["15m"] + 0.10 * doi_q["5m"]
    sticky = clamp_val(0.45 * oiv["1h"] + 0.35 * oiv["4h"] + 0.20 * oiv["24h"], -0.4, 0.4)
    mom_turn = clamp_val(0.4 * dp["1h"] + 0.35 * dp["30m"] + 0.25 * dp["5m"] - 0.25 * dp["12h"], -0.15, 0.15)
    liq_cas = 0.45 * liq_sk["1h"] + 0.30 * liq_sk["4h"] + 0.15 * liq_sk["12h"] + 0.10 * liq_sk["24h"]
    flow_cmp = 0.50 * fa1h + 0.30 * fa4h + 0.20 * f_micro
    f_adj = clamp_val(-1.5 * (f_oi - f_vol), -0.03, 0.03)
    l_bon = clamp_val(0.20 * oi_imp + 0.08 * doi_q["4h"] + 0.04 * sticky + 0.06 * mom_turn + 0.05 * flow_cmp + 0.04 * liq_cas + f_adj, -0.05, 0.07)
    s_bon = clamp_val(0.14 * max(0.0, doi_q["24h"] - dp["24h"]) - 0.06 * mom_turn - 0.05 * flow_cmp - 0.04 * liq_cas - f_adj, -0.05, 0.07)
    return {
        "dp": dp, "doi_real": doi_q, "taker_lsr": tlsr, "sliq_share": sliq_sh, "lliq_share": lliq_sh,
        "fund_oi": f_oi, "fund_skew": f_oi - f_vol, "long_mtf_bonus": round(l_bon, 4), "short_mtf_bonus": round(s_bon, 4),
        "long_pre_rank": round(2.5 * l_bon + 0.3 * max(0.0, doi_q["4h"]), 4),
        "short_pre_rank": round(2.5 * s_bon + 0.2 * max(0.0, doi_q["24h"]), 4),
    }


def eval_lsr_trapped(rec, cur_px):
    if not rec or cur_px <= 0:
        return {"long_lsr_bonus": 0.0, "short_lsr_bonus": 0.0}
    r, r30, wr = rec.get("ratio"), rec.get("ratio_30m"), rec.get("whale_ratio")
    d_imp = 0.2 * (rec.get("delta_2m") or 0.0) + 0.4 * (rec.get("delta_30m") or 0.0) + 0.4 * (rec.get("delta_4h") or 0.0)
    w_imp = 0.5 * (rec.get("whale_delta_30m") or 0.0) + 0.5 * (rec.get("whale_delta_4h") or 0.0)
    lae, sae = rec.get("long_avg_entry"), rec.get("short_avg_entry")
    wlae, wsae = rec.get("whale_long_avg_entry"), rec.get("whale_short_avg_entry")
    lp_sh, swp_sh = rec.get("ov_long_profit_share"), rec.get("ov_short_whale_profit_share")
    sh_uw = max((cur_px / sae - 1.0) if (sae and sae > 0) else 0.0, (cur_px / wsae - 1.0) if (wsae and wsae > 0) else 0.0)
    lg_uw = max((1.0 - cur_px / lae) if (lae and lae > 0) else 0.0, (1.0 - cur_px / wlae) if (wlae and wlae > 0) else 0.0)
    trapped_s = (sh_uw > 0.005) and ((swp_sh is not None and swp_sh <= 0.40) or sh_uw >= 0.025)
    trapped_l = (lg_uw > 0.005) and ((lp_sh is not None and lp_sh <= 0.40) or lg_uw >= 0.020)
    l_flow = ((r is not None and r <= float(max_lsr_ratio)) or (r30 is not None and r is not None and r30 > r) or d_imp > 0.02 or w_imp > 0.025)
    l_bag = bool(lae and lae > 0 and cur_px < lae * 0.95 and lp_sh is not None and lp_sh < 0.25 and (r or 1.0) > 1.50)
    s_flow = ((r is not None and r >= 1.45) or (wr is not None and wr < 0.85) or d_imp < -0.02 or w_imp < -0.025 or (swp_sh is not None and swp_sh >= 0.60))
    s_haz = bool(wsae and wsae > 0 and cur_px > wsae * 1.03 and swp_sh is not None and swp_sh < 0.25 and w_imp > 0.04)
    return {
        "long_lsr_bonus": round(clamp_val((0.050 if trapped_s else 0.0) + (0.030 if l_flow else 0.0) - (0.060 if l_bag else 0.0), -0.07, 0.09), 4),
        "short_lsr_bonus": round(clamp_val((0.050 if trapped_l else 0.0) + (0.030 if s_flow else 0.0) - (0.065 if s_haz else 0.0), -0.08, 0.09), 4),
    }


def fetch_batch_lsr_deep(symbols, api_key, price_map):
    uniq = list(dict.fromkeys(s.upper().removesuffix("USDT") for s in symbols if s))
    out = {}
    keys = ("ratio", "ratio_30m", "delta_2m", "delta_30m", "delta_4h", "whale_ratio", "whale_delta_30m", "whale_delta_4h", "long_avg_entry", "short_avg_entry", "whale_long_avg_entry", "whale_short_avg_entry")
    for i in range(0, len(uniq), 15):
        batch = ",".join(urllib.parse.quote(s) for s in uniq[i:i + 15])
        for it in _cg_data(f"/api/lsr/signals?symbols={batch}&mode=trader", api_key):
            if not isinstance(it, dict) or it.get("found") is False:
                continue
            sym = str(it.get("symbol") or "").upper().removesuffix("USDT")
            lt, lpt = fval(it, "ov_long_traders", None), fval(it, "ov_long_profit_traders", None)
            sw, spw = fval(it, "ov_short_whales", None), fval(it, "ov_short_profit_whales", None)
            rec = {k: fval(it, k, None) for k in keys}
            rec["ov_long_profit_share"] = (lpt / lt) if (lt and lt > 0 and lpt is not None) else None
            rec["ov_short_whale_profit_share"] = (spw / sw) if (sw and sw > 0 and spw is not None) else None
            if sym in price_map:
                rec.update(eval_lsr_trapped(rec, float(price_map[sym])))
            out[sym] = rec
    return out


def create_live_wl_job(now_sec):
    return {"phase": "0a", "macro": dict(LIVE_MACRO_STATE), "fr_map": {}, "queue": [], "lsr_map": {}, "cm_feats": {}, "armed_until": now_sec + max(1800, int(coil_refresh_min) * 60 + 900)}


def step_live_wl_job(job, mkts, positions, long_cd, short_cd, live_long_wl, live_short_wl, now_sec, api_key):
    """4-phase non-blocking live stepper (max 6 CG / 3 LSR calls per 15s tick -> 0 limiter Sleep() calls)."""
    if not job:
        return False, True
    if not api_key:
        Log("提示：未填写 cg_api_key，模拟盘/实盘无法刷新 vip2.coinglass.site 全维度蓄势池")
        return False, True

    if job["phase"] == "0a":
        if not CG_LIMITER.can_spend(8):
            return False, False
        job["macro"] = refresh_live_macro_state(now_sec, api_key)
        job["phase"] = "0b" if enable_p3_heatmap else "1"
        return True, False

    if job["phase"] == "0b":
        if not CG_LIMITER.can_spend(1):
            return False, False
        job["fr_map"] = parse_cross_ex_funding_spread(_cg_data("/api/futures/funding-rate/exchange-list", api_key))
        job["phase"] = "1"
        return False, False

    if job["phase"] == "1":
        if not (CG_LIMITER.can_spend(5) and LSR_LIMITER.can_spend(3)):
            return False, False
        bn_meta = fetch_binance_coin_meta(now_sec)
        min_age_l = int(min_listing_days) * 86400
        long_mkt, short_mkt, px_map = {}, {}, {}
        for page in range(1, 6):
            rows = _cg_data(f"/api/futures/coins-markets?per_page=200&page={page}", api_key)
            if not rows:
                break
            min_p_oi = 1e18
            for row in rows:
                sym = str(row.get("symbol") or "")
                oi_u = fval(row, "open_interest_usd")
                if oi_u < min_p_oi:
                    min_p_oi = oi_u
                if not sym or sym in MEGA_EXCLUDED or sym in positions or (sym + "_USDT.swap") not in mkts:
                    continue
                info = bn_meta.get(sym) if bn_meta else (1, 0, 0, "Other")
                vol24 = fval(row, "volume_usd") or (oi_u / max(0.01, fval(row, "open_interest_volume_ratio", 1.0)))
                om, mcap = fval(row, "open_interest_market_cap_ratio"), fval(row, "market_cap_usd")
                if not info or info[0] != 1 or oi_u < float(min_oi_usd) or vol24 < float(min_vol24_usd):
                    continue
                cm = extract_cm_mtf_features(row)
                job["cm_feats"][sym] = cm
                px_map[sym] = fval(row, "current_price")
                fr_arb = job["fr_map"].get(sym) or {}
                if enable_longs and now_sec >= long_cd.get(sym, 0) and not (exclude_alpha_long and info[1] == 1) and (info[2] == 0 or (now_sec - info[2]) >= min_age_l):
                    if om >= float(min_oi_mcap) and (mcap <= 0 or 5_000_000 <= mcap <= float(max_mcap_usd)):
                        long_mkt[sym] = (om + cm["long_pre_rank"] + 2.0 * float(fr_arb.get("long_arb_bonus") or 0.0), row, info)
                if enable_shorts and now_sec >= short_cd.get(sym, 0) and (info[2] == 0 or (now_sec - info[2]) >= 3 * 86400) and cm["dp"]["24h"] <= 0.08 and cm["fund_oi"] > -0.035:
                    short_mkt[sym] = (om + (0.25 if info[1] == 1 else 0.0) + cm["short_pre_rank"] + 2.0 * float(fr_arb.get("short_arb_bonus") or 0.0), row, info)
            if len(rows) < 200 or min_p_oi < float(min_oi_usd):
                break
        pool = {}
        for flag, mkt, cap in (("try_l", long_mkt, 14), ("try_s", short_mkt, 12)):
            for sym, (_, row, info) in sorted(mkt.items(), key=lambda x: -x[1][0])[:cap]:
                pool.setdefault(sym, {"row": row, "info": info, "try_l": False, "try_s": False})[flag] = True
        job["lsr_map"] = fetch_batch_lsr_deep(list(pool.keys()), api_key, px_map) if pool else {}
        job["queue"] = list(pool.items())
        job["phase"] = "2"
        return False, len(job["queue"]) == 0

    if not job["queue"]:
        return False, True
    if not CG_LIMITER.can_spend(6 if enable_p3_heatmap else 5):
        return False, False

    sym, spec = job["queue"].pop(0)
    row, info, cm = spec["row"], spec["info"], job["cm_feats"][sym]
    cur_4h_ms = (now_sec // 14400) * 14400 * 1000
    armed_until = job["armed_until"]
    q_sym, q_pair = urllib.parse.quote(sym), urllib.parse.quote(sym + "USDT")

    oi_r = _cg_data(f"/api/futures/open-interest/aggregated-history?symbol={q_sym}&interval=4h&limit=45", api_key)
    gl_r = _cg_data(f"/api/futures/global-long-short-account-ratio/history?exchange=Binance&symbol={q_pair}&interval=4h&limit=45", api_key)
    recs = _safe_records(sym + "_USDT.swap", PERIOD_H4)
    changed = False

    if oi_r and gl_r and recs and len(recs) >= 25:
        oi_t = {int(x["time"]): float(x["close"]) for x in oi_r if "time" in x and x.get("close") is not None}
        gl_t = {int(x["time"]): float(x["global_account_long_short_ratio"]) for x in gl_r if "time" in x and x.get("global_account_long_short_ratio") is not None}
        closed_b = [b for b in recs if int(b["Time"]) < cur_4h_ms]
        px_t = {int(b["Time"]): float(b["Close"]) for b in closed_b}
        hi_t = {int(b["Time"]): float(b["High"]) for b in closed_b}
        lo_t = {int(b["Time"]): float(b["Low"]) for b in closed_b}
        common = sorted(t for t in (set(oi_t) & set(gl_t) & set(px_t)) if t < cur_4h_ms)
        if common and (cur_4h_ms - common[-1]) <= 2 * 14400000 and (common[-1] - 6 * 14400000) in common:
            t1 = common[-1]
            t4, t12, t24, t48, t72, t168 = t1 - 14400000, t1 - 3 * 14400000, t1 - 6 * 14400000, t1 - 12 * 14400000, t1 - 18 * 14400000, t1 - 42 * 14400000
            c1, c24, g1 = px_t[t1], px_t[t24], gl_t[t1]
            q1, q24 = oi_t[t1] / c1, oi_t[t24] / c24
            dq24, dp24, dgl24 = q1 / q24 - 1.0, c1 / c24 - 1.0, g1 / gl_t[t24] - 1.0
            dq12 = (q1 / (oi_t[t12] / px_t[t12]) - 1.0) if (t12 in oi_t and t12 in px_t) else dq24
            dq48 = (q1 / (oi_t[t48] / px_t[t48]) - 1.0) if (t48 in oi_t and t48 in px_t) else dq24
            dq72 = (q1 / (oi_t[t72] / px_t[t72]) - 1.0) if (t72 in oi_t and t72 in px_t) else dq48
            dq168 = (q1 / (oi_t[t168] / px_t[t168]) - 1.0) if (t168 in oi_t and t168 in px_t) else dq72
            dp48 = (c1 / px_t[t48] - 1.0) if t48 in px_t else dp24
            dgl48 = (g1 / gl_t[t48] - 1.0) if t48 in gl_t else dgl24

            w7_t = [t for t in common if (t1 - t) <= 41 * 14400000]
            lo7, hi7 = min(lo_t[t] for t in w7_t), max(hi_t[t] for t in w7_t)
            pos_7d = clamp_val((c1 - lo7) / (hi7 - lo7), 0.0, 1.0) if hi7 > lo7 else 0.5
            gl_pct7d = sum(1 for t in w7_t if gl_t[t] <= g1) / max(1, len(w7_t))

            need_l = spec["try_l"] and (0.28 <= pos_7d <= 0.88 and gl_pct7d <= 0.65) and ((dq48 >= 0.16 and -0.12 <= dp48 <= 0.22) or ((dq12 >= 0.11 or dq24 >= 0.14) and -0.10 <= dp24 <= 0.18))
            need_s = spec["try_s"] and (g1 >= float(min_short_gl_ratio) and 0.08 <= pos_7d <= 0.72 and (gl_pct7d >= 0.60 or g1 >= 2.00) and (dgl24 >= 0.09 or dgl48 >= 0.10) and (dq24 >= 0.08 or dq48 >= 0.12 or dq72 >= 0.16) and (-0.14 <= dp24 <= 0.05) and (-0.18 <= dp48 <= 0.09))

            if need_l or need_s:
                tp_r = _cg_data(f"/api/futures/top-long-short-position-ratio/history?exchange=Binance&symbol={q_pair}&interval=4h&limit=16", api_key)
                ta_r = _cg_data(f"/api/futures/top-long-short-account-ratio/history?exchange=Binance&symbol={q_pair}&interval=4h&limit=16", api_key)
                tp_t = {int(x["time"]): float(x["top_position_long_short_ratio"]) for x in tp_r if "time" in x and x.get("top_position_long_short_ratio") is not None}
                ta_t = {int(x["time"]): float(x["top_account_long_short_ratio"]) for x in ta_r if "time" in x and x.get("top_account_long_short_ratio") is not None}
                w_conc = (tp_t[t1] / ta_t[t1]) if (t1 in tp_t and t1 in ta_t and ta_t[t1] > 0) else 1.0
                div24 = ((tp_t[t1] / tp_t[t24] - 1.0) - dgl24) if (t1 in tp_t and t24 in tp_t) else 0.0
                div48 = ((tp_t[t1] / tp_t[t48] - 1.0) - dgl48) if (t1 in tp_t and t48 in tp_t) else 0.0

                use_ob = (info[1] == 1)
                if use_ob:
                    ob_r = [x for x in _cg_data(f"/api/futures/orderbook/aggregated-ask-bids-history?exchange_list=Binance,OKX,Bybit&symbol={q_sym}&interval=4h&limit=12", api_key) if int(x.get("time", 0)) < cur_4h_ms][-3:]
                    obi = _imb_rows(ob_r, "aggregated_bids_usd", "aggregated_asks_usd", "bids_usd", "asks_usd")
                    spot_tk_12h = None
                else:
                    sp_r = [x for x in _cg_data(f"/api/spot/aggregated-taker-buy-sell-volume/history?exchange_list=Binance,OKX,Bybit&symbol={q_sym}&interval=4h&limit=12", api_key) if int(x.get("time", 0)) < cur_4h_ms][-3:]
                    sb = sum(fval(x, "aggregated_buy_volume_usd") for x in sp_r)
                    ss = sum(fval(x, "aggregated_sell_volume_usd") for x in sp_r)
                    spot_tk_12h = (sb / ss) if ss > 0 else None
                    obi = 0.0

                hm_snap = compact_hm_snapshot(http_get_cg(f"/api/futures/liquidation/aggregated-heatmap/model1?symbol={q_sym}&range=24h", api_key)) if enable_p3_heatmap else None
                fr_arb = job["fr_map"].get(sym) or {}

                # Exact Phase-1/Phase-2 C2 sweep-bar alignment matching offline `_eval_smt_4h` (mandatory lsr_div / gl_up)
                def _live_c2_smt(side_s):
                    c2_obj = detect_htf_c2_sweep(closed_b, cur_4h_ms, side_s)
                    if not c2_obj:
                        return 0
                    tc2 = int(c2_obj["c2_open_ms"])
                    tpv = tc2 - 14400000
                    if tc2 not in oi_t or tc2 not in px_t or tpv not in oi_t or tpv not in px_t or tc2 not in gl_t or tpv not in gl_t:
                        return 0
                    dq_c = (oi_t[tc2] / px_t[tc2]) / (oi_t[tpv] / px_t[tpv]) - 1.0
                    dgl_c = gl_t[tc2] / gl_t[tpv] - 1.0
                    dtp_c = (tp_t[tc2] / tp_t[tpv] - 1.0) if (tc2 in tp_t and tpv in tp_t) else None
                    if side_s == "LONG":
                        lsr_div = ((dtp_c - dgl_c) >= 0.015) if dtp_c is not None else (dgl_c <= -0.015)
                        if not lsr_div:
                            return 0
                        return 1 + (1 if dq_c >= 0.005 else 0) + (1 if (spot_tk_12h is not None and spot_tk_12h >= 1.02) else 0)
                    gl_up = gl_t[tc2] >= 1.75 and (dgl_c >= 0.010 or dq_c >= 0.010)
                    if not gl_up:
                        return 0
                    return 1 + (1 if (dtp_c is not None and (dtp_c - dgl_c) <= -0.010) else 0) + (1 if (cm["taker_lsr"]["4h"] <= 0.96) else 0)

                smt_l = _live_c2_smt("LONG")
                smt_s = _live_c2_smt("SHORT")

                cb4 = closed_b[-43:]
                e3 = e9 = float(cb4[0]["Close"])
                for b in cb4[1:]:
                    cl = float(b["Close"])
                    e3 = 0.5 * cl + 0.5 * e3
                    e9 = 0.2 * cl + 0.8 * e9
                ema3_vs_9 = (e3 / e9 - 1.0) if e9 > 0 else 0.0
                rets = [math.log(float(cb4[k]["Close"]) / float(cb4[k - 1]["Close"])) for k in range(1, len(cb4)) if float(cb4[k - 1]["Close"]) > 0]
                sig = clamp_val((statistics.pstdev(rets) * math.sqrt(6)) if len(rets) >= 6 else 0.10, 0.04, 0.24)
                tk12, tk4 = cm["taker_lsr"]["12h"], cm["taker_lsr"]["4h"]
                f_pct = cm["fund_oi"]
                sliq12, lliq12 = cm["sliq_share"]["12h"], cm["lliq_share"]["12h"]
                mac_val = float(job["macro"].get("macro_regime", 0.0))
                lsr_ev = eval_lsr_trapped(job["lsr_map"].get(sym), c1)

                matched_l = False
                if need_l:
                    l1_ok = (dq48 >= 0.16 or dq72 >= 0.22) and (dgl48 <= -0.10 or gl_pct7d <= 0.30 or f_pct <= -0.008 or div48 >= 0.10) and (-0.12 <= dp48 <= 0.22)
                    l2_ok = (dq12 >= 0.11 or dq24 >= 0.14) and (dgl24 <= -0.07 or gl_pct7d <= 0.28 or f_pct <= -0.002 or div24 >= 0.09) and (-0.10 <= dp24 <= 0.18)
                    if (l1_ok or l2_ok) and (0.68 <= tk12 <= 1.26 and tk4 >= 0.84) and obi >= -0.45:
                        gc = 3 if (l1_ok and l2_ok) else (1 if l1_ok else 2)
                        mtf_c = 1 + (1 if (dq72 >= 0.10 and gl_pct7d <= 0.45) else 0) + (1 if (tk4 >= 0.96 or (spot_tk_12h is not None and spot_tk_12h >= 1.02)) else 0) + (1 if ema3_vs_9 >= 0.0 else 0)
                        hm_bon_l = eval_liquidation_heatmap(hm_snap, c1, "LONG", 0.055, info[1])["hm_bonus"] if hm_snap else 0.0
                        _unused_l_extra = clamp_val(cm["long_mtf_bonus"] + lsr_ev["long_lsr_bonus"] + float(fr_arb.get("long_arb_bonus") or 0.0) + hm_bon_l + clamp_val((w_conc - 1.0) * 0.15, -0.03, 0.04) + 0.04 * obi, -0.10, 0.16)
                        sc_l = score_long_mtf(gc, mtf_c, dq48, dq24, dq12, max(dq72, dq168 * 0.75), pos_7d, gl_pct7d, dgl48, dgl24, max(div48, div24), tk12, tk4, spot_tk_12h, f_pct, 0.0, sig, ema3_vs_9, dp24, mac_val, 0.0)
                        if sc_l:
                            live_long_wl[sym] = {
                                "armed_until": armed_until, "gate_code": gc, "sec": info[3], "is_alpha": info[1],
                                "sc_info": sc_l, "sigma_day": sig, "fund_pct": f_pct, "spot_tk": spot_tk_12h, "hm_snap": hm_snap, "smt_legs": smt_l,
                                "meta_tag": f"WC={w_conc:.2f} OI48={dq48*100:+.0f}% F={f_pct:+.3f}%",
                            }
                            live_short_wl.pop(sym, None)
                            matched_l = True
                            changed = True

                if need_s and not matched_l and not (dq48 >= 0.18 and dgl48 <= -0.10) and tk12 <= 1.16 and tk4 <= 1.12 and sliq12 <= 0.58 and obi <= 0.45:
                    mtf_cs = 1 + (1 if gl_pct7d >= 0.72 else 0) + (1 if (tk4 <= 0.96 or (spot_tk_12h is not None and spot_tk_12h <= 0.96)) else 0) + (1 if ema3_vs_9 <= 0.0 else 0)
                    hm_bon_s = eval_liquidation_heatmap(hm_snap, c1, "SHORT", 0.065, info[1])["hm_bonus"] if hm_snap else 0.0
                    _unused_s_extra = clamp_val(cm["short_mtf_bonus"] + lsr_ev["short_lsr_bonus"] + float(fr_arb.get("short_arb_bonus") or 0.0) + hm_bon_s + clamp_val((1.0 - w_conc) * 0.15, -0.03, 0.04) - 0.04 * obi, -0.10, 0.16)
                    sc_s = score_short_mtf(mtf_cs, g1, gl_pct7d, pos_7d, max(dgl24, dgl48), max(dq24, dq48, dq72 * 0.85), dp24, min(div24, div48), tk4, tk4 - tk12, spot_tk_12h, sliq12, lliq12, f_pct, sig, ema3_vs_9, fval(row, "open_interest_usd"), fval(row, "volume_usd", 1e6), info[1], mac_val, 0.0)
                    if sc_s:
                        live_short_wl[sym] = {
                            "armed_until": armed_until, "sec": info[3], "is_alpha": info[1],
                            "sc_info": sc_s, "sigma_day": sig, "fund_pct": f_pct, "spot_tk": spot_tk_12h, "hm_snap": hm_snap, "smt_legs": smt_s,
                            "meta_tag": f"GL={g1:.2f}(P7d={gl_pct7d:.0%}) WC={w_conc:.2f} OI={max(dq24,dq48)*100:+.0f}%",
                        }
                        live_long_wl.pop(sym, None)
                        changed = True

    done = (len(job["queue"]) == 0)
    if done:
        for d in (live_long_wl, live_short_wl):
            for k in [x for x, v in d.items() if int(v.get("armed_until", 0)) <= now_sec]:
                del d[k]
                changed = True
    return changed, done


def check_live_4h_bar_state(sym, now_sec, api_key):
    if not api_key:
        return 0.0, 0.0, 0, None
    cur_4h_open_ms = (now_sec // 14400) * 14400 * 1000
    q_sym = urllib.parse.quote(sym)
    oi_r = http_get_cg(f"/api/futures/open-interest/aggregated-history?symbol={q_sym}&interval=4h&limit=4", api_key)
    fu_r = http_get_cg(f"/api/futures/funding-rate/oi-weight-history?symbol={q_sym}&interval=8h&limit=3", api_key)
    recs = _safe_records(sym + "_USDT.swap", PERIOD_H4)
    if not oi_r or not recs or len(recs) < 3:
        return 0.0, 0.0, 0, None
    oi_closed = [x for x in (oi_r.get("data") or []) if int(x.get("time", 0)) < cur_4h_open_ms]
    closed_b = [b for b in recs if int(b["Time"]) < cur_4h_open_ms]
    px_map = {int(b["Time"]): float(b["Close"]) for b in closed_b}
    bull_4h = 1 if (closed_b and float(closed_b[-1]["Close"]) > float(closed_b[-1]["Open"])) else 0
    dq_4h, t_last = 0.0, 0
    if len(oi_closed) >= 2:
        t_last, t_prev = int(oi_closed[-1]["time"]), int(oi_closed[-2]["time"])
        if t_last in px_map and t_prev in px_map and px_map[t_last] > 0 and px_map[t_prev] > 0:
            dq_4h = (float(oi_closed[-1]["close"]) / px_map[t_last]) / (float(oi_closed[-2]["close"]) / px_map[t_prev]) - 1.0
    fu_closed = [x for x in ((fu_r or {}).get("data") or []) if int(x.get("time", 0)) + 28800000 <= cur_4h_open_ms]
    f_rate = float(fu_closed[-1].get("close") or 0.0) if fu_closed else 0.0
    if not use_deriv_exit:
        return dq_4h, f_rate, bull_4h, None
    if dq_4h <= -0.12 and t_last > 0:
        lq_r = http_get_cg(f"/api/futures/liquidation/aggregated-history?exchange_list=Binance,OKX,Bybit&symbol={q_sym}&interval=4h&limit=3", api_key)
        lq_c = [x for x in ((lq_r or {}).get("data") or []) if int(x.get("time", 0)) == t_last]
        if lq_c and float(lq_c[0].get("aggregated_long_liquidation_usd") or 0) > 2.0 * float(lq_c[0].get("aggregated_short_liquidation_usd") or 0) + 10000.0:
            return dq_4h, f_rate, bull_4h, "DERIV"
    if f_rate >= 0.15 and t_last > 0:
        tk_r = http_get_cg(f"/api/futures/aggregated-taker-buy-sell-volume/history?exchange_list=Binance,OKX,Bybit&symbol={q_sym}&interval=4h&limit=3", api_key)
        tk_c = [x for x in ((tk_r or {}).get("data") or []) if int(x.get("time", 0)) == t_last]
        if tk_c:
            bv = float(tk_c[0].get("aggregated_buy_volume_usd") or 0.0)
            sv = float(tk_c[0].get("aggregated_sell_volume_usd") or 0.0)
            if sv > 0 and (bv / sv) < 0.85:
                return dq_4h, f_rate, bull_4h, "DERIV"
    return dq_4h, f_rate, bull_4h, None


def recover_live_state(mkts, now_sec, init_eq):
    saved_pos = _G("basket_positions_v8") or _G("basket_positions_v7") or {}
    saved_lcd = _G("basket_long_cd_v8") or _G("basket_long_cd_v7") or {}
    saved_scd = _G("basket_short_cd_v8") or _G("basket_short_cd_v7") or {}
    saved_lwl = _G("basket_long_wl_v8") or _G("basket_long_wl_v7") or {}
    saved_swl = _G("basket_short_wl_v8") or _G("basket_short_wl_v7") or {}
    saved_risk = _G("basket_risk_v8") or _G("basket_risk_v7") or {}
    if saved_risk.get("macro_regime") is not None:
        LIVE_MACRO_STATE["macro_regime"] = float(saved_risk["macro_regime"])
    positions = {}
    for pos in (_C(exchange.GetPositions) or []):
        sym_swap = str(pos.get("Symbol") or "")
        amt = float(pos.get("Amount") or 0)
        if amt <= 0 or not sym_swap.endswith("_USDT.swap"):
            continue
        sym = sym_swap[:-10]
        if sym == "BTC":
            continue
        ptype = pos.get("Type")
        if ptype not in (PD_LONG, PD_SHORT):
            continue
        side = "LONG" if ptype == PD_LONG else "SHORT"
        m = mkts.get(sym_swap) or {}
        ct_val = float(m.get("CtVal") or 1.0)
        epx = float(pos.get("Price") or 0)
        prev = saved_pos.get(sym) or {}
        ent_px = float(prev.get("entry_px") or epx)
        c_sl = float(prev.get("coin_sl") or 0.065)
        positions[sym] = {
            "side": side,
            "qty": amt,
            "ct_val": ct_val,
            "entry_px": ent_px,
            "orig_entry_px": float(prev.get("orig_entry_px") or ent_px),
            "peak_px": max(float(prev.get("peak_px") or ent_px), epx),
            "trough_px": min(float(prev.get("trough_px") or ent_px), epx if epx > 0 else 1e18),
            "last_px": epx,
            "entry_sec": int(prev.get("entry_sec") or now_sec),
            "coin_sl": c_sl,
            "orig_sl": float(prev.get("orig_sl") or c_sl),
            "lev": int(prev.get("lev") or 5),
            "tier": str(prev.get("tier") or "B"),
            "score": float(prev.get("score") or 0.55),
            "sector": str(prev.get("sector") or "Other"),
            "partial_done": bool(prev.get("partial_done", False)),
            "pyramid_done": bool(prev.get("pyramid_done", False)),
            "be_locked": bool(prev.get("be_locked", False) or prev.get("partial_done", False) or prev.get("pyramid_done", False)),
            "be_gross": float(prev.get("be_gross") or 0.010),
            "native_sl_oid": prev.get("native_sl_oid"),
            "native_sl_px": prev.get("native_sl_px"),
            "native_sl_qty": prev.get("native_sl_qty"),
            "last_dq_4h": float(prev.get("last_dq_4h") or 0.0),
            "last_fu": float(prev.get("last_fu") or 0.0),
            "last_bull": int(prev.get("last_bull") or 0),
            "last_d_exit": prev.get("last_d_exit"),
            "b4_bucket": int(prev.get("b4_bucket") or -1),
            "note": str(prev.get("note") or "recovered"),
        }
        sync_native_stop(mkts, sym, positions[sym], is_bt=False)
    lwl = {k: v for k, v in saved_lwl.items() if isinstance(v, dict) and int(v.get("armed_until", 0)) > now_sec}
    swl = {k: v for k, v in saved_swl.items() if isinstance(v, dict) and int(v.get("armed_until", 0)) > now_sec}
    rec_peak_eq = max(init_eq, float(saved_risk.get("peak_eq") or init_eq))
    rec_halt = int(saved_risk.get("halt_until_sec") or 0)
    return positions, {k: int(v) for k, v in saved_lcd.items()}, {k: int(v) for k, v in saved_scd.items()}, lwl, swl, rec_peak_eq, rec_halt


def main():
    global max_long_slots, max_short_slots, max_lev_long, max_lev_short, risk_long_lo, risk_long_hi, risk_short_lo, risk_short_hi, max_coin_exp_long_pct, max_coin_exp_short_pct
    max_long_slots = max_short_slots = int(max_side_slots)
    max_lev_long = max_lev_short = int(max_leverage)
    risk_long_lo = risk_short_lo = round(0.85 * float(risk_per_trade), 5)
    risk_long_hi = risk_short_hi = round(1.15 * float(risk_per_trade), 5)
    max_coin_exp_long_pct = max_coin_exp_short_pct = float(max_coin_exp_pct)
    is_bt = IsVirtual()
    exchange.SetContractType("swap")
    exchange.SetMarginLevel(5)
    mkts = _C(exchange.GetMarkets)
    init_acc = _C(exchange.GetAccount)
    init_eq = float(init_acc.get("Equity") or init_acc["Balance"])

    bt_syms = []
    bt_meta = {}
    bt_mac_ts, bt_mac_val = [], []
    bt_l_ts, bt_l_val = {}, {}
    bt_s_ts, bt_s_val = {}, {}
    bt_b4_ts, bt_b4_val = {}, {}
    live_long_wl, live_short_wl = {}, {}

    if is_bt:
        blob = bt_cg_override if bt_cg_override else BT_CG_V8_B64
        cg_hist = json.loads(zlib.decompress(base64.b64decode(blob)).decode("utf-8"))
        bt_meta = cg_hist.get("meta") or {}
        for _s, _e in FMZ_BT_DATA_END.items():
            _m = bt_meta.get(_s)
            if _m and len(_m) > 4:
                _m[4] = min(int(_m[4]) or _e, _e)
        m_rows = sorted(cg_hist.get("mac") or [], key=lambda x: x[0])
        bt_mac_ts = [int(r[0]) for r in m_rows]
        bt_mac_val = [r[1] / 10000.0 for r in m_rows]
        all_s = set()
        for sym, rows in (cg_hist.get("lent") or {}).items():
            if (sym + "_USDT.swap") in mkts and rows:
                rs = sorted(rows, key=lambda x: x[0])
                bt_l_ts[sym] = [int(r[0]) for r in rs]
                bt_l_val[sym] = [r[1:] for r in rs]
                all_s.add(sym)
        for sym, rows in (cg_hist.get("sent") or {}).items():
            if (sym + "_USDT.swap") in mkts and rows:
                rs = sorted(rows, key=lambda x: x[0])
                bt_s_ts[sym] = [int(r[0]) for r in rs]
                bt_s_val[sym] = [r[1:] for r in rs]
                all_s.add(sym)
        for sym, rows in (cg_hist.get("b4") or {}).items():
            if (sym + "_USDT.swap") in mkts and rows:
                rs = sorted(rows, key=lambda x: x[0])
                bt_b4_ts[sym] = [int(r[0]) for r in rs]
                bt_b4_val[sym] = [r[1:] for r in rs]
                all_s.add(sym)
        bt_syms = sorted(all_s)
        Log(f"v11 去过拟合精简稳健版(含8下架币防幸存者偏差+实盘回测100%同构+20参数精简)初始化：载入 {len(bt_syms)} 纯币合约 | 宏观序列={len(bt_mac_ts)} | 最高杠杆={max_lev_long}x/{max_lev_short}x")
        positions, long_cd, short_cd = {}, {}, {}
        peak_eq, halt_until_sec = init_eq, 0
    else:
        positions, long_cd, short_cd, live_long_wl, live_short_wl, peak_eq, halt_until_sec = recover_live_state(mkts, int(Unix()), init_eq)
        if positions:
            Log(f"重启恢复 {len(positions)} 个双向持仓槽位:", ",".join(f"{k}({v['side']}:{v['lev']}x)" for k, v in sorted(positions.items())))

    stats = {
        "PYRAMID": 0, "PARTIAL_TP": 0, "RUNNER_TRAIL": 0, "TRAIL": 0, "TP": 0, "BE_STOP": 0,
        "SL": 0, "OI_UNWIND": 0, "STALL_EXIT": 0, "SQZ_ABORT": 0, "DERIV": 0,
        "PREEMPT_ROT": 0, "TIME": 0, "CB_HALT": 0, "FRAC_ENTRIES": 0,
        "long_entries": 0, "short_entries": 0, "long_wins": 0, "short_wins": 0,
        "long_closed": 0, "short_closed": 0, "lev_sum": 0, "max_lev_used": 0,
        "tier_Aplus": 0, "tier_A": 0, "tier_B": 0, "tier_C": 0,
    }
    last_4h_bucket = -1
    last_wl_refresh_sec = 0
    wl_job = None
    last_15m_bucket = -1
    last_eq = init_eq

    def get_cur_macro(now_sec):
        if is_bt:
            if not bt_mac_ts:
                return 0.0
            ix = bisect.bisect_right(bt_mac_ts, now_sec) - 1
            return bt_mac_val[ix] if ix >= 0 else 0.0
        return float(LIVE_MACRO_STATE.get("macro_regime", 0.0))

    def persist_live():
        if not is_bt:
            _G("basket_positions_v8", positions)
            _G("basket_long_cd_v8", long_cd)
            _G("basket_short_cd_v8", short_cd)
            _G("basket_long_wl_v8", live_long_wl)
            _G("basket_short_wl_v8", live_short_wl)
            _G("basket_risk_v8", {"peak_eq": peak_eq, "halt_until_sec": halt_until_sec, "macro_regime": LIVE_MACRO_STATE.get("macro_regime", 0.0)})

    def run_loop():
        nonlocal last_4h_bucket, last_wl_refresh_sec, wl_job, last_15m_bucket, last_eq, peak_eq, halt_until_sec
        while True:
            tk_btc = exchange.GetTicker("BTC_USDT.swap")
            if not tk_btc:
                Sleep(5000)
                continue
            now_ms = int(tk_btc["Time"]) if is_bt else int(Unix() * 1000)
            now_sec = now_ms // 1000
            cur_4h_bucket = now_sec // 14400
            is_4h_boundary = (cur_4h_bucket != last_4h_bucket)
            cur_15m_bucket = now_sec // 900
            is_new_15m = (cur_15m_bucket != last_15m_bucket)
            closed_any = False
            partial_any = False
            pyramid_any = False
            ext_updated = False

            if not is_bt:
                if reconcile_live_positions(positions, mkts, is_bt=False, long_cd=long_cd, short_cd=short_cd, now_sec=now_sec):
                    closed_any = True
                    ext_updated = True

            # Synchronize all held altcoin mark prices BEFORE reading account Equity
            fresh_px = {}
            for sym, p in positions.items():
                tk_p = _safe_ticker(sym + "_USDT.swap")
                if tk_p and tk_p["Last"] > 0:
                    px_p = float(tk_p["Last"])
                    fresh_px[sym] = px_p
                    p["last_px"] = px_p
                    if px_p > p["peak_px"]:
                        p["peak_px"] = px_p
                        ext_updated = True
                    if px_p < p["trough_px"]:
                        p["trough_px"] = px_p
                        ext_updated = True

            if is_new_15m:
                last_15m_bucket = cur_15m_bucket
                acc_top = exchange.GetAccount()
                if acc_top:
                    last_eq = float(acc_top.get("Equity") or acc_top["Balance"])
                    if (enable_smooth_engine or is_4h_boundary or not positions) and last_eq > peak_eq:
                        peak_eq = last_eq
                        ext_updated = True

            acct_dd = max(0.0, 1.0 - last_eq / peak_eq) if peak_eq > 0 else 0.0
            macro_val = get_cur_macro(now_sec)

            # Account-level circuit breaker (`circuit_breaker_dd`: 100% urgent direct market orders + native SL cleanup)
            if float(circuit_breaker_dd) > 0 and acct_dd >= float(circuit_breaker_dd) and positions and now_sec >= halt_until_sec:
                for sym in list(positions.keys()):
                    p = positions[sym]
                    cancel_native_stop(sym, p, is_bt)
                    act = "closebuy" if p["side"] == "LONG" else "closesell"
                    exchange.CreateOrder(sym + "_USDT.swap", act, -1, p["qty"], f"账户熔断 {acct_dd*100:.1f}%")
                    stats["CB_HALT"] += 1
                    stats["long_closed" if p["side"] == "LONG" else "short_closed"] += 1
                    del positions[sym]
                for bpos in (exchange.GetPositions("BTC_USDT.swap") or []):
                    if bpos["Type"] == PD_SHORT and float(bpos["Amount"]) > 0:
                        exchange.CreateOrder("BTC_USDT.swap", "closesell", -1, float(bpos["Amount"]), "熔断平BTC对冲")
                halt_until_sec = now_sec + 48 * 3600
                peak_eq = last_eq
                closed_any = True
                Log(f"触发账户级回撤熔断 ({acct_dd*100:.1f}%)：已平空全部多空仓位并暂停 48h")

            # 1. Single-Anchor Progressive Harvest + Chandelier Exit + P1 House-Money Pyramiding
            for sym in list(positions.keys()):
                if sym not in positions:
                    continue
                p = positions[sym]
                swap = sym + "_USDT.swap"
                px = fresh_px.get(sym, 0.0)
                m_inf_p = bt_meta.get(sym) if is_bt else None
                deliv_p = int(m_inf_p[4]) if (m_inf_p and len(m_inf_p) > 4) else 0
                if deliv_p > 0 and now_sec >= (deliv_p - 14400):
                    px_d = px if px > 0 else float(p.get("last_px") or p["entry_px"])
                    cancel_native_stop(sym, p, is_bt)
                    act_d = "closebuy" if p["side"] == "LONG" else "closesell"
                    ret_d = (px_d / p["entry_px"] - 1.0) if p["side"] == "LONG" else (1.0 - px_d / p["entry_px"])
                    if smart_order(mkts, swap, act_d, p["qty"], f"DELIST_SETTLE {ret_d*100:+.1f}%", urgent=True, is_bt=is_bt, use_maker=False)[0]:
                        stats["TIME"] += 1
                        stats["long_closed" if p["side"] == "LONG" else "short_closed"] += 1
                        if ret_d > 0.001 or p["partial_done"]:
                            stats["long_wins" if p["side"] == "LONG" else "short_wins"] += 1
                        del positions[sym]
                        closed_any = True
                        continue
                if px <= 0:
                    continue

                age_h = (now_sec - p["entry_sec"]) / 3600.0
                dq_4h, fu_4h, bull_4h, d_exit = 0.0, 0.0, 0, None
                if is_bt:
                    ts_b4 = bt_b4_ts.get(sym)
                    if ts_b4:
                        ix = bisect.bisect_right(ts_b4, now_sec) - 1
                        if ix >= 0 and 0 <= (now_sec - ts_b4[ix]) < 14400:
                            b4v = bt_b4_val[sym][ix]
                            dq_4h, fu_4h, bull_4h = b4v[0] / 10000.0, b4v[1] / 10000.0, int(b4v[2])
                            if b4v[3] > 0:
                                d_exit = "DERIV"
                elif p.get("b4_bucket") != cur_4h_bucket and CG_LIMITER.can_spend(4):
                    dq_4h, fu_4h, bull_4h, d_exit = check_live_4h_bar_state(sym, now_sec, cg_api_key.strip())
                    p["last_dq_4h"], p["last_fu"], p["last_bull"], p["last_d_exit"] = dq_4h, fu_4h, bull_4h, d_exit
                    p["b4_bucket"] = cur_4h_bucket
                    ext_updated = True
                else:
                    dq_4h, fu_4h, bull_4h, d_exit = p.get("last_dq_4h", 0.0), p.get("last_fu", 0.0), p.get("last_bull", 0), p.get("last_d_exit")

                m = mkts.get(swap) or {}
                prec = int(m.get("AmountPrecision") or 0)
                min_q = float(m.get("MinQty") or 0.0)
                orig_epx = float(p.get("orig_entry_px") or p["entry_px"])
                orig_sl = float(p.get("orig_sl") or p["coin_sl"])

                if p["side"] == "LONG":
                    orig_ret = px / orig_epx - 1.0
                    w_ret = px / p["entry_px"] - 1.0
                    peak_ret = p["peak_px"] / orig_epx - 1.0
                    dd_peak = px / p["peak_px"] - 1.0
                    stage1_tp = clamp_val(1.80 * orig_sl, 0.090, 0.150)
                    stage1_frac = 0.50

                    if (not p["partial_done"]) and orig_ret >= stage1_tp:
                        part_q = round_qty(p["qty"] * stage1_frac, prec)
                        rem_q = sub_qty(p["qty"], part_q, prec)
                        if part_q >= min_q and rem_q >= min_q:
                            ok_p, fq_p, _ = smart_order(mkts, swap, "closebuy", part_q, f"多单锁利{int(stage1_frac*100)}% {orig_ret*100:+.1f}% 余仓渐进吊灯", urgent=True, is_bt=is_bt, use_maker=False)
                            if ok_p and fq_p > 0:
                                p["qty"] = sub_qty(p["qty"], fq_p, prec)
                                p["partial_done"] = True
                                p["be_locked"] = True
                                p["be_gross"] = 0.011 if enable_smooth_engine else 0.010
                                sync_native_stop(mkts, sym, p, is_bt)
                                stats["PARTIAL_TP"] += 1
                                partial_any = True

                    reason = None
                    bel = bool(p.get("be_locked") or p.get("pyramid_done") or p.get("partial_done"))
                    be_g = float(p.get("be_gross") or (0.010 if p["partial_done"] else 0.0055))
                    if p["partial_done"]:
                        if enable_smooth_engine:
                            eff_dd = 0.060 if peak_ret >= 0.25 else 0.080
                        else:
                            eff_dd = 0.050 if peak_ret >= 1.00 else (0.070 if peak_ret >= 0.50 else float(runner_chandelier_dd))
                        if dd_peak <= -eff_dd:
                            reason = "RUNNER_TRAIL"
                        elif w_ret <= be_g:
                            reason = "BE_STOP"
                        elif use_deriv_exit and d_exit:
                            reason = "DERIV"
                        elif age_h >= (180.0 if enable_smooth_engine else 240.0):
                            reason = "TIME"
                    else:
                        tr_arm = 0.105 if enable_smooth_engine else 0.12
                        tr_dd = 0.050 if enable_smooth_engine else 0.065
                        if peak_ret >= tr_arm and dd_peak <= -tr_dd:
                            reason = "TRAIL"
                        elif bel and w_ret <= be_g:
                            reason = "BE_STOP"
                        elif (not bel) and orig_sl > 0 and orig_ret <= -orig_sl:
                            reason = "SL"
                        elif use_deriv_exit and d_exit:
                            reason = "DERIV"
                        elif (not bel) and age_h >= 18.0 and orig_ret < -0.015 and peak_ret < 0.06 and dq_4h <= -0.075:
                            reason = "OI_UNWIND"
                        elif (not bel) and is_new_15m and age_h >= 30.0 and peak_ret < 0.05 and (-0.035 <= orig_ret <= 0.015) and dq_4h <= -0.015 and is_15m_trend_broken(swap, now_ms, "LONG"):
                            reason = "STALL_EXIT"
                        elif (age_h >= 84.0 and orig_ret <= 0.02 and not bel) or age_h >= 168.0:
                            reason = "TIME"

                    if reason:
                        cancel_native_stop(sym, p, is_bt)
                        urg = reason in URGENT_REASONS
                        ok_c, _, _ = smart_order(mkts, swap, "closebuy", p["qty"], f"L_{reason} {w_ret*100:+.1f}% ({age_h:.1f}h)", urgent=urg, is_bt=is_bt, use_maker=(bool(enable_maker_exec) and not urg))
                        if ok_c:
                            if enable_smooth_engine and reason in ("SL", "OI_UNWIND", "DERIV"):
                                long_cd[sym] = max(long_cd.get(sym, 0), now_sec + 72 * 3600)
                            stats[reason] += 1
                            stats["long_closed"] += 1
                            if w_ret > 0.001 or p["partial_done"] or p.get("pyramid_done"):
                                stats["long_wins"] += 1
                            del positions[sym]
                            closed_any = True
                            continue

                    # P1: Zero-Principal-Risk Long House-Money Pyramiding strictly BEFORE Stage-1 TP (zero wash-trade churn!)
                    if enable_pyramid and (not p.get("pyramid_done")) and (not p["partial_done"]) and (not d_exit) and float(p.get("score", 0.0)) >= 0.64:
                        min_gain = max(1.25 * orig_sl, 0.068) if enable_smooth_engine else max(1.45 * orig_sl, 0.080)
                        min_rw = 0.025 if enable_smooth_engine else 0.050
                        pyr_frac = 0.25 if enable_smooth_engine else 0.35
                        if age_h >= 1.5 and dq_4h > -0.015 and orig_ret >= min_gain and (stage1_tp - orig_ret) >= min_rw and dd_peak >= -0.015:
                            cur_n = p["qty"] * p["ct_val"] * px
                            max_sym_u = float(max_coin_exp_long_pct) * last_eq
                            raw_add = min(pyr_frac * cur_n, max(0.0, max_sym_u - cur_n)) if enable_smooth_engine else (pyr_frac * cur_n)
                            add_u = clip_v8_notional_to_budget(positions, "LONG", raw_add, int(p["lev"]), orig_sl, last_eq, acct_dd, macro_val, add_to_sym=sym)
                            if add_u >= 150.0:
                                tk_add = _safe_ticker(swap)
                                if check_spread_ok(tk_add):
                                    px_add = float(tk_add["Last"])
                                    add_q = round_qty(add_u / px_add / p["ct_val"], prec)
                                    if add_q >= min_q and (add_q * p["ct_val"] * px_add) >= max(5.0, float(m.get("MinNotional") or 5.0)):
                                        ok_py, fq_py, fill_py = smart_order(mkts, swap, "buy", add_q, f"P1浮盈加仓{int(pyr_frac*100)}% {orig_ret*100:+.1f}% 锁保本", urgent=False, is_bt=is_bt, use_maker=bool(enable_maker_exec))
                                        if ok_py and fq_py > 0:
                                            eff_py_px = fill_py if fill_py > 0 else px_add
                                            old_q, old_epx = p["qty"], p["entry_px"]
                                            new_q = round_qty(old_q + fq_py, prec) if prec > 0 else float(round(old_q + fq_py))
                                            p["entry_px"] = (old_q * old_epx + fq_py * eff_py_px) / new_q
                                            p["qty"] = new_q
                                            p["last_px"] = eff_py_px
                                            p["pyramid_done"] = True
                                            p["be_locked"] = True
                                            p["be_gross"] = 0.0045  # >= +0.31% net profit floor with >5.4% structural cushion!
                                            sync_native_stop(mkts, sym, p, is_bt)
                                            stats["PYRAMID"] += 1
                                            pyramid_any = True

                else:
                    s_ret = 1.0 - px / p["entry_px"]
                    peak_drop = max(0.0, 1.0 - p["trough_px"] / p["entry_px"])
                    bounce_from_low = px / p["trough_px"] - 1.0 if p["trough_px"] > 0 else 0.0
                    s_stage1_tp = clamp_val(1.20 * float(p["coin_sl"]), 0.070, 0.110)
                    s_part_frac = 0.50

                    if (not p["partial_done"]) and (s_stage1_tp <= s_ret < 0.38):
                        part_s = round_qty(p["qty"] * s_part_frac, prec)
                        rem_s = sub_qty(p["qty"], part_s, prec)
                        if part_s >= min_q and rem_s >= min_q:
                            ok_sp, fq_sp, _ = smart_order(mkts, swap, "closesell", part_s, f"空单止盈{int(s_part_frac*100)}% {s_ret*100:+.1f}% 移保本损", urgent=True, is_bt=is_bt, use_maker=False)
                            if ok_sp and fq_sp > 0:
                                p["qty"] = sub_qty(p["qty"], fq_sp, prec)
                                p["partial_done"] = True
                                p["be_locked"] = True
                                p["be_gross"] = 0.0065 if enable_smooth_engine else (0.0055 if enable_p2_short_sl else 0.0060)
                                sync_native_stop(mkts, sym, p, is_bt)
                                stats["PARTIAL_TP"] += 1
                                partial_any = True

                    s_reason = None
                    be_arm_s = 0.068 if enable_smooth_engine else 0.075
                    if (not p.get("be_locked")) and peak_drop >= be_arm_s:
                        p["be_locked"] = True
                        if not p["partial_done"]:
                            p["be_gross"] = 0.0055 if (enable_smooth_engine or enable_p2_short_sl) else 0.0060
                        sync_native_stop(mkts, sym, p, is_bt)
                    be_locked = bool(p.get("be_locked") or p["partial_done"])
                    if enable_smooth_engine:
                        tr_arm_s, tr_b1, tr_b2 = 0.115, 0.036, 0.025
                        be_s = float(p.get("be_gross") or (0.0065 if p["partial_done"] else 0.0055))
                    else:
                        tr_arm_s = 0.13
                        tr_b1, tr_b2, d_be = (0.040, 0.028, 0.0055) if enable_p2_short_sl else (0.042, 0.030, 0.0060)
                        be_s = float(p.get("be_gross") or d_be)
                    if s_ret >= (0.35 if enable_smooth_engine else 0.38):
                        s_reason = "TP"
                    elif peak_drop >= tr_arm_s and bounce_from_low >= (tr_b2 if peak_drop >= 0.19 else tr_b1):
                        s_reason = "TRAIL"
                    elif be_locked and s_ret <= be_s:
                        s_reason = "BE_STOP"
                    elif s_ret <= -p["coin_sl"]:
                        s_reason = "SL"
                    elif fu_4h <= -0.045 and s_ret < 0.035:
                        s_reason = "SQZ_ABORT"
                    elif age_h >= 12.0 and s_ret < 0.02 and dq_4h <= -0.065 and bull_4h == 1:
                        s_reason = "OI_UNWIND"
                    elif is_new_15m and age_h >= 30.0 and peak_drop < 0.045 and (-0.035 <= s_ret <= 0.015) and is_15m_trend_broken(swap, now_ms, "SHORT"):
                        s_reason = "STALL_EXIT"
                    elif age_h >= 84.0:
                        s_reason = "TIME"

                    if s_reason:
                        cancel_native_stop(sym, p, is_bt)
                        urg_s = s_reason in URGENT_REASONS
                        ok_sc, _, _ = smart_order(mkts, swap, "closesell", p["qty"], f"S_{s_reason} {s_ret*100:+.1f}% ({age_h:.1f}h)", urgent=urg_s, is_bt=is_bt, use_maker=(bool(enable_maker_exec) and not urg_s))
                        if ok_sc:
                            if enable_smooth_engine and s_reason in ("SL", "SQZ_ABORT", "OI_UNWIND"):
                                short_cd[sym] = max(short_cd.get(sym, 0), now_sec + 48 * 3600)
                            stats[s_reason] += 1
                            stats["short_closed"] += 1
                            if s_ret > 0.001 or p["partial_done"]:
                                stats["short_wins"] += 1
                            del positions[sym]
                            closed_any = True

            if closed_any or partial_any or pyramid_any:
                tk_mid = exchange.GetTicker("BTC_USDT.swap")
                if tk_mid:
                    now_ms = int(tk_mid["Time"]) if is_bt else int(Unix() * 1000)
                    now_sec = now_ms // 1000
                acc_mid = exchange.GetAccount()
                if acc_mid:
                    last_eq = float(acc_mid.get("Equity") or acc_mid["Balance"])
                    if (closed_any or partial_any) and last_eq > peak_eq:
                        peak_eq = last_eq
                        ext_updated = True
                acct_dd = max(0.0, 1.0 - last_eq / peak_eq) if peak_eq > 0 else 0.0

            # 2. Non-Blocking Live 4-Phase Stepper & 5-Timeframe + Fractal Entry Engine
            opened_any = False
            if not is_bt:
                api_k = cg_api_key.strip()
                if wl_job is None and (now_sec - last_wl_refresh_sec) >= max(600, int(coil_refresh_min) * 60):
                    last_wl_refresh_sec = now_sec
                    wl_job = create_live_wl_job(now_sec) if api_k else None
                    if not api_k:
                        Log("提示：未填写 cg_api_key，模拟盘/实盘无法刷新 vip2.coinglass.site 全维度蓄势池")
                if wl_job is not None:
                    wl_chg, wl_done = step_live_wl_job(wl_job, mkts, positions, long_cd, short_cd, live_long_wl, live_short_wl, now_sec, api_k)
                    if wl_chg:
                        ext_updated = True
                    if wl_done:
                        wl_job = None
                        ext_updated = True
                now_ms = int(Unix() * 1000)
                now_sec = now_ms // 1000
                macro_val = get_cur_macro(now_sec)

            should_check = ((not is_bt) or is_new_15m or closed_any)
            if should_check and now_sec >= halt_until_sec:
                min_age_long = int(min_listing_days) * 86400
                min_age_short = 3 * 86400
                triggered = []

                if is_bt:
                    for sym in bt_syms:
                        if sym in MEGA_EXCLUDED or sym in positions:
                            continue
                        m_info = bt_meta.get(sym) or [1, 0, 0, "Other", 0]
                        if m_info[0] != 1:
                            continue
                        is_alp, onboard_s, sec = int(m_info[1]), int(m_info[2]), str(m_info[3])
                        deliv_s = int(m_info[4]) if len(m_info) > 4 else 0
                        if deliv_s > 0 and now_sec >= (deliv_s - 86400):
                            continue
                        swap = sym + "_USDT.swap"

                        # Armed 5-Timeframe + Fractal LONG setup
                        if enable_longs and now_sec >= long_cd.get(sym, 0):
                            if not (exclude_alpha_long and is_alp == 1) and (onboard_s == 0 or (now_sec - onboard_s) >= min_age_long):
                                ts_l = bt_l_ts.get(sym)
                                if ts_l:
                                    il = bisect.bisect_right(ts_l, now_sec) - 1
                                    if il >= 0 and 0 <= (now_sec - ts_l[il]) < 14400:
                                        lv = bt_l_val[sym][il]
                                        if lv[18] * 1000.0 >= float(min_oi_usd) and lv[19] * 1000.0 >= float(min_vol24_usd):
                                            smt_l = int(lv[20]) if len(lv) > 20 else 0
                                            c24, c48, closed_4h = get_4h_anchors_and_closed(swap, now_ms)
                                            sp_tk = (lv[13] / 1000.0) if lv[13] >= 0 else None
                                            ign_l, px_n, box_w, atr_1h, s_dist, h1_al, uw_r, f_bon, t_tag = check_mtf_1h_15m_trigger(swap, now_ms, "LONG", c24, c48, closed_4h, int(lv[0]), smt_l, sp_tk)
                                            if ign_l:
                                                dp24_n = (px_n / c24 - 1.0) if (c24 and c24 > 0) else 0.0
                                                sc_base_l = score_long_mtf(
                                                    int(lv[0]), int(lv[1]),
                                                    lv[2] / 1e4, lv[3] / 1e4, lv[4] / 1e4, lv[5] / 1e4,
                                                    lv[6] / 1e3, lv[7] / 1e3, lv[8] / 1e4, lv[9] / 1e4, lv[10] / 1e4,
                                                    (lv[11] / 1e3 if lv[11] >= 0 else None), (lv[12] / 1e3 if lv[12] >= 0 else None), sp_tk,
                                                    lv[14] / 1e4, lv[15] / 1e4, lv[16] / 1e4, lv[17] / 1e4,
                                                    dp24_n, macro_val, 0.0,
                                                )
                                                if sc_base_l:
                                                    sc_l = dict(sc_base_l, score=round(clamp_val(sc_base_l["score"] + f_bon, 0.0, 1.0), 4))
                                                    sig_d, f_p = lv[16] / 1e4, lv[14] / 1e4
                                                    c_sl = compute_v8_structural_sl("LONG", sig_d, box_w, atr_1h, s_dist, is_alp, uw_r)
                                                    mtf_tot = sc_l["mtf_base"] + h1_al
                                                    sz = compute_v8_leverage_and_size("LONG", sc_l["score"], sc_l["min_sc"], sig_d, c_sl, mtf_tot, is_alp, f_p, last_eq, acct_dd, macro_val, sp_tk)
                                                    if sz:
                                                        plan_l = {"side": "LONG", "score": sc_l["score"], "tag": t_tag, **sz}
                                                        sp_tag = f"SP={sp_tk:.2f}" if sp_tk is not None else "SP=na"
                                                        note_tpl = f"[L|{sec}|{sz['tier']}|{sc_l['gate']}|{t_tag}] SC={sc_l['score']:.2f} MTF={mtf_tot} LEV=__LEV__x SL=-{c_sl*100:.1f}% | {sp_tag} MAC={macro_val:+.2f}"
                                                        triggered.append((sc_l["score"], sym, "LONG", sec, plan_l, note_tpl))
                                                        continue

                        # Armed 5-Timeframe + Fractal SHORT setup
                        if enable_shorts and now_sec >= short_cd.get(sym, 0):
                            if onboard_s == 0 or (now_sec - onboard_s) >= min_age_short:
                                ts_s = bt_s_ts.get(sym)
                                if ts_s:
                                    is_idx = bisect.bisect_right(ts_s, now_sec) - 1
                                    if is_idx >= 0 and 0 <= (now_sec - ts_s[is_idx]) < 14400:
                                        sv = bt_s_val[sym][is_idx]
                                        smt_s = int(sv[18]) if len(sv) > 18 else 0
                                        sp_tks = (sv[10] / 1000.0) if sv[10] >= 0 else None
                                        sc_pre = score_short_mtf(
                                            int(sv[0]), sv[1] / 100.0, sv[2] / 1e3, sv[3] / 1e3,
                                            sv[4] / 1e4, sv[5] / 1e4, sv[6] / 1e4, sv[7] / 1e4,
                                            (sv[8] / 1e3 if sv[8] >= 0 else None), sv[9] / 1e3, sp_tks, (sv[11] / 1e3 if sv[11] >= 0 else None), (sv[12] / 1e3 if sv[12] >= 0 else None),
                                            sv[13] / 1e4, sv[14] / 1e4, sv[15] / 1e4,
                                            sv[16] * 1000.0, sv[17] * 1000.0, is_alp, macro_val, 0.0,
                                        )
                                        if sc_pre:
                                            c24, c48, closed_4h = get_4h_anchors_and_closed(swap, now_ms)
                                            ign_s, _, box_w, atr_1h, s_dist, h1_al, uw_r, f_bon_s, t_tag = check_mtf_1h_15m_trigger(swap, now_ms, "SHORT", c24, c48, closed_4h, 1, smt_s)
                                            if ign_s:
                                                sc_s = dict(sc_pre, score=round(clamp_val(sc_pre["score"] + f_bon_s, 0.0, 1.0), 4))
                                                if sc_s:
                                                    sig_d, f_p = sv[14] / 1e4, sv[13] / 1e4
                                                    c_sl = compute_v8_structural_sl("SHORT", sig_d, box_w, atr_1h, s_dist, is_alp, uw_r)
                                                    mtf_tot = sc_s["mtf_base"] + h1_al
                                                    sz = compute_v8_leverage_and_size("SHORT", sc_s["score"], sc_s["min_sc"], sig_d, c_sl, mtf_tot, is_alp, f_p, last_eq, acct_dd, macro_val, sp_tks)
                                                    if sz:
                                                        plan_s = {"side": "SHORT", "score": sc_s["score"], "tag": t_tag, **sz}
                                                        note_tpl = f"[S|{sec}|{sz['tier']}|{sc_s['gate']}|{t_tag}] SC={sc_s['score']:.2f} MTF={mtf_tot} LEV=__LEV__x SL=+{c_sl*100:.1f}% | GL={sv[1]/100:.2f} MAC={macro_val:+.2f}"
                                                        triggered.append((sc_s["score"], sym, "SHORT", sec, plan_s, note_tpl))
                else:
                    for sym, w in list(live_long_wl.items()):
                        if sym in positions or now_sec < long_cd.get(sym, 0) or now_sec > int(w.get("armed_until", 0)):
                            continue
                        swap = sym + "_USDT.swap"
                        c24, c48, closed_4h = get_4h_anchors_and_closed(swap, now_ms)
                        ign_l, px_l, box_w, atr_1h, s_dist, h1_al, uw_r, f_bon, t_tag = check_mtf_1h_15m_trigger(swap, now_ms, "LONG", c24, c48, closed_4h, int(w.get("gate_code", 1)), int(w.get("smt_legs", 0)), w.get("spot_tk"))
                        if ign_l:
                            sc_l = w["sc_info"]
                            eff_sc_l = round(clamp_val(float(sc_l["score"]) + f_bon, 0.0, 1.0), 4)
                            raw_sl = compute_v8_structural_sl("LONG", float(w["sigma_day"]), box_w, atr_1h, s_dist, int(w["is_alpha"]), uw_r)
                            c_sl = eval_liquidation_heatmap(w.get("hm_snap"), px_l, "LONG", raw_sl, int(w["is_alpha"]))["adj_sl"] if (enable_p3_heatmap and w.get("hm_snap")) else raw_sl
                            mtf_tot = int(sc_l["mtf_base"]) + h1_al
                            sz = compute_v8_leverage_and_size("LONG", eff_sc_l, sc_l["min_sc"], float(w["sigma_day"]), c_sl, mtf_tot, int(w["is_alpha"]), float(w["fund_pct"]), last_eq, acct_dd, macro_val, w.get("spot_tk"))
                            if sz:
                                plan_l = {"side": "LONG", "score": eff_sc_l, "tag": t_tag, **sz}
                                note_tpl = f"[L|{w['sec']}|{sz['tier']}|{sc_l['gate']}|{t_tag}] SC={eff_sc_l:.2f} MTF={mtf_tot} LEV=__LEV__x SL=-{c_sl*100:.1f}% | {w['meta_tag']} MAC={macro_val:+.2f}"
                                triggered.append((eff_sc_l, sym, "LONG", w["sec"], plan_l, note_tpl))

                    for sym, w in list(live_short_wl.items()):
                        if sym in positions or any(x[1] == sym for x in triggered) or now_sec < short_cd.get(sym, 0) or now_sec > int(w.get("armed_until", 0)):
                            continue
                        swap = sym + "_USDT.swap"
                        c24, c48, closed_4h = get_4h_anchors_and_closed(swap, now_ms)
                        ign_s, px_s, box_w, atr_1h, s_dist, h1_al, uw_r, f_bon_s, t_tag = check_mtf_1h_15m_trigger(swap, now_ms, "SHORT", c24, c48, closed_4h, 1, int(w.get("smt_legs", 0)))
                        if ign_s:
                            sc_s = w["sc_info"]
                            eff_sc_s = round(clamp_val(float(sc_s["score"]) + f_bon_s, 0.0, 1.0), 4)
                            raw_sl = compute_v8_structural_sl("SHORT", float(w["sigma_day"]), box_w, atr_1h, s_dist, int(w["is_alpha"]), uw_r)
                            c_sl = eval_liquidation_heatmap(w.get("hm_snap"), px_s, "SHORT", raw_sl, int(w["is_alpha"]))["adj_sl"] if (enable_p3_heatmap and w.get("hm_snap")) else raw_sl
                            mtf_tot = int(sc_s["mtf_base"]) + h1_al
                            sz = compute_v8_leverage_and_size("SHORT", eff_sc_s, sc_s["min_sc"], float(w["sigma_day"]), c_sl, mtf_tot, int(w["is_alpha"]), float(w["fund_pct"]), last_eq, acct_dd, macro_val, w.get("spot_tk"))
                            if sz:
                                plan_s = {"side": "SHORT", "score": eff_sc_s, "tag": t_tag, **sz}
                                note_tpl = f"[S|{w['sec']}|{sz['tier']}|{sc_s['gate']}|{t_tag}] SC={eff_sc_s:.2f} MTF={mtf_tot} LEV=__LEV__x SL=+{c_sl*100:.1f}% | {w['meta_tag']} MAC={macro_val:+.2f}"
                                triggered.append((eff_sc_s, sym, "SHORT", w["sec"], plan_s, note_tpl))

                triggered.sort(key=lambda x: (-x[0], x[1]))

                for cand_score, sym, side, sec, plan, note_tpl in triggered:
                    if sym in positions:
                        continue
                    n_long, n_short, _, _, _, _, _, _ = get_portfolio_totals(positions)
                    side_full = (side == "LONG" and n_long >= int(max_long_slots)) or (side == "SHORT" and n_short >= int(max_short_slots))
                    tot_full = len(positions) >= int(max_total_slots)

                    rot_min_sc, rot_age, rot_gap = (0.58, 10.0, 0.08) if enable_v8_tiers else (0.60, 12.0, 0.12)
                    weak_sym = None
                    if (side_full or tot_full) and enable_rotation and cand_score >= rot_min_sc:
                        weak_key = None
                        for h_sym, hp in positions.items():
                            if (side_full and hp["side"] != side) or hp["partial_done"] or hp.get("pyramid_done") or hp.get("be_locked"):
                                continue
                            h_age = (now_sec - hp["entry_sec"]) / 3600.0
                            o_epx = float(hp.get("orig_entry_px") or hp["entry_px"])
                            h_ret = (hp["last_px"] / o_epx - 1.0) if hp["side"] == "LONG" else (1.0 - hp["last_px"] / o_epx)
                            if h_age >= rot_age and (-0.025 <= h_ret <= 0.012) and (cand_score - hp["score"]) >= rot_gap:
                                if side_sector_allowed(positions, side, sec, exclude_sym=h_sym):
                                    k = (hp["score"], h_ret)
                                    if weak_key is None or k < weak_key:
                                        weak_key, weak_sym = k, h_sym
                    if (side_full or tot_full) and not weak_sym:
                        continue
                    if not side_sector_allowed(positions, side, sec, exclude_sym=weak_sym):
                        continue

                    swap = sym + "_USDT.swap"
                    m = mkts.get(swap) or {}
                    mkt_max_lev = int(m.get("MaxMarginLevel") or m.get("MaxLeverage") or 20)
                    eff_lev = max(1, min(int(plan["lev"]), mkt_max_lev))

                    alloc_usdt = clip_v8_notional_to_budget(positions, side, plan["notional"], eff_lev, plan["coin_sl"], last_eq, acct_dd, macro_val, exclude_sym=weak_sym)
                    if alloc_usdt < 350.0:
                        continue

                    # Validate spread, min_qty & MinNotional BEFORE closing weak_sym or pre-releasing BTC hedge!
                    tk_s = _safe_ticker(swap)
                    if not check_spread_ok(tk_s):
                        continue
                    px = float(tk_s["Last"])
                    ct_val = float(m.get("CtVal") or 1.0)
                    prec = int(m.get("AmountPrecision") or 0)
                    min_qty = float(m.get("MinQty") or 0.0)
                    qty = round_qty(alloc_usdt / px / ct_val, prec)
                    if qty <= 0 or qty < min_qty or (qty * ct_val * px) < max(5.0, float(m.get("MinNotional") or 5.0)):
                        continue

                    if weak_sym:
                        wp = positions[weak_sym]
                        cancel_native_stop(weak_sym, wp, is_bt)
                        w_act = "closebuy" if wp["side"] == "LONG" else "closesell"
                        w_ret = (wp["last_px"] / wp["entry_px"] - 1.0) if wp["side"] == "LONG" else (1.0 - wp["last_px"] / wp["entry_px"])
                        if not exchange.CreateOrder(weak_sym + "_USDT.swap", w_act, -1, wp["qty"], f"PREEMPT->{sym} {w_ret*100:+.1f}%"):
                            continue
                        stats["PREEMPT_ROT"] += 1
                        stats["long_closed" if wp["side"] == "LONG" else "short_closed"] += 1
                        if w_ret > 0.001:
                            stats["long_wins" if wp["side"] == "LONG" else "short_wins"] += 1
                        del positions[weak_sym]
                        closed_any = True

                    if side == "SHORT" and hedge_btc:
                        sim_pos = dict(positions)
                        sim_pos[sym] = {"side": "SHORT", "qty": 1.0, "ct_val": alloc_usdt, "last_px": 1.0, "lev": eff_lev, "coin_sl": plan["coin_sl"]}
                        sync_residual_btc_hedge(sim_pos, mkts, last_eq, macro_val, is_bt)

                    set_ok = False
                    for try_lv in (eff_lev, min(eff_lev, 15), min(eff_lev, 10), min(eff_lev, 5)):
                        try:
                            exchange.SetMarginLevel(swap, int(try_lv))
                            eff_lev = int(try_lv)
                            set_ok = True
                            break
                        except Exception:
                            continue
                    if not set_ok:
                        exchange.SetMarginLevel(min(eff_lev, 5))
                        eff_lev = min(eff_lev, 5)

                    note = note_tpl.replace("__LEV__", str(eff_lev))
                    ord_dir = "buy" if side == "LONG" else "sell"
                    # Contradiction #6 fix: momentum entries execute immediately (-1) to prevent breakout adverse-selection miss!
                    oid = exchange.CreateOrder(swap, ord_dir, -1, qty, f"{note} ${alloc_usdt:.0f}")
                    if oid:
                        fill_px = px
                        exp_type = PD_LONG if side == "LONG" else PD_SHORT
                        for pos in (exchange.GetPositions(swap) or []):
                            if pos["Type"] == exp_type and float(pos["Amount"]) > 0:
                                fill_px = float(pos["Price"])
                                break
                        positions[sym] = {
                            "side": side,
                            "qty": qty,
                            "ct_val": ct_val,
                            "entry_px": fill_px,
                            "orig_entry_px": fill_px,
                            "peak_px": fill_px,
                            "trough_px": fill_px,
                            "last_px": fill_px,
                            "entry_sec": now_sec,
                            "coin_sl": plan["coin_sl"],
                            "orig_sl": plan["coin_sl"],
                            "lev": eff_lev,
                            "tier": plan["tier"],
                            "score": cand_score,
                            "sector": sec,
                            "partial_done": False,
                            "pyramid_done": False,
                            "be_locked": False,
                            "be_gross": 0.010,
                            "last_dq_4h": 0.0,
                            "last_fu": 0.0,
                            "last_bull": 0,
                            "last_d_exit": None,
                            "b4_bucket": cur_4h_bucket,
                            "note": note,
                        }
                        sync_native_stop(mkts, sym, positions[sym], is_bt)
                        if "FRAC_" in str(plan.get("tag", "")):
                            stats["FRAC_ENTRIES"] += 1
                        if side == "LONG":
                            long_cd[sym] = now_sec + 72 * 3600
                            stats["long_entries"] += 1
                        else:
                            short_cd[sym] = now_sec + 48 * 3600
                            stats["short_entries"] += 1
                        stats["lev_sum"] += eff_lev
                        if eff_lev > stats["max_lev_used"]:
                            stats["max_lev_used"] = eff_lev
                        t_key = "tier_Aplus" if plan["tier"] == "A+" else f"tier_{plan['tier']}"
                        stats[t_key] = stats.get(t_key, 0) + 1
                        opened_any = True

            if is_4h_boundary:
                last_4h_bucket = cur_4h_bucket

            if closed_any or opened_any or partial_any or pyramid_any or is_new_15m:
                sync_residual_btc_hedge(positions, mkts, last_eq, macro_val, is_bt)
                acc = exchange.GetAccount()
                if acc:
                    last_eq = float(acc.get("Equity") or acc["Balance"])
                    if (enable_smooth_engine or closed_any or partial_any or is_4h_boundary or not positions) and last_eq > peak_eq:
                        peak_eq = last_eq
                        ext_updated = True

            if closed_any or opened_any or partial_any or pyramid_any or ext_updated:
                persist_live()

            if closed_any or opened_any or partial_any or pyramid_any or is_4h_boundary or (not is_bt and is_new_15m):
                cur_dd = (1.0 - last_eq / peak_eq) * 100.0 if peak_eq > 0 else 0.0
                LogProfit(round(last_eq - init_eq, 2))
                nl, ns, lu, su, am, _, _, _ = get_portfolio_totals(positions)
                tot_closed = stats["long_closed"] + stats["short_closed"]
                tot_wins = stats["long_wins"] + stats["short_wins"]
                wr = (tot_wins / tot_closed * 100.0) if tot_closed else 0.0
                pos_tags = ",".join(f"{k}:{'L' if p['side']=='LONG' else 'S'}{p['lev']}x({p['tier']}{'+P' if p.get('pyramid_done') else ''})" for k, p in sorted(positions.items())) or "空仓"
                LogStatus(
                    f"净值: ${last_eq:.2f} ({last_eq - init_eq:+.2f}, DD {cur_dd:.1f}%, MAC {macro_val:+.2f}) | "
                    f"持仓: {nl}L(${lu:.0f})+{ns}S(${su:.0f}) 山寨IM:${am:.0f} [{pos_tags}] | "
                    f"已平: {tot_closed} (L:{stats['long_closed']} S:{stats['short_closed']}, 胜率 {wr:.1f}%, 最高杠 {stats['max_lev_used']}x) | "
                    f"加仓:{stats['PYRAMID']} 分批:{stats['PARTIAL_TP']} 吊灯:{stats['RUNNER_TRAIL']+stats['TRAIL']} 保本:{stats['BE_STOP']} SL:{stats['SL']}"
                )

            if is_bt:
                tk_end = exchange.GetTicker("BTC_USDT.swap")
                end_ms = int(tk_end["Time"]) if tk_end else now_ms
                next_15m_ms = ((end_ms // 900000) + 1) * 900000
                Sleep(max(60000, next_15m_ms - end_ms))
            else:
                Sleep(15 * 1000)

    if is_bt:
        try:
            run_loop()
        except BaseException as e:
            if not isinstance(e, EOFError) and "EOF" not in repr(e) and "EOF" not in str(e):
                Log("FATAL_BT_ERR:", repr(e))
                raise
        LogProfit(round(last_eq - init_eq, 2))
        tot_ent = stats["long_entries"] + stats["short_entries"]
        avg_lev = round(stats["lev_sum"] / tot_ent, 2) if tot_ent else 0.0
        Log("FINAL_STATS=" + json.dumps({"equity": round(last_eq, 2), "net_pnl": round(last_eq - init_eq, 2), "open_at_end": len(positions), "avg_lev": avg_lev, **stats}))
    else:
        run_loop()


# 90-day Deep Coinglass Pro + Derivatives SMT cache (2026-09-01..11-29; contains NO API keys)
BT_CG_V8_B64 = "__FMZ_BASKET_PACK_B64__"
