"""Data pack and FMZ source for the altcoin perpetual basket strategy (FMZ 554997).

    raw folders + window start  ->  build_pack()    ->  base64 pack (never committed: derived from paid data)
    pack + per-run parameters   ->  build_source()  ->  the source FMZ runs

The entry gates in build_pack() decide which 4h bars reach the strategy, so they are strategy rules: they are
the original v11 builder's code unchanged, and a change here is a change of the strategy.
"""
from __future__ import annotations

import base64
import json
import math
import statistics as st
import zlib
from pathlib import Path
from typing import Any, Mapping

STRATEGY_FILE = Path(__file__).with_name("strategy_source.py")
PACK_PLACEHOLDER = "__FMZ_BASKET_PACK_B64__"
PARAM_ANCHOR = 'CG_GATEWAY = "https://vip2.coinglass.site"'  # per-run parameters go on the lines after this one

# Sub-folders of a raw root, in read order: the first folder holding a non-empty {kind}_{sym}.json wins.
RAW_FOLDERS = ("cg_v7", "cg_mainboard", "cg_extra", "cg_delisted", "raw_bt")
UNIVERSE_FOLDERS = ("raw_bt", "cg_mainboard", "cg_delisted")  # a coin is in the basket if one of these has its px file
PRIORITY_SECTORS = ["Meme", "AI", "Gaming", "DeFi", "Layer-2", "Layer-1", "Infrastructure", "NFT", "Metaverse", "RWA",
                    "PoW", "Storage", "Payment"]
BAR_4H_MS = 14_400_000
FUND_8H_MS = 28_800_000


def clamp_val(val, lo, hi):
    return min(hi, max(lo, val))


def load_series(raw_root: Path, kind: str, sym: str) -> dict[int, dict]:
    for folder in RAW_FOLDERS:
        f = raw_root / folder / f"{kind}_{sym}.json"
        if f.exists():
            try:
                rows = json.loads(f.read_text()).get("data") or []
                if rows:
                    return {int(x["time"]): x for x in rows if "time" in x}
            except Exception:  # noqa: BLE001 - an unreadable file counts as missing, as in the original builder
                continue
    return {}


def load_exinfo_meta(exinfo_path: Path, window_start_sec: int) -> dict[str, dict]:
    """Binance exchangeInfo -> per-coin meta; a coin delisted inside the window stays tradable until delivery."""
    meta = {}
    for s in json.loads(exinfo_path.read_text()).get("symbols", []):
        if s.get("quoteAsset") != "USDT" or s.get("contractType") in ("CURRENT_QUARTER", "NEXT_QUARTER"):
            continue
        status = str(s.get("status") or "")
        deliv_ms = int(s.get("deliveryDate") or 0)
        # Binance uses ~4133404800000 (year 2100) as placeholder for perpetuals with no scheduled settlement
        delivery_sec = (deliv_ms // 1000) if (status != "TRADING" and 0 < deliv_ms < 3_000_000_000_000) else 0
        raw_subs = s.get("underlyingSubType") or []
        subs = [x for x in raw_subs if x not in ("Crypto", "Alpha")]
        active_in_window = (status == "TRADING") or (delivery_sec >= window_start_sec)
        is_perp_coin = str(s.get("contractType") or "") == "PERPETUAL" and str(s.get("underlyingType") or "") == "COIN"
        meta[s["baseAsset"]] = {
            "pure_coin": 1 if (is_perp_coin and active_in_window) else 0,
            "is_alpha": 1 if "Alpha" in raw_subs else 0,
            "onboard_sec": int(s.get("onboardDate") or 0) // 1000,
            "sector": next((p for p in PRIORITY_SECTORS if p in subs), subs[0] if subs else "Other"),
            "delivery_sec": delivery_sec,
        }
    return meta


def build_macro_series(raw_root: Path) -> list[list[int]]:
    """Causal 4h macro regime in [-1, +1] x 10000: Coinbase premium, BTC/ETH spot flow, order-book walls, whale
    concentration, fear & greed. Each point is stamped with the time its bar closes."""
    v7 = raw_root / "cg_v7"
    cb_raw = (json.loads((v7 / "cb_premium.json").read_text()).get("data") or []) if (v7 / "cb_premium.json").exists() else []
    cb_map = {
        (int(x["time"]) * 1000 if int(x["time"]) < 10_000_000_000 else int(x["time"])): float(x["premium_rate"])
        for x in cb_raw if "time" in x and x.get("premium_rate") is not None
    }
    fg_pairs = []
    if (v7 / "fear_greed.json").exists():
        fg_d = json.loads((v7 / "fear_greed.json").read_text()).get("data") or {}
        if isinstance(fg_d, dict) and fg_d.get("time_list") and fg_d.get("data_list"):
            fg_pairs = sorted(zip([int(t) for t in fg_d["time_list"]], [float(v) for v in fg_d["data_list"]]))

    btc_sp, eth_sp = load_series(raw_root, "sptk", "BTC"), load_series(raw_root, "sptk", "ETH")
    btc_ob, eth_ob = load_series(raw_root, "ob", "BTC"), load_series(raw_root, "ob", "ETH")
    btc_tp = {t: float(x["top_position_long_short_ratio"]) for t, x in load_series(raw_root, "top", "BTC").items() if x.get("top_position_long_short_ratio") is not None}
    btc_ta = {t: float(x["top_account_long_short_ratio"]) for t, x in load_series(raw_root, "topa", "BTC").items() if x.get("top_account_long_short_ratio") is not None}

    def imb_win(m, t_end, n_bars, kp, kn):
        p = n = 0.0
        for b in range(n_bars):
            row = m.get(t_end - b * BAR_4H_MS)
            if row:
                p += float(row.get(kp) or 0.0)
                n += float(row.get(kn) or 0.0)
        return (p - n) / (p + n) if (p + n) > 0 else 0.0

    mac_pts = []
    for t_ms in sorted(set(cb_map) | set(btc_sp) | set(btc_ob)):
        avail_ms = t_ms + BAR_4H_MS
        cb_now = cb_map.get(t_ms, 0.0)
        cb_prev = cb_map.get(t_ms - 6 * BAR_4H_MS, cb_now)
        s_cb = clamp_val(0.65 * (cb_now / 0.08) + 0.35 * ((cb_now - cb_prev) / 0.06), -1.0, 1.0)

        sp_b = 0.6 * imb_win(btc_sp, t_ms, 6, "aggregated_buy_volume_usd", "aggregated_sell_volume_usd") + 0.4 * imb_win(btc_sp, t_ms, 2, "aggregated_buy_volume_usd", "aggregated_sell_volume_usd")
        sp_e = 0.6 * imb_win(eth_sp, t_ms, 6, "aggregated_buy_volume_usd", "aggregated_sell_volume_usd") + 0.4 * imb_win(eth_sp, t_ms, 2, "aggregated_buy_volume_usd", "aggregated_sell_volume_usd")
        s_sp = clamp_val((0.65 * sp_b + 0.35 * sp_e) / 0.09, -1.0, 1.0)

        ob_b = imb_win(btc_ob, t_ms, 4, "aggregated_bids_usd", "aggregated_asks_usd")
        ob_e = imb_win(eth_ob, t_ms, 4, "aggregated_bids_usd", "aggregated_asks_usd")
        s_ob = clamp_val((0.65 * ob_b + 0.35 * ob_e) / 0.18, -1.0, 1.0)

        wc = (btc_tp[t_ms] / btc_ta[t_ms] - 1.0) if (t_ms in btc_tp and t_ms in btc_ta and btc_ta[t_ms] > 0) else 0.0
        s_wc = clamp_val(wc / 0.25, -1.0, 1.0)

        fg_val = 50.0
        for tfg, vfg in fg_pairs:
            if tfg + 86_400_000 <= avail_ms:
                fg_val = vfg
            else:
                break
        s_fg = clamp_val((fg_val - 50.0) / 35.0, -1.0, 1.0)

        mac = round(clamp_val(0.28 * s_cb + 0.30 * s_sp + 0.18 * s_ob + 0.14 * s_wc + 0.10 * s_fg, -1.0, 1.0), 4)
        mac_pts.append([avail_ms // 1000, round(mac * 10000)])
    return mac_pts


def build_pack(raw_root: Path, exinfo_path: Path, window_start_sec: int) -> tuple[str, dict[str, int]]:
    """Raw folders -> (base64 pack, counts). Missing endpoints give neutral values, never a free score."""
    raw_root = Path(raw_root)
    meta_map = load_exinfo_meta(Path(exinfo_path), window_start_sec)
    mac_pts = build_macro_series(raw_root)
    syms = sorted({p.stem.split("_", 1)[1] for d in UNIVERSE_FOLDERS for p in (raw_root / d).glob("px_*.json")
                   if p.stem.split("_", 1)[1].isascii()})

    coin_meta_out = {}
    long_map, short_map, bar4h_map = {}, {}, {}

    for s in syms:
        m_info = meta_map.get(s, {"pure_coin": 1, "is_alpha": 0, "onboard_sec": 0, "sector": "Other", "delivery_sec": 0})
        deliv_sec = int(m_info["delivery_sec"])
        px = load_series(raw_root, "px", s)
        traded_ts = [t for t, row in px.items() if float(row.get("volume_usd") or 0.0) > 0.0]
        if deliv_sec > 0 and traded_ts:
            deliv_sec = min(deliv_sec, (max(traded_ts) + BAR_4H_MS) // 1000)
        coin_meta_out[s] = [m_info["pure_coin"], m_info["is_alpha"], m_info["onboard_sec"], m_info["sector"], deliv_sec]

        oi = {t: float(x["close"]) for t, x in load_series(raw_root, "oi", s).items() if x.get("close") is not None}
        gl = {t: float(x["global_account_long_short_ratio"]) for t, x in load_series(raw_root, "gl", s).items() if x.get("global_account_long_short_ratio") is not None}
        fu_raw = sorted((t, float(x["close"])) for t, x in load_series(raw_root, "fu", s).items() if x.get("close") is not None)
        top = {t: float(x["top_position_long_short_ratio"]) for t, x in load_series(raw_root, "top", s).items() if x.get("top_position_long_short_ratio") is not None}
        tk = load_series(raw_root, "tk", s)
        sptk = load_series(raw_root, "sptk", s)
        lq = load_series(raw_root, "lq", s)

        ts = sorted(t for t in (set(traded_ts) & set(oi)) if (deliv_sec == 0 or (t + BAR_4H_MS) // 1000 <= deliv_sec))
        if len(ts) < 15:
            continue
        o_px = [float(px[t]["open"]) for t in ts]
        h_px = [float(px[t]["high"]) for t in ts]
        l_px = [float(px[t]["low"]) for t in ts]
        c = [float(px[t]["close"]) for t in ts]
        vol = [float(px[t].get("volume_usd") or 0.0) for t in ts]
        q = [oi[t] / c[i] if c[i] > 0 else 0.0 for i, t in enumerate(ts)]
        fu_settled = [(t_fu + FUND_8H_MS, rate) for t_fu, rate in fu_raw]

        ema3_arr, ema9_arr = [c[0]], [c[0]]
        for k in range(1, len(ts)):
            if ts[k] - ts[k - 1] == BAR_4H_MS:
                ema3_arr.append(0.5 * c[k] + 0.5 * ema3_arr[-1])
                ema9_arr.append(0.2 * c[k] + 0.8 * ema9_arr[-1])
            else:
                ema3_arr.append(c[k])
                ema9_arr.append(c[k])

        def latest_funding(avail_ms):
            val = 0.0
            for t_settle, rate in fu_settled:
                if t_settle <= avail_ms:
                    val = rate
                else:
                    break
            return val

        l_pts, s_pts, b4_pts = [], [], []
        for i in range(6, len(ts)):
            t = ts[i]
            avail_ms = t + BAR_4H_MS
            avail_sec = avail_ms // 1000
            f_rate = latest_funding(avail_ms)
            dfu24 = f_rate - latest_funding(avail_ms - 6 * BAR_4H_MS)

            if ts[i] - ts[i - 1] == BAR_4H_MS and q[i - 1] > 0:
                dq_4h_step = q[i] / q[i - 1] - 1.0
                lq_bar = lq.get(t) or {}
                lliq_4h = float(lq_bar.get("aggregated_long_liquidation_usd") or 0.0)
                sliq_4h = float(lq_bar.get("aggregated_short_liquidation_usd") or 0.0)
                tk_bar = tk.get(t) or {}
                bv_4h = float(tk_bar.get("aggregated_buy_volume_usd") or 0.0)
                sv_4h = float(tk_bar.get("aggregated_sell_volume_usd") or 0.0)
                tkr_4h = (bv_4h / sv_4h) if sv_4h > 0 else 1.0
                d_exit = 0
                if dq_4h_step <= -0.12 and lliq_4h > (2.0 * sliq_4h + 10000.0):
                    d_exit = 1
                elif f_rate >= 0.15 and sv_4h > 0 and tkr_4h < 0.85:
                    d_exit = 2
                bull_4h = 1 if c[i] > o_px[i] else 0
                if d_exit > 0 or dq_4h_step <= -0.015 or f_rate <= -0.045:
                    b4_pts.append([avail_sec, round(dq_4h_step * 10000), round(f_rate * 10000), bull_4h, d_exit])

            def rel_q(bars):
                k = i - bars
                return (q[i] / q[k] - 1.0) if (k >= 0 and ts[i] - ts[k] == bars * BAR_4H_MS and q[k] > 0) else None

            def rel_p(bars):
                k = i - bars
                return (c[i] / c[k] - 1.0) if (k >= 0 and ts[i] - ts[k] == bars * BAR_4H_MS and c[k] > 0) else None

            dq72, dq168 = rel_q(18), rel_q(42)
            w7_idx = [k for k in range(max(0, i - 41), i + 1) if (t - ts[k]) <= 41 * BAR_4H_MS]
            lo_7d = min(l_px[k] for k in w7_idx)
            hi_7d = max(h_px[k] for k in w7_idx)
            pos_7d = clamp_val((c[i] - lo_7d) / (hi_7d - lo_7d), 0.0, 1.0) if hi_7d > lo_7d else 0.5

            g_now = gl.get(t)
            gl_win = [gl[ts[k]] for k in w7_idx if ts[k] in gl]
            gl_pct7d = (sum(1 for x in gl_win if x <= g_now) / len(gl_win)) if (g_now is not None and len(gl_win) >= 6) else 0.5

            dq12, dq24, dq48 = rel_q(3), rel_q(6), rel_q(12)
            dp12, dp24, dp48 = rel_p(3), rel_p(6), rel_p(12)
            g_24 = gl.get(ts[i - 6]) if (i >= 6 and ts[i] - ts[i - 6] == 6 * BAR_4H_MS) else None
            g_48 = gl.get(ts[i - 12]) if (i >= 12 and ts[i] - ts[i - 12] == 12 * BAR_4H_MS) else None
            dgl24 = (g_now / g_24 - 1.0) if (g_now is not None and g_24) else 9.99
            dgl48 = (g_now / g_48 - 1.0) if (g_now is not None and g_48) else 9.99

            # a missing whale `top` series gives 0 divergence; it never falls back to -dgl24 / -dgl48
            tp_now = top.get(t)
            tp_24 = top.get(ts[i - 6]) if (i >= 6 and ts[i - 6] in top and ts[i] - ts[i - 6] == 6 * BAR_4H_MS) else None
            tp_48 = top.get(ts[i - 12]) if (i >= 12 and ts[i - 12] in top and ts[i] - ts[i - 12] == 12 * BAR_4H_MS) else None
            div24 = ((tp_now / tp_24 - 1.0) - dgl24) if (tp_now is not None and tp_24 and dgl24 < 9.0) else 0.0
            div48 = ((tp_now / tp_48 - 1.0) - dgl48) if (tp_now is not None and tp_48 and dgl48 < 9.0) else 0.0

            dq_4h, dp_4h = rel_q(1), rel_p(1)
            b_12 = s_12 = lliq_12 = sliq_12 = sb_12 = ss_12 = 0.0
            has_tk = 0
            has_lq = 0
            for k in (i - 2, i - 1, i):
                if k >= 0 and (t - ts[k]) <= 2 * BAR_4H_MS:
                    tb = tk.get(ts[k])
                    if tb and (float(tb.get("aggregated_buy_volume_usd") or 0.0) + float(tb.get("aggregated_sell_volume_usd") or 0.0)) > 0:
                        has_tk = 1
                        b_12 += float(tb.get("aggregated_buy_volume_usd") or 0.0)
                        s_12 += float(tb.get("aggregated_sell_volume_usd") or 0.0)
                    spb = sptk.get(ts[k])
                    if spb:
                        sb_12 += float(spb.get("aggregated_buy_volume_usd") or 0.0)
                        ss_12 += float(spb.get("aggregated_sell_volume_usd") or 0.0)
                    lb = lq.get(ts[k])
                    if lb and (float(lb.get("aggregated_long_liquidation_usd") or 0.0) + float(lb.get("aggregated_short_liquidation_usd") or 0.0)) > 0:
                        has_lq = 1
                        lliq_12 += float(lb.get("aggregated_long_liquidation_usd") or 0.0)
                        sliq_12 += float(lb.get("aggregated_short_liquidation_usd") or 0.0)

            taker_12h = (b_12 / s_12) if (has_tk and s_12 > 0) else None
            tb_now = tk.get(t) or {}
            b_4 = float(tb_now.get("aggregated_buy_volume_usd") or 0.0)
            s_4 = float(tb_now.get("aggregated_sell_volume_usd") or 0.0)
            taker_4h = (b_4 / s_4) if s_4 > 0 else None
            spot_tk_12h = (sb_12 / ss_12) if ss_12 > 0 else None

            lb_now = lq.get(t) or {}
            lliq_4h = float(lb_now.get("aggregated_long_liquidation_usd") or 0.0)
            sliq_4h = float(lb_now.get("aggregated_short_liquidation_usd") or 0.0)
            # missing liquidation history is stored as -1, not as a full-score share
            sliq_sh_12h = (sliq_12 / (sliq_12 + lliq_12 + 1000.0)) if has_lq else None
            lliq_sh_12h = (lliq_12 / (sliq_12 + lliq_12 + 1000.0)) if has_lq else None

            rets = [math.log(c[k] / c[k - 1]) for k in range(max(1, i - 41), i + 1) if c[k] > 0 and c[k - 1] > 0 and (ts[k] - ts[k - 1] == BAR_4H_MS)]
            sigma_day = clamp_val((st.pstdev(rets) * math.sqrt(6)) if len(rets) >= 6 else 0.10, 0.04, 0.24)
            oi_usd_now = oi[t]
            vol_24h = sum(vol[k] for k in range(max(0, i - 5), i + 1) if (t - ts[k]) <= 5 * BAR_4H_MS)
            ema3_vs_9 = (ema3_arr[i] / ema9_arr[i] - 1.0) if ema9_arr[i] > 0 else 0.0
            bull_cur = c[i] > o_px[i]

            # a missing `taker_4h` never adds a timeframe-agreement layer
            t1_l = (0.28 <= pos_7d <= 0.88 and gl_pct7d <= 0.65 and (dq72 is None or dq72 >= 0.04 or (dq168 is not None and dq168 >= 0.12)))
            l1_slow = (dq48 is not None and dp48 is not None and (dq48 >= 0.16 or (dq72 or 0.0) >= 0.22) and (dgl48 <= -0.10 or gl_pct7d <= 0.30 or f_rate <= -0.008 or div48 >= 0.10) and (-0.12 <= dp48 <= 0.22))
            l2_fast = (dq12 is not None and dq24 is not None and dp24 is not None and (dq12 >= 0.11 or dq24 >= 0.14) and (dgl24 <= -0.07 or gl_pct7d <= 0.28 or f_rate <= -0.002 or div24 >= 0.09) and (-0.10 <= dp24 <= 0.18))
            t3_l = (taker_12h is None or (0.68 <= taker_12h <= 1.26 and (taker_4h is None or taker_4h >= 0.84))) and not ((dq_4h or 0.0) <= -0.08 and lliq_4h > 2.0 * sliq_4h + 10000.0) and sigma_day <= 0.135 and (spot_tk_12h is None or spot_tk_12h >= 0.68)
            spring_turn = (ema3_vs_9 >= -0.012 and bull_cur and gl_pct7d <= 0.30 and (f_rate <= 0.0 or div24 >= 0.08))
            t4_l = (ema3_vs_9 >= 0.0 or (ema3_vs_9 >= -0.003 and (dp24 or 0.0) >= 0.0) or spring_turn)

            if t1_l and (l1_slow or l2_fast) and f_rate <= 0.028 and dfu24 <= 0.004 and t3_l and t4_l:
                gcode = 3 if (l1_slow and l2_fast) else (1 if l1_slow else 2)
                tk_mtf_ok = (taker_4h is not None and taker_4h >= 0.96) or (spot_tk_12h is not None and spot_tk_12h >= 1.02)
                mtf_cnt = 1 + (1 if ((dq72 or 0.0) >= 0.10 and gl_pct7d <= 0.45) else 0) + (1 if tk_mtf_ok else 0) + (1 if ema3_vs_9 >= 0.0 else 0)
                l_pts.append([
                    avail_sec, gcode, mtf_cnt,
                    round((dq48 or 0.0) * 10000), round((dq24 or 0.0) * 10000), round((dq12 or 0.0) * 10000),
                    round(max(dq72 or 0.0, (dq168 or 0.0) * 0.75) * 10000),
                    round(pos_7d * 1000), round(gl_pct7d * 1000),
                    round(dgl48 * 10000), round(dgl24 * 10000), round(max(div48, div24) * 10000),
                    round(taker_12h * 1000) if taker_12h is not None else -1,
                    round(taker_4h * 1000) if taker_4h is not None else -1,
                    round(spot_tk_12h * 1000) if spot_tk_12h is not None else -1,
                    round(f_rate * 10000), round(dfu24 * 10000), round(sigma_day * 10000), round(ema3_vs_9 * 10000),
                    round(oi_usd_now / 1000.0), round(vol_24h / 1000.0), 0,
                ])

            t1_s = (g_now is not None and g_now >= 1.75 and (0.08 <= pos_7d <= 0.72) and (gl_pct7d >= 0.60 or g_now >= 2.00))
            dgl_ok = (dgl24 < 9.0 and dgl24 >= 0.09) or (dgl48 < 9.0 and dgl48 >= 0.10)
            oi_ok = (dq24 or 0.0) >= 0.08 or (dq48 or 0.0) >= 0.12 or (dq72 or 0.0) >= 0.16
            stall_ok = dp24 is not None and dp48 is not None and (-0.14 <= dp24 <= 0.05) and (-0.18 <= dp48 <= 0.09)
            sqz_veto = (f_rate <= -0.035) or ((dq48 or 0.0) >= 0.18 and dgl48 <= -0.10) or (dfu24 <= -0.025 and f_rate < -0.005)
            t3_s = (taker_12h is None or (taker_12h <= 1.16 and (taker_4h is None or taker_4h <= 1.12))) and (sliq_sh_12h is None or sliq_sh_12h <= 0.58) and sigma_day <= 0.175 and not (sliq_4h > 2.5 * lliq_4h + 15000.0 and (dp_4h or 0.0) > 0.01) and (spot_tk_12h is None or spot_tk_12h <= 1.38)
            t4_s = not (ema3_vs_9 > 0.018 and (dp12 or 0.0) > 0.025)

            if t1_s and dgl_ok and oi_ok and stall_ok and (not sqz_veto) and t3_s and t4_s:
                dgl_best = max(dgl24 if dgl24 < 9.0 else 0.0, dgl48 if dgl48 < 9.0 else 0.0)
                dq_best = max(dq24 or 0.0, dq48 or 0.0, (dq72 or 0.0) * 0.85)
                tk_s_ok = (taker_4h is not None and taker_4h <= 0.96) or (spot_tk_12h is not None and spot_tk_12h <= 0.96)
                mtf_cnt_s = 1 + (1 if gl_pct7d >= 0.72 else 0) + (1 if tk_s_ok else 0) + (1 if ema3_vs_9 <= 0.0 else 0)
                s_pts.append([
                    avail_sec, mtf_cnt_s, round(g_now * 100), round(gl_pct7d * 1000), round(pos_7d * 1000),
                    round(dgl_best * 10000), round(dq_best * 10000), round(dp24 * 10000), round(min(div24, div48) * 10000),
                    round(taker_4h * 1000) if taker_4h is not None else -1,
                    round((taker_4h - taker_12h) * 1000) if (taker_4h is not None and taker_12h is not None) else 0,
                    round(spot_tk_12h * 1000) if spot_tk_12h is not None else -1,
                    round(sliq_sh_12h * 1000) if sliq_sh_12h is not None else -1,
                    round(lliq_sh_12h * 1000) if lliq_sh_12h is not None else -1,
                    round(f_rate * 10000), round(sigma_day * 10000), round(ema3_vs_9 * 10000),
                    round(oi_usd_now / 1000.0), round(vol_24h / 1000.0), 0,
                ])

        if l_pts:
            long_map[s] = l_pts
        if s_pts:
            short_map[s] = s_pts
        if b4_pts:
            bar4h_map[s] = b4_pts

    payload = {"meta": coin_meta_out, "mac": mac_pts, "lent": long_map, "sent": short_map, "b4": bar4h_map}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    counts = {"coins": len(syms), "tradable": sum(1 for v in coin_meta_out.values() if v[0] == 1),
              "delisted": sum(1 for v in coin_meta_out.values() if v[4] > 0),
              "long_bars": sum(map(len, long_map.values())), "short_bars": sum(map(len, short_map.values()))}
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"), counts


def build_source(pack_b64: str, params: Mapping[str, Any] | None = None) -> str:
    """Strategy code with the pack injected. `params` become module-level assignments, which is how a backtest
    sent as source gets its strategy arguments; without them the result is the source saved on FMZ."""
    src = STRATEGY_FILE.read_text(encoding="utf-8")
    if src.count(PACK_PLACEHOLDER) != 1 or src.count(PARAM_ANCHOR) != 1:
        raise ValueError(f"{STRATEGY_FILE.name} must hold the pack placeholder and the parameter anchor exactly once")
    if params:
        src = src.replace(PARAM_ANCHOR, PARAM_ANCHOR + "\n" + "\n".join(f"{k} = {v!r}" for k, v in params.items()))
    return src.replace(PACK_PLACEHOLDER, pack_b64)
