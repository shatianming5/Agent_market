"""Phase 3 standalone quantitative & engineering gate verifier (Groups A, B, C, D).

Read-only verification against production ``src/agent_market/factor_lab/``:
- NEVER touches REAL_TEST3, post-2026-06-12 data, holdout_factor_report.json, shadow/*, or .env*.
- Run under ``OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 0,1``.
- Exit 0 and outputs JSON with ``"status": "PASS"`` when all Groups A-D and ``holdout_looks_real_test3_count == 0`` pass.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
TESTS_DIR = REPO_ROOT / "tests"
for _p in (str(SRC_DIR), str(TESTS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fmz_fake as fmz_fake_mod  # noqa: E402
from fmz_fake import FakeFmz, bars_from_panel  # noqa: E402

from agent_market import paths as repo_paths  # noqa: E402
from agent_market.factor_lab import (  # noqa: E402
    agent_probe,
    factor_pnl,
    fitness,
    fmz_gate,
    holdout_audit,
    knowledge,
    live_evaluator,
    mining,
    mining_diversity,
    purification,
    shadow_trading,
    tensor_factor,
    tensor_factor as tf,
    validation,
)
from agent_market.factor_lab.rank_portfolio import DEFAULT_FUNDING_8H, _settlements  # noqa: E402
from agent_market.factor_lab.rank_portfolio_models import (  # noqa: E402
    RiskConfig,
    SelectedFactor,
    snap_funding_timestamp,
)
from agent_market.factor_lab.rank_portfolio_signals import (  # noqa: E402
    _effective_top_k,
    build_horizon_signal,
    compute_target_weights,
)
from agent_market.factor_lab.tensor_kernel import _avg_ranks, _pearson_rows, _row_median  # noqa: E402
from agent_market.factor_lab.timeframes import timeframe_minutes  # noqa: E402

REPO = REPO_ROOT
POOL_DIR = REPO / "artifacts" / "preholdout_pool_data"
POOL_PANEL_PATH = POOL_DIR / "preholdout_pool_panel.feather"
POOL_MANIFEST_PATH = POOL_DIR / "pool_manifest.json"
POOL_RANKING_PATH = POOL_DIR / "universe_ranking.json"
POOL_FUNDING_DIR = POOL_DIR / "funding"
CUT = pd.Timestamp("2026-06-12 20:00:00", tz="UTC")
BAR = pd.Timedelta(hours=4)
LABEL = 6
EMBARGO = 12
PURGE = LABEL + EMBARGO
SPLITS = {
    "search_train": ("2024-12-25 00:00:00+00:00", "2025-10-30 00:00:00+00:00"),
    "hidden_select": ("2025-11-02 04:00:00+00:00", "2026-02-27 00:00:00+00:00"),
    "inner_oos": ("2026-03-02 04:00:00+00:00", "2026-06-12 20:00:00+00:00"),
}
CAPITAL = 10_000.0
MAKER_BPS = 2.5


def read_precut_feather(path: Path) -> pd.DataFrame:
    df = pd.read_feather(path)
    if not df.empty and "date" in df.columns:
        dt = pd.to_datetime(df["date"], utc=True)
        df = df.loc[dt <= CUT].copy()
        df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


def purged_splits(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    assert dates.max() <= CUT
    out: dict[str, np.ndarray] = {}
    for name, (s, e) in SPLITS.items():
        out[name] = np.asarray((dates >= pd.Timestamp(s)) & (dates <= pd.Timestamp(e)))
    st_end = int(np.flatnonzero(out["search_train"])[-1])
    hs_start = int(np.flatnonzero(out["hidden_select"])[0])
    hs_end = int(np.flatnonzero(out["hidden_select"])[-1])
    oos_start = int(np.flatnonzero(out["inner_oos"])[0])
    assert hs_start - st_end - 1 == PURGE
    assert oos_start - hs_end - 1 == PURGE
    return out


def load_funding_map_pool(
    pairs: list[str], *, panel: pd.DataFrame | None = None
) -> dict[tuple[str, pd.Timestamp], float]:
    if panel is None:
        panel = read_precut_feather(POOL_PANEL_PATH)
    norm_set = {p.upper().replace(" ", "") for p in pairs}
    p_col = panel["__pair__"].astype(str).str.upper().str.replace(" ", "", regex=False)
    sub = panel.loc[p_col.isin(norm_set), ["date", "__pair__", "funding_rate_4h_cashflow", "inferred_funding_interval_hours"]]
    dt = pd.to_datetime(sub["date"], utc=True)
    assert dt.max() <= CUT
    is_odd = (dt.dt.hour % 8 == 4).to_numpy()
    iv = sub["inferred_funding_interval_hours"].to_numpy(dtype=np.int64)
    cf = sub["funding_rate_4h_cashflow"].to_numpy(dtype=np.float64)
    assert np.all(cf[is_odd & (iv != 4)] == 0.0)
    fmap: dict[tuple[str, pd.Timestamp], float] = {}
    for npair, ts, rate in zip(p_col.loc[sub.index].tolist(), dt, cf):
        if np.isfinite(rate):
            fmap[(npair, pd.Timestamp(ts))] = float(rate)
    return fmap


def load_funding_map_pool_8h(pairs: list[str]) -> dict[tuple[str, pd.Timestamp], float]:
    fmap: dict[tuple[str, pd.Timestamp], float] = {}
    for pair in pairs:
        norm = pair.upper().replace(" ", "")
        pf = POOL_FUNDING_DIR / f"{norm.replace('/', '_')}-funding.feather"
        df = read_precut_feather(pf)
        dt = pd.to_datetime(df["date"], utc=True)
        assert dt.max() <= CUT
        col = "funding_rate_8h_equiv" if "funding_rate_8h_equiv" in df.columns else "funding_rate"
        for ts, rate in zip(dt, df[col].to_numpy(float)):
            if np.isfinite(rate):
                fmap[(norm, snap_funding_timestamp(ts))] = float(rate)
    return fmap


def build_ledger_open_funding(
    dates: pd.DatetimeIndex, pairs: list[str], funding_map: dict[tuple[str, pd.Timestamp], float]
) -> np.ndarray:
    t_cnt, n_cnt = len(dates), len(pairs)
    norm_pairs = [p.upper().replace(" ", "") for p in pairs]
    out = np.zeros((t_cnt, n_cnt), dtype=np.float64)
    for t in range(t_cnt):
        ts = pd.Timestamp(dates[t])
        for j, npair in enumerate(norm_pairs):
            out[t, j] = float(funding_map.get((npair, ts), 0.0))
    return out


def build_ledger_open_funding_8h(
    dates: pd.DatetimeIndex, pairs: list[str], funding_map_8h: dict[tuple[str, pd.Timestamp], float]
) -> np.ndarray:
    t_cnt, n_cnt = len(dates), len(pairs)
    norm_pairs = [p.upper().replace(" ", "") for p in pairs]
    out = np.zeros((t_cnt, n_cnt), dtype=np.float64)
    for t in range(t_cnt - 1):
        instants = _settlements(dates[t], dates[t + 1])
        if not instants:
            continue
        for j, npair in enumerate(norm_pairs):
            out[t, j] = sum(funding_map_8h.get((npair, inst), DEFAULT_FUNDING_8H) for inst in instants)
    return out


def load_pool_panel() -> dict[str, Any]:
    manifest = json.loads(POOL_MANIFEST_PATH.read_text(encoding="utf-8"))
    ranking = json.loads(POOL_RANKING_PATH.read_text(encoding="utf-8"))
    panel = read_precut_feather(POOL_PANEL_PATH)
    assert panel["date"].max() <= CUT
    tail = panel.loc[panel["date"] > (CUT - BAR * LABEL), "__fwd_ret__"]
    assert tail.isna().all()
    assert "funding_rate_8h_equiv" in panel.columns
    assert "funding_rate_4h_cashflow" in panel.columns
    assert "inferred_funding_interval_hours" in panel.columns
    assert panel["funding_rate_4h_cashflow"].isna().sum() == 0
    assert np.allclose(
        panel["funding_rate"].to_numpy(dtype=np.float64),
        panel["funding_rate_8h_equiv"].to_numpy(dtype=np.float64),
        equal_nan=True,
    )
    is_odd_bar = (panel["date"].dt.hour % 8 == 4).to_numpy()
    iv_arr = panel["inferred_funding_interval_hours"].to_numpy(dtype=np.int64)
    cf_arr = panel["funding_rate_4h_cashflow"].to_numpy(dtype=np.float64)
    assert np.all(cf_arr[is_odd_bar & (iv_arr != 4)] == 0.0)

    raw, t_codes, p_codes = tf.panel_to_raw(panel)
    dates = pd.DatetimeIndex(pd.to_datetime(raw["dates"], utc=True))
    pairs = [str(p) for p in raw["pairs"]]
    assert dates.max() <= CUT and len(pairs) == 50

    net_new_set = set(manifest["net_new_pairs"])
    b16_set = set(pairs) - net_new_set
    assert len(net_new_set) == 34 and len(b16_set) == 16
    net_new_col_mask = np.array([p in net_new_set for p in pairs], dtype=bool)
    b16_col_mask = ~net_new_col_mask

    shape = (len(dates), len(pairs))
    close = np.asarray(raw["close"], dtype=np.float64)
    open_px = np.asarray(raw["open"], dtype=np.float64)
    high_px = np.asarray(raw["high"], dtype=np.float64)
    low_px = np.asarray(raw["low"], dtype=np.float64)
    vol_px = np.asarray(raw["volume"], dtype=np.float64)
    rv_72 = np.asarray(raw["rv_72"], dtype=np.float64)

    fwd6 = np.full(shape, np.nan, dtype=np.float64)
    fwd6[t_codes, p_codes] = panel["__fwd_ret__"].to_numpy(dtype=np.float64)
    tradable_mask = np.zeros(shape, dtype=bool)
    tradable_mask[t_codes, p_codes] = panel["tradable_mask"].to_numpy(dtype=bool)
    vol30 = np.full(shape, np.nan, dtype=np.float64)
    vol30[t_codes, p_codes] = panel["rolling_30d_median_usd_vol"].to_numpy(dtype=np.float64)
    age_bars = np.zeros(shape, dtype=np.int64)
    age_bars[t_codes, p_codes] = panel["age_bars"].to_numpy(dtype=np.int64)
    valid_bars_30d = np.zeros(shape, dtype=np.int64)
    valid_bars_30d[t_codes, p_codes] = panel["valid_bars_30d"].to_numpy(dtype=np.int64)
    has_verified_funding = np.zeros(shape, dtype=bool)
    has_verified_funding[t_codes, p_codes] = panel["has_verified_funding"].to_numpy(dtype=bool)

    vol1m_mask = (
        (age_bars >= 180)
        & (valid_bars_30d >= 171)
        & np.isfinite(vol30)
        & (vol30 >= 1_000_000.0)
        & has_verified_funding
        & np.isfinite(close)
        & (close > 0.0)
        & np.isfinite(vol_px)
        & (vol_px > 0.0)
    )
    next_open_ret = np.full(shape, np.nan, dtype=np.float64)
    next_open_ret[:-2] = open_px[2:] / np.maximum(open_px[1:-1], 1e-12) - 1.0
    valid_open = np.isfinite(open_px) & (open_px > 0.0)
    next_open_ret[:-2] = np.where(valid_open[1:-1] & valid_open[2:], next_open_ret[:-2], np.nan)
    next_open_finite = np.isfinite(next_open_ret)
    next_open_ret_clean = np.nan_to_num(next_open_ret, nan=0.0)

    splits = purged_splits(dates)
    funding_map = load_funding_map_pool(pairs, panel=panel)
    funding_map_8h = load_funding_map_pool_8h(pairs)
    open_span_funding = build_ledger_open_funding(dates, pairs, funding_map)
    open_span_funding_8h = build_ledger_open_funding_8h(dates, pairs, funding_map_8h)
    assert np.allclose(
        open_span_funding[t_codes, p_codes],
        panel["funding_rate_4h_cashflow"].to_numpy(dtype=np.float64),
        atol=1e-15,
    )
    return {
        "panel": panel,
        "raw": raw,
        "t_codes": t_codes,
        "p_codes": p_codes,
        "dates": dates,
        "pairs": pairs,
        "shape": shape,
        "manifest": manifest,
        "ranking": ranking,
        "net_new_set": net_new_set,
        "b16_set": b16_set,
        "net_new_col_mask": net_new_col_mask,
        "b16_col_mask": b16_col_mask,
        "close": close,
        "open": open_px,
        "high": high_px,
        "low": low_px,
        "volume": vol_px,
        "rv_72": rv_72,
        "fwd6": fwd6,
        "tradable_mask": tradable_mask,
        "vol1m_mask": vol1m_mask,
        "vol30": vol30,
        "has_verified_funding": has_verified_funding,
        "next_open_ret": next_open_ret,
        "next_open_ret_clean": next_open_ret_clean,
        "next_open_finite": next_open_finite,
        "funding_map": funding_map,
        "funding_map_8h": funding_map_8h,
        "open_span_funding": open_span_funding,
        "open_span_funding_8h": open_span_funding_8h,
        "splits": splits,
    }


def build_canonical_primitives() -> list[dict[str, Any]]:
    defs = [
        (
            "c1_st_reversal_24h",
            "reversal",
            "def c1_st_reversal_24h(raw, ops):\n    return -ops.xs_zscore(ops.pct_change(raw['close'], 6))",
        ),
        (
            "c2_funding_carry_72h",
            "carry",
            "def c2_funding_carry_72h(raw, ops):\n    return -ops.xs_zscore(ops.roll_mean(raw['funding_rate_8h_equiv'], 18))",
        ),
        (
            "c3_oi_price_div_48h",
            "oi_divergence",
            "def c3_oi_price_div_48h(raw, ops):\n    return ops.xs_zscore(ops.pct_change(raw['close'], 12)) - ops.xs_zscore(ops.pct_change(raw['cg_oi_usd'], 12))",
        ),
        (
            "c4_taker_imbalance_24h",
            "orderflow",
            "def c4_taker_imbalance_24h(raw, ops):\n    b = ops.roll_mean(raw['cg_taker_buy_usd'], 6)\n    s = ops.roll_mean(raw['cg_taker_sell_usd'], 6)\n    return ops.xs_zscore((b - s) / (b + s + 1e-9))",
        ),
        (
            "c5_idio_vol_72b_12d",
            "low_vol",
            "def c5_idio_vol_72b_12d(raw, ops):\n    r = ops.pct_change(raw['close'], 1)\n    return -ops.xs_zscore(ops.roll_std(ops.xs_demean(r), 72))",
        ),
        (
            "c6_med_momentum_14d",
            "momentum",
            "def c6_med_momentum_14d(raw, ops):\n    r1 = ops.pct_change(raw['close'], 1)\n    return ops.xs_zscore(ops.pct_change(raw['close'], 84) / (ops.roll_std(r1, 84) + 1e-9))",
        ),
    ]
    out = []
    for fn_name, fam, src in defs:
        expr = tf.encode(src, fn_name, {})
        assert not agent_probe.lookahead_detail(expr)
        out.append({"name": fn_name, "family": fam, "expr": expr})
    return out


def eval_factor_grid(
    panel: pd.DataFrame, expr: str, shape: tuple[int, int], t_codes: np.ndarray, p_codes: np.ndarray
) -> np.ndarray:
    vals = tf.factor_values(panel, expr).to_numpy(dtype=np.float64)
    m = np.full(shape, np.nan, dtype=np.float64)
    m[t_codes, p_codes] = vals
    return np.where(np.isinf(m), np.nan, m)


def mad_zscore_xs(mat: np.ndarray) -> np.ndarray:
    x = np.asarray(mat, dtype=np.float64)
    med = _row_median(x)
    mad = _row_median(np.abs(x - med))
    width = 5.0 * 1.4826 * mad
    xc = np.where(mad > 1e-12, np.clip(x, med - width, med + width), x)
    ok = np.isfinite(xc)
    cnt = np.maximum(ok.sum(axis=-1, keepdims=True), 1)
    xc0 = np.where(ok, xc, 0.0)
    mu = xc0.sum(axis=-1, keepdims=True) / cnt
    diff = np.where(ok, xc - mu, 0.0)
    sd = np.sqrt((diff * diff).sum(axis=-1, keepdims=True) / cnt)
    z = np.where(sd > 1e-12, diff / (sd + 1e-9), 0.0)
    return np.where(np.isfinite(x), z, np.nan)


def xs_rank_ic_series_batch(f_batch: np.ndarray, y_2d: np.ndarray) -> np.ndarray:
    single = f_batch.ndim == 2
    fb = f_batch[None, :, :] if single else f_batch
    m_cnt, t_cnt, n_cnt = fb.shape
    f_flat = fb.reshape(m_cnt * t_cnt, n_cnt)
    y_flat = np.tile(y_2d, (m_cnt, 1))
    valid = np.isfinite(f_flat) & np.isfinite(y_flat)
    n_val = valid.sum(axis=1)
    (rf, tied_f), (ry, tied_y) = _avg_ranks(f_flat, valid), _avg_ranks(y_flat, valid)
    ic = _pearson_rows(rf, ry, valid, n_val)
    ok = (n_val >= 4) & (~tied_f) & (~tied_y) & np.isfinite(ic)
    ic_out = np.where(ok, ic, np.nan).reshape(m_cnt, t_cnt)
    return ic_out[0] if single else ic_out


def fast_compounding_ledger(
    w_grid: np.ndarray,
    next_open_ret: np.ndarray,
    next_open_finite: np.ndarray,
    open_span_funding: np.ndarray,
    split_mask: np.ndarray,
    *,
    fee_rate: float = 0.0004,
    slippage: float = 0.0003,
) -> dict[str, Any]:
    idx = np.flatnonzero(split_mask)
    w_sub = w_grid[idx].copy()
    w_sub[-1, :] = 0.0
    r_sub = next_open_ret[idx].copy()
    fin_sub = next_open_finite[idx].copy()
    if len(idx) >= 2:
        fin_sub[-2:] = False
    elif len(idx) == 1:
        fin_sub[-1:] = False
    f_sub = open_span_funding[idx]

    equity = CAPITAL
    prev = np.zeros(w_sub.shape[1], dtype=np.float64)
    tot_gross = tot_fee = tot_slip = tot_fund = 0.0
    trades = 0
    curve = np.empty(len(idx) + 1, dtype=np.float64)
    curve[0] = CAPITAL

    for t in range(len(idx)):
        w = w_sub[t]
        live = (np.abs(w) > 0.0) & fin_sub[t]
        gross = float(np.sum(np.where(live, w * r_sub[t] * equity, 0.0)))
        fund = float(np.sum(prev * equity * f_sub[t])) if (0 < t <= len(idx) - 2) else 0.0
        turn_usd = float(np.sum(np.abs(w - prev))) * equity
        fee = turn_usd * fee_rate
        slip = turn_usd * slippage
        trades += int(np.sum((np.abs(prev) <= 1e-12) & (np.abs(w) > 1e-12)))
        tot_gross += gross
        tot_fee += fee
        tot_slip += slip
        tot_fund += fund
        equity = max(0.0, equity + gross - fee - slip - fund)
        curve[t + 1] = equity
        prev = w

    high = np.maximum.accumulate(curve)
    dd = high - curve
    net = equity - CAPITAL
    friction = tot_fee + tot_slip + tot_fund
    if equity > 0.0:
        assert abs(net - (tot_gross - friction)) < 1e-6
    traded_notional = tot_fee / fee_rate if fee_rate > 0 else 0.0
    active_gross = float(np.mean(np.sum(np.abs(w_sub[:-1]), axis=1))) if len(w_sub) > 1 else 0.0
    turn_bars = np.sum(np.abs(np.diff(w_sub, axis=0, prepend=np.zeros((1, w_sub.shape[1])))), axis=1)
    mean_turn_per_bar = float(np.mean(turn_bars[:-1])) if len(turn_bars) > 1 else 0.0
    return {
        "gross_pnl_usd": tot_gross,
        "fee_usd": tot_fee,
        "slippage_usd": tot_slip,
        "cost_fee_slip_usd": tot_fee + tot_slip,
        "funding_cost_usd": tot_fund,
        "net_pnl_usd": net,
        "max_drawdown_usd": float(dd.max()),
        "max_drawdown_pct": float((dd / np.maximum(high, 1e-12)).max() * 100.0),
        "trades": trades,
        "avg_active_gross": active_gross,
        "mean_traded_turnover_per_4h": mean_turn_per_bar,
        "mean_two_sided_turnover_per_4h": mean_turn_per_bar,
        "mean_oneway_turnover_per_4h": 0.5 * mean_turn_per_bar,
        "traded_notional_usd": traded_notional,
        "breakeven_cost_before_funding_bps": (tot_gross / traded_notional * 1e4) if traded_notional > 1e-6 else 0.0,
        "breakeven_cost_after_funding_bps": (
            (tot_gross - tot_fund) / traded_notional * 1e4 if traded_notional > 1e-6 else 0.0
        ),
        "implied_maker_2p5bps_net_usd": tot_gross - tot_fund - traded_notional * (MAKER_BPS * 1e-4),
    }
from user_data.strategies.ELRankPortfolioLeverageStrategy import ELRankPortfolioLeverageStrategy  # noqa: E402

PREHOLDOUT_CUT = pd.Timestamp("2026-06-12T20:00:00Z")
OOS50_START = "2026-03-02 04:00:00"
OOS50_END = "2026-06-12 20:00:00"
OOS50_TAKER_FEE = 0.0004
OOS50_SLIPPAGE = 0.0003
OOS50_MAKER_FEE = 0.00025

E4_TARGETS = {
    "taker_7bps_net_usd": -155.022734,
    "maker_2p5bps_net_usd": 154.872882,
    "funding_cost_usd": -193.523167,
    "max_drawdown_pct": 15.889944,
}
E5_E6_TARGETS = {
    "taker_7bps_net_usd": -413.339369,
    "maker_2p5bps_net_usd": -107.736552,
    "funding_cost_usd": -217.241890,
    "max_drawdown_pct": 18.359901,
}


def _count_holdout_looks_real_test3() -> int:
    ledger = repo_paths.artifacts_root() / "factor_lab" / "holdout_looks.jsonl"
    if not ledger.exists():
        return 0
    bad = 0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        win = row.get("real_test3") or [row.get("window_start"), row.get("window_end")]
        for ts_raw in win:
            if not ts_raw:
                continue
            ts = pd.Timestamp(ts_raw)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            if ts > PREHOLDOUT_CUT:
                bad += 1
                break
    return bad


def _verify_group_a(pool: Dict[str, Any]) -> Dict[str, Any]:
    assert mining.MiningConfig().purify_basis == "lean_k2"
    assert purification.PurifyConfig().basis == "lean_k2"

    mask = pool["tradable_mask"]
    b1, b2 = purification.build_lean_exposures(pool["close"], pool["pairs"], active_mask=mask)
    lean_k2_params = int(b1.shape[2] + 1)  # intercept + beta_btc = 2
    lean_k3_params = int(b2.shape[2] + 1)  # intercept + beta_btc + rv_72 = 3
    assert lean_k2_params == 2
    assert lean_k3_params == 3

    st_hs = pool["splits"]["search_train"] | pool["splits"]["hidden_select"]
    hs_idx = np.flatnonzero(pool["splits"]["hidden_select"] & (mask.sum(axis=1) >= 8))

    dofs, conds_x, conds_xtx = [], [], []
    for t in np.flatnonzero(st_hs & (mask.sum(axis=1) >= 4)):
        valid_t = mask[t]
        X = np.column_stack([np.ones(int(valid_t.sum())), b1[t, valid_t, 0]])
        dofs.append(int(valid_t.sum()) - lean_k2_params)
        conds_x.append(float(np.linalg.cond(X)))
        conds_xtx.append(float(np.linalg.cond(X.T @ X)))

    rng = np.random.default_rng(701)
    iso = np.where(mask, rng.standard_normal(pool["shape"]), np.nan)
    resid_k1 = purification.neutralize_xs(iso, basis="lean_k1", active_mask=mask)
    resid_k2 = purification.neutralize_xs(iso, b1, basis="lean_k2", active_mask=mask)
    iso_var_ret = float(np.nanvar(resid_k2[st_hs]) / max(float(np.nanvar(resid_k1[st_hs])), 1e-12))

    # Phase-2-consistent cross-sectional Type-I error (~0.05) on Hidden-Select under Lean_K2 + NW(maxlags=12)
    y_w = pool["fwd6"][hs_idx]
    b1_w = b1[hs_idx]
    m_w = mask[hs_idx]
    nw_false = 0
    n_null = 200
    for _ in range(n_null):
        z_null = np.where(m_w, rng.standard_normal(y_w.shape), np.nan)
        z_neut = purification.neutralize_xs(z_null, b1_w, basis="lean_k2", active_mask=m_w)
        ic_series = xs_rank_ic_series_batch(z_neut, y_w)
        if abs(fitness.xs_newey_west_tstat(ic_series, maxlags=12)["t_stat"]) >= 1.96:
            nw_false += 1
    xs_type1_rate = nw_false / float(n_null)

    # Planted-signal power + BH-FDR gate across 20 candidates (2 planted + 18 null) under Lean_K2
    y_rank_raw = np.where(m_w, stats.rankdata(np.nan_to_num(y_w, nan=0.0), axis=1), np.nan)
    y_rank_z = purification.neutralize_xs(y_rank_raw, b1_w, basis="lean_k2", active_mask=m_w)
    pvals: List[float] = []
    for k in range(20):
        noise = np.where(m_w, rng.standard_normal(y_w.shape), np.nan)
        raw_sig = (noise + 0.055 * y_rank_z) if k < 2 else noise
        neut_sig = purification.neutralize_xs(raw_sig, b1_w, basis="lean_k2", active_mask=m_w)
        ic_s = xs_rank_ic_series_batch(neut_sig, y_w)
        pvals.append(float(fitness.xs_newey_west_tstat(ic_s, maxlags=12)["p_value"]))
    fdr = fitness.bh_fdr(pvals, q=0.05)

    assert float(np.median(dofs)) >= 10.0
    assert float(np.median(conds_x)) <= 5.0 and float(np.median(conds_xtx)) <= 10.0
    assert iso_var_ret >= 0.85
    assert 0.01 <= xs_type1_rate <= 0.10
    assert fdr["rejected"][0] and fdr["rejected"][1] and fdr["n_rejected"] >= 2

    return {
        "status": "PASS",
        "basis": "lean_k2",
        "lean_k2_exposure_params_per_bar": lean_k2_params,
        "lean_k3_exposure_params_per_bar": lean_k3_params,
        "real_panel_median_residual_dof": float(np.median(dofs)),
        "real_panel_median_cond_x": float(np.median(conds_x)),
        "real_panel_median_cond_xtx": float(np.median(conds_xtx)),
        "empirical_iso_var_retained": iso_var_ret,
        "xs_lean_k2_nw12_type1_rate": xs_type1_rate,
        "planted_signal_bh_fdr_rejected": int(fdr["n_rejected"]),
        "planted_indices_detected": [bool(fdr["rejected"][0]), bool(fdr["rejected"][1])],
    }


def _verify_group_b() -> Dict[str, Any]:
    assert agent_probe.PROBE_BASIS == "lean_k2"
    assert agent_probe.MAX_WARMUP_BARS == 360
    assert agent_probe.MIN_ACTIVE_COVERAGE_FRAC == 0.85
    assert knowledge.KNOWLEDGE_INJECTION_DISABLED is True
    assert not hasattr(mining, "_rewrite_ast")

    t1 = tensor_factor.encode("def fn_a(raw, ops, w):\n    return ops.ts_z(raw['close'], w)\n", "fn_a", {"w": 12})
    t2 = tensor_factor.encode("def fn_b(raw, ops, n):\n    return ops.ts_z(raw['close'], n)\n", "fn_b", {"n": 12})
    ast_dedup_ok = mining_diversity.canonical_ast_body_key(t1) == mining_diversity.canonical_ast_body_key(t2)
    assert ast_dedup_ok

    rng = np.random.default_rng(702)
    n_bars = 1100
    dates = pd.date_range("2025-09-01", periods=n_bars, freq="4h", tz="UTC")
    rows = []
    for p in ("BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "ADA/USDT", "DOGE/USDT", "AVAX/USDT"):
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n_bars)))
        open_ = close.copy()
        fwd1 = pd.Series(close).shift(-1).to_numpy() / close - 1.0
        fwd3 = pd.Series(close).shift(-3).to_numpy() / close - 1.0
        sig_alpha = np.nan_to_num((0.5 * fwd1 + 0.5 * fwd3) / 0.01) + rng.normal(0.0, 0.4, n_bars)
        sparse_sig = sig_alpha.copy()
        sparse_sig[::2] = np.nan  # 50% active coverage (< 0.85)
        rows.append(pd.DataFrame({
            "date": dates, "__pair__": p, "open": open_, "high": close * 1.005,
            "low": close * 0.995, "close": close, "volume": 1000.0,
            "sig_alpha": sig_alpha, "sparse_sig": sparse_sig,
        }))
    panel = pd.concat(rows, ignore_index=True)
    panel["__fwd_ret__"] = panel.groupby("__pair__", sort=False)["close"].shift(-3) / panel["close"] - 1.0

    cfg = mining.MiningConfig(
        timeframe="4h", label_period=3, eval_mode="composite", purify_mode="blend", purify_basis="lean_k2",
        xs_weight=0.5, train3=("2025-09-01", "2025-12-20"), val3=("2025-12-20", "2026-01-20"),
        real_test3=("2026-01-20", "2026-02-20"), val_windows=(("2025-12-20", "2026-01-20"),),
        ic_gate=0.02, sign_gate=2, no_cache=True,
    )
    p_view, view_cfg = agent_probe.search_view(panel, cfg)
    allowed = {"close", "open", "high", "low", "volume", "sig_alpha", "sparse_sig"}

    # Invoke production agent_probe.probe_expression
    dsl_pass = agent_probe.probe_expression(
        p_view, "sig_alpha", view_cfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
    )
    dsl_warmup = agent_probe.probe_expression(
        p_view, "roll_mean(sig_alpha, 365)", view_cfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
    )
    dsl_lookahead = agent_probe.probe_expression(
        p_view, "zscore_xs(sig_alpha)", view_cfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
    )
    dsl_low_cov = agent_probe.probe_expression(
        p_view, "sparse_sig", view_cfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
    )
    assert dsl_pass["passes"] is True
    assert not dsl_warmup["passes"] and "warmup_exceeded" in dsl_warmup["rejection_reasons"]
    assert not dsl_lookahead["passes"] and "lookahead" in dsl_lookahead["rejection_reasons"]
    assert not dsl_low_cov["passes"] and "low_coverage" in dsl_low_cov["rejection_reasons"]
    assert dsl_low_cov["active_coverage_frac"] < 0.85

    # Invoke production agent_probe.Prober.probe_tensor
    with tempfile.TemporaryDirectory() as td:
        ctx = {
            "config": asdict(view_cfg),
            "allowed_columns": sorted(allowed),
            "feature_stats": {},
            "pool": [],
            "kernel_cache_dir": str(Path(td) / "kcache"),
        }
        prober = agent_probe.Prober(ctx, panel=p_view, cfg=view_cfg)
        t_rows = [
            {
                "name": "t_good",
                "family": "flow",
                "expression": tensor_factor.encode(
                    "def t_good(raw, ops, w):\n    return ops.roll_mean(raw['sig_alpha'], w)\n",
                    "t_good",
                    {"w": 1},
                ),
            },
            {
                "name": "t_wb",
                "family": "flow",
                "expression": tensor_factor.encode(
                    "def t_wb(raw, ops, w):\n    return ops.roll_mean(raw['sig_alpha'], w)\n",
                    "t_wb",
                    {"w": 365},
                ),
            },
            {
                "name": "t_la",
                "family": "flow",
                "expression": tensor_factor.encode(
                    "def t_la(raw, ops):\n    return raw['sig_alpha'] - raw['sig_alpha'].mean(axis=0, keepdims=True)\n",
                    "t_la",
                    {},
                ),
            },
            {
                "name": "t_cov",
                "family": "flow",
                "expression": tensor_factor.encode(
                    "def t_cov(raw, ops):\n    return raw['sparse_sig']\n",
                    "t_cov",
                    {},
                ),
            },
        ]
        t_res = {r["name"]: r for r in prober.probe_tensor(t_rows)}
    assert t_res["t_good"]["passes"] is True
    assert not t_res["t_wb"]["passes"] and "warmup_exceeded" in t_res["t_wb"]["rejection_reasons"]
    assert not t_res["t_la"]["passes"] and "lookahead_violation" in t_res["t_la"]["rejection_reasons"]
    assert not t_res["t_cov"]["passes"] and "low_coverage" in t_res["t_cov"]["rejection_reasons"]
    assert float(t_res["t_cov"]["active_coverage_frac"]) < 0.85

    # Prefix causality checks (DSL <= 1e-9, Tensor <= 1e-12)
    sub = p_view.loc[p_view["date"] <= pd.Timestamp(p_view["date"].unique()[len(p_view["date"].unique()) // 2])].copy()
    dsl_full = tensor_factor.factor_values(p_view, "roll_mean(sig_alpha, 12)")
    dsl_cut = tensor_factor.factor_values(sub, "roll_mean(sig_alpha, 12)")
    prefix_dsl_diff = float(np.nanmax(np.abs(dsl_full.loc[sub.index] - dsl_cut)))
    assert prefix_dsl_diff <= 1e-9

    t_sig = tensor_factor.encode("def fn_sig(raw, ops, w):\n    return ops.ts_z(raw['sig_alpha'], w)\n", "fn_sig", {"w": 12})
    t_full = tensor_factor.factor_values(p_view, t_sig)
    t_cut = tensor_factor.factor_values(sub, t_sig)
    prefix_tensor_diff = float(np.nanmax(np.abs(t_full.loc[sub.index] - t_cut)))
    assert prefix_tensor_diff <= 1e-12
    assert np.array_equal(np.isnan(t_full.loc[sub.index]), np.isnan(t_cut))

    return {
        "status": "PASS",
        "probe_basis": agent_probe.PROBE_BASIS,
        "max_warmup_bars": agent_probe.MAX_WARMUP_BARS,
        "min_active_coverage_frac": agent_probe.MIN_ACTIVE_COVERAGE_FRAC,
        "knowledge_injection_disabled": knowledge.KNOWLEDGE_INJECTION_DISABLED,
        "ast_dedup_across_functions": ast_dedup_ok,
        "dsl_probe": {
            "pass_ok": bool(dsl_pass["passes"]),
            "warmup_reasons": dsl_warmup["rejection_reasons"],
            "lookahead_reasons": dsl_lookahead["rejection_reasons"],
            "low_cov_reasons": dsl_low_cov["rejection_reasons"],
            "low_cov_frac": float(dsl_low_cov["active_coverage_frac"]),
        },
        "tensor_probe": {
            "pass_ok": bool(t_res["t_good"]["passes"]),
            "warmup_reasons": t_res["t_wb"]["rejection_reasons"],
            "lookahead_reasons": t_res["t_la"]["rejection_reasons"],
            "low_cov_reasons": t_res["t_cov"]["rejection_reasons"],
            "low_cov_frac": float(t_res["t_cov"]["active_coverage_frac"]),
        },
        "prefix_dsl_diff": prefix_dsl_diff,
        "prefix_tensor_diff": prefix_tensor_diff,
    }


def _verify_group_c(pool: Dict[str, Any]) -> Dict[str, Any]:
    t_cnt, n_cnt = pool["shape"]
    mask_50_strict = pool["tradable_mask"]
    exp_50, _ = purification.build_lean_exposures(pool["close"], pool["pairs"], active_mask=mask_50_strict)

    canon_defs = build_canonical_primitives()
    raw_mats = [
        eval_factor_grid(pool["panel"], c["expr"], pool["shape"], pool["t_codes"], pool["p_codes"])
        for c in canon_defs
    ]
    base_k2 = [
        purification.neutralize_xs(m, exposures_3d=exp_50, basis="lean_k2", active_mask=mask_50_strict)
        for m in raw_mats
    ]

    # Orient strictly via Search-Train XS Rank-IC matching Phase 2 E4/E5
    st_mask = pool["splits"]["search_train"]
    st_ic_idx = np.flatnonzero(st_mask & (mask_50_strict.sum(axis=1) >= 4))
    signs = [
        1.0 if float(np.nanmean(xs_rank_ic_series_batch(m[st_ic_idx], pool["fwd6"][st_ic_idx]))) >= 0.0 else -1.0
        for m in base_k2
    ]

    oos_mask = pool["splits"]["inner_oos"]
    oos_idx = np.flatnonzero(oos_mask)
    s_t0, s_t1 = int(oos_idx[0]), int(oos_idx[-1]) + 1
    dates_oos = pool["dates"][oos_idx]
    pairs = pool["pairs"]
    base_sub_df = pool["panel"].loc[
        pool["panel"]["date"].isin(dates_oos),
        ["date", "__pair__", "open", "high", "low", "close"],
    ].copy()
    base_sub_df["pair"] = base_sub_df["__pair__"]
    base_sub_df["rp_stop_pct"] = 0.99
    base_sub_df["rp_liq_distance"] = 999.0
    rcfg_c = RiskConfig.from_profile("unified", timeframe="4h", stop_mode="none")
    rcfg_c.fee_rate = OOS50_TAKER_FEE
    rcfg_c.slippage = OOS50_SLIPPAGE

    out_modes: Dict[str, Any] = {}
    worst_abs_diff = 0.0
    for mode, targets in (("single_4h", E4_TARGETS), ("mh_decay_roll_4h_12h_24h", E5_E6_TARGETS)):
        # Multi-horizon signal on already-Lean_K2-neutralized matrices, MAD XS-z, equal weight comp5 (c1,c2,c3,c5,c6)
        z_list = [mad_zscore_xs(build_horizon_signal(sgn * m, mode)) for sgn, m in zip(signs, base_k2)]
        comp5 = np.zeros((t_cnt, n_cnt), dtype=np.float64)
        for idx_f in (0, 1, 2, 4, 5):
            comp5 += z_list[idx_f] / 5.0

        w_oos = compute_target_weights(
            comp5[s_t0:s_t1],
            mask_50_strict[s_t0:s_t1],
            exposures=exp_50[s_t0:s_t1],
            basis="lean_k2",
            weighting="top_k_2",
            reb=12,
            lam=0.0,
            gross_cap=1.0,
            horizon_mode=mode,
            min_pairs_for_top_k=8,
            low_pair_top_k=2,
            neutralize_scores=False,
            apply_horizon=False,
        )
        w_full = np.zeros((t_cnt, n_cnt), dtype=np.float64)
        w_full[s_t0:s_t1] = w_oos
        led_p2 = fast_compounding_ledger(
            w_full, pool["next_open_ret_clean"], pool["next_open_finite"], pool["open_span_funding"], oos_mask
        )

        w_map = {
            (pd.Timestamp(dates_oos[t]), pairs[j]): float(w_oos[t, j])
            for t in range(len(oos_idx))
            for j in range(n_cnt)
        }
        sub_df = base_sub_df.copy()
        sub_df["rp_target_weight"] = [w_map[(pd.Timestamp(d), p)] for d, p in zip(sub_df["date"], sub_df["pair"])]

        led_prod = factor_pnl.simulate_dollar_ledger(
            sub_df,
            rcfg_c,
            capital_usd=10000.0,
            min_notional_usd=0.0,
            funding_panel=pool["funding_map"],
            close_terminal_bar=True,
            holding_mode="constant_weight",
        )
        led_open = factor_pnl.simulate_dollar_ledger(
            sub_df,
            rcfg_c,
            capital_usd=10000.0,
            min_notional_usd=0.0,
            funding_panel=pool["funding_map"],
            close_terminal_bar=False,
            holding_mode="constant_weight",
        )
        traded_notional = float(led_prod["fee_usd"]) / OOS50_TAKER_FEE
        prod_maker_net = (
            float(led_prod["gross_pnl_usd"]) - float(led_prod["funding_cost_usd"]) - traded_notional * OOS50_MAKER_FEE
        )
        diffs = {
            "taker_7bps_net_usd": abs(float(led_prod["net_pnl_usd"]) - targets["taker_7bps_net_usd"]),
            "maker_2p5bps_net_usd": abs(prod_maker_net - targets["maker_2p5bps_net_usd"]),
            "funding_cost_usd": abs(float(led_prod["funding_cost_usd"]) - targets["funding_cost_usd"]),
            "max_drawdown_pct": abs(float(led_prod["max_drawdown_pct"]) - targets["max_drawdown_pct"]),
            "fast_compounding_vs_simulate_dollar_ledger_usd": abs(
                float(led_prod["net_pnl_usd"]) - float(led_p2["net_pnl_usd"])
            ),
        }
        worst_abs_diff = max(worst_abs_diff, max(diffs.values()))
        assert max(diffs.values()) <= 1e-6, f"Group C {mode} parity failed: {diffs}"
        out_modes[mode] = {
            "got": {
                "taker_7bps_net_usd": float(led_prod["net_pnl_usd"]),
                "maker_2p5bps_net_usd": prod_maker_net,
                "funding_cost_usd": float(led_prod["funding_cost_usd"]),
                "max_drawdown_pct": float(led_prod["max_drawdown_pct"]),
            },
            "simulate_dollar_ledger_4h_closed_net_usd": float(led_prod["net_pnl_usd"]),
            "simulate_dollar_ledger_4h_open_terminal_net_usd": float(led_open["net_pnl_usd"]),
            "simulate_dollar_ledger_4h_funding_usd": float(led_prod["funding_cost_usd"]),
            "fast_compounding_ledger_net_usd": float(led_p2["net_pnl_usd"]),
            "expected": targets,
            "max_abs_diff": max(diffs.values()),
        }

    return {
        "status": "PASS",
        "regression_scope_note": (
            "Phase 2 prototype ledger regression parity check on consumed OOS 50 window — "
            "NOT out-of-sample profitability proof (N1 Option 1)"
        ),
        "window": f"{OOS50_START}..{OOS50_END}",
        "max_ledger_abs_diff_usd": worst_abs_diff,
        "modes": out_modes,
    }


def _measured_order_weight_drift_bps(
    fmz_okx: FakeFmz,
    fmz_cont: FakeFmz,
    *,
    ct_val_okx: float,
    ct_val_cont: float,
) -> float:
    """Measure max post-order weight drift (bps) between OKX lot-rounded and continuous FakeFmz."""
    assert fmz_okx.rt is not None and fmz_cont.rt is not None
    orders_okx = list(fmz_okx.rt.orders)
    orders_cont = list(fmz_cont.rt.orders)
    assert len(orders_okx) > 0 and len(orders_cont) > 0

    def _state_by_t(orders: List[Dict[str, Any]], ct_val: float, fee_rate: float, init_cash: float) -> Dict[int, tuple[Dict[str, float], float]]:
        cash = init_cash
        pos: Dict[str, float] = {}
        px_last: Dict[str, float] = {}
        out: Dict[int, tuple[Dict[str, float], float]] = {}
        idx = 0
        while idx < len(orders):
            t_cur = int(orders[idx]["t"])
            while idx < len(orders) and int(orders[idx]["t"]) == t_cur:
                o = orders[idx]
                sym = str(o["sym"])
                sign = 1.0 if o["side"] in ("buy", "closesell") else -1.0
                notional = float(o["qty"]) * ct_val * float(o["px"])
                cash -= sign * notional + notional * fee_rate
                pos[sym] = pos.get(sym, 0.0) + sign * float(o["qty"])
                px_last[sym] = float(o["px"])
                idx += 1
            eq = cash + sum(q * ct_val * px_last[s] for s, q in pos.items() if abs(q) > 0.0)
            weights = {s: (pos.get(s, 0.0) * ct_val * px_last[s]) / max(eq, 1e-12) for s in px_last}
            out[t_cur] = (weights, eq)
        return out

    s_okx = _state_by_t(orders_okx, ct_val_okx, fmz_okx.rt.fee, float(fmz_okx.request["exchanges"][0]["balance"]))
    s_cont = _state_by_t(orders_cont, ct_val_cont, fmz_cont.rt.fee, float(fmz_cont.request["exchanges"][0]["balance"]))
    worst_bps = 0.0
    for t_ms in sorted(set(s_okx) | set(s_cont)):
        w_o, _ = s_okx.get(t_ms, ({}, 1.0))
        w_c, _ = s_cont.get(t_ms, ({}, 1.0))
        for sym in set(w_o) | set(w_c):
            worst_bps = max(worst_bps, abs(w_o.get(sym, 0.0) - w_c.get(sym, 0.0)) * 10_000.0)
    return float(worst_bps)


def _verify_group_d() -> Dict[str, Any]:
    assert mining.MiningConfig().stop_before_holdout is True
    assert RiskConfig.from_profile("unified", timeframe="4h").strict_sidecar_failclosed is True
    assert _effective_top_k(12, min_pairs=8, low_k=2, top_k=2) == 2
    assert _effective_top_k(6, min_pairs=8, low_k=2, top_k=2) == 2
    assert _effective_top_k(3, min_pairs=8, low_k=2, top_k=2) == 0
    assert ELRankPortfolioLeverageStrategy.minimal_roi == {"0": 100.0}

    # Explicit window rejections (in memory, no disk writes)
    cfg = mining.MiningConfig(timeframe="4h")
    rcfg = RiskConfig.from_profile("unified", timeframe="4h")
    tiny_panel = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=4, freq="4h", tz="UTC"),
        "__pair__": ["BTC/USDT"] * 4,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0, "sig": 1.0,
    })
    for fn in (
        lambda: factor_pnl.run_factor_pnl(start=None, end="2026-01-02"),
        lambda: fmz_gate.build_request("SRC", cfg, rcfg, window_start="", window_end="2026-01-02"),
        lambda: fmz_gate._replay(  # noqa: SLF001
            cfg, tiny_panel, [], {}, Path("."), lambda *_: {}, lambda _: None,
            window_start="", window_end="2026-01-02",
        ),
        lambda: validation.validate(Path("unused.json"), start=None, end="2026-01-02"),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for missing explicit window")

    # --------------------------------------------------------------------------
    # Tier 1 (M3): 5-caller parity across >= 40-bar panel (<= 1e-9)
    # --------------------------------------------------------------------------
    rng = np.random.default_rng(704)
    n_bars, n_pairs = 160, 12
    dates = pd.date_range("2026-01-01", periods=n_bars, freq="4h", tz="UTC")
    pairs = ["BTC/USDT"] + [f"C{i:02d}/USDT" for i in range(1, n_pairs)]
    mkt = rng.normal(0.0, 0.008, n_bars)
    rows = []
    for j, p in enumerate(pairs):
        beta = 1.0 if j == 0 else (0.7 + 0.2 * ((-1) ** j))
        ret = beta * mkt + rng.normal(0.0, 0.006, n_bars)
        close = 100.0 * np.exp(np.cumsum(ret))
        open_ = np.concatenate([[close[0]], close[:-1]])
        rows.append(pd.DataFrame({
            "date": dates, "__pair__": p, "open": open_,
            "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998,
            "close": close, "volume": 1000.0 + 50.0 * j,
        }))
    panel = pd.concat(rows, ignore_index=True)
    # Deliberately inject extreme non-neutral LSR columns: all 5 callers must ignore unilateral LSR crowding
    panel["lsr_whale_ratio"] = 0.10
    panel["lsr_ratio_30m"] = 0.50
    panel["lsr_whale_short_profit_share"] = 0.95

    ts_start = dates[80]
    dates_idx = pd.DatetimeIndex(dates)
    tc = np.searchsorted(dates, panel["date"].to_numpy())
    pc = np.searchsorted(np.asarray(pairs, dtype=object), panel["__pair__"].to_numpy())
    close_2d = np.full((n_bars, n_pairs), np.nan)
    close_2d[tc, pc] = panel["close"].to_numpy()
    ret1_2d = np.full((n_bars, n_pairs), np.nan)
    ret1_2d[1:] = close_2d[1:] / close_2d[:-1] - 1.0
    active_2d = np.ones((n_bars, n_pairs), dtype=bool)
    b1, _ = purification.build_lean_exposures(close_2d, pairs, active_mask=active_2d)

    w_direct = compute_target_weights(
        ret1_2d, active_2d, exposures=b1, basis="lean_k2", weighting="top_k_2", reb=12, lam=0.0,
        gross_cap=1.0, horizon_mode="mh_decay_roll_4h_12h_24h", min_pairs_for_top_k=8, low_pair_top_k=2,
        active_eval_mask=(dates_idx >= ts_start), close_prices=close_2d, pairs=pairs,
        dates=dates_idx, bar_minutes=240, epoch_anchor=None, rebalance_anchor="utc_epoch",
    )
    rcfg_t1 = RiskConfig.from_profile(
        "unified", timeframe="4h", stop_mode="none", edge_mode="off",
        rebalance_hours=48, rebalance_bars=12, min_abs_score_z=0.0, strict_sidecar_failclosed=True,
        rebalance_anchor="utc_epoch",
    )
    sf = SelectedFactor(
        name="f_ret1", expression="pct_change(close, 1)", direction=1.0, weight=1.0,
        ensemble_score=0.05, neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9,
        sign_agree=10, primary_family="momentum",
    )
    venue = panel[["date", "__pair__", "open", "high", "low", "close", "volume"]].copy()
    sig_pnl, errs_pnl = factor_pnl.portfolio_signals(panel, venue, [sf], rcfg_t1, trading_start=ts_start)
    assert not errs_pnl
    g_pnl = sig_pnl.pivot(index="date", columns="pair", values="rp_target_weight").reindex(index=dates[80:], columns=pairs).to_numpy()

    end_t1 = dates[-1] + pd.Timedelta(hours=8)
    pack = fmz_gate.build_pack(sig_pnl.loc[sig_pnl["date"] >= ts_start], rcfg_t1, end=end_t1, min_notional_usd=0.0)
    g_fmz = np.zeros_like(w_direct[80:])
    cur_pack: Dict[str, float] = {}
    for idx_t, d_t in enumerate(dates[80:]):
        ms_key = str(int(pd.Timestamp(d_t).timestamp() * 1000))
        if ms_key in pack["targets"]:
            cur_pack = {c: v[0] for c, v in pack["targets"][ms_key].items()}
        for j, p in enumerate(pairs):
            g_fmz[idx_t, j] = cur_pack.get(p.replace("/", "_"), 0.0)

    ohlcv_by_pair = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel.groupby("__pair__")}
    sig_live, _ = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair, selected_factors=[sf], risk_cfg=rcfg_t1, timeframe="4h",
        trading_start=ts_start, strict_sidecar_failclosed=True,
    )
    g_live = sig_live.pivot(index="date", columns="pair", values="rp_target_weight").reindex(index=dates[80:], columns=pairs).to_numpy()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        udir = td_p / "user_data"
        fut_dir = udir / "data" / "okx" / "futures"
        fut_dir.mkdir(parents=True)
        for p, sub in ohlcv_by_pair.items():
            sub.to_feather(fut_dir / f"{p.replace('/', '_')}_USDT-4h-futures.feather")
        expr_p = udir / "expr.json"
        expr_p.write_text(json.dumps({
            "expressions": [{"name": "f_ret1", "expression": "pct_change(close, 1)", "oos_ic": 0.05, "neutralized_ic": 0.05}]
        }), encoding="utf-8")
        cfg_p = udir / "cfg.json"
        cfg_p.write_text(json.dumps({
            "trading_mode": "futures", "dry_run": True, "dry_run_wallet": 10000, "timeframe": "4h",
            "datadir": str(udir / "data" / "okx"), "user_data_dir": str(udir),
            "exchange": {"name": "okx", "key": "", "secret": "", "password": "", "pair_whitelist": [f"{p}:USDT" for p in pairs]},
            "factor_lab_shadow": {
                "expressions_file": str(expr_p), "basis": "lean_k2", "weighting": "top_k_2",
                "rebalance_hours": 48, "rebalance_bars": 12, "stop_mode": "none", "edge_mode": "off",
                "score_threshold": 0.0, "strict_sidecar_failclosed": True,
            },
        }), encoding="utf-8")
        old_ud = os.environ.get("AGENT_MARKET_USER_DATA_ROOT")
        old_ar = os.environ.get("AGENT_MARKET_ARTIFACTS_ROOT")
        old_mode = os.environ.get("RP_SIGNAL_MODE")
        os.environ["AGENT_MARKET_USER_DATA_ROOT"] = str(udir)
        os.environ["AGENT_MARKET_ARTIFACTS_ROOT"] = str(td_p / "artifacts")
        try:
            shadow_trading.run_shadow_step(
                shadow_id="g3_t1", ft_config=cfg_p, trading_start=ts_start.isoformat(),
                max_new_bars=n_bars, reset=True, shadow_root=td_p / "shadow",
            )
            sh_sig = pd.read_feather(td_p / "shadow" / "g3_t1" / "shadow_signals.feather")
            g_shadow = sh_sig.pivot(index="date", columns="pair", values="rp_target_weight").reindex(index=dates[80:], columns=pairs).to_numpy()

            strat = ELRankPortfolioLeverageStrategy({"dry_run_wallet": 10000.0, "factor_lab_shadow": {
                "expressions_file": str(expr_p), "basis": "lean_k2", "weighting": "top_k_2",
                "rebalance_hours": 48, "rebalance_bars": 12, "stop_mode": "none", "edge_mode": "off",
                "score_threshold": 0.0, "strict_sidecar_failclosed": True, "trading_start": ts_start.isoformat(),
            }})
            strat.timeframe = "4h"
            strat.dp = SimpleNamespace(
                current_whitelist=lambda: [f"{p}:USDT" for p in pairs],
                ohlcv=lambda pair, tf: ohlcv_by_pair[pair.split(":")[0]],
            )
            os.environ["RP_SIGNAL_MODE"] = "live"
            st_rows = []
            for p in pairs:
                ind = strat.populate_indicators(ohlcv_by_pair[p], {"pair": f"{p}:USDT"})
                ind["pair"] = p
                st_rows.append(ind[["date", "pair", "rp_target_weight"]])
            g_strat = pd.concat(st_rows, ignore_index=True).pivot(index="date", columns="pair", values="rp_target_weight").reindex(index=dates[80:], columns=pairs).to_numpy()
        finally:
            for k_env, v_old in (("AGENT_MARKET_USER_DATA_ROOT", old_ud), ("AGENT_MARKET_ARTIFACTS_ROOT", old_ar), ("RP_SIGNAL_MODE", old_mode)):
                if v_old is None:
                    os.environ.pop(k_env, None)
                else:
                    os.environ[k_env] = v_old

    tier1_diffs = {
        "factor_pnl": float(np.max(np.abs(w_direct[80:] - g_pnl))),
        "fmz_gate_pack": float(np.max(np.abs(w_direct[80:] - g_fmz))),
        "live_evaluator": float(np.max(np.abs(w_direct[80:] - g_live))),
        "shadow_trading": float(np.max(np.abs(w_direct[80:] - g_shadow))),
        "freqtrade_strategy": float(np.max(np.abs(w_direct[80:] - g_strat))),
    }
    assert max(tier1_diffs.values()) <= 1e-9, f"Tier 1 5-caller parity failed: {tier1_diffs}"
    # dates[84] is the first UTC-epoch 12-bar (48h) rebalance inside dates[80:]
    assert float(np.abs(w_direct[84]).sum()) > 0.5
    rebal_net_max = float(np.max(np.abs(w_direct[84::12].sum(axis=1))))
    assert rebal_net_max <= 1e-9

    # --------------------------------------------------------------------------
    # Tier 2 (M4): Non-circular variable-price single-reb & multi-reb (reb=12)
    # --------------------------------------------------------------------------
    panel_t2 = panel.copy()
    panel_t2["sig"] = panel_t2.groupby("__pair__", sort=False)["close"].pct_change().fillna(0.0)
    cfg_t2 = mining.MiningConfig(
        timeframe="4h", data_venue="okx", purify_basis="lean_k2",
        portfolio_gate_rebalance_hours=48, portfolio_gate_side_mode="both",
        portfolio_gate_stop_mode="none", portfolio_gate_score_threshold=0.0,
        portfolio_gate_min_trades=2, portfolio_gate_min_final_equity=0.5,
        portfolio_gate_max_drawdown_pct=50.0,
    )
    sel_t2 = [SimpleNamespace(expression="sig", neutralized_ic=0.05, oos_ic=0.05, sign_agree=10)]

    with holdout_audit._suppress_sub_looks():  # noqa: SLF001
        # FakeFmz simulates zero funding; supply explicit 0.0 funding_panel so DEFAULT_FUNDING_8H is not injected.
        zero_fund_t2 = {(p, pd.Timestamp(d)): 0.0 for p in pairs for d in dates}
        # (i) Variable-price 1-rebalance (3-bar active window) continuous lot-free parity <= 1e-6 USD
        ws1, we1 = str(dates[108].isoformat()), str(dates[111].isoformat())
        sig1, errs1, rcfg1, _ = factor_pnl.mining_window_signals(panel_t2, sel_t2, cfg_t2, start=ws1, end=we1)
        assert errs1 == []
        w1 = sig1.loc[sig1["date"] >= pd.Timestamp(ws1)].copy()
        local_1reb = factor_pnl.simulate_dollar_ledger(
            w1, rcfg1, capital_usd=cfg_t2.capital_usd, min_notional_usd=0.0, funding_panel=zero_fund_t2, close_terminal_bar=False,
            holding_mode="fixed_contracts",
        )
        assert local_1reb["trades"] >= 2
        with tempfile.TemporaryDirectory() as td:
            orig_ct = fmz_fake_mod.CT_VAL
            fmz_fake_mod.CT_VAL = 1e-10
            try:
                g1 = fmz_gate.run_gate(
                    cfg_t2, panel_t2, sel_t2, window_start=ws1, window_end=we1,
                    out_dir=Path(td), call=FakeFmz(bars_from_panel(panel_t2)), sleep=lambda _: None,
                )
            finally:
                fmz_fake_mod.CT_VAL = orig_ct
        assert g1["status"] == "passed"
        fmz_1reb_net = float(cfg_t2.capital_usd) * (float(g1["result"]["final_equity_ratio"]) - 1.0)
        tier2_1reb_diff_usd = abs(fmz_1reb_net - float(local_1reb["net_pnl_usd"]))
        assert tier2_1reb_diff_usd <= 1e-6

        # (ii) Variable-price multi-rebalance (reb=12): direct production fixed_contracts vs FakeFmz(CT_VAL=1e-10) <= 1e-6 USD
        ws_m, we_m = str(dates[96].isoformat()), str(dates[-1].isoformat())
        sig_m, errs_m, rcfg_m, _ = factor_pnl.mining_window_signals(panel_t2, sel_t2, cfg_t2, start=ws_m, end=we_m)
        assert errs_m == []
        wm = sig_m.loc[sig_m["date"] >= pd.Timestamp(ws_m)].copy()
        local_res = factor_pnl.simulate_dollar_ledger(
            wm, rcfg_m, capital_usd=cfg_t2.capital_usd, min_notional_usd=0.0, funding_panel=zero_fund_t2, close_terminal_bar=False,
            holding_mode="fixed_contracts",
        )
        assert local_res["periods"] >= 40 and local_res["trades"] >= 4

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "cont").mkdir()
            (td_p / "okx").mkdir()
            orig_ct = fmz_fake_mod.CT_VAL
            fmz_fake_mod.CT_VAL = 1e-10
            try:
                fmz_cont = FakeFmz(bars_from_panel(panel_t2))
                g_cont = fmz_gate.run_gate(
                    cfg_t2, panel_t2, sel_t2, window_start=ws_m, window_end=we_m,
                    out_dir=td_p / "cont", call=fmz_cont, sleep=lambda _: None,
                )
            finally:
                fmz_fake_mod.CT_VAL = orig_ct
            fmz_okx = FakeFmz(bars_from_panel(panel_t2))
            g_okx = fmz_gate.run_gate(
                cfg_t2, panel_t2, sel_t2, window_start=ws_m, window_end=we_m,
                out_dir=td_p / "okx", call=fmz_okx, sleep=lambda _: None,
            )
        assert g_cont["status"] == "passed" and g_okx["status"] == "passed"
        fmz_cont_net = float(cfg_t2.capital_usd) * (float(g_cont["result"]["final_equity_ratio"]) - 1.0)
        fmz_okx_net = float(cfg_t2.capital_usd) * (float(g_okx["result"]["final_equity_ratio"]) - 1.0)
        tier2_multireb_diff_usd = abs(fmz_cont_net - float(local_res["net_pnl_usd"]))
        okx_eq_drift_bps = abs(fmz_okx_net - fmz_cont_net) / float(cfg_t2.capital_usd) * 10_000.0
        okx_order_wt_drift_bps = _measured_order_weight_drift_bps(
            fmz_okx, fmz_cont, ct_val_okx=0.01, ct_val_cont=1e-10,
        )
        assert tier2_multireb_diff_usd <= 1e-6
        assert okx_eq_drift_bps <= 10.0
        assert okx_order_wt_drift_bps <= 25.0

    # --------------------------------------------------------------------------
    # Tier 3 (M5): >= 36-bar (64 active bars = 256h > 48h) Freqtrade lifecycle sim
    # --------------------------------------------------------------------------
    n_t3, n_p3 = 144, 10
    dates_t3 = pd.date_range("2026-01-01", periods=n_t3, freq="4h", tz="UTC")
    pairs_t3 = ["BTC/USDT"] + [f"T{i:02d}/USDT" for i in range(1, n_p3)]
    rng_t3 = np.random.default_rng(55)
    rows_t3 = []
    for j, p in enumerate(pairs_t3):
        r = np.zeros(n_t3)
        if j == 1:
            r[:] = 0.015  # held > 48h, equity grows -> adjust_trade_position scales
        elif j == 2:
            r[:100] = 0.012
            r[100:] = -0.025  # long -> short flip
        elif j == 3:
            r[:100] = -0.012
            r[100:] = 0.025  # short -> long flip
        elif j == 4:
            r[:] = -0.015  # persistent short > 48h
        else:
            r[:] = rng_t3.normal(0.0, 0.002, n_t3)
        close_t3 = 100.0 * np.exp(np.cumsum(r))
        open_t3 = np.concatenate([[close_t3[0]], close_t3[:-1]])
        rows_t3.append(pd.DataFrame({
            "date": dates_t3, "__pair__": p, "open": open_t3,
            "high": np.maximum(open_t3, close_t3) * 1.002,
            "low": np.minimum(open_t3, close_t3) * 0.998,
            "close": close_t3, "volume": 1000.0,
        }))
    panel_t3 = pd.concat(rows_t3, ignore_index=True)
    ohlcv_t3 = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel_t3.groupby("__pair__")}

    with tempfile.TemporaryDirectory() as td:
        expr_t3 = Path(td) / "expr_t3.json"
        expr_t3.write_text(json.dumps({
            "expressions": [{"name": "mom1", "expression": "pct_change(close, 1)", "oos_ic": 0.05, "neutralized_ic": 0.05}]
        }), encoding="utf-8")
        ts_t3 = dates_t3[80]
        wallet = 10_000.0
        strat_t3 = ELRankPortfolioLeverageStrategy({"dry_run_wallet": wallet, "factor_lab_shadow": {
            "expressions_file": str(expr_t3), "basis": "lean_k2", "weighting": "top_k_2",
            "rebalance_hours": 48, "rebalance_bars": 12, "stop_mode": "none", "edge_mode": "off",
            "score_threshold": 0.0, "strict_sidecar_failclosed": True, "trading_start": ts_t3.isoformat(),
        }})
        strat_t3.timeframe = "4h"
        strat_t3.dp = SimpleNamespace(
            current_whitelist=lambda: [f"{p}:USDT" for p in pairs_t3],
            ohlcv=lambda pair, tf: ohlcv_t3[pair.split(":")[0]],
        )
        old_mode = os.environ.get("RP_SIGNAL_MODE")
        os.environ["RP_SIGNAL_MODE"] = "live"
        try:
            trends_t3 = {}
            for p in pairs_t3:
                ind = strat_t3.populate_indicators(ohlcv_t3[p], {"pair": f"{p}:USDT"})
                ind = strat_t3.populate_exit_trend(strat_t3.populate_entry_trend(ind, {"pair": f"{p}:USDT"}), {"pair": f"{p}:USDT"})
                for c in ("enter_long", "enter_short", "exit_long", "exit_short"):
                    ind[c] = ind[c].fillna(0).astype(int)
                trends_t3[p] = ind
        finally:
            if old_mode is None:
                os.environ.pop("RP_SIGNAL_MODE", None)
            else:
                os.environ["RP_SIGNAL_MODE"] = old_mode

        strat_t3.dp = SimpleNamespace(
            current_whitelist=lambda: [f"{p}:USDT" for p in pairs_t3],
            ohlcv=lambda pair, tf: ohlcv_t3[pair.split(":")[0]],
            get_analyzed_dataframe=lambda pair, tf: (trends_t3[pair.split(":")[0]], dates_t3[-1]),
        )
        open_trades: Dict[str, Dict[str, Any]] = {}
        roi_48h_forced_exits = 0
        same_side_adjustments = 0
        cross_zero_expected = 0
        cross_zero_exits_then_enters = 0
        positions_held_gt_48h = 0
        max_weight_drift_lots = 0.0
        ct_val_t3 = 0.01

        for t in range(80, n_t3):
            ts_bar = pd.Timestamp(dates_t3[t])
            for p, tr in list(open_trades.items()):
                px = float(trends_t3[p].loc[t, "close"])
                ret_bar = (px / tr["last_px"] - 1.0) * (-1.0 if tr["is_short"] else 1.0) * tr["leverage"]
                wallet += tr["stake_amount"] * ret_bar
                tr["last_px"] = px
                dur_h = (ts_bar - tr["open_date"]).total_seconds() / 3600.0
                if dur_h > 48.0:
                    positions_held_gt_48h += 1
                cur_profit = (px / tr["open_rate"] - 1.0) * (-1.0 if tr["is_short"] else 1.0) * tr["leverage"]
                dur_min = dur_h * 60.0
                for m_str, roi_val in sorted(strat_t3.minimal_roi.items(), key=lambda kv: int(kv[0]), reverse=True):
                    if dur_min >= int(m_str) and cur_profit >= float(roi_val):
                        roi_48h_forced_exits += 1
                        open_trades.pop(p)
                        break

            strat_t3.wallets = SimpleNamespace(get_total_stake_amount=lambda w=wallet: w)
            for p in pairs_t3:
                row = trends_t3[p].iloc[t]
                px = float(row["close"])
                tw = float(row["rp_target_weight"])
                rebal = bool(row["rp_rebalance"])
                tr = open_trades.get(p)
                prior_side = (-1 if tr["is_short"] else 1) if tr else 0
                tgt_side = 1 if tw > 1e-12 else (-1 if tw < -1e-12 else 0)
                is_flip = prior_side != 0 and tgt_side != 0 and prior_side != tgt_side
                if is_flip:
                    cross_zero_expected += 1
                exited = False
                if tr is not None:
                    if (not tr["is_short"] and int(row["exit_long"]) == 1) or (tr["is_short"] and int(row["exit_short"]) == 1):
                        open_trades.pop(p)
                        exited = True
                if p not in open_trades:
                    if int(row["enter_long"]) == 1 or int(row["enter_short"]) == 1:
                        is_short = int(row["enter_short"]) == 1
                        side_s = "short" if is_short else "long"
                        lev = strat_t3.leverage(f"{p}:USDT", ts_bar, px, 1.0, 5.0, None, side_s)
                        raw_stake = strat_t3.custom_stake_amount(f"{p}:USDT", ts_bar, px, 0.0, 10.0, wallet, lev, None, side_s)
                        lot_usd = ct_val_t3 * px
                        q_stake = round(raw_stake * lev / lot_usd) * lot_usd / lev
                        if q_stake >= 10.0:
                            open_trades[p] = {
                                "pair": f"{p}:USDT", "is_short": is_short, "leverage": lev,
                                "stake_amount": q_stake, "open_rate": px, "last_px": px, "open_date": ts_bar,
                            }
                            if is_flip and exited:
                                cross_zero_exits_then_enters += 1
                else:
                    tr = open_trades[p]
                    cur_profit = (px / tr["open_rate"] - 1.0) * (-1.0 if tr["is_short"] else 1.0) * tr["leverage"]
                    adj = strat_t3.adjust_trade_position(SimpleNamespace(**tr), ts_bar, px, cur_profit, min_stake=10.0, max_stake=wallet)
                    if adj is not None:
                        same_side_adjustments += 1
                        lot_usd = ct_val_t3 * px
                        new_stake = tr["stake_amount"] + adj
                        tr["stake_amount"] = round(new_stake * tr["leverage"] / lot_usd) * lot_usd / tr["leverage"]
                if rebal:
                    tr_now = open_trades.get(p)
                    act_w = ((tr_now["stake_amount"] * tr_now["leverage"]) * (-1.0 if tr_now["is_short"] else 1.0) / wallet) if tr_now else 0.0
                    lot_w = (ct_val_t3 * px) / wallet
                    max_weight_drift_lots = max(max_weight_drift_lots, abs(act_w - tw) / max(lot_w, 1e-12))

    cross_zero_pct = float(cross_zero_exits_then_enters / cross_zero_expected) if cross_zero_expected > 0 else 0.0
    assert roi_48h_forced_exits == 0
    assert positions_held_gt_48h >= 1
    assert same_side_adjustments >= 1
    assert cross_zero_expected >= 1 and cross_zero_pct == 1.0
    assert max_weight_drift_lots <= 1.0

    # ProductionPromotionGateDefaults sanity on synthetic returns
    d = fitness.ProductionPromotionGateDefaults()
    tv = fitness.compute_trial_var(rng.normal(0.0, 0.004, size=(20, 650)), ddof=1)
    assert tv > 0.0 and d.nw_maxlags_4h == 12 and d.max_drawdown_pct == 10.0

    return {
        "status": "PASS",
        "stop_before_holdout_default": True,
        "unified_strict_sidecar_failclosed_default": True,
        "explicit_window_errors_enforced": True,
        "tier1_5caller_max_diff": tier1_diffs,
        "extreme_lsr_injected_neutrality_ok": True,
        "max_abs_net_exposure_rebalance_bar": rebal_net_max,
        "tier2_1reb_var_px_abs_diff_usd": tier2_1reb_diff_usd,
        "tier2_multireb_var_px_abs_diff_usd": tier2_multireb_diff_usd,
        "tier2_okx_eq_drift_bps": okx_eq_drift_bps,
        "tier2_okx_measured_order_weight_drift_bps": okx_order_wt_drift_bps,
        "tier3_lifecycle": {
            "active_bars": n_t3 - 80,
            "positions_held_gt_48h_bar_events": positions_held_gt_48h,
            "same_side_adjustments": same_side_adjustments,
            "cross_zero_flips": cross_zero_expected,
            "cross_zero_exit_then_enter_pct": cross_zero_pct,
            "roi_48h_forced_exits": roi_48h_forced_exits,
            "max_weight_drift_lots": max_weight_drift_lots,
        },
    }


def main() -> None:
    real_test3_before = _count_holdout_looks_real_test3()
    assert real_test3_before == 0, f"Forbidden REAL_TEST3 looks detected: {real_test3_before}"

    pool = load_pool_panel()
    group_a = _verify_group_a(pool)
    group_b = _verify_group_b()
    group_c = _verify_group_c(pool)
    group_d = _verify_group_d()

    real_test3_after = _count_holdout_looks_real_test3()
    assert real_test3_after == 0, f"Forbidden REAL_TEST3 looks created during verification: {real_test3_after}"

    report = {
        "status": "PASS",
        "holdout_looks_real_test3_count": real_test3_after,
        "group_a": group_a,
        "group_b": group_b,
        "group_c": group_c,
        "group_d": group_d,
    }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
