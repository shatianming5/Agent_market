"""Phase 3 unified contract tests: Group A/B/D thresholds, Tier 1-3 parity, G1-G5, zero network.

Tier 2 Parity Scope Note:
- Under Owner Decision A1 (``holding_mode="fixed_contracts"`` default), ``factor_pnl.simulate_dollar_ledger``
  (``close_terminal_bar=False``) matches ``fmz_gate`` (``FakeFmz(CT_VAL=1e-10)``) to ``<= 1e-6 USD`` on BOTH
  single-rebalance and variable-price multi-rebalance (``reb=12``) paths.
- Realistic OKX contract rounding (``CT_VAL=0.01``, ``min_notional=10.0``) stays within ``<= 10 bps`` equity drift
  and ``<= 25 bps`` measured order weight drift vs continuous ``FakeFmz(CT_VAL=1e-10)``.
"""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import fmz_fake as fmz_fake_mod
from fmz_fake import FakeFmz, bars_from_panel

from agent_market.factor_lab import (
    agent_miner,
    agent_probe,
    data as data_mod,
    factor_pnl,
    fitness,
    fmz_gate,
    holdout_audit,
    knowledge,
    live_evaluator,
    mining,
    mining_diversity,
    mining_eval,
    purification,
    shadow_trading,
    tensor_factor,
    validation,
)
from agent_market.factor_lab.rank_portfolio_models import RiskConfig, SelectedFactor, snap_funding_timestamp
from agent_market.factor_lab.rank_portfolio_signals import (
    _effective_top_k,
    build_horizon_signal,
    build_rank_signals,
    compute_target_weights,
)
from agent_market.factor_lab.timeframes import timeframe_minutes
from scripts.factor_lab import build_parser
from user_data.strategies.ELRankPortfolioLeverageStrategy import ELRankPortfolioLeverageStrategy


def _synthetic_wide_panel(
    *,
    n_bars: int = 320,
    n_pairs: int = 16,
    seed: int = 42,
    freq: str = "4h",
    start: str = "2026-01-01",
    with_alpha: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_bars, freq=freq, tz="UTC")
    pair_names = ["BTC/USDT"] + [f"C{i:02d}/USDT" for i in range(1, n_pairs)]
    mkt = rng.normal(0.0, 0.008, n_bars)
    rows: List[pd.DataFrame] = []
    for j, pair in enumerate(pair_names):
        beta = 1.0 if j == 0 else (0.7 + 0.25 * ((-1) ** j))
        idio_scale = 0.004 * (0.6 + 0.15 * ((j * 5) % n_pairs))
        idio_sig = rng.normal(0.0, 0.004, n_bars)
        alpha = np.roll(idio_sig, 1) if with_alpha else np.zeros(n_bars)
        ret = beta * mkt + 0.6 * idio_sig + rng.normal(0.0, idio_scale, n_bars)
        close = 100.0 * np.exp(np.cumsum(ret))
        open_ = np.concatenate([[close[0]], close[:-1]])
        spread = rng.uniform(0.001, 0.006, n_bars)
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread)
        rv_72 = pd.Series(ret).rolling(72, min_periods=24).std(ddof=0).to_numpy()
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "__pair__": pair,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": 1000.0 + 100.0 * j + rng.uniform(0.0, 50.0, n_bars),
                    "rv_72": rv_72,
                    "sig": idio_sig if with_alpha else rng.normal(0.0, 1.0, n_bars),
                    "alpha_next": alpha,
                }
            )
        )
    out = pd.concat(rows, ignore_index=True)
    # 1-bar forward return aligned cleanly without leakage beyond end of panel
    out["__fwd_ret__"] = out.groupby("__pair__", sort=False)["close"].shift(-1) / out["close"] - 1.0
    out["__lbl__"] = out["__fwd_ret__"]
    return out


# ==============================================================================
# GROUP A: Lean_K2 purification, exposure budget, DOF/conditioning & AR(1) test
# ==============================================================================

def test_group_a_lean_k2_construction_causality_and_dof_conditioning() -> None:
    assert mining.MiningConfig().purify_basis == "lean_k2"
    assert purification.normalize_basis("k0") == "raw"
    assert purification.normalize_basis("lean_k1") == "lean_k1"
    assert purification.normalize_basis("Lean_K2") == "lean_k2"
    assert purification.normalize_basis("lean_k3") == "lean_k3"

    panel = _synthetic_wide_panel(n_bars=260, n_pairs=16, seed=11)
    dates = np.sort(panel["date"].unique())
    pairs = sorted(panel["__pair__"].unique())
    t_cnt, n_cnt = len(dates), len(pairs)
    t_codes = np.searchsorted(dates, panel["date"].to_numpy())
    p_codes = np.searchsorted(np.asarray(pairs, dtype=object), panel["__pair__"].to_numpy())
    close = np.full((t_cnt, n_cnt), np.nan)
    sig = np.full((t_cnt, n_cnt), np.nan)
    close[t_codes, p_codes] = panel["close"].to_numpy()
    sig[t_codes, p_codes] = panel["sig"].to_numpy()
    mask = np.isfinite(close) & np.isfinite(sig)

    b1, b2 = purification.build_lean_exposures(close, pairs, active_mask=mask)
    assert b1.shape == (t_cnt, n_cnt, 1)
    assert b2.shape == (t_cnt, n_cnt, 2)
    assert int(b1.shape[2] + 1) == 2
    assert int(b2.shape[2] + 1) == 3
    # Strict prefix causality: changing prices after bar t_cut does not alter exposures[:t_cut+1]
    t_cut = 140
    close_mod = close.copy()
    close_mod[t_cut + 1 :, :] *= 1.5
    b1_mod, b2_mod = purification.build_lean_exposures(close_mod, pairs, active_mask=mask)
    assert np.nanmax(np.abs(b1[: t_cut + 1] - b1_mod[: t_cut + 1])) <= 1e-12
    assert np.nanmax(np.abs(b2[: t_cut + 1] - b2_mod[: t_cut + 1])) <= 1e-12

    # Exposure params <= 3 (intercept + 1 for lean_k2 = 2, intercept + 2 for lean_k3 = 3)
    for basis, exp, k_params in (("lean_k2", b1, 2), ("lean_k3", b2, 3)):
        assert k_params <= 3
        resid = purification.neutralize_xs(sig, exp, basis=basis, active_mask=mask)
        assert resid.shape == sig.shape
        dofs, conds_x, conds_xtx = [], [], []
        for t in range(80, t_cnt):
            valid = mask[t]
            dofs.append(int(valid.sum()) - k_params)
            cols = [np.ones(int(valid.sum()))] + [exp[t, valid, c] for c in range(exp.shape[2])]
            X = np.column_stack(cols)
            conds_x.append(float(np.linalg.cond(X)))
            conds_xtx.append(float(np.linalg.cond(X.T @ X)))
        assert float(np.median(dofs)) >= 10.0
        assert float(np.median(conds_x)) <= 5.0
        assert float(np.median(conds_xtx)) <= 10.0
        # Isotropic idiosyncratic signal preserves >= 85% variance after neutralization
        var_clean = float(np.nanvar(purification.neutralize_xs(sig[80:], basis="lean_k1", active_mask=mask[80:])))
        var_neut = float(np.nanvar(resid[80:]))
        assert var_neut / max(var_clean, 1e-12) >= 0.85


def test_group_a_synthetic_ar1_phi085_type1_and_power_gate() -> None:
    from scipy import stats

    # 1. AR(1) phi=0.85 diagnostic: naive i.i.d. t-stat inflates Type-I vs NW(maxlags=12)
    rng = np.random.default_rng(2026)
    phi = 0.85
    t_len = 600
    n_null = 250
    naive_rej = 0
    nw_rej = 0
    for _ in range(n_null):
        x = np.zeros(t_len, dtype=np.float64)
        eps = rng.normal(0.0, 1.0, t_len)
        for t in range(1, t_len):
            x[t] = phi * x[t - 1] + eps[t]
        se_naive = float(np.std(x, ddof=1) / np.sqrt(t_len))
        if abs(float(np.mean(x)) / max(se_naive, 1e-12)) >= 1.96:
            naive_rej += 1
        if abs(fitness.xs_newey_west_tstat(x, maxlags=12)["t_stat"]) >= 1.96:
            nw_rej += 1
    assert naive_rej > nw_rej

    # 2. Cross-sectional Lean_K2 + NW(maxlags=12) Type-I error (~0.05 in [0.01, 0.10]) and planted FDR power
    panel = _synthetic_wide_panel(n_bars=320, n_pairs=16, seed=709)
    dates = np.sort(panel["date"].unique())
    pairs = sorted(panel["__pair__"].unique())
    t_cnt, n_cnt = len(dates), len(pairs)
    tc = np.searchsorted(dates, panel["date"].to_numpy())
    pc = np.searchsorted(np.asarray(pairs, dtype=object), panel["__pair__"].to_numpy())
    close = np.full((t_cnt, n_cnt), np.nan)
    fwd = np.full((t_cnt, n_cnt), np.nan)
    close[tc, pc] = panel["close"].to_numpy()
    fwd[tc, pc] = panel["__fwd_ret__"].to_numpy()
    mask = np.isfinite(close) & np.isfinite(fwd)
    b1, _ = purification.build_lean_exposures(close, pairs, active_mask=mask)

    w_sl = slice(80, t_cnt - 1)
    y_w = fwd[w_sl]
    b1_w = b1[w_sl]
    m_w = mask[w_sl]

    def _xs_rank_ic_series(sig_mat: np.ndarray, fwd_mat: np.ndarray) -> np.ndarray:
        out_ic = np.full(sig_mat.shape[0], np.nan, dtype=np.float64)
        for t in range(sig_mat.shape[0]):
            v = np.isfinite(sig_mat[t]) & np.isfinite(fwd_mat[t])
            if int(v.sum()) < 4:
                continue
            rx = stats.rankdata(sig_mat[t, v])
            ry = stats.rankdata(fwd_mat[t, v])
            sx, sy = rx - rx.mean(), ry - ry.mean()
            den = float(np.sqrt(np.sum(sx * sx) * np.sum(sy * sy)))
            if den > 1e-12:
                out_ic[t] = float(np.sum(sx * sy) / den)
        return out_ic

    xs_false = 0
    n_xs_null = 200
    for _ in range(n_xs_null):
        z_null = np.where(m_w, rng.standard_normal(y_w.shape), np.nan)
        z_neut = purification.neutralize_xs(z_null, b1_w, basis="lean_k2", active_mask=m_w)
        ic_s = _xs_rank_ic_series(z_neut, y_w)
        if abs(fitness.xs_newey_west_tstat(ic_s, maxlags=12)["t_stat"]) >= 1.96:
            xs_false += 1
    xs_type1_rate = xs_false / float(n_xs_null)
    assert 0.01 <= xs_type1_rate <= 0.10

    # Planted Lean_K2-neutralized signal power + BH-FDR gate across 20 candidates (2 planted + 18 null)
    y_rank_raw = np.where(m_w, stats.rankdata(np.nan_to_num(y_w, nan=0.0), axis=1), np.nan)
    y_rank_z = purification.neutralize_xs(y_rank_raw, b1_w, basis="lean_k2", active_mask=m_w)
    pvals = []
    for k in range(20):
        noise = np.where(m_w, rng.standard_normal(y_w.shape), np.nan)
        raw_sig = (noise + 0.08 * y_rank_z) if k < 2 else noise
        neut_sig = purification.neutralize_xs(raw_sig, b1_w, basis="lean_k2", active_mask=m_w)
        ic_s = _xs_rank_ic_series(neut_sig, y_w)
        pvals.append(float(fitness.xs_newey_west_tstat(ic_s, maxlags=12)["p_value"]))
    fdr = fitness.bh_fdr(pvals, q=0.05)
    assert fdr["rejected"][0] and fdr["rejected"][1]
    assert fdr["n_rejected"] >= 2


# ==============================================================================
# GROUP B: Agent Probe Lean_K2, AST dedup, causality, warmup & no N8/M10
# ==============================================================================

def test_group_b_probe_basis_warmup_ast_dedup_causality_and_no_m10_n8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert agent_probe.PROBE_BASIS == "lean_k2"
    assert agent_probe.MAX_WARMUP_BARS == 360
    assert knowledge.KNOWLEDGE_INJECTION_DISABLED is True
    assert not hasattr(mining, "_rewrite_ast")
    assert not hasattr(agent_probe, "_rewrite_ast")

    # Cross-function canonical AST dedup across DSL variants AND Tensor function/param renames
    assert mining_diversity.canonical_ast_body_key("roll_mean(close, 24)") == mining_diversity.canonical_ast_body_key(
        "roll_mean( close , 24 )"
    )
    t1 = tensor_factor.encode("def alpha_one(raw, ops, win):\n    return ops.ts_z(raw['close'], win)\n", "alpha_one", {"win": 12})
    t2 = tensor_factor.encode("def alpha_two(raw, ops, k):\n    return ops.ts_z(raw['close'], k)\n", "alpha_two", {"k": 12})
    assert mining_diversity.canonical_ast_body_key(t1) == mining_diversity.canonical_ast_body_key(t2)

    panel = _synthetic_wide_panel(n_bars=1200, n_pairs=12, seed=7)
    # Build context via search_view / write_context and confirm zero N8 prose injection
    monkeypatch.setenv("AGENT_MARKET_GLOBAL_FACTOR_MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.setattr(knowledge, "bootstrap_clean_ledger", lambda cfg: [])
    cfg = mining.MiningConfig(
        timeframe="4h",
        eval_mode="composite",
        train3=("2026-01-01", "2026-06-15"),
        val3=("2026-06-15", "2026-07-10"),
        real_test3=("2026-07-10", "2026-07-20"),
        val_windows=(("2026-06-15", "2026-07-10"),),
    )
    ctx_dir = tmp_path / "loop"
    panel_p = tmp_path / "panel.feather"
    panel.to_feather(panel_p)
    ctx = agent_miner.write_context(
        ctx_dir,
        tag="g_b",
        loop=1,
        cfg=cfg,
        panel_path=panel_p,
        panel_max_date="2026-02-19",
        cut="2026-02-19",
        allowed_columns=["close", "volume", "sig"],
        feature_stats={},
        usable_features=["close", "volume", "sig"],
        survivors=[],
        memory={},
        rejection_stats={},
    )
    assert ctx["probe_basis"] == "lean_k2"
    assert ctx["knowledge_injection_disabled"] is True
    assert "BEGIN KNOWLEDGE PAGE" not in (ctx_dir / "prompt.md").read_text(encoding="utf-8")

    # Prefix view + warmup > 360 rejection + dup_corr >= 0.85 rejection + lookahead rejection
    p_view, view_cfg = agent_probe.search_view(panel, cfg)
    allowed = ["close", "volume", "sig"]

    long_expr = "roll_mean(sig, 365)"
    res_long = agent_probe.probe_expression(
        p_view, long_expr, view_cfg, feature_stats={}, pool_ranks={}, allowed_columns=allowed,
    )
    assert not res_long["passes"] and "warmup_exceeded" in res_long["rejection_reasons"]

    res_la = agent_probe.probe_expression(
        p_view, "zscore_xs(sig)", view_cfg, feature_stats={}, pool_ranks={}, allowed_columns=allowed,
    )
    assert not res_la["passes"] and "lookahead" in res_la["rejection_reasons"]

    res_base = agent_probe.probe_expression(
        p_view, "roll_mean(sig, 12)", view_cfg, feature_stats={}, pool_ranks={}, allowed_columns=allowed,
    )
    # Near-duplicate with |corr| >= 0.85 rejected when base is already in pool
    base_ranks = {"roll_mean(sig, 12)": agent_probe.pool_rank_cache(p_view, ["roll_mean(sig, 12)"], view_cfg)["roll_mean(sig, 12)"]}
    res_dup = agent_probe.probe_expression(
        p_view, "roll_mean(sig, 12) * 2.0", view_cfg, feature_stats={}, pool_ranks=base_ranks, allowed_columns=allowed,
    )
    assert res_dup["max_corr_to_pool"] >= 0.85
    assert "duplicate_corr" in res_dup["rejection_reasons"] or "duplicate_ast" in res_dup["rejection_reasons"]
    assert not res_dup["passes"]

    # Prefix causality check (DSL <= 1e-9, Tensor <= 1e-12) and zero NaN mismatch
    dates = np.sort(p_view["date"].unique())
    cut_ts = dates[len(dates) // 2]
    p_sub = p_view.loc[p_view["date"] <= cut_ts].copy()
    dsl_full = tensor_factor.factor_values(p_view, "roll_mean(sig, 12)")
    dsl_cut = tensor_factor.factor_values(p_sub, "roll_mean(sig, 12)")
    assert np.array_equal(np.isnan(dsl_full.loc[p_sub.index]), np.isnan(dsl_cut))
    assert float(np.nanmax(np.abs(dsl_full.loc[p_sub.index] - dsl_cut))) <= 1e-9

    t_expr = tensor_factor.encode("def causal_sig(raw, ops):\n    return ops.ts_z(raw['sig'], 12)\n", "causal_sig", {})
    t_full = tensor_factor.factor_values(p_view, t_expr)
    t_cut = tensor_factor.factor_values(p_sub, t_expr)
    assert np.array_equal(np.isnan(t_full.loc[p_sub.index]), np.isnan(t_cut))
    assert float(np.nanmax(np.abs(t_full.loc[p_sub.index] - t_cut))) <= 1e-12
    assert agent_probe.lookahead_detail("roll_mean(sig, 12)") == ""


# ==============================================================================
# GROUP D: Windows, holdout_looks audit, Tier 1-3 parity, G1-G5 & Promo Gate
# ==============================================================================

def test_group_d_stop_before_holdout_explicit_windows_and_holdout_looks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    assert mining.MiningConfig().stop_before_holdout is True

    panel = _synthetic_wide_panel(n_bars=180, n_pairs=10, seed=13)
    cfg = mining.MiningConfig(timeframe="4h", data_venue="okx", purify_basis="lean_k2", real_test3=("2026-01-15", "2026-01-28"))
    risk_cfg = RiskConfig.from_profile("unified", timeframe="4h")
    sel = [SimpleNamespace(expression="sig", neutralized_ic=0.05, oos_ic=0.05, sign_agree=10)]

    with pytest.raises(ValueError):
        factor_pnl.run_factor_pnl(start=None, end="2026-01-20")
    with pytest.raises(ValueError):
        factor_pnl.mining_window_dollars(panel, sel, cfg, start="", end="2026-01-20")
    with pytest.raises(ValueError):
        factor_pnl.mining_window_signals(panel, sel, cfg, start="2026-01-10", end=None)
    with pytest.raises(ValueError):
        fmz_gate.build_request("SRC", cfg, risk_cfg, window_start="", window_end="2026-01-20")
    with pytest.raises(ValueError):
        fmz_gate._replay(  # noqa: SLF001
            panel, risk_cfg, sel, {}, tmp_path, lambda *_: {}, lambda _: None,
            window_start="", window_end="2026-01-20",
        )
    with pytest.raises(ValueError):
        fmz_gate.run_gate(cfg, panel, sel, window_start="", window_end="2026-01-20", out_dir=tmp_path / "bad_gate")
    with pytest.raises(ValueError):
        validation.validate(tmp_path / "missing.json", start=None, end="2026-01-20")
    with pytest.raises(ValueError):
        validation.validate_panel(panel, [{"name": "f", "expression": "sig"}], real_test3=("", ""))
    with pytest.raises(ValueError):
        fitness.ics_by_windows(np.zeros(10), np.zeros(10), np.ones(10, dtype=bool), [])

    ws, we = "2026-01-15", "2026-01-28"
    factor_pnl.mining_window_dollars(panel, sel, cfg, start=ws, end=we)
    validation.validate_panel(panel, [{"name": "f", "expression": "sig"}], real_test3=(ws, we), n_random=2)
    fmz = FakeFmz(bars_from_panel(panel))
    fmz_gate.run_gate(cfg, panel, sel, window_start=ws, window_end=we, out_dir=tmp_path / "gate", call=fmz, sleep=lambda _: None)
    holdout_audit.audit_factors(
        panel,
        [mining.CandidateRecord(expression="sig", origin="dsl", train_ic=0.05, oos_ic=0.05, neutralized_ic=0.05, sign_agree=3)],
        cfg,
        base_feats=["sig"],
        out_dir=tmp_path / "audit",
    )

    ledger = tmp_path / "artifacts" / "factor_lab" / "holdout_looks.jsonl"
    assert ledger.exists()
    sources = {json.loads(line)["source"] for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert {
        "factor_pnl.mining_window_dollars",
        "validation.validate_panel",
        "fmz_gate.run_gate",
        "holdout_audit.audit_factors",
    }.issubset(sources)


def test_group_d_tier1_compute_target_weights_and_multi_caller_l1_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    # Locked below-min-active contract
    assert _effective_top_k(12, min_pairs=8, low_k=2, top_k=2) == 2
    assert _effective_top_k(6, min_pairs=8, low_k=2, top_k=2) == 2
    assert _effective_top_k(3, min_pairs=8, low_k=2, top_k=2) == 0

    # Zero-target flatten & post-flatten re-entry skipping EWMA + non-rebalance exit clearing (reb=2 -> rebal at bars 0,2,4)
    row_scores = np.array([3.0, 1.0, -1.0, -3.0, 2.0, 0.5, -0.5, -2.0], dtype=float)
    scores = np.tile(row_scores, (6, 1))
    scores[2, :] = 0.0
    tradable = np.ones_like(scores, dtype=bool)
    tradable[2, :5] = False  # bar 2 (rebalance bar): only 3 active -> wt==0 immediate flatten even with lam=0.5
    tradable[5, 0] = False   # bar 5 (non-rebalance bar): pair 0 exits without renorm of survivors
    w = compute_target_weights(
        scores,
        tradable,
        basis="raw",
        weighting="top_k_2",
        reb=2,
        lam=0.5,
        gross_cap=1.0,
        horizon_mode="single_4h",
        min_pairs_for_top_k=8,
        low_pair_top_k=2,
        neutralize_scores=False,
        apply_horizon=False,
    )
    assert np.allclose(w[2], 0.0, atol=1e-12)
    assert abs(float(np.abs(w[4]).sum()) - 1.0) <= 1e-9  # bar 4 post-flatten re-entry skips EWMA -> full size
    assert abs(float(np.sum(w[4]))) <= 1e-9
    assert w[5, 0] == 0.0  # cleared on non-rebalance exit
    # Surviving pairs on bar 5 keep their exact bar 4 weights without renormalization
    assert np.allclose(w[5, 1:], w[4, 1:], atol=1e-12)

    # Multi-caller Tier 1 parity (M3) across all 5 callers:
    # compute_target_weights, factor_pnl.portfolio_signals, fmz_gate.build_pack,
    # live_evaluator.evaluate_live_rank_panel, shadow_trading & ELRankPortfolioLeverageStrategy.
    panel = _synthetic_wide_panel(n_bars=160, n_pairs=12, seed=21)
    # Deliberately inject extreme non-neutral LSR columns: all 5 callers must ignore unilateral LSR crowding
    panel["lsr_whale_ratio"] = 0.10
    panel["lsr_ratio_30m"] = 0.50
    panel["lsr_whale_short_profit_share"] = 0.95
    pairs = sorted(panel["__pair__"].unique())
    dates = np.sort(panel["date"].unique())
    t_cnt, n_cnt = len(dates), len(pairs)
    tc = np.searchsorted(dates, panel["date"].to_numpy())
    pc = np.searchsorted(np.asarray(pairs, dtype=object), panel["__pair__"].to_numpy())
    close_2d = np.full((t_cnt, n_cnt), np.nan)
    close_2d[tc, pc] = panel["close"].to_numpy()
    ret1_2d = np.full((t_cnt, n_cnt), np.nan)
    ret1_2d[1:] = close_2d[1:] / close_2d[:-1] - 1.0
    active_2d = np.ones((t_cnt, n_cnt), dtype=bool)
    b1, _ = purification.build_lean_exposures(close_2d, pairs, active_mask=active_2d)

    ts_start = dates[80]
    dates_idx = pd.DatetimeIndex(dates)
    w_direct = compute_target_weights(
        ret1_2d,
        active_2d,
        exposures=b1,
        basis="lean_k2",
        weighting="top_k_2",
        reb=12,
        lam=0.0,
        gross_cap=1.0,
        horizon_mode="mh_decay_roll_4h_12h_24h",
        min_pairs_for_top_k=8,
        low_pair_top_k=2,
        active_eval_mask=(dates_idx >= ts_start),
        close_prices=close_2d,
        pairs=pairs,
        dates=dates_idx,
        bar_minutes=240,
        epoch_anchor=None,
        rebalance_anchor="utc_epoch",
    )
    assert float(np.abs(w_direct[84]).sum()) > 0.5
    assert np.max(np.abs(w_direct[84::12].sum(axis=1))) <= 1e-9

    rcfg = RiskConfig.from_profile(
        "unified", timeframe="4h", stop_mode="none", edge_mode="off",
        rebalance_hours=48, rebalance_bars=12, min_abs_score_z=0.0, strict_sidecar_failclosed=True,
        rebalance_anchor="utc_epoch",
    )
    sf = SelectedFactor(
        name="f001", expression="pct_change(close, 1)", direction=1.0, weight=1.0, ensemble_score=0.05,
        neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9, sign_agree=10, primary_family="momentum",
    )
    venue = panel[["date", "__pair__", "open", "high", "low", "close", "volume"]].copy()
    sig_pnl, errs_pnl = factor_pnl.portfolio_signals(panel, venue, [sf], rcfg, trading_start=ts_start)
    assert not errs_pnl
    g_pnl = sig_pnl.pivot(index="date", columns="pair", values="rp_target_weight").reindex(index=dates[80:], columns=pairs).to_numpy()

    end_t1 = dates[-1] + pd.Timedelta(hours=8)
    pack = fmz_gate.build_pack(sig_pnl.loc[sig_pnl["date"] >= ts_start], rcfg, end=end_t1, min_notional_usd=0.0)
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
        ohlcv_by_pair, selected_factors=[sf], risk_cfg=rcfg, timeframe="4h",
        trading_start=ts_start, strict_sidecar_failclosed=True,
    )
    g_live = sig_live.pivot(index="date", columns="pair", values="rp_target_weight").reindex(index=dates[80:], columns=pairs).to_numpy()

    udir = tmp_path / "t1_udir"
    fut_dir = udir / "data" / "okx" / "futures"
    fut_dir.mkdir(parents=True)
    for p, sub in ohlcv_by_pair.items():
        sub.to_feather(fut_dir / f"{p.replace('/', '_')}_USDT-4h-futures.feather")
    expr_p = udir / "expr.json"
    expr_p.write_text(json.dumps({
        "expressions": [{"name": "f001", "expression": "pct_change(close, 1)", "oos_ic": 0.05, "neutralized_ic": 0.05}]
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
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(udir))
    shadow_trading.run_shadow_step(
        shadow_id="t1_5caller", ft_config=cfg_p, trading_start=ts_start.isoformat(),
        max_new_bars=t_cnt, reset=True, shadow_root=tmp_path / "shadow_t1",
    )
    sh_sig = pd.read_feather(tmp_path / "shadow_t1" / "t1_5caller" / "shadow_signals.feather")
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
    monkeypatch.setenv("RP_SIGNAL_MODE", "live")
    st_rows = []
    for p in pairs:
        ind = strat.populate_indicators(ohlcv_by_pair[p], {"pair": f"{p}:USDT"})
        ind["pair"] = p
        st_rows.append(ind[["date", "pair", "rp_target_weight"]])
    g_strat = pd.concat(st_rows, ignore_index=True).pivot(index="date", columns="pair", values="rp_target_weight").reindex(index=dates[80:], columns=pairs).to_numpy()

    for caller_mat in (g_pnl, g_fmz, g_live, g_shadow, g_strat):
        assert float(np.max(np.abs(w_direct[80:] - caller_mat))) <= 1e-9


def test_cross_slice_utc_epoch_rebalance_alignment_across_all_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Major #1A: research, fmz_gate, shadow-step, and ELRankPortfolioLeverageStrategy trigger rebalances
    on the exact same UTC epoch timestamps across different trading_start / slice offsets."""
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    panel = _synthetic_wide_panel(n_bars=160, n_pairs=10, seed=37)
    pairs = sorted(panel["__pair__"].unique())
    dates = np.sort(panel["date"].unique())
    ohlcv_by_pair = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel.groupby("__pair__")}
    venue = panel[["date", "__pair__", "open", "high", "low", "close", "volume"]].copy()
    sf = SelectedFactor(
        name="f001", expression="pct_change(close, 1)", direction=1.0, weight=1.0, ensemble_score=0.05,
        neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9, sign_agree=10, primary_family="momentum",
    )
    rcfg = RiskConfig.from_profile(
        "unified", timeframe="4h", stop_mode="none", edge_mode="off",
        rebalance_hours=48, rebalance_bars=12, min_abs_score_z=0.0, strict_sidecar_failclosed=True,
    )
    assert rcfg.rebalance_anchor == "utc_epoch"

    # Expected UTC-epoch rebalance timestamps in [dates[84], dates[-1]]
    epoch_ns = int(pd.Timestamp("1970-01-01T00:00:00Z").value)
    step_ns = int(pd.Timedelta(hours=4).value)
    expected_rebal_ts = {
        pd.Timestamp(d) for d in dates[84:]
        if (((int(pd.Timestamp(d).as_unit("ns").value) - epoch_ns) // step_ns) % 12) == 0
    }
    assert pd.Timestamp(dates[84]) in expected_rebal_ts

    # Slice offsets: non-epoch-aligned dates[80], dates[83], and epoch-aligned dates[84]
    for offset_idx, ts_offset in enumerate((dates[80], dates[83], dates[84])):
        sig_pnl, errs = factor_pnl.portfolio_signals(panel, venue, [sf], rcfg, trading_start=ts_offset)
        assert not errs
        pnl_sub = sig_pnl.loc[sig_pnl["date"] >= ts_offset]
        pnl_reb = set(pd.Timestamp(d) for d, g in pnl_sub.groupby("date") if bool(g["rp_rebalance"].all()))
        assert pnl_reb == {d for d in expected_rebal_ts if d >= pd.Timestamp(ts_offset)}

        pack = fmz_gate.build_pack(pnl_sub, rcfg, end=dates[-1] + pd.Timedelta(hours=8), min_notional_usd=0.0)
        fmz_reb = {pd.Timestamp(int(k), unit="ms", tz="UTC") for k in pack["rebalances"]}
        assert fmz_reb == pnl_reb
        # Weight-change bars in pack["targets"] also occur strictly on UTC-epoch rebalance timestamps
        prev_w_pack: Dict[str, float] = {}
        weight_change_ts = set()
        for ms_s in sorted(pack["targets"], key=int):
            cur_w_pack = {c: float(v[0]) for c, v in pack["targets"][ms_s].items()}
            if cur_w_pack != prev_w_pack:
                weight_change_ts.add(pd.Timestamp(int(ms_s), unit="ms", tz="UTC"))
                prev_w_pack = cur_w_pack
        assert weight_change_ts.issubset(pnl_reb) and len(weight_change_ts) >= 1

        udir = tmp_path / f"udir_{offset_idx}"
        fut_dir = udir / "data" / "okx" / "futures"
        fut_dir.mkdir(parents=True)
        for p, sub in ohlcv_by_pair.items():
            sub.to_feather(fut_dir / f"{p.replace('/', '_')}_USDT-4h-futures.feather")
        expr_p = udir / "expr.json"
        expr_p.write_text(json.dumps({
            "expressions": [{"name": "f001", "expression": "pct_change(close, 1)", "oos_ic": 0.05, "neutralized_ic": 0.05}]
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
        monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(udir))
        shadow_trading.run_shadow_step(
            shadow_id=f"utc_slice_{offset_idx}", ft_config=cfg_p, trading_start=ts_offset.isoformat(),
            max_new_bars=len(dates), reset=True, shadow_root=tmp_path / f"sh_{offset_idx}",
        )
        sh_sig = pd.read_feather(tmp_path / f"sh_{offset_idx}" / f"utc_slice_{offset_idx}" / "shadow_signals.feather")
        sh_reb = set(pd.Timestamp(d) for d, g in sh_sig.groupby("date") if bool(g["rp_rebalance"].all()))
        assert sh_reb == pnl_reb

        strat = ELRankPortfolioLeverageStrategy({"dry_run_wallet": 10000.0, "factor_lab_shadow": {
            "expressions_file": str(expr_p), "basis": "lean_k2", "weighting": "top_k_2",
            "rebalance_hours": 48, "rebalance_bars": 12, "stop_mode": "none", "edge_mode": "off",
            "score_threshold": 0.0, "strict_sidecar_failclosed": True, "trading_start": ts_offset.isoformat(),
        }})
        strat.timeframe = "4h"
        strat.dp = SimpleNamespace(
            current_whitelist=lambda: [f"{p}:USDT" for p in pairs],
            ohlcv=lambda pair, tf: ohlcv_by_pair[pair.split(":")[0]],
        )
        monkeypatch.setenv("RP_SIGNAL_MODE", "live")
        ind0 = strat.populate_indicators(ohlcv_by_pair[pairs[0]], {"pair": f"{pairs[0]}:USDT"})
        ind0_sub = ind0.loc[ind0["date"] >= ts_offset]
        strat_reb = {pd.Timestamp(d) for d in ind0_sub.loc[ind0_sub["rp_rebalance"], "date"]}
        assert strat_reb == pnl_reb


def _measured_order_weight_drift_bps(
    fmz_okx: FakeFmz,
    fmz_cont: FakeFmz,
    *,
    ct_val_okx: float,
    ct_val_cont: float,
) -> float:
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


def test_group_d_tier2_factor_pnl_vs_fake_fmz_continuous_and_okx_lot_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    panel = _synthetic_wide_panel(n_bars=220, n_pairs=10, seed=31)
    dates = np.sort(panel["date"].unique())
    monkeypatch.setenv("RP_BASIS", "lean_k2")
    monkeypatch.setenv("RP_WEIGHTING", "top_k_2")
    monkeypatch.setenv("RP_EWMA_LAMBDA", "0.0")
    monkeypatch.setenv("RP_HORIZON_MODE", "mh_decay_roll_4h_12h_24h")
    monkeypatch.setenv("RP_EDGE_MODE", "off")
    cfg = mining.MiningConfig(
        timeframe="4h",
        data_venue="okx",
        purify_basis="lean_k2",
        portfolio_gate_rebalance_hours=48,
        portfolio_gate_side_mode="both",
        portfolio_gate_stop_mode="none",
        portfolio_gate_score_threshold=0.0,
        portfolio_gate_min_trades=2,
        portfolio_gate_min_final_equity=0.5,
        portfolio_gate_max_drawdown_pct=50.0,
    )
    sel = [SimpleNamespace(expression="sig", neutralized_ic=0.05, oos_ic=0.05, sign_agree=10)]

    with holdout_audit._suppress_sub_looks():  # noqa: SLF001
        # FakeFmz simulates zero funding; supply explicit 0.0 funding_panel so DEFAULT_FUNDING_8H is not injected.
        pairs_t2 = sorted(panel["__pair__"].unique())
        zero_fund_t2 = {(p, pd.Timestamp(d)): 0.0 for p in pairs_t2 for d in dates}
        # (i) Non-circular variable-price single-rebalance continuous parity <= 1e-6 USD
        ws1, we1 = str(dates[108].isoformat()), str(dates[111].isoformat())
        sig_1reb, err_1reb, risk_1reb, _ = factor_pnl.mining_window_signals(panel, sel, cfg, start=ws1, end=we1)
        assert err_1reb == []
        w_1reb = sig_1reb.loc[sig_1reb["date"] >= pd.Timestamp(ws1)].copy()
        local_1reb = factor_pnl.simulate_dollar_ledger(
            w_1reb, risk_1reb, capital_usd=cfg.capital_usd, min_notional_usd=0.0, funding_panel=zero_fund_t2, close_terminal_bar=False,
        )
        assert local_1reb["trades"] >= 2
        (tmp_path / "cont_1reb").mkdir(parents=True, exist_ok=True)
        with monkeypatch.context() as m:
            m.setattr(fmz_fake_mod, "CT_VAL", 1e-10)
            gate_1reb = fmz_gate.run_gate(
                cfg, panel, sel, window_start=ws1, window_end=we1,
                out_dir=tmp_path / "cont_1reb", call=FakeFmz(bars_from_panel(panel)), sleep=lambda _: None,
            )
        assert gate_1reb["status"] == "passed"
        fmz_1reb_net = float(cfg.capital_usd) * (float(gate_1reb["result"]["final_equity_ratio"]) - 1.0)
        assert abs(fmz_1reb_net - float(local_1reb["net_pnl_usd"])) <= 1e-6

        # (ii) Variable-price multi-rebalance (reb=12): direct production fixed_contracts vs FakeFmz(CT_VAL=1e-10) <= 1e-6 USD
        ws_m, we_m = str(dates[96].isoformat()), str(dates[-1].isoformat())
        signals, errors, risk_cfg, _ = factor_pnl.mining_window_signals(panel, sel, cfg, start=ws_m, end=we_m)
        assert errors == []
        w_sig = signals.loc[signals["date"] >= pd.Timestamp(ws_m)].copy()
        local_res = factor_pnl.simulate_dollar_ledger(
            w_sig, risk_cfg, capital_usd=cfg.capital_usd, min_notional_usd=0.0, funding_panel=zero_fund_t2, close_terminal_bar=False,
            holding_mode="fixed_contracts",
        )
        assert local_res["periods"] >= 40 and local_res["trades"] >= 4

        (tmp_path / "cont_p").mkdir(parents=True, exist_ok=True)
        fmz_cont = FakeFmz(bars_from_panel(panel))
        with monkeypatch.context() as m:
            m.setattr(fmz_fake_mod, "CT_VAL", 1e-10)
            gate_cont = fmz_gate.run_gate(
                cfg, panel, sel, window_start=ws_m, window_end=we_m,
                out_dir=tmp_path / "cont_p", call=fmz_cont, sleep=lambda _: None,
            )
        assert gate_cont["status"] == "passed"
        fmz_cont_net = float(cfg.capital_usd) * (float(gate_cont["result"]["final_equity_ratio"]) - 1.0)
        assert abs(fmz_cont_net - float(local_res["net_pnl_usd"])) <= 1e-6

        (tmp_path / "okx").mkdir(parents=True, exist_ok=True)
        fmz_okx = FakeFmz(bars_from_panel(panel))
        gate_okx = fmz_gate.run_gate(
            cfg, panel, sel, window_start=ws_m, window_end=we_m,
            out_dir=tmp_path / "okx", call=fmz_okx, sleep=lambda _: None,
        )
        assert gate_okx["status"] == "passed"
        okx_eq_drift_bps = abs(float(gate_okx["result"]["final_equity_ratio"]) - float(gate_cont["result"]["final_equity_ratio"])) * 10_000.0
        assert okx_eq_drift_bps <= 10.0
        measured_wt_drift_bps = _measured_order_weight_drift_bps(
            fmz_okx, fmz_cont, ct_val_okx=0.01, ct_val_cont=1e-10,
        )
        assert measured_wt_drift_bps <= 25.0


def test_group_d_tier3_offline_freqtrade_trade_lifecycle_and_failclosed_g1_g5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    # G5 contract: >= 36-bar (64 active bars = 256h > 48h) multi-rebalance ELRankPortfolioLeverageStrategy lifecycle sim
    assert ELRankPortfolioLeverageStrategy.minimal_roi == {"0": 100.0}
    n_t3, n_p3 = 144, 10
    dates_t3 = pd.date_range("2026-01-01", periods=n_t3, freq="4h", tz="UTC")
    pairs_t3 = ["BTC/USDT"] + [f"T{i:02d}/USDT" for i in range(1, n_p3)]
    rng_t3 = np.random.default_rng(55)
    rows_t3 = []
    for j, p in enumerate(pairs_t3):
        r = np.zeros(n_t3)
        if j == 1:
            r[:] = 0.015  # held > 48h across rebalances; equity grows -> adjust_trade_position scales
        elif j == 2:
            r[:100] = 0.012
            r[100:] = -0.025  # long -> short side flip
        elif j == 3:
            r[:100] = -0.012
            r[100:] = 0.025  # short -> long side flip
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
    expr_t3 = tmp_path / "expr_t3.json"
    expr_t3.write_text(json.dumps({
        "expressions": [{"name": "mom1", "expression": "pct_change(close, 1)", "oos_ic": 0.05, "neutralized_ic": 0.05}]
    }), encoding="utf-8")

    ts_t3 = dates_t3[80]
    wallet = 10_000.0
    strat = ELRankPortfolioLeverageStrategy({"dry_run_wallet": wallet, "factor_lab_shadow": {
        "expressions_file": str(expr_t3), "basis": "lean_k2", "weighting": "top_k_2",
        "rebalance_hours": 48, "rebalance_bars": 12, "stop_mode": "none", "edge_mode": "off",
        "score_threshold": 0.0, "strict_sidecar_failclosed": True, "trading_start": ts_t3.isoformat(),
    }})
    strat.timeframe = "4h"
    strat.dp = SimpleNamespace(
        current_whitelist=lambda: [f"{p}:USDT" for p in pairs_t3],
        ohlcv=lambda pair, tf: ohlcv_t3[pair.split(":")[0]],
    )
    monkeypatch.setenv("RP_SIGNAL_MODE", "live")
    trends_t3: Dict[str, pd.DataFrame] = {}
    for p in pairs_t3:
        ind = strat.populate_indicators(ohlcv_t3[p], {"pair": f"{p}:USDT"})
        ind = strat.populate_exit_trend(strat.populate_entry_trend(ind, {"pair": f"{p}:USDT"}), {"pair": f"{p}:USDT"})
        for c in ("enter_long", "enter_short", "exit_long", "exit_short"):
            ind[c] = ind[c].fillna(0).astype(int)
        trends_t3[p] = ind

    strat.dp = SimpleNamespace(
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
            for m_str, roi_val in sorted(strat.minimal_roi.items(), key=lambda kv: int(kv[0]), reverse=True):
                if dur_min >= int(m_str) and cur_profit >= float(roi_val):
                    roi_48h_forced_exits += 1
                    open_trades.pop(p)
                    break

        strat.wallets = SimpleNamespace(get_total_stake_amount=lambda w=wallet: w)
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
                    lev = strat.leverage(f"{p}:USDT", ts_bar, px, 1.0, 5.0, None, side_s)
                    raw_stake = strat.custom_stake_amount(f"{p}:USDT", ts_bar, px, 0.0, 10.0, wallet, lev, None, side_s)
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
                adj = strat.adjust_trade_position(SimpleNamespace(**tr), ts_bar, px, cur_profit, min_stake=10.0, max_stake=wallet)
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

    assert roi_48h_forced_exits == 0
    assert positions_held_gt_48h >= 1
    assert same_side_adjustments >= 1
    assert cross_zero_expected >= 1 and (cross_zero_exits_then_enters / cross_zero_expected) == 1.0
    assert max_weight_drift_lots <= 1.0

    # Failclosed halt suppresses new entries and adjust_trade_position
    df_fc = trends_t3[pairs_t3[1]].iloc[-4:].drop(
        columns=["enter_long", "enter_short", "exit_long", "exit_short"], errors="ignore",
    ).copy().reset_index(drop=True)
    df_fc["rp_rebalance"] = True
    df_fc["rp_kill_mode"] = "failclosed_halt"
    df_fc["rp_failclosed_halt"] = True
    df_fc["rp_side"] = 1
    df_fc["rp_target_weight"] = 0.25
    strat.dp = SimpleNamespace(get_analyzed_dataframe=lambda pair, tf: (df_fc, df_fc["date"].iloc[-1]))
    trend_fc = strat.populate_exit_trend(strat.populate_entry_trend(df_fc.copy(), {"pair": "T01/USDT:USDT"}), {"pair": "T01/USDT:USDT"})
    assert int(trend_fc["enter_long"].fillna(0).sum()) == 0 if "enter_long" in trend_fc else True
    assert int(trend_fc["enter_short"].fillna(0).sum()) == 0 if "enter_short" in trend_fc else True
    assert strat.adjust_trade_position(
        SimpleNamespace(pair="T01/USDT:USDT", is_short=False, leverage=1.0, stake_amount=2500.0),
        df_fc["date"].iloc[-1], 100.0, 0.0, min_stake=10.0, max_stake=10000.0,
    ) is None

    # G2/U3 fail-closed halt on stale Coinglass > 8h or stale funding > 12h (zero .fillna(0.0), zero partial renorm)
    from agent_market.factor_lab.coinglass_history import CG_PRO_COLS

    panel = _synthetic_wide_panel(n_bars=260, n_pairs=8, seed=41)
    ohlcv_by_pair = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel.groupby("__pair__")}
    dates_p = sorted(panel["date"].unique())
    cg_dir = tmp_path / "cg_pro"
    cg_dir.mkdir()
    cg_col = CG_PRO_COLS[0]
    stale_dt = dates_p[0]  # stale by >> 8 hours relative to end of panel
    for p in ohlcv_by_pair:
        tok = p.replace("/", "_")
        pd.DataFrame({"date": [stale_dt], cg_col: [1.0]}).to_feather(cg_dir / f"{tok}-4h-cgpro.feather")
    rcfg_fc = RiskConfig.from_profile("unified", timeframe="4h", basis="lean_k2", weighting="top_k_2",
                                      tau_cg_cgpro_hours=8.0, tau_funding_hours=12.0, failclosed_policy="hold_freeze")
    sig_fc, rep_fc = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair,
        selected_factors=[
            SelectedFactor(
                name="f1", expression=cg_col, direction=1.0, weight=1.0, ensemble_score=0.1,
                neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9, sign_agree=10, primary_family="micro",
            )
        ],
        risk_cfg=rcfg_fc,
        timeframe="4h",
        cg_pro_dir=cg_dir,
        strict_sidecar_failclosed=True,
    )
    assert rep_fc["failclosed_halted_bars"] > 0
    assert sig_fc["rp_failclosed_halt"].iloc[-1] == True  # noqa: E712

    # G1 CLI --cg-pro-dir parser plumbing
    p = build_parser()
    ss_args = p.parse_args(["shadow-step", "--cg-pro-dir", str(cg_dir)])
    assert ss_args.cg_pro_dir == str(cg_dir)

    # G4 download_funding incremental offline mock & snap_funding_timestamp
    fdir = tmp_path / "funding"
    fdir.mkdir()
    existing = pd.DataFrame({"date": pd.to_datetime(["2026-06-01T00:00:00Z", "2026-06-01T08:00:00Z"]), "funding_rate": [0.0001, 0.0002]})
    existing.to_feather(fdir / "BTC_USDT-funding.feather")

    class _FakeResp:
        status_code = 200
        def json(self):
            return {"data": [{"fundingTime": str(int(pd.Timestamp("2026-06-01T16:00:00Z").timestamp() * 1000)), "fundingRate": "0.0003"}]}

    class _FakeSession:
        headers: Dict[str, str] = {}
        def get(self, *a, **k):
            return _FakeResp()

    monkeypatch.setattr(data_mod.requests, "Session", _FakeSession)
    res_dl = data_mod.download_funding(
        start="2026-05-30", end="2026-06-02", pairs=["BTC/USDT"], sleep_s=0.0, funding_dir=fdir, incremental=True,
    )
    assert res_dl["BTC/USDT"] >= 3
    merged_f = pd.read_feather(fdir / "BTC_USDT-funding.feather")
    assert len(merged_f) == 3 and abs(float(merged_f["funding_rate"].iloc[-1]) - 0.0003) <= 1e-9
    assert snap_funding_timestamp("2026-06-01T08:00:01Z") == pd.Timestamp("2026-06-01T08:00:00Z")

    # m20: G4 shadow-step BBO telemetry offline fallback AND mocked fetch_live=True
    bbo_off = shadow_trading._collect_okx_bbo_telemetry(  # noqa: SLF001
        ["BTC/USDT", "ETH/USDT"],
        {"entry_pricing": {"use_order_book": False, "price_side": "other"}, "exit_pricing": {"price_side": "other"}},
        venue="okx",
        fetch_live=False,
    )
    assert bbo_off["source"] == "offline_fallback"
    assert bbo_off["pricing_mode"] == "taker_cross"
    assert bbo_off["assumed_cost_bps"] == pytest.approx(7.0)
    assert bbo_off["median_spread_bps"] is None

    class _FakeTickerResp:
        status_code = 200
        def json(self):
            return {
                "data": [
                    {"instId": "BTC-USDT-SWAP", "bidPx": "99995.0", "askPx": "100005.0", "bidSz": "10.0", "askSz": "12.0"},
                    {"instId": "ETH-USDT-SWAP", "bidPx": "2999.0", "askPx": "3001.0", "bidSz": "50.0", "askSz": "60.0"},
                ]
            }

    monkeypatch.setattr(shadow_trading.requests, "get", lambda *a, **k: _FakeTickerResp())
    bbo_live = shadow_trading._collect_okx_bbo_telemetry(  # noqa: SLF001
        ["BTC/USDT", "ETH/USDT"],
        {"entry_pricing": {"use_order_book": True, "price_side": "same"}, "exit_pricing": {"price_side": "same"}},
        venue="okx",
        fetch_live=True,
    )
    assert bbo_live["source"] == "okx_public_tickers"
    assert bbo_live["pricing_mode"] == "maker_bbo"
    assert bbo_live["assumed_cost_bps"] == pytest.approx(2.5)
    assert bbo_live["by_pair"]["BTC/USDT"]["spread_bps"] == pytest.approx(1.0, abs=1e-4)
    assert bbo_live["by_pair"]["BTC/USDT"]["bid_depth_usd"] == pytest.approx(999950.0)
    assert bbo_live["median_spread_bps"] is not None and bbo_live["median_spread_bps"] > 0.0


def test_group_d_production_promotion_gate_defaults_synthetic_only() -> None:
    d = fitness.ProductionPromotionGateDefaults()
    assert d.single_factor_nw_t_min == pytest.approx(1.96)
    assert d.nw_maxlags_4h == 12
    assert d.bh_fdr_max_q == pytest.approx(0.05)
    assert d.ensemble_min_dsr == pytest.approx(0.95)
    assert d.n_total_for_dsr == 3918
    assert d.min_post_cost_taker_sharpe_ann == pytest.approx(0.5)
    assert d.max_drawdown_pct == pytest.approx(10.0)
    assert d.max_mean_two_sided_turnover_per_4h == pytest.approx(0.12)
    assert d.min_bars_4h == 600
    assert d.max_abs_net_exposure_rebalance_bar == pytest.approx(1e-9)

    with pytest.raises(ValueError, match="trial_var or cand_bar_returns_2d"):
        fitness.deflated_sharpe_ratio(np.ones(20))

    # Dynamic trial_var + DSR pass vs fail on synthetic 700-bar returns
    rng = np.random.default_rng(99)
    cands = rng.normal(0.0, 0.004, size=(40, 700))
    tv = fitness.compute_trial_var(cands, ddof=1)
    assert tv > 0.0

    weak = rng.normal(0.0, 0.004, size=700)
    strong = rng.normal(0.0012, 0.003, size=700)
    res_weak = fitness.deflated_sharpe_ratio(weak, cand_bar_returns_2d=cands, n_trials=d.n_total_for_dsr)
    res_strong = fitness.deflated_sharpe_ratio(strong, trial_var=tv, n_trials=d.n_total_for_dsr)
    assert res_weak["dsr"] < d.ensemble_min_dsr
    assert res_strong["dsr"] >= d.ensemble_min_dsr
    assert res_strong["sr_ann"] >= d.min_post_cost_taker_sharpe_ann


# ==============================================================================
# Iteration 2 Remediation Unit Tests (M4 Reviewer + Challenger findings)
# ==============================================================================

def test_lean_k1_nan_preservation_and_tensor_kernel_eval_ic_parity() -> None:
    from agent_market.factor_lab.tensor_kernel import TensorKernel

    # 1. Challenger repro: bar 5 has std == 0 (1 finite, 3 NaNs) -> must preserve NaNs as [0.0, nan, nan, nan]
    d = pd.date_range("2025-01-01", periods=6, freq="4h", tz="UTC")
    df = pd.concat(
        [pd.DataFrame({"date": d, "__pair__": p, "sig": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan]}) for p in ("A", "B", "C", "D")],
        ignore_index=True,
    )
    df.loc[(df["date"] == d[5]) & (df["__pair__"] == "A"), "sig"] = 2.0
    res = purification.apply_purification(df, df["sig"], purification.PurifyConfig(mode="neutralized", basis="lean_k1"))
    got_bar5 = res.neutralized.loc[df["date"] == d[5]].tolist()
    assert got_bar5[0] == pytest.approx(0.0, abs=1e-12)
    assert all(np.isnan(v) for v in got_bar5[1:])

    # Direct standardize_cross_section also preserves NaNs when std <= 1e-12
    z_std = purification.standardize_cross_section(df, df["sig"], "zscore")
    got_z5 = z_std.loc[df["date"] == d[5]].tolist()
    assert got_z5[0] == pytest.approx(0.0, abs=1e-12)
    assert all(np.isnan(v) for v in got_z5[1:])

    # 2. TensorKernel.score vs mining.eval_ic parity (<= 1e-12) under lean_k1 with ties & warmup NaNs
    panel = _synthetic_wide_panel(n_bars=800, n_pairs=10, seed=77)
    pairs = sorted(panel["__pair__"].unique())
    dates = np.sort(panel["date"].unique())
    t_cnt, n_cnt = len(dates), len(pairs)
    tc = np.searchsorted(dates, panel["date"].to_numpy())
    pc = np.searchsorted(np.asarray(pairs, dtype=object), panel["__pair__"].to_numpy())
    # Inject warmup NaNs and tied cross-section rows
    sig_col = panel["sig"].to_numpy(dtype=float).copy()
    sig_col[tc < 4] = np.nan
    sig_col[tc == 10] = 3.5  # all tied -> std == 0
    sig_col[(tc == 11) & (pc > 0)] = np.nan  # 1 finite + 9 NaNs -> std == 0
    panel["sig_tied"] = sig_col

    cfg = mining.MiningConfig(
        timeframe="4h",
        eval_mode="composite",
        purify_mode="neutralized",
        purify_basis="lean_k1",
        train3=(str(pd.Timestamp(dates[0]).date()), str(pd.Timestamp(dates[450]).date())),
        val3=(str(pd.Timestamp(dates[450]).date()), str(pd.Timestamp(dates[-1]).date())),
        real_test3=(str(pd.Timestamp(dates[-1]).date()), "2026-06-01"),
        val_windows=((str(pd.Timestamp(dates[450]).date()), str(pd.Timestamp(dates[-1]).date())),),
        no_cache=True,
    )
    mat = np.full((t_cnt, n_cnt), np.nan, dtype=np.float64)
    mat[tc, pc] = sig_col
    tk = TensorKernel(panel, cfg)
    tk_res = tk.score([mat], ["sig_tied"])[0]
    ref_res = mining.eval_ic(panel, "sig_tied", cfg)
    assert tk_res["status"] == "ok" and ref_res["status"] == "ok"
    assert abs(float(tk_res["train_ic"]) - float(ref_res["train_ic"])) <= 1e-12
    assert abs(float(tk_res["oos_ic"]) - float(ref_res["oos_ic"])) <= 1e-12


def test_g2_cg_oi_chg_4_warmup_nan_no_false_halt_and_stale_still_halts(tmp_path: Path) -> None:
    panel = _synthetic_wide_panel(n_bars=40, n_pairs=6, seed=88)
    ohlcv_by_pair = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel.groupby("__pair__")}
    dates_p = sorted(panel["date"].unique())
    cg_dir = tmp_path / "cg"
    cg_dir.mkdir()
    for j, p in enumerate(ohlcv_by_pair):
        tok = p.replace("/", "_")
        pd.DataFrame(
            {
                "date": dates_p,
                "cg_oi_close": 1e6 + np.arange(len(dates_p), dtype=float) * (1000.0 + 100.0 * j),
                "cg_funding_close": 0.0001,
                "cg_liq_long_usd": 1000.0,
                "cg_liq_short_usd": 1000.0,
            }
        ).to_feather(cg_dir / f"{tok}-4h-cg.feather")

    rcfg = RiskConfig.from_profile(
        "unified", timeframe="4h", basis="lean_k2", weighting="top_k_2",
        tau_cg_cgpro_hours=8.0, strict_sidecar_failclosed=True,
    )
    factors = [
        SelectedFactor(
            name="f_cg", expression="cg_oi_chg_4", direction=1.0, weight=1.0, ensemble_score=0.1,
            neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9, sign_agree=10, primary_family="oi",
        )
    ]

    # Clean up-to-date CG feather with post-warmup trading_start: pre-trading_start warmup NaNs MUST NOT halt
    sig_ok, rep_ok = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair, selected_factors=factors, risk_cfg=rcfg, timeframe="4h",
        trading_start=dates_p[8], cg_dir=cg_dir,
    )
    assert rep_ok["failclosed_halt"] is False
    assert rep_ok["latest_bar_failclosed_halt"] is False
    assert rep_ok["failclosed_halted_bars"] == 0
    assert bool(sig_ok["rp_failclosed_halt"].any()) is False

    # Stale tail > 8h on one pair: MUST still fail closed on stale bars and latest bar
    tok0 = sorted(ohlcv_by_pair)[0].replace("/", "_")
    stale_cg = pd.read_feather(cg_dir / f"{tok0}-4h-cg.feather").iloc[:-4].copy()
    stale_cg.to_feather(cg_dir / f"{tok0}-4h-cg.feather")
    sig_bad, rep_bad = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair, selected_factors=factors, risk_cfg=rcfg, timeframe="4h",
        trading_start=dates_p[8], cg_dir=cg_dir,
    )
    assert rep_bad["failclosed_halt"] is True
    assert rep_bad["latest_bar_failclosed_halt"] is True
    assert bool(sig_bad["rp_failclosed_halt"].iloc[-1]) is True


def test_live_and_shadow_respect_strict_failclosed_and_rebalance_hours_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. live_evaluator respects risk_cfg.strict_sidecar_failclosed=False when arg is None
    panel = _synthetic_wide_panel(n_bars=40, n_pairs=6, seed=91)
    ohlcv_by_pair = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel.groupby("__pair__")}
    dates_p = sorted(panel["date"].unique())
    cg_dir = tmp_path / "cg"
    cg_dir.mkdir()
    for p in ohlcv_by_pair:
        tok = p.replace("/", "_")
        pd.DataFrame({"date": [dates_p[0]], "cg_oi_close": [1e6], "cg_funding_close": [0.0001],
                      "cg_liq_long_usd": [100.0], "cg_liq_short_usd": [100.0]}).to_feather(cg_dir / f"{tok}-4h-cg.feather")

    factors = [
        SelectedFactor(
            name="f_cg", expression="cg_oi_usd", direction=1.0, weight=1.0, ensemble_score=0.1,
            neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9, sign_agree=10, primary_family="oi",
        )
    ]
    rcfg_off = RiskConfig.from_profile("unified", timeframe="4h", strict_sidecar_failclosed=False)
    _, rep_off = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair, selected_factors=factors, risk_cfg=rcfg_off, timeframe="4h", cg_dir=cg_dir,
    )
    assert rep_off["strict_sidecar_failclosed"] is False
    assert rep_off["failclosed_halt"] is False

    # 2. shadow-step --rebalance-hours and RP_REBALANCE_HOURS override shadow_cfg["rebalance_bars"]
    udir = tmp_path / "user_data"
    fut_dir = udir / "data" / "okx" / "futures"
    fut_dir.mkdir(parents=True)
    for p, sub in ohlcv_by_pair.items():
        tok = p.replace("/", "_") + "_USDT"
        sub.to_feather(fut_dir / f"{tok}-4h-futures.feather")
    expr_p = udir / "expr.json"
    expr_p.write_text(json.dumps({"expressions": [{"name": "s", "expression": "ret_1", "oos_ic": 0.05, "neutralized_ic": 0.05}]}), encoding="utf-8")
    cfg_p = udir / "shadow_cfg.json"
    cfg_p.write_text(
        json.dumps(
            {
                "trading_mode": "futures",
                "dry_run": True,
                "dry_run_wallet": 10000,
                "timeframe": "4h",
                "datadir": str(udir / "data" / "okx"),
                "user_data_dir": str(udir),
                "exchange": {"name": "okx", "key": "", "secret": "", "password": "", "pair_whitelist": [f"{p}:USDT" for p in sorted(ohlcv_by_pair)]},
                "factor_lab_shadow": {
                    "expressions_file": str(expr_p),
                    "basis": "lean_k2",
                    "weighting": "top_k_2",
                    "rebalance_hours": 48,
                    "rebalance_bars": 12,
                    "strict_sidecar_failclosed": False,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(udir))
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    res_cli = shadow_trading.run_shadow_step(
        shadow_id="s_override",
        ft_config=cfg_p,
        rebalance_hours=24,
        max_new_bars=4,
        reset=True,
        shadow_root=tmp_path / "shadow",
    )
    state_saved = json.loads((tmp_path / "shadow" / "s_override" / "shadow_state.json").read_text(encoding="utf-8"))
    assert state_saved["risk_config"]["rebalance_hours"] == 6
    assert state_saved["risk_config"]["rebalance_bars"] == 6
    assert state_saved["risk_config"]["strict_sidecar_failclosed"] is False
    assert res_cli["shadow_id"] == "s_override"

    # 3. ELRankPortfolioLeverageStrategy respects RP_REBALANCE_HOURS and passes strict_sidecar_failclosed
    strat = ELRankPortfolioLeverageStrategy({"dry_run_wallet": 10000.0, "factor_lab_shadow": {
        "expressions_file": str(expr_p), "basis": "lean_k2", "weighting": "top_k_2",
        "rebalance_hours": 48, "rebalance_bars": 12, "strict_sidecar_failclosed": False,
    }})
    strat.timeframe = "4h"
    captured_fc: List[bool] = []
    orig_eval = live_evaluator.evaluate_live_rank_panel

    def _spy_eval(*a, **kw):
        captured_fc.append(bool(kw.get("strict_sidecar_failclosed")))
        captured_fc.append(int(kw["risk_cfg"].rebalance_bars))
        return orig_eval(*a, **kw)

    monkeypatch.setattr(live_evaluator, "evaluate_live_rank_panel", _spy_eval)
    monkeypatch.setenv("RP_REBALANCE_HOURS", "24")
    monkeypatch.setenv("RP_STRICT_SIDECAR_FAILCLOSED", "0")
    strat.dp = SimpleNamespace(
        current_whitelist=lambda: [f"{p}:USDT" for p in sorted(ohlcv_by_pair)],
        ohlcv=lambda pair, tf: ohlcv_by_pair[pair.split(":")[0]],
    )
    p0 = sorted(ohlcv_by_pair)[0]
    strat._evaluate_live_signals_for_pair(f"{p0}:USDT", ohlcv_by_pair[p0])  # noqa: SLF001
    assert captured_fc == [False, 6]


def test_ewma_lambda_post_exit_keeps_unselected_pairs_zero() -> None:
    row_scores = np.array([0.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0, 0.0], dtype=float)
    scores = np.tile(row_scores, (5, 1))
    tradable = np.ones_like(scores, dtype=bool)
    tradable[2, 1] = False  # held long pair 1 exits mid-interval
    w = compute_target_weights(
        scores,
        tradable,
        basis="raw",
        weighting="top_k_2",
        reb=4,
        lam=0.5,
        gross_cap=1.0,
        horizon_mode="single_4h",
        min_pairs_for_top_k=8,
        low_pair_top_k=2,
        neutralize_scores=False,
        apply_horizon=False,
    )
    # Bar 4 is next rebalance after mid-interval exit: unselected pairs (0, 3, 4, 7) MUST stay strictly 0.0
    for idx_unsel in (0, 3, 4, 7):
        assert w[4, idx_unsel] == 0.0
    assert abs(float(np.sum(w[4]))) <= 1e-9
    assert abs(float(np.sum(np.abs(w[4]))) - 1.0) <= 1e-9


def test_rank_backtest_and_sweep_require_explicit_window_and_audit_holdout_looks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_market.factor_lab import mining, rank_portfolio

    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(tmp_path / "user_data"))
    monkeypatch.setattr(mining, "LAB_STATE", tmp_path / "state")

    with pytest.raises(ValueError, match="explicit start and end"):
        rank_portfolio.rank_backtest(start=None, end="2026-01-20")
    with pytest.raises(ValueError, match="explicit start and end"):
        rank_portfolio.rank_sweep(start="2026-01-01", end="")
    with pytest.raises(ValueError, match="start < end"):
        rank_portfolio.rank_backtest(start="2026-02-01", end="2026-01-01")

    parser = build_parser()
    for cmd in ("rank-backtest", "rank-sweep"):
        with pytest.raises(SystemExit):
            parser.parse_args([cmd])

    # Minimal feather & checkpoint to verify holdout_looks.jsonl recording from both rank_backtest & rank_sweep
    panel = _synthetic_wide_panel(n_bars=20, n_pairs=4, seed=5, freq="1h", start="2026-01-01")
    fut_dir = tmp_path / "user_data" / "data" / "okx" / "futures"
    fut_dir.mkdir(parents=True)
    ku_dir = tmp_path / "user_data" / "data" / "kucoin"
    ku_dir.mkdir(parents=True)
    for pair, sub in panel.groupby("__pair__"):
        df_p = sub.drop(columns="__pair__").reset_index(drop=True)
        df_p.to_feather(fut_dir / f"{pair.replace('/', '_')}_USDT-1h-futures.feather")
        df_p.to_feather(ku_dir / f"{pair.replace('/', '_')}-1h.feather")

    mining.save_state(
        "rb_unit",
        1,
        [mining.CandidateRecord(expression="close", origin="unit", oos_ic=0.05, neutralized_ic=0.05, sign_agree=7)],
        set(),
    )
    pairs_l = sorted(panel["__pair__"].unique())
    rank_portfolio.rank_backtest(
        tag="rb_unit", venue="okx", timeframe="1h", data_venue="okx",
        pairs=pairs_l, start="2026-01-01", end="2026-01-01T18:00:00Z", recompute_corr=False,
    )
    rank_portfolio.rank_sweep(
        tag="rb_unit", venue="okx", timeframe="1h", data_venue="okx",
        pairs=pairs_l, start="2026-01-01", end="2026-01-01T18:00:00Z",
        gross_caps=(1.0,), top_ks=(1,), score_thresholds=(0.0,), rebalance_hours_values=(4,), recompute_corr=False,
    )
    ledger = tmp_path / "artifacts" / "factor_lab" / "holdout_looks.jsonl"
    sources = {json.loads(line)["source"] for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert {"rank_portfolio.rank_backtest", "rank_portfolio.rank_sweep"}.issubset(sources)


def test_factor_pnl_simulate_dollar_ledger_settles_4h_funding_instants() -> None:
    # 7 4h bars: 00:00, 04:00, 08:00, 12:00, 16:00, 20:00, next-day 00:00
    # Bar 0 sets long 0.5 held across [04:00, 08:00) -> settles 04:00 (only on 4h pair!)
    # Bar 1 sets long 0.5 held across [08:00, 12:00) -> settles 08:00
    # Bar 2 sets long 0.5 held across [12:00, 16:00) -> settles 12:00 (only on 4h pair!)
    # Bar 3 sets long 0.5 held across [16:00, 20:00) -> settles 16:00
    # Bar 4 sets long 0.5 held across [20:00, next 00:00) -> settles 20:00 (only on 4h pair!)
    dates = pd.date_range("2026-01-01 00:00:00", periods=7, freq="4h", tz="UTC")
    sig = pd.DataFrame(
        {
            "date": dates,
            "pair": "OKX4H/USDT",
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "rp_target_weight": 0.5,
            "rp_leverage": 1.0,
            "rp_stop_pct": 0.99,
            "rp_liq_distance": 0.99,
        }
    )
    f_8h_only = {("OKX4H/USDT", dates[t]): 0.001 for t in (0, 2, 4, 6)}  # 00, 08, 16, next 00
    f_4h_full = {("OKX4H/USDT", dates[t]): 0.001 for t in range(7)}      # 00, 04, 08, 12, 16, 20, next 00
    cfg = RiskConfig(timeframe="4h", fee_rate=0.0, slippage=0.0, stop_mode="none")

    led_8h = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10000.0, min_notional_usd=0.0, funding_panel=f_8h_only, holding_mode="constant_weight",
    )
    led_4h = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10000.0, min_notional_usd=0.0, funding_panel=f_4h_full, holding_mode="constant_weight",
    )
    # 8h-only settles 2 instants (08:00, 16:00); 4h settles 5 instants (04:00, 08:00, 12:00, 16:00, 20:00)
    assert led_8h["funding_cost_usd"] == pytest.approx(10000.0 * (1.0 - (1.0 - 0.5 * 0.001) ** 2), rel=1e-9)
    assert led_4h["funding_cost_usd"] == pytest.approx(10000.0 * (1.0 - (1.0 - 0.5 * 0.001) ** 5), rel=1e-9)
    assert led_4h["funding_cost_usd"] > led_8h["funding_cost_usd"] * 2.0

    # Under fixed_contracts (default), constant 50 contracts * $100 * 0.001 = $5.00 per settlement instant:
    # open_terminal (close_terminal_bar=False) runs bars 0..4 (4 settlements: 04, 08, 12, 16 -> $20.0);
    # close_terminal_bar=True also settles [20:00, next 00:00) (5 settlements -> $25.0).
    led_8h_fc = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10000.0, min_notional_usd=0.0, funding_panel=f_8h_only, holding_mode="fixed_contracts",
    )
    led_4h_fc = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10000.0, min_notional_usd=0.0, funding_panel=f_4h_full, holding_mode="fixed_contracts",
    )
    led_4h_fc_closed = factor_pnl.simulate_dollar_ledger(
        sig, cfg, capital_usd=10000.0, min_notional_usd=0.0, funding_panel=f_4h_full,
        close_terminal_bar=True, holding_mode="fixed_contracts",
    )
    assert led_8h_fc["funding_cost_usd"] == pytest.approx(2.0 * 5.0, abs=1e-9)
    assert led_4h_fc["funding_cost_usd"] == pytest.approx(4.0 * 5.0, abs=1e-9)
    assert led_4h_fc_closed["funding_cost_usd"] == pytest.approx(5.0 * 5.0, abs=1e-9)


# ==============================================================================
# Iteration 3 Remediation Unit Tests (Challenger R2 residual findings)
# ==============================================================================

def test_g2_post_trading_start_warmup_nan_never_masked_adversarial_cases(tmp_path: Path) -> None:
    panel = _synthetic_wide_panel(n_bars=40, n_pairs=8, seed=101)
    ohlcv_by_pair = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel.groupby("__pair__")}
    dates_p = sorted(panel["date"].unique())
    pairs_sorted = sorted(ohlcv_by_pair)

    cg_dir = tmp_path / "cg"
    cg_dir.mkdir()
    for j, p in enumerate(pairs_sorted):
        tok = p.replace("/", "_")
        pd.DataFrame(
            {
                "date": dates_p,
                "cg_oi_close": 1e6 + np.arange(len(dates_p), dtype=float) * (1000.0 + 100.0 * j),
                "cg_funding_close": 0.0001,
                "cg_liq_long_usd": 1000.0,
                "cg_liq_short_usd": 1000.0,
            }
        ).to_feather(cg_dir / f"{tok}-4h-cg.feather")

    rcfg = RiskConfig.from_profile(
        "unified", timeframe="4h", basis="lean_k2", weighting="top_k_2",
        tau_cg_cgpro_hours=8.0, tau_funding_hours=12.0, strict_sidecar_failclosed=True,
    )

    # (a) cg_oi_chg_4 (NaN on bars 0..3): ts=bar 0 / bar 2 / None MUST halt; ts=bar 8 stays False
    f_chg4 = [
        SelectedFactor(
            name="f_cg4", expression="cg_oi_chg_4", direction=1.0, weight=1.0, ensemble_score=0.1,
            neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9, sign_agree=10, primary_family="oi",
        )
    ]
    for ts_bad, exp_halted in ((None, 4), (dates_p[0], 4), (dates_p[2], 2)):
        _, rep = live_evaluator.evaluate_live_rank_panel(
            ohlcv_by_pair, selected_factors=f_chg4, risk_cfg=rcfg, timeframe="4h",
            trading_start=ts_bad, cg_dir=cg_dir,
        )
        assert rep["failclosed_halt"] is True
        assert rep["failclosed_halted_bars"] == exp_halted
        assert rep["latest_bar_failclosed_halt"] is False

    _, rep_warm = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair, selected_factors=f_chg4, risk_cfg=rcfg, timeframe="4h",
        trading_start=dates_p[8], cg_dir=cg_dir,
    )
    assert rep_warm["failclosed_halt"] is False
    assert rep_warm["failclosed_halted_bars"] == 0

    _, rep_off = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair, selected_factors=f_chg4, risk_cfg=rcfg, timeframe="4h",
        trading_start=dates_p[0], cg_dir=cg_dir, strict_sidecar_failclosed=False,
    )
    assert rep_off["failclosed_halt"] is False

    # (b) cg_oi_chg_24 (NaN on bars 0..23): ts=bar 10 leaves 14 post-ts NaN bars (bars 10..23) -> MUST halt
    f_chg24 = [
        SelectedFactor(
            name="f_cg24", expression="cg_oi_chg_24", direction=1.0, weight=1.0, ensemble_score=0.1,
            neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9, sign_agree=10, primary_family="oi",
        )
    ]
    _, rep_24 = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair, selected_factors=f_chg24, risk_cfg=rcfg, timeframe="4h",
        trading_start=dates_p[10], cg_dir=cg_dir,
    )
    assert rep_24["failclosed_halt"] is True
    assert rep_24["failclosed_halted_bars"] == 14
    assert rep_24["latest_bar_failclosed_halt"] is False

    # (c) funding_z_200 with 48h missing funding on pair 0 across bars 0..11 and ts=bar 6 -> MUST halt
    f_dir = tmp_path / "funding"
    f_dir.mkdir()
    pre_fund = pd.date_range(dates_p[0] - pd.Timedelta(hours=48), dates_p[-1], freq="8h", tz="UTC")
    for j, p in enumerate(pairs_sorted):
        sym = p.split("/", 1)[0]
        f_dates = pre_fund[pre_fund >= dates_p[12]] if j == 0 else pre_fund
        pd.DataFrame(
            {
                "date": f_dates,
                "funding_rate": np.linspace(0.0001, 0.0003, len(f_dates)),
            }
        ).to_feather(f_dir / f"{sym}_USDT-funding.feather")

    f_fz = [
        SelectedFactor(
            name="f_fz", expression="funding_z_200", direction=1.0, weight=1.0, ensemble_score=0.1,
            neutralized_ic=0.05, oos_ic=0.05, residual_ic_ratio=0.9, sign_agree=10, primary_family="funding",
        )
    ]
    _, rep_fz = live_evaluator.evaluate_live_rank_panel(
        ohlcv_by_pair, selected_factors=f_fz, risk_cfg=rcfg, timeframe="4h",
        trading_start=dates_p[6], funding_dir=f_dir,
    )
    assert rep_fz["failclosed_halt"] is True
    assert rep_fz["failclosed_halted_bars"] > 0
    assert rep_fz["latest_bar_failclosed_halt"] is False


def test_shadow_step_strict_sidecar_failclosed_env_and_arg_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _synthetic_wide_panel(n_bars=24, n_pairs=6, seed=103)
    ohlcv_by_pair = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel.groupby("__pair__")}
    dates_p = sorted(panel["date"].unique())
    pairs_sorted = sorted(ohlcv_by_pair)

    udir = tmp_path / "user_data"
    fut_dir = udir / "data" / "okx" / "futures"
    cg_dir = udir / "data" / "coinglass"
    fut_dir.mkdir(parents=True)
    cg_dir.mkdir(parents=True)
    for j, p in enumerate(pairs_sorted):
        tok_fut = p.replace("/", "_") + "_USDT"
        tok_cg = p.replace("/", "_")
        ohlcv_by_pair[p].to_feather(fut_dir / f"{tok_fut}-4h-futures.feather")
        # Make pair 0 CG stale by 12h (> 8h tolerance) at tail
        cg_dates = dates_p[:-3] if j == 0 else dates_p
        pd.DataFrame(
            {
                "date": cg_dates,
                "cg_oi_close": 1e6 + np.arange(len(cg_dates), dtype=float) * 1000.0,
                "cg_funding_close": 0.0001,
                "cg_liq_long_usd": 1000.0,
                "cg_liq_short_usd": 1000.0,
            }
        ).to_feather(cg_dir / f"{tok_cg}-4h-cg.feather")

    expr_p = udir / "expr.json"
    expr_p.write_text(
        json.dumps({"expressions": [{"name": "cg_oi", "expression": "cg_oi_usd", "oos_ic": 0.05, "neutralized_ic": 0.05}]}),
        encoding="utf-8",
    )
    cfg_p = udir / "shadow_cfg.json"
    cfg_p.write_text(
        json.dumps(
            {
                "trading_mode": "futures",
                "dry_run": True,
                "dry_run_wallet": 10000,
                "timeframe": "4h",
                "datadir": str(udir / "data" / "okx"),
                "user_data_dir": str(udir),
                "exchange": {
                    "name": "okx", "key": "", "secret": "", "password": "",
                    "pair_whitelist": [f"{p}:USDT" for p in pairs_sorted],
                },
                "factor_lab_shadow": {
                    "expressions_file": str(expr_p),
                    "cg_dir": str(cg_dir),
                    "basis": "lean_k2",
                    "weighting": "top_k_2",
                    "rebalance_hours": 48,
                    "rebalance_bars": 12,
                    "tau_cg_cgpro_hours": 8.0,
                    "strict_sidecar_failclosed": True,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_MARKET_USER_DATA_ROOT", str(udir))
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))

    # 1. RP_STRICT_SIDECAR_FAILCLOSED="0" overrides shadow_cfg["strict_sidecar_failclosed"]=True when arg is None
    monkeypatch.setenv("RP_STRICT_SIDECAR_FAILCLOSED", "0")
    s_env = shadow_trading.run_shadow_step(
        shadow_id="env_override",
        ft_config=cfg_p,
        trading_start=dates_p[-4].isoformat(),
        max_new_bars=4,
        reset=True,
        shadow_root=tmp_path / "shadow_env",
    )
    assert s_env["risk_config"]["strict_sidecar_failclosed"] is False
    sig_env = pd.read_feather(tmp_path / "shadow_env" / "env_override" / "shadow_signals.feather")
    assert bool(sig_env["rp_failclosed_halt"].any()) is False

    # 2. Explicit Python arg strict_sidecar_failclosed=True overrides RP_STRICT_SIDECAR_FAILCLOSED="0"
    s_arg = shadow_trading.run_shadow_step(
        shadow_id="arg_override",
        ft_config=cfg_p,
        trading_start=dates_p[-4].isoformat(),
        max_new_bars=4,
        strict_sidecar_failclosed=True,
        reset=True,
        shadow_root=tmp_path / "shadow_arg",
    )
    assert s_arg["risk_config"]["strict_sidecar_failclosed"] is True
    sig_arg = pd.read_feather(tmp_path / "shadow_arg" / "arg_override" / "shadow_signals.feather")
    assert bool(sig_arg["rp_failclosed_halt"].iloc[-1]) is True

    # 3. Unset env falls back to shadow_cfg["strict_sidecar_failclosed"]=True
    monkeypatch.delenv("RP_STRICT_SIDECAR_FAILCLOSED", raising=False)
    s_cfg = shadow_trading.run_shadow_step(
        shadow_id="cfg_fallback",
        ft_config=cfg_p,
        trading_start=dates_p[-4].isoformat(),
        max_new_bars=4,
        reset=True,
        shadow_root=tmp_path / "shadow_cfg",
    )
    assert s_cfg["risk_config"]["strict_sidecar_failclosed"] is True
    sig_cfg = pd.read_feather(tmp_path / "shadow_cfg" / "cfg_fallback" / "shadow_signals.feather")
    assert bool(sig_cfg["rp_failclosed_halt"].iloc[-1]) is True


# ==============================================================================
# Gate 3 Round-1 Remediation Contracts (M2, M7, CM1, m6, m10, m11)
# ==============================================================================

def test_m2_rolling_window_rebalance_phase_invariant_on_utc_epoch_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2: Rolling-window L=300 forward-sliding shift=0..24 triggers rebalance strictly every 12 bars on UTC epoch grid."""
    monkeypatch.setenv("AGENT_MARKET_ARTIFACTS_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RP_SIGNAL_MODE", "live")
    monkeypatch.delenv("RP_TRADING_START", raising=False)

    n_bars, n_pairs = 340, 10
    panel = _synthetic_wide_panel(n_bars=n_bars, n_pairs=n_pairs, seed=202, freq="4h", start="2026-01-01")
    pairs = sorted(panel["__pair__"].unique())
    dates = np.sort(panel["date"].unique())
    dates_idx = pd.DatetimeIndex(dates)
    ohlcv_by_pair = {p: sub.drop(columns="__pair__").reset_index(drop=True) for p, sub in panel.groupby("__pair__")}

    tc = np.searchsorted(dates, panel["date"].to_numpy())
    pc = np.searchsorted(np.asarray(pairs, dtype=object), panel["__pair__"].to_numpy())
    close_full = np.full((n_bars, n_pairs), np.nan)
    close_full[tc, pc] = panel["close"].to_numpy()
    ret1_full = np.full((n_bars, n_pairs), np.nan)
    ret1_full[1:] = close_full[1:] / close_full[:-1] - 1.0
    active_full = np.ones((n_bars, n_pairs), dtype=bool)
    b1_full, _ = purification.build_lean_exposures(close_full, pairs, active_mask=active_full)
    w_full = compute_target_weights(
        ret1_full,
        active_full,
        exposures=b1_full,
        basis="lean_k2",
        weighting="top_k_2",
        reb=12,
        lam=0.0,
        gross_cap=1.0,
        horizon_mode="mh_decay_roll_4h_12h_24h",
        min_pairs_for_top_k=8,
        low_pair_top_k=2,
        close_prices=close_full,
        pairs=pairs,
        dates=dates_idx,
        bar_minutes=240,
        epoch_anchor=None,
    )

    expr_p = tmp_path / "expr_m2.json"
    expr_p.write_text(
        json.dumps({"expressions": [{"name": "m1", "expression": "pct_change(close, 1)", "oos_ic": 0.05, "neutralized_ic": 0.05}]}),
        encoding="utf-8",
    )
    strat = ELRankPortfolioLeverageStrategy({
        "dry_run_wallet": 10000.0,
        "factor_lab_shadow": {
            "expressions_file": str(expr_p),
            "basis": "lean_k2",
            "weighting": "top_k_2",
            "rebalance_hours": 48,
            "rebalance_bars": 12,
            "stop_mode": "none",
            "edge_mode": "off",
            "score_threshold": 0.0,
            "strict_sidecar_failclosed": True,
        },
    })
    strat.timeframe = "4h"

    window_len = 300
    rebal_shifts: List[int] = []
    epoch_ns = int(pd.Timestamp("1970-01-01T00:00:00Z").value)
    step_ns = int(pd.Timedelta(hours=4).value)
    p0 = pairs[0]

    for shift in range(25):
        sl_dates = dates_idx[shift : shift + window_len]
        sub_close = close_full[shift : shift + window_len]
        sub_ret1 = np.full_like(sub_close, np.nan)
        sub_ret1[1:] = sub_close[1:] / sub_close[:-1] - 1.0
        sub_active = active_full[shift : shift + window_len]
        b1_sub, _ = purification.build_lean_exposures(sub_close, pairs, active_mask=sub_active)
        w_sub = compute_target_weights(
            sub_ret1,
            sub_active,
            exposures=b1_sub,
            basis="lean_k2",
            weighting="top_k_2",
            reb=12,
            lam=0.0,
            gross_cap=1.0,
            horizon_mode="mh_decay_roll_4h_12h_24h",
            min_pairs_for_top_k=8,
            low_pair_top_k=2,
            close_prices=sub_close,
            pairs=pairs,
            dates=sl_dates,
            bar_minutes=240,
            epoch_anchor=None,
        )
        assert np.allclose(w_sub[-1], w_full[shift + window_len - 1], atol=1e-9)

        sub_ohlcv = {p: ohlcv_by_pair[p].iloc[shift : shift + window_len].reset_index(drop=True) for p in pairs}
        strat.dp = SimpleNamespace(
            current_whitelist=lambda: [f"{p}:USDT" for p in pairs],
            ohlcv=lambda pair, tf, _d=sub_ohlcv: _d[pair.split(":")[0]],
        )
        ind = strat.populate_indicators(sub_ohlcv[p0], {"pair": f"{p0}:USDT"})
        latest_idx = shift + window_len - 1
        expected_rebal = (((int(sl_dates[-1].value) - epoch_ns) // step_ns) % 12) == 0
        assert bool(ind["rp_rebalance"].iloc[-1]) is expected_rebal
        assert float(ind["rp_target_weight"].iloc[-1]) == pytest.approx(float(w_full[latest_idx, 0]), abs=1e-9)
        if expected_rebal:
            rebal_shifts.append(shift)

    # For 2026-01-01 00:00Z + (shift + 299) * 4h, multiples of 12 are index 300 (shift=1) and 312 (shift=13)
    assert rebal_shifts == [1, 13]


def test_agent_probe_m7_low_coverage_cm1_failclosed_and_m10_lookahead_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import asdict
    from agent_market.factor_lab.tensor_kernel import TensorKernel

    assert agent_probe.MIN_ACTIVE_COVERAGE_FRAC == pytest.approx(0.85)
    rng = np.random.default_rng(707)
    n_bars, n_pairs = 1100, 8
    dates = pd.date_range("2025-09-01", periods=n_bars, freq="4h", tz="UTC")
    pairs = ["BTC/USDT"] + [f"A{i:02d}/USDT" for i in range(1, n_pairs)]
    rows = []
    for p in pairs:
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n_bars)))
        fwd1 = pd.Series(close).shift(-1).to_numpy() / close - 1.0
        fwd3 = pd.Series(close).shift(-3).to_numpy() / close - 1.0
        sig_alpha = np.nan_to_num((0.5 * fwd1 + 0.5 * fwd3) / 0.01) + rng.normal(0.0, 0.4, n_bars)
        sparse_sig = sig_alpha.copy()
        sparse_sig[::2] = np.nan  # 0.50 < 0.85
        rows.append(pd.DataFrame({
            "date": dates, "__pair__": p, "open": close, "high": close * 1.005,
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
    p_view, vcfg = agent_probe.search_view(panel, cfg)
    allowed = {"close", "open", "high", "low", "volume", "sig_alpha", "sparse_sig"}

    # m10: z(roll_mean(sig_alpha, 400)) must reject as "lookahead" BEFORE "warmup_exceeded" and without calling eval_ic
    with monkeypatch.context() as m:
        m.setattr(mining, "eval_ic", lambda *a, **k: pytest.fail("lookahead must reject before eval_ic"))
        r_m10 = agent_probe.probe_expression(
            p_view, "z(roll_mean(sig_alpha, 400))", vcfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
        )
    assert not r_m10["passes"] and r_m10["rejection_reasons"] == ["lookahead"]

    # M7: low_coverage (< 0.85) rejected on both DSL and Tensor paths
    r_dsl_cov = agent_probe.probe_expression(
        p_view, "sparse_sig", vcfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
    )
    assert not r_dsl_cov["passes"] and "low_coverage" in r_dsl_cov["rejection_reasons"]
    assert r_dsl_cov["active_coverage_frac"] < 0.85

    ctx = {
        "config": asdict(vcfg),
        "allowed_columns": sorted(allowed),
        "feature_stats": {},
        "pool": [],
        "kernel_cache_dir": str(tmp_path / "kcache"),
    }
    prober = agent_probe.Prober(ctx, panel=p_view, cfg=vcfg)
    t_sparse = [{"name": "t_sparse", "family": "flow", "expression": tensor_factor.encode(
        "def t_sparse(raw, ops):\n    return raw['sparse_sig']\n", "t_sparse", {},
    )}]
    r_ten_cov = prober.probe_tensor(t_sparse)[0]
    assert not r_ten_cov["passes"] and "low_coverage" in r_ten_cov["rejection_reasons"]
    assert r_ten_cov["active_coverage_frac"] < 0.85

    # CM1: fail-closed "pnl_gate_error" (no silent swallow) on both DSL & Tensor
    with monkeypatch.context() as m:
        def _boom(*a, **k):
            raise RuntimeError("boom_pnl")

        m.setattr(agent_probe, "_compute_damped_net_pnl_usd", _boom)
        r_dsl_err = agent_probe.probe_expression(
            p_view, "sig_alpha", vcfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
        )
        t_good = [{"name": "t_good", "family": "flow", "expression": tensor_factor.encode(
            "def t_good(raw, ops):\n    return ops.roll_mean(raw['sig_alpha'], 1)\n", "t_good", {},
        )}]
        r_ten_err = prober.probe_tensor(t_good)[0]
    assert not r_dsl_err["passes"] and "pnl_gate_error" in r_dsl_err["rejection_reasons"]
    assert not r_ten_err["passes"] and "pnl_gate_error" in r_ten_err["rejection_reasons"]

    # CM1: fail-closed "missing_open_for_pnl_gate" when len(panel) >= 24 & close present & open missing
    p_no_open = p_view.drop(columns=["open"]).copy()
    r_dsl_no_open = agent_probe.probe_expression(
        p_no_open, "sig_alpha", vcfg, allowed_columns=allowed - {"open"}, feature_stats={}, pool_ranks={},
    )
    assert not r_dsl_no_open["passes"] and "missing_open_for_pnl_gate" in r_dsl_no_open["rejection_reasons"]

    prober_no_open = agent_probe.Prober({**ctx, "allowed_columns": sorted(allowed - {"open"})}, panel=p_no_open, cfg=vcfg)
    r_ten_no_open = prober_no_open.probe_tensor(t_good)[0]
    assert not r_ten_no_open["passes"] and "missing_open_for_pnl_gate" in r_ten_no_open["rejection_reasons"]
    assert TensorKernel.cache_key(p_view, vcfg) != TensorKernel.cache_key(p_view, mining.MiningConfig(**{**asdict(vcfg), "nw_maxlags": 6}))


def test_m6_unified_strict_failclosed_and_m11_segmented_nw_cache_invalidation() -> None:
    from agent_market.factor_lab.tensor_kernel import TensorKernel

    # m6: unified and phase2 profiles default strict_sidecar_failclosed=True
    assert RiskConfig.from_profile("unified", timeframe="4h").strict_sidecar_failclosed is True
    assert RiskConfig.from_profile("phase2", timeframe="4h").strict_sidecar_failclosed is True
    assert RiskConfig.from_profile("unified", timeframe="4h", strict_sidecar_failclosed=False).strict_sidecar_failclosed is False

    # m11: xs_newey_west_tstat_segmented produces ZERO cross-gap autocovariance across [tr, val]
    # Construct two segments whose boundary values have strong opposite/same-sign spike at tr[-1] and val[0]:
    # concatenated xs_newey_west_tstat picks up cross-gap lag-1 covariance, while segmented matches NaN-gapped series.
    rng = np.random.default_rng(111)
    tr = rng.normal(0.02, 0.05, 80)
    val = rng.normal(0.02, 0.05, 80)
    tr[-6:] = [5.0, -5.0, 5.0, -5.0, 5.0, 10.0]
    val[:6] = [10.0, -5.0, 5.0, -5.0, 5.0, -5.0]
    seg_res = fitness.xs_newey_west_tstat_segmented([tr, val], maxlags=12)
    concat_res = fitness.xs_newey_west_tstat(np.concatenate([tr, val]), maxlags=12)
    gapped_res = fitness.xs_newey_west_tstat(np.concatenate([tr, np.full(12, np.nan), val]), maxlags=12)
    assert seg_res["t_stat"] == pytest.approx(gapped_res["t_stat"], rel=1e-12, abs=1e-12)
    assert seg_res["se"] == pytest.approx(gapped_res["se"], rel=1e-12, abs=1e-12)
    assert abs(seg_res["se"] - concat_res["se"]) > 1e-3

    # m11: nw_maxlags invalidates both mining_eval._eval_payload and TensorKernel.cache_key
    panel = _synthetic_wide_panel(n_bars=40, n_pairs=6, seed=19)
    cfg_12 = mining.MiningConfig(timeframe="4h", nw_maxlags=12)
    cfg_6 = mining.MiningConfig(timeframe="4h", nw_maxlags=6)
    p12 = mining_eval._eval_payload(panel, "sig", cfg_12)  # noqa: SLF001
    p6 = mining_eval._eval_payload(panel, "sig", cfg_6)  # noqa: SLF001
    assert p12["nw_maxlags"] == 12 and p6["nw_maxlags"] == 6 and p12 != p6
    assert TensorKernel.cache_key(panel, cfg_12) != TensorKernel.cache_key(panel, cfg_6)


def test_g3r2_agent_probe_coverage_and_pnl_gate_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 3 R2 targeted tests for agent_probe 3 fixes:
    1) finite 0.0 values count as valid active coverage (>= 0.85),
    2) t_cnt < 24 rejects with 'insufficient_bars_for_pnl_gate' when require_positive_damped_net=True,
    3) coverage computation exception always rejects with 'coverage_error' regardless of require_positive_damped_net.
    """
    from dataclasses import asdict

    # 1. Finite 0.0 values count as active coverage
    mat_zero = np.zeros((10, 6), dtype=np.float64)
    mask_all = np.ones((10, 6), dtype=bool)
    assert agent_probe._post_warmup_active_coverage(mat_zero, mask_all, warmup_bars=2) == pytest.approx(1.0)  # noqa: SLF001

    panel = _synthetic_wide_panel(n_bars=1100, n_pairs=8, seed=404, start="2025-09-01")
    # 90% finite 0.0 values + 10% non-zero values: eval_ic is status=="ok" and active_coverage_frac must be 1.0 (not 0.10)
    bar_codes = pd.factorize(panel["date"])[0]
    panel["zero_sig"] = np.where((bar_codes % 10) == 0, panel["sig"], 0.0)
    cfg_ok = mining.MiningConfig(
        timeframe="4h", label_period=1, eval_mode="composite", purify_mode="blend", purify_basis="lean_k2",
        train3=("2025-09-01", "2025-12-20"), val3=("2025-12-20", "2026-01-20"),
        real_test3=("2026-01-20", "2026-02-20"), val_windows=(("2025-12-20", "2026-01-20"),),
        ic_gate=0.01, sign_gate=1, no_cache=True,
    )
    p_view, vcfg = agent_probe.search_view(panel, cfg_ok)
    vcfg.require_positive_damped_net = False  # type: ignore[attr-defined]
    allowed = {"close", "open", "high", "low", "volume", "sig", "zero_sig"}

    r_zero = agent_probe.probe_expression(
        p_view, "zero_sig", vcfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
    )
    assert r_zero["status"] == "ok"
    assert r_zero["active_coverage_frac"] == pytest.approx(1.0)
    assert "low_coverage" not in r_zero["rejection_reasons"]

    ctx_zero = {
        "config": asdict(vcfg),
        "allowed_columns": sorted(allowed),
        "feature_stats": {},
        "pool": [],
        "kernel_cache_dir": str(tmp_path / "kcache_zero"),
    }
    prober_zero = agent_probe.Prober(ctx_zero, panel=p_view, cfg=vcfg)
    t_zero_expr = [{"name": "t_z", "family": "flow", "expression": tensor_factor.encode(
        "def t_z(raw, ops):\n    return raw['zero_sig']\n", "t_z", {},
    )}]
    r_zero_ten = prober_zero.probe_tensor(t_zero_expr)[0]
    assert r_zero_ten["status"] == "ok"
    assert r_zero_ten["active_coverage_frac"] == pytest.approx(1.0)
    assert "low_coverage" not in r_zero_ten["rejection_reasons"]

    # gate_metrics maps None active_coverage_frac -> NaN -> rejects as 'low_coverage'
    gm_out = {"expression": "zero_sig", "warmup_bars": 0}
    agent_probe.gate_metrics(
        gm_out, p_view, vcfg,
        {"status": "ok", "oos_ic": 0.1, "train_ic": 0.1, "sign_agree": 5, "fitness": 1.0,
         "active_coverage_frac": None, "oos_series": [0.1, 0.1]},
        {},
    )
    assert not gm_out["passes"] and "low_coverage" in gm_out["rejection_reasons"]

    # 2. t_cnt < 24 -> 'insufficient_bars_for_pnl_gate' when require_positive_damped_net=True (DSL & Tensor)
    from agent_market.factor_lab.tensor_kernel import TensorKernel

    short_panel = _synthetic_wide_panel(n_bars=20, n_pairs=6, seed=405)
    cfg_short = mining.MiningConfig(
        timeframe="4h", label_period=1, eval_mode="composite", purify_mode="blend", purify_basis="lean_k2",
        train3=("2026-01-01", "2026-01-03"), val3=("2026-01-03", "2026-01-04"),
        real_test3=("2026-01-04", "2026-01-05"), val_windows=(("2026-01-03", "2026-01-04"),),
        ic_gate=0.01, sign_gate=1, no_cache=True,
    )
    ok_metrics = {
        "status": "ok", "oos_ic": 0.05, "train_ic": 0.05, "sign_agree": 5, "fitness": 1.0,
        "oos_series": [0.05] * 5, "kernel_path": "unit", "max_corr_to_pool": 0.0, "collision_expression": "",
    }
    t_sig_expr = [{"name": "t_s", "family": "flow", "expression": tensor_factor.encode(
        "def t_s(raw, ops):\n    return ops.roll_mean(raw['sig'], 1)\n", "t_s", {},
    )}]
    with monkeypatch.context() as m:
        m.setattr(mining, "eval_ic", lambda *a, **k: dict(ok_metrics))
        m.setattr(TensorKernel, "score", lambda self, mats, exprs, *a, **kw: [dict(ok_metrics) for _ in exprs])
        r_short_dsl = agent_probe.probe_expression(
            short_panel, "sig", cfg_short, allowed_columns={"close", "open", "high", "low", "volume", "sig"},
            feature_stats={}, pool_ranks={},
        )
        ctx_short = {
            "config": asdict(cfg_short),
            "allowed_columns": ["close", "high", "low", "open", "sig", "volume"],
            "feature_stats": {},
            "pool": [],
            "kernel_cache_dir": str(tmp_path / "kcache_short"),
        }
        prober_short = agent_probe.Prober(ctx_short, panel=short_panel, cfg=cfg_short)
        r_short_ten = prober_short.probe_tensor(t_sig_expr)[0]
    assert not r_short_dsl["passes"] and "insufficient_bars_for_pnl_gate" in r_short_dsl["rejection_reasons"]
    assert not r_short_ten["passes"] and "insufficient_bars_for_pnl_gate" in r_short_ten["rejection_reasons"]

    # 3. Coverage error always rejects with 'coverage_error' regardless of require_positive_damped_net
    ctx_ok = {
        "config": asdict(vcfg),
        "allowed_columns": sorted(allowed),
        "feature_stats": {},
        "pool": [],
        "kernel_cache_dir": str(tmp_path / "kcache_cov_err"),
    }
    prober_ok = agent_probe.Prober(ctx_ok, panel=p_view, cfg=vcfg)
    with monkeypatch.context() as m:
        def _cov_boom(*a, **k):
            raise RuntimeError("boom_cov")

        m.setattr(agent_probe, "_post_warmup_active_coverage", _cov_boom)
        r_cov_dsl = agent_probe.probe_expression(
            p_view, "sig", vcfg, allowed_columns=allowed, feature_stats={}, pool_ranks={},
        )
        r_cov_ten = prober_ok.probe_tensor(t_sig_expr)[0]
    assert not r_cov_dsl["passes"] and "coverage_error" in r_cov_dsl["rejection_reasons"]
    assert not r_cov_ten["passes"] and "coverage_error" in r_cov_ten["rejection_reasons"]


def test_g3r2_m5_m6_and_strict_timeframe_validation() -> None:
    """Gate 3 R2 targeted tests for m5 (daily_halt disabled on unified/phase2),
    m6 (RiskConfig().strict_sidecar_failclosed is True), and empty/unknown timeframe raising ValueError."""
    from agent_market.factor_lab import fmz_gate_strategy
    from agent_market.factor_lab.rank_portfolio_models import AccountRiskController
    from agent_market.factor_lab.rank_portfolio_signals import _warmup_start_for_rank_signals

    # m6: bare RiskConfig() defaults strict_sidecar_failclosed=True and rebalance_anchor="utc_epoch"
    bare = RiskConfig()
    assert bare.strict_sidecar_failclosed is True
    assert bare.rebalance_anchor == "utc_epoch"

    # m5: unified & phase2 profiles disable daily_halt in AccountRiskController & fmz_gate_strategy.Controller
    d0 = pd.Timestamp("2026-01-01T00:00:00Z")
    d1 = pd.Timestamp("2026-01-01T04:00:00Z")
    for prof in ("unified", "phase2"):
        cfg_p = RiskConfig.from_profile(prof, timeframe="4h")
        assert cfg_p.daily_loss_limit == pytest.approx(1.0)
        ctrl = AccountRiskController(cfg_p)
        ctrl.update(d0, 1.0)
        st = ctrl.update(d1, 0.92)  # -8% intraday loss (> 6% old limit, < 12% weekly) -> NO daily_halt under unified/phase2
        assert st.allow_new_entries is True and st.mode == "normal"

    # Minor #2: RiskConfig.daily_loss_limit default is 1.0, so aggressive profile also disables daily_halt by default
    cfg_agg = RiskConfig.from_profile("aggressive", timeframe="4h")
    assert cfg_agg.daily_loss_limit == pytest.approx(1.0)
    ctrl_agg = AccountRiskController(cfg_agg)
    ctrl_agg.update(d0, 1.0)
    st_agg = ctrl_agg.update(d1, 0.93)  # -7% single-day drawdown -> NO daily_halt by default
    assert st_agg.allow_new_entries is True and st_agg.mode == "normal"

    # Explicit daily_loss_limit < 1.0 on non-unified profile retains daily_halt when opted in
    cfg_agg_halt = RiskConfig.from_profile("aggressive", timeframe="4h")
    cfg_agg_halt.daily_loss_limit = 0.06
    ctrl_agg_halt = AccountRiskController(cfg_agg_halt)
    ctrl_agg_halt.update(d0, 1.0)
    st_agg_halt = ctrl_agg_halt.update(d1, 0.92)  # -8% >= 6% explicit daily_loss_limit
    assert st_agg_halt.allow_new_entries is False and st_agg_halt.mode == "daily_halt"

    # fmz_gate_strategy.Controller disables daily_halt when daily_loss >= 1.0
    fmz_ctrl_uni = fmz_gate_strategy.Controller(1.0, 0.99, 0.99)
    fmz_ctrl_uni.update(int(d0.timestamp() * 1000), 1.0)
    assert fmz_ctrl_uni.update(int(d1.timestamp() * 1000), 0.85) == ("normal", None)
    fmz_ctrl_agg = fmz_gate_strategy.Controller(0.06, 0.99, 0.99)
    fmz_ctrl_agg.update(int(d0.timestamp() * 1000), 1.0)
    assert fmz_ctrl_agg.update(int(d1.timestamp() * 1000), 0.90) == ("daily_halt", 0.0)

    # Empty / None / unknown timeframe raises ValueError in rank_portfolio_signals
    panel = _synthetic_wide_panel(n_bars=12, n_pairs=4, seed=406)
    sf = pd.DataFrame({
        "date": panel["date"], "__pair__": panel["__pair__"], "rp_score": panel["sig"], "rp_score_z": panel["sig"],
    })
    vf = panel[["date", "__pair__", "open", "high", "low", "close", "volume"]].copy()
    for bad_tf in ("", "   ", None, "99m"):
        bad_cfg = RiskConfig(timeframe=bad_tf)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            _warmup_start_for_rank_signals("2026-01-01", bad_cfg)
        with pytest.raises(ValueError):
            build_rank_signals(sf, vf, bad_cfg)
        # Also verify _build_rank_signals_unified directly
        from agent_market.factor_lab.rank_portfolio_signals import _build_rank_signals_unified
        with pytest.raises(ValueError):
            _build_rank_signals_unified(sf, vf, bad_cfg)
