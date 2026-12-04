from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from agent_market.factor_lab import mining, purification
from agent_market.freqai.llm_miner_v2 import FactorExample, build_generation_prompt_v2, build_system_prompt


def _panel(
    n_dates: int = 80,
    pairs: tuple[str, ...] = ("A/USDT", "BTC/USDT", "C/USDT", "D/USDT", "E/USDT"),
) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n_dates, freq="1h", tz="UTC")
    rng = np.random.default_rng(123)
    t_idx = np.arange(n_dates, dtype=np.float64)
    r_btc = rng.normal(0.0, 0.01, n_dates)
    close_cols = []
    pair_loads = []
    for i, pair in enumerate(pairs):
        load = 1.0 if pair == "BTC/USDT" else float(i - 2) * 0.6
        pair_loads.append(load)
        r_pair = r_btc if pair == "BTC/USDT" else load * r_btc + rng.normal(0.0, 0.002, n_dates)
        close_cols.append(100.0 * (1.0 + 0.05 * i) * np.exp(np.cumsum(r_pair)))
    close_grid = np.column_stack(close_cols)
    beta1_std, _ = purification.build_lean_exposures(close_grid, pairs)
    shock = 0.5 * np.sin(t_idx / 5.0)
    rows = []
    for t, date in enumerate(dates):
        has_beta = bool(np.any(np.abs(beta1_std[t, :, 0]) > 1e-12))
        for j, pair in enumerate(pairs):
            alpha = float(rng.normal(0.0, 0.3))
            base_exp = float(beta1_std[t, j, 0]) if has_beta else float(pair_loads[j])
            exposure = float(base_exp + shock[t])
            rows.append(
                {
                    "date": date,
                    "__pair__": pair,
                    "close": float(close_grid[t, j]),
                    "volume": 1000.0 + 10.0 * pair_loads[j],
                    "pair_beta_72_btc": exposure,
                    "alpha": alpha,
                    "__fwd_ret__": alpha,
                }
            )
    return pd.DataFrame(rows)


def test_winsor_zscore_neutralize_removes_linear_exposure() -> None:
    panel = _panel(n_dates=80)
    raw = panel["pair_beta_72_btc"].copy()
    raw.iloc[200] = 10_000.0

    clipped = purification.winsorize_cross_section(panel, raw, "mad")
    assert float(clipped.iloc[200]) < 10_000.0

    z = purification.standardize_cross_section(panel, clipped, "zscore")
    grouped = z.groupby(panel["date"])
    assert abs(float(grouped.mean().abs().max())) < 1e-9
    assert abs(float(grouped.std(ddof=0).dropna().median()) - 1.0) < 1e-6

    assert purification.PurifyConfig().basis == "lean_k2"
    cfg = purification.PurifyConfig(
        mode="neutralized",
        basis="lean_k2",
        winsor="none",
        standardize="zscore",
        neutralize="ridge",
        ridge_alpha=1e-6,
    )
    warm = panel.loc[panel["date"] >= pd.Timestamp("2025-01-02 04:00", tz="UTC")].copy()
    pur = purification.apply_purification(panel, panel["pair_beta_72_btc"], cfg)
    assert pur.diagnostics["exposure_count"] == 1
    assert float(pur.neutralized.loc[warm.index].abs().mean()) < 1e-3
    assert purification.residual_exposure_r2(warm, pur.clean.loc[warm.index], pur.neutralized.loc[warm.index]) > 0.999

    pur_off = purification.apply_purification(panel, panel["pair_beta_72_btc"], purification.PurifyConfig(mode="off"))
    assert pur_off.diagnostics["purify_mode"] == "off"
    assert pur_off.diagnostics["exposure_count"] == 0


def test_lean_k2_degraded_fallback_diagnostics_when_close_missing_or_lt3_pairs() -> None:
    panel = _panel()
    no_close = panel.drop(columns=["close"]).copy()
    pur_missing = purification.apply_purification(
        no_close, no_close["alpha"], purification.PurifyConfig(mode="neutralized", basis="lean_k2"),
    )
    assert pur_missing.diagnostics["purify_basis"] == "degraded_cross_section:missing_close"
    assert pur_missing.diagnostics["purify_basis_requested"] == "lean_k2"
    assert pur_missing.diagnostics["purify_degraded"] is True
    assert pur_missing.diagnostics["purify_fallback_reason"] == "missing_close"

    two_pairs = panel.loc[panel["__pair__"].isin(["A/USDT", "BTC/USDT"])].copy()
    pur_lt3 = purification.apply_purification(
        two_pairs, two_pairs["alpha"], purification.PurifyConfig(mode="neutralized", basis="lean_k2"),
    )
    assert pur_lt3.diagnostics["purify_basis"] == "degraded_cross_section:lt_3_pairs"
    assert pur_lt3.diagnostics["purify_basis_requested"] == "lean_k2"
    assert pur_lt3.diagnostics["purify_degraded"] is True
    assert pur_lt3.diagnostics["purify_fallback_reason"] == "lt_3_pairs"


def test_neutralized_ic_preserves_independent_alpha_component() -> None:
    panel = _panel(n_dates=720)
    panel["factor"] = panel["pair_beta_72_btc"] + panel["alpha"]
    cfg = mining.MiningConfig(
        train3=("2025-01-01", "2025-01-16"),
        val3=("2025-01-16", "2025-01-31"),
        val_windows=(("2025-01-16", "2025-01-31"),),
        eval_mode="composite",
        ic_gate=0.01,
        sign_gate=1,
        purify_mode="blend",
        purify_neutralize="ridge",
    )

    metrics = mining.eval_ic(panel, "factor", cfg)

    assert metrics["status"] == "ok"
    assert "raw_ic" in metrics
    assert "clean_ic" in metrics
    assert "neutralized_ic" in metrics
    assert metrics["residual_ic_ratio"] > 0.05
    assert metrics["exposure_count"] == 1


def test_cached_and_uncached_purification_metrics_match(tmp_path) -> None:
    panel = _panel(n_dates=720)
    panel["factor"] = panel["pair_beta_72_btc"] + panel["alpha"]
    common = dict(
        train3=("2025-01-01", "2025-01-16"),
        val3=("2025-01-16", "2025-01-31"),
        val_windows=(("2025-01-16", "2025-01-31"),),
        eval_mode="composite",
        ic_gate=0.01,
        sign_gate=1,
        purify_mode="blend",
        purify_neutralize="ridge",
    )
    uncached = mining.eval_ic(panel, "factor", mining.MiningConfig(**common, no_cache=True))
    cached = mining.eval_ic(panel, "factor", mining.MiningConfig(**common, cache_dir=str(tmp_path / "cache")))

    assert cached["status"] == uncached["status"] == "ok"
    for key in ("raw_ic", "clean_ic", "neutralized_ic", "residual_ic_ratio", "exposure_r2"):
        assert np.isclose(float(cached[key]), float(uncached[key]), atol=1e-12)


def test_cached_eval_hit_skips_recompute(tmp_path, monkeypatch) -> None:
    panel = _panel(n_dates=20)
    cfg = mining.MiningConfig(cache_dir=str(tmp_path / "cache"))
    calls = {"n": 0}

    def fake_eval(_big, _expr, _cfg, _return_oos_series):  # noqa: ANN001
        calls["n"] += 1
        return {
            "status": "ok",
            "train_ic": 0.1,
            "oos_ic": 0.2,
            "sign_agree": 3,
            "n_pairs": 5,
            "combined": 0.06,
            "fitness": 0.06,
            "passes": True,
            "eval_mode": "composite",
        }

    monkeypatch.setattr(mining, "_eval_composite", fake_eval)
    first = mining.eval_ic(panel, "alpha", cfg)
    second = mining.eval_ic(panel, "alpha", cfg)

    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert calls["n"] == 1

    with pytest.raises(ValueError, match="unsupported eval_mode"):
        mining.eval_ic(panel, "alpha", mining.MiningConfig(eval_mode="legacy", cache_dir=str(tmp_path / "cache")))


def test_error_eval_is_never_served_from_cache(tmp_path, monkeypatch) -> None:
    panel = _panel(n_dates=20)
    cfg = mining.MiningConfig(cache_dir=str(tmp_path / "cache"))
    calls = {"n": 0}

    def flaky_eval(_big, _expr, _cfg, _return_oos_series):  # noqa: ANN001
        calls["n"] += 1
        if calls["n"] == 1:
            raise MemoryError("transient")
        return {"status": "ok", "train_ic": 0.1, "oos_ic": 0.2, "sign_agree": 3, "passes": True}

    monkeypatch.setattr(mining, "_eval_composite", flaky_eval)
    failed = mining.eval_ic(panel, "alpha", cfg)
    assert failed["status"] == "error"
    entry = mining._cache_for_cfg(cfg).root / "eval" / f"{failed['cache_key']}.json"
    assert not entry.exists()  # the failure was not saved

    # an entry left by a run that still cached failures is a miss, not a hit
    entry.write_text(json.dumps({"metrics": {"status": "error", "error": "transient"}}), encoding="utf-8")
    retried = mining.eval_ic(panel, "alpha", cfg)
    assert (retried["status"], retried["cache_hit"], calls["n"]) == ("ok", False, 2)
    assert mining.eval_ic(panel, "alpha", cfg)["cache_hit"] is True and calls["n"] == 2


def test_panel_and_exposure_cache_keys_invalidate(tmp_path, monkeypatch) -> None:
    dates = pd.date_range("2025-01-01", periods=80, freq="1h", tz="UTC")
    for pair, close in {
        "BTC_USDT": np.linspace(100.0, 110.0, len(dates)),
        "ETH_USDT": np.linspace(200.0, 230.0, len(dates)),
        "SOL_USDT": np.linspace(50.0, 65.0, len(dates)),
    }.items():
        pd.DataFrame(
            {
                "date": dates,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 1000.0,
            }
        ).to_feather(tmp_path / f"{pair}-1h.feather")
    feat_file = tmp_path / "freqai_features_real.json"
    feat_file.write_text(json.dumps({"features": []}), encoding="utf-8")
    monkeypatch.setattr(mining, "FEATURE_FILE", feat_file)
    monkeypatch.setattr(mining, "apply_configured_features", lambda df, _cfg: df)

    cache_dir = tmp_path / "cache"
    big_a, _ = mining.build_big(
        timeframe="1h",
        label_bars=3,
        label_mode="forward_return",
        data_dir=tmp_path,
        pairs="auto",
        cache_dir=cache_dir,
    )
    big_b, _ = mining.build_big(
        timeframe="1h",
        label_bars=3,
        label_mode="pair_spread_btc",
        pair_reference="BTC/USDT",
        data_dir=tmp_path,
        pairs="auto",
        cache_dir=cache_dir,
    )
    feat_file.write_text(json.dumps({"features": [{"name": "noop"}]}), encoding="utf-8")
    big_c, _ = mining.build_big(
        timeframe="1h",
        label_bars=3,
        label_mode="forward_return",
        data_dir=tmp_path,
        pairs="auto",
        cache_dir=cache_dir,
    )

    assert big_a.attrs["factor_lab_panel_key"] != big_b.attrs["factor_lab_panel_key"]
    assert big_a.attrs["factor_lab_panel_key"] != big_c.attrs["factor_lab_panel_key"]

    ver_k2 = mining.factor_versions(
        big_a, "close", mining.MiningConfig(purify_mode="neutralized", purify_basis="lean_k2", cache_dir=str(cache_dir)),
    )
    ver_k3 = mining.factor_versions(
        big_a, "close", mining.MiningConfig(purify_mode="neutralized", purify_basis="lean_k3", cache_dir=str(cache_dir)),
    )
    assert ver_k2["cache_key"] != ver_k3["cache_key"]


def test_pure_residual_rejects_exposure_only_factor() -> None:
    panel = _panel(n_dates=720)
    panel["__fwd_ret__"] = panel["pair_beta_72_btc"]
    panel["exp_only"] = panel["pair_beta_72_btc"] + np.random.default_rng(7).normal(0.0, 0.02, len(panel))
    cfg = mining.MiningConfig(
        train3=("2025-01-01", "2025-01-16"),
        val3=("2025-01-16", "2025-01-31"),
        val_windows=(("2025-01-16", "2025-01-31"),),
        eval_mode="composite",
        purify_mode="neutralized",
        purify_neutralize="ridge",
        alpha_objective="pure_residual",
    )

    metrics = mining.eval_ic(panel, "exp_only", cfg)

    assert not metrics.get("passes")
    assert abs(float(metrics.get("raw_ic", 0.0))) > 0.5
    assert abs(float(metrics.get("neutralized_ic", 0.0))) < 0.008


def test_pure_residual_accepts_exposure_plus_independent_alpha() -> None:
    pairs = ("BTC/USDT",) + tuple(f"P{i}/USDT" for i in range(1, 10))
    panel = _panel(n_dates=720, pairs=pairs)
    panel["factor"] = 0.1 * panel["pair_beta_72_btc"] + panel["alpha"]
    cfg = mining.MiningConfig(
        train3=("2025-01-01", "2025-01-16"),
        val3=("2025-01-16", "2025-01-31"),
        val_windows=(("2025-01-16", "2025-01-31"),),
        eval_mode="composite",
        purify_mode="neutralized",
        purify_neutralize="ridge",
        alpha_objective="pure_residual",
    )

    metrics = mining.eval_ic(panel, "factor", cfg)

    assert metrics["status"] == "ok"
    assert metrics["passes"]
    assert abs(metrics["neutralized_ic"]) >= 0.008
    assert metrics["residual_ic_ratio"] >= 0.15
    assert metrics["exposure_r2"] <= 0.90
    assert metrics["combined"] == metrics["fitness"]


def test_pure_residual_gate_rejects_high_exposure_and_low_residual_ratio() -> None:
    cfg = mining.MiningConfig(alpha_objective="pure_residual")
    low_ratio = {
        "status": "ok",
        "neutralized_ic": 0.02,
        "sign_agree": 10,
        "n_pairs": 10,
        "cost_mult": 1.0,
        "residual_ic_ratio": 0.05,
        "exposure_r2": 0.1,
        "max_exposure_corr": 0.1,
    }
    high_exposure = dict(low_ratio, residual_ic_ratio=0.4, exposure_r2=0.95)

    low_ratio_scored = mining._apply_pure_residual_objective(low_ratio, cfg)  # noqa: SLF001
    high_exposure_scored = mining._apply_pure_residual_objective(high_exposure, cfg)  # noqa: SLF001

    assert not low_ratio_scored["passes"]
    assert "low_residual_ratio" in low_ratio_scored["reject_reasons"]
    assert not high_exposure_scored["passes"]
    assert "high_exposure_r2" in high_exposure_scored["reject_reasons"]


def test_residual_alpha_prompt_profile_includes_purity_feedback() -> None:
    sys_prompt = build_system_prompt(prompt_profile="residual_alpha_v2")
    prompt = build_generation_prompt_v2(
        feature_glossary="alpha\npair_beta_72_btc\nfunding_z_200",
        functions_doc="z(x), ifelse(cond, a, b)",
        success_examples=[
            FactorExample(
                name="pure_1",
                expression="z(alpha)",
                category="micro",
                abs_ic=0.02,
                oos_ic=0.02,
                raw_ic=0.03,
                clean_ic=0.025,
                neutralized_ic=0.018,
                residual_ic_ratio=0.72,
                exposure_r2=0.12,
                max_exposure_corr=0.21,
            )
        ],
        avoid_examples=[],
        failure_patterns=[],
        round_idx=3,
        request_count=2,
        label_period=12,
        prompt_profile="residual_alpha_v2",
        rejection_summary={
            "counts": {"low_neutralized_ic": 4, "high_exposure_r2": 2},
            "recent": [{"reason": "high_exposure_r2", "expression": "pair_beta_72_btc"}],
        },
    )

    assert "neutralized_ic" in sys_prompt
    assert "neutralized_ic=+0.0180" in prompt
    assert "residual_ic_ratio=0.72" in prompt
    assert "exposure_r2=0.12" in prompt
    assert "orthogonality_claim" in prompt
    assert "Recent rejection summary" in prompt
    assert "pair_beta_*" in prompt


def test_pure_residual_checkpoint_saves_gates_and_rejection_summary(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(mining, "LAB_STATE", tmp_path)
    cfg = mining.MiningConfig(
        alpha_objective="pure_residual",
        cache_dir=str(tmp_path / "cache"),
    )
    summary = mining._new_rejection_summary()  # noqa: SLF001
    loop_counts = {reason: 0 for reason in mining.REJECTION_REASON_ORDER}
    mining._record_rejection(  # noqa: SLF001
        summary,
        loop_counts,
        "low_neutralized_ic",
        expression="pair_beta_72_btc",
    )

    mining.save_state("unit", 1, [], set(), cfg, rejection_summary=summary)

    payload = json.loads((tmp_path / "mining" / "unit" / "latest.json").read_text(encoding="utf-8"))
    assert payload["alpha_objective"] == "pure_residual"
    assert payload["pure_residual_gates"]["min_abs_neutralized_ic"] == 0.008
    assert payload["cache_stats"]["enabled"] is True
    assert payload["rejection_summary"]["total"]["low_neutralized_ic"] == 1
