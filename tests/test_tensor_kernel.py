from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent_market.factor_lab import mining
from agent_market.factor_lab import tensor_factor as tf
from agent_market.factor_lab import tensor_kernel as tk
from agent_market.factor_lab.mining_state import MiningConfig

TOL = 1e-9
SKIP_KEYS = {"cache_key", "cache_hit", "factor_cache_key", "factor_cache_hit"}
REAL_DIR = Path(__file__).resolve().parents[1] / "artifacts/factor_lab/mining/opus16_4h_2yr_20261130/workflow"


def _panel(n_pairs: int = 12, n: int = 1500, seed: int = 3, ragged: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    frames = []
    for j, pair in enumerate(["BTC/USDT"] + [f"P{i}/USDT" for i in range(n_pairs - 1)]):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
        vol = rng.lognormal(10, 1, n)
        f = pd.DataFrame({
            "date": dates, "__pair__": pair, "close": close, "volume": vol,
            "funding_rate": np.where(rng.random(n) < 0.05, np.nan, rng.normal(0, 1e-4, n)),
            "atr_norm_14": np.abs(rng.normal(0.02, 0.005, n)), "realized_vol_24": np.abs(rng.normal(0.5, 0.1, n)),
            "open_interest_chg": rng.normal(0, 1, n), "pair_beta": rng.normal(1, 0.2, n),
            "dollar_volume": vol * close, "amihud_24": np.abs(rng.normal(0, 1e-6, n)),
            "mtf_trend_1d": rng.normal(0, 1, n), "micro_imb": np.round(rng.normal(0, 1, n), 1),
            "feat_a": rng.normal(0, 1, n),
        })
        f["__fwd_ret__"] = np.r_[close[6:] / close[:-6] - 1, [np.nan] * 6] + 0.002 * f["feat_a"].to_numpy()
        if ragged and j == 3:
            f = f.drop(f.index[rng.choice(n, 60, replace=False)])
        if ragged and j == 5:
            f = f.iloc[:450]
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def _cfg(**kw) -> MiningConfig:
    base = dict(
        eval_mode="composite", purify_mode="neutralized", no_cache=True, cache_dir="",
        train3=("2024-01-01", "2024-04-10"), val3=("2024-04-10", "2024-09-01"),
        val_windows=(("2024-04-10", "2024-05-28"), ("2024-05-28", "2024-07-15"), ("2024-07-15", "2024-09-01")),
        sign_gate=5, purify_exposures="market,pair,volatility,liquidity,funding,mtf,micro",
    )
    base.update(kw)
    return MiningConfig(**base)


BODIES = [
    'ops.ts_z(raw["feat_a"], 5)',
    'ops.xs_rank(ops.pct_change(raw["close"], 6))',
    'np.sign(ops.diff(raw["close"], 1))',  # heavy ties
    'np.where(raw["volume"] > 0, 1.0, 1.0)',  # constant: every IC falls back to 0
    'raw["micro_imb"]',  # discrete values: ties survive cleaning
    'ops.btc_lead_resid(ops.pct_change(raw["close"], 1), raw["btc_idx"], 30)',
]


def _candidates(panel: pd.DataFrame, bodies, params=None):
    exprs = [tf.encode(f"def f(raw, ops, **p):\n    return {b}\n", "f", params or {}) for b in bodies]
    raw, _, _ = tf.panel_to_raw(panel)
    mats = []
    for e in exprs:
        spec = tf.tensor_record(e)
        mats.append(tf.compile_function(spec["source"], "f")(raw, tf.OPS, **spec["params"]))
    return exprs, mats


def _worst_diffs(ref: dict, got: dict) -> dict:
    out = {}
    for key, rv in ref.items():
        if key in SKIP_KEYS:
            continue
        assert key in got, key
        gv = got[key]
        if isinstance(rv, (dict, str, bool)) or rv is None or (isinstance(rv, list) and (not rv or isinstance(rv[0], str))):
            assert rv == gv, key
            out[key] = 0.0
        elif isinstance(rv, (list, np.ndarray)):
            a, b = np.asarray(rv, float), np.asarray(gv, float)
            assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)), key
            out[key] = float(np.nanmax(np.abs(a - b))) if a.size and not np.isnan(a).all() else 0.0
        else:
            out[key] = 0.0 if np.isnan(rv) and np.isnan(gv) else abs(float(rv) - float(gv))
    return out


def _assert_equivalent(panel, cfg, exprs, mats, kernel=None):
    kernel = kernel or tk.TensorKernel(panel, cfg)
    assert kernel.reason == ""
    got = kernel.score(mats, exprs)
    for expr, g in zip(exprs, got):
        assert g["kernel_path"] == "kernel"
        diffs = _worst_diffs(mining.eval_ic(panel, expr, cfg, return_oos_series=True), g)
        assert max(diffs.values()) < TOL, {k: v for k, v in diffs.items() if v >= TOL}
    return got


def test_kernel_matches_reference_on_synthetic_panel() -> None:
    panel = _panel()
    exprs, mats = _candidates(panel, BODIES)
    got = _assert_equivalent(panel, _cfg(), exprs, mats)
    assert got[3]["active_frac"] == 1.0 and 0.0 < got[2]["active_frac"] < 1.0
    assert all("max_corr_to_pool" in g for g in got)


@pytest.mark.parametrize("cfg_kw", [{"purify_mode": "blend"}, {"alpha_objective": "pure_residual"}],
                         ids=["blend", "pure_residual"])
def test_kernel_matches_reference_in_other_purify_modes(cfg_kw) -> None:
    panel = _panel(ragged=False, seed=9)
    exprs, mats = _candidates(panel, [BODIES[1], BODIES[2], BODIES[4]])
    _assert_equivalent(panel, _cfg(**cfg_kw), exprs, mats)


def test_kernel_cache_roundtrip_and_pool_collision(tmp_path) -> None:
    panel, cfg = _panel(), _cfg()
    exprs, mats = _candidates(panel, BODIES[:2])
    cold = tk.TensorKernel.load(panel, cfg, tmp_path)
    warm = tk.TensorKernel.load(panel, cfg, tmp_path)
    assert cold.timings["cache_hit"] == 0.0 and warm.timings["cache_hit"] == 1.0
    a, b = cold.score(mats, exprs), warm.score(mats, exprs)
    for x, y in zip(a, b):
        assert max(_worst_diffs(x, y).values()) == 0.0
    pool = {"pooled": pd.Series(a[0]["oos_series"]).rank().to_numpy()}
    again = warm.score(mats[:1], exprs[:1], pool_ranks=pool)[0]
    assert again["max_corr_to_pool"] == pytest.approx(1.0) and again["collision_expression"] == "pooled"


def test_unsupported_config_uses_reference_path() -> None:
    panel, cfg = _panel(n_pairs=4, n=900, ragged=False), _cfg(purify_mode="clean", sign_gate=2)
    exprs, mats = _candidates(panel, BODIES[:1])
    kernel = tk.TensorKernel(panel, cfg)
    assert kernel.reason
    got = kernel.score(mats, exprs)[0]
    assert got["kernel_path"] == "reference"
    assert max(_worst_diffs(mining.eval_ic(panel, exprs[0], cfg, return_oos_series=True), got).values()) == 0.0


@pytest.mark.skipif(not (REAL_DIR / "pre_holdout_panel.feather").exists(), reason="saved pre-holdout panel not present")
def test_kernel_matches_reference_on_saved_pre_holdout_panel() -> None:
    from agent_market.factor_lab.agent_probe import config_from_dict, load_panel

    cfg = config_from_dict(json.loads((REAL_DIR / "prepare.json").read_text())["config"])
    panel = load_panel(REAL_DIR / "pre_holdout_panel.feather")
    exprs, mats = _candidates(panel, [
        'ops.xs_rank(-ops.roll_std(ops.pct_change(raw["close"], 1), p["w"]))',
        'np.sign(ops.diff(raw["funding_rate"], p["w"]))',
    ], {"w": 24})
    kernel = tk.TensorKernel(panel, cfg)
    assert len(kernel.cols) == 62
    _assert_equivalent(panel, cfg, exprs, mats, kernel)
