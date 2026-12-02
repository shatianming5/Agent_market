from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agent_market.factor_lab import tensor_factor as tf
from agent_market.freqai.expression_engine import safe_eval_expression

PAIRS = ["ADA/USDT:USDT", "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT", "DOGE/USDT:USDT"]


def _panel(n_dates: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="4h", tz="UTC")
    frames = []
    for pair in PAIRS:
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, n_dates)))
        funding = rng.normal(0, 1e-4, n_dates)
        funding[rng.random(n_dates) < 0.05] = np.nan
        frames.append(pd.DataFrame({
            "date": dates, "__pair__": pair, "close": close, "volume": rng.lognormal(10, 1, n_dates),
            "funding_rate": funding, "__fwd_ret__": rng.normal(0, 0.01, n_dates),
        }))
    return pd.concat(frames, ignore_index=True)


def _tensor(body: str, name: str = "f", params: dict | None = None) -> str:
    return tf.encode(f"def {name}(raw, ops, **p):\n    return {body}\n", name, params or {})


@pytest.mark.parametrize("dsl, body", [
    ("roll_mean(close, 20)", 'ops.roll_mean(raw["close"], 20)'),
    ("roll_std(pct_change(close, 1), 30)", 'ops.roll_std(ops.pct_change(raw["close"], 1), 30)'),
    ("rolling_sum(volume, 12)", 'ops.roll_sum(raw["volume"], 12)'),
    ("rolling_max(close, 15) - rolling_min(close, 15)", 'ops.roll_max(raw["close"], 15) - ops.roll_min(raw["close"], 15)'),
    ("ema(close, 24)", 'ops.ewm(raw["close"], 24)'),
    ("decay_linear(funding_rate, 6)", 'ops.decay_linear(raw["funding_rate"], 6)'),
    ("ts_z(volume, 40)", 'ops.ts_z(raw["volume"], 40)'),
    ("robust_z(funding_rate, 25)", 'ops.robust_z(raw["funding_rate"], 25)'),
    ("diff(shift(close, 3), 2)", 'ops.diff(ops.shift(raw["close"], 3), 2)'),
])
def test_time_ops_match_dsl(dsl: str, body: str) -> None:
    panel = _panel()
    expected = tf.factor_values(panel, dsl)
    got = tf.factor_values(panel, _tensor(body))
    np.testing.assert_array_equal(np.isnan(expected), np.isnan(got))
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=1e-10, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("xs_dsl, inner_dsl, body", [
    ("rank_xs(m)", "pct_change(close, 6)", 'ops.xs_rank(ops.pct_change(raw["close"], 6))'),
    ("zscore_xs(m)", "funding_rate", 'ops.xs_zscore(raw["funding_rate"])'),
])
def test_cross_section_ops_match_dsl_on_whole_panel(xs_dsl: str, inner_dsl: str, body: str) -> None:
    panel = _panel()
    inner = tf.factor_values(panel, inner_dsl)  # time ops stay inside a pair, the xs op spans the date
    expected = safe_eval_expression(xs_dsl, pd.DataFrame({"date": panel["date"], "m": inner}))
    got = tf.factor_values(panel, _tensor(body))
    np.testing.assert_allclose(got.to_numpy(), np.asarray(expected, dtype=float), rtol=1e-10, atol=1e-12, equal_nan=True)


def test_raw_is_read_only_and_hides_label_columns() -> None:
    raw, _, _ = tf.panel_to_raw(_panel())
    assert "__fwd_ret__" not in raw and "__pair__" not in raw
    assert raw["btc_idx"] == raw["pairs"].index("BTC/USDT:USDT") and raw["eth_idx"] is not None
    with pytest.raises(ValueError):
        raw["close"][0, 0] = 1.0
    with pytest.raises(TypeError):
        raw["close"] = None  # type: ignore[index]
    with pytest.raises(ValueError):
        tf.shift(raw["close"], -1)


@pytest.mark.parametrize("source", [
    "import os\ndef f(raw, ops):\n    return raw['close']\n",
    "def f(raw, ops):\n    return open('x')\n",
    "def f(raw, ops):\n    return eval('1')\n",
    "def f(raw, ops):\n    return getattr(ops, 'shift')(raw['close'])\n",
    "def f(raw, ops):\n    return raw.__class__\n",
    "def f(raw, ops):\n    global g\n    return raw['close']\n",
    "def f(raw, ops):\n    class A: pass\n    return raw['close']\n",
    "def f(raw, ops):\n    with ops:\n        return raw['close']\n",
    "def f(raw, ops):\n    try:\n        return raw['close']\n    except Exception:\n        return raw['close']\n",
    "def f(raw, ops):\n    ops.shift = None\n    return raw['close']\n",
])
def test_ast_whitelist_rejects(source: str) -> None:
    with pytest.raises(tf.UnsafeCode):
        tf.compile_function(source, "f")


def test_load_candidates_expands_micro_grid_and_never_executes(tmp_path) -> None:
    path = tmp_path / "candidates.py"
    path.write_text(
        '"""agent candidates"""\n'
        "def mom(raw, ops, w):\n    return ops.xs_rank(ops.pct_change(raw['close'], w))\n\n"
        "CANDIDATES = [{'fn': mom, 'name': 'mom', 'family': 'trend', 'hypothesis': 'h',\n"
        "               'orthogonality_claim': 'o', 'params': [{'w': 6}, {'w': 24}]}]\n",
        encoding="utf-8",
    )
    rows = tf.load_candidates(path)
    assert [r["name"] for r in rows] == ["mom_0", "mom_1"] and rows[1]["params"] == {"w": 24}
    record = tf.tensor_record(rows[1]["expression"])
    assert record["kind"] == "tensor" and record["function"] == "mom" and "def mom" in record["source"]
    assert tf.factor_expression(record) == rows[1]["expression"]
    path.write_text("import os\nCANDIDATES = []\n", encoding="utf-8")
    with pytest.raises(tf.UnsafeCode):
        tf.load_candidates(path)
    path.write_text("x = 1\nCANDIDATES = []\n", encoding="utf-8")
    with pytest.raises(tf.UnsafeCode):
        tf.load_candidates(path)


LOOKAHEAD = {
    "negative_roll": 'np.roll(ops.pct_change(raw["close"], 1), -1, axis=0)',
    "full_sample_norm": '(raw["close"] - np.nanmean(raw["close"], axis=0)) / np.nanstd(raw["close"], axis=0)',
}
CENTRED = (
    "def f(raw, ops, **p):\n"
    "    c = raw['close']\n"
    "    out = np.full_like(c, np.nan)\n"
    "    out[2:-2] = (c[:-4] + c[1:-3] + c[2:-2] + c[3:-1] + c[4:]) / 5.0\n"
    "    return out\n"
)


def _run(source: str, raw, params=None, timeout: float = 30.0):
    return tf.run_variant(source, "f", params or {}, raw, timeout=timeout)


@pytest.mark.parametrize("body", list(LOOKAHEAD.values()), ids=list(LOOKAHEAD))
def test_prefix_gate_catches_lookahead(body: str) -> None:
    raw, _, _ = tf.panel_to_raw(_panel())
    values, reasons, _ = _run(f"def f(raw, ops, **p):\n    return {body}\n", raw)
    assert values is None and reasons == ["lookahead_violation"]


def test_prefix_gate_catches_centred_window() -> None:
    raw, _, _ = tf.panel_to_raw(_panel())
    values, reasons, _ = _run(CENTRED, raw)
    assert values is None and reasons == ["lookahead_violation"]


@pytest.mark.parametrize("body", [
    'ops.ts_z(raw["volume"], 40)',
    'ops.xs_rank(-ops.roll_std(ops.pct_change(raw["close"], 1), 20))',
    'ops.event_ewm(np.where(np.abs(ops.ts_z(raw["volume"], 30)) > 2.0, 1.0, 0.0), 6)',
    'ops.btc_lead_resid(ops.pct_change(raw["close"], 1), raw["btc_idx"], 30)',
    'ops.xs_demean(ops.decay_linear(raw["funding_rate"], 6)) + ops.xs_median(raw["close"]) * 0.0',
    'ops.robust_z(raw["funding_rate"], 25)',
])
def test_causal_candidates_pass(body: str) -> None:
    raw, _, _ = tf.panel_to_raw(_panel())
    values, reasons, detail = _run(f"def f(raw, ops, **p):\n    return {body}\n", raw)
    assert reasons == [], detail
    assert values.shape == (len(raw["dates"]), len(raw["pairs"]))


@pytest.mark.parametrize("body, reason", [
    ('raw["close"][:10]', "wrong_shape"),
    ('np.where(raw["close"] > 100.0, 1, 0)', "non_float_output"),
    ('1.0 / (raw["close"] - raw["close"])', "inf_output"),
    ('raw["no_such_column"]', "runtime_error"),
    ('[0.0]', "non_array_output"),
])
def test_output_checks(body: str, reason: str) -> None:
    raw, _, _ = tf.panel_to_raw(_panel(60))
    assert _run(f"def f(raw, ops, **p):\n    return {body}\n", raw)[1] == [reason]


def test_wall_clock_limit() -> None:
    raw, _, _ = tf.panel_to_raw(_panel(30))
    source = "def f(raw, ops, **p):\n    while True:\n        pass\n    return raw['close']\n"
    assert _run(source, raw, timeout=0.3)[1] == ["timeout"]


# Adversarial canaries: each peeks at the future in a way the earlier gate let through. All must be rejected,
# and the variant must never run on the real full panel (the gate runs on cut copies and tampered copies first).
CANARIES = {
    "mutable_default_cache": (
        "def f(raw, ops, memo={}):\n"
        "    if 'k' not in memo:\n"
        "        memo['k'] = np.roll(raw['close'], -6, axis=0)\n"
        "    return memo['k'][:raw['close'].shape[0]]\n", "unsafe_code"),
    "lambda_default_cache": (
        "def f(raw, ops):\n"
        "    keep = lambda m={}: m\n"
        "    keep().setdefault('k', np.roll(raw['close'], -6, axis=0))\n"
        "    return keep()['k'][:raw['close'].shape[0]]\n", "unsafe_code"),
    "base_view_peek": (
        "def f(raw, ops):\n"
        "    c = raw['close']\n"
        "    full = c if c.base is None else c.base\n"
        "    return np.roll(full, -1, axis=0)[:c.shape[0]]\n", "unsafe_code"),
    "late_branch_peek": (  # peeks only past row 258 of 300 (0.86T): the old cuts at T/3 and 2T/3 never saw it
        "def f(raw, ops):\n"
        "    c = raw['close']\n"
        "    out = ops.pct_change(c, 1)\n"
        "    if c.shape[0] > 258:\n"
        "        out[258:] = np.roll(out, -1, axis=0)[258:]\n"
        "    return out\n", "lookahead_violation"),
    "full_sample_norm": (
        "def f(raw, ops):\n"
        "    c = raw['close']\n"
        "    return (c - np.nanmean(c, axis=0)) / np.nanstd(c, axis=0)\n", "lookahead_violation"),
}


@pytest.mark.parametrize("name", list(CANARIES))
def test_lookahead_canaries_rejected_before_full_panel_run(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    source, reason = CANARIES[name]
    raw, _, _ = tf.panel_to_raw(_panel(300))
    assert max(tf.cut_points(300)) > 0.85 * 300
    seen = []
    compile_function = tf.compile_function

    def spy(src, fname):
        fn = compile_function(src, fname)
        return lambda r, ops, **p: (seen.append(r is raw), fn(r, ops, **p))[1]

    monkeypatch.setattr(tf, "compile_function", spy)
    values, reasons, _ = _run(source, raw)
    assert values is None and reasons == [reason]
    assert not any(seen), "the variant ran on the real full panel before it was rejected"


def test_slice_raw_returns_copies_without_a_path_back() -> None:
    raw, _, _ = tf.panel_to_raw(_panel(60))
    cut = tf.slice_raw(raw, 20)["close"]
    assert cut.base is None and not np.shares_memory(cut, raw["close"]) and not cut.flags.writeable


def test_causal_variant_runs_once_on_the_full_panel_after_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    raw, _, _ = tf.panel_to_raw(_panel(120))
    seen = []
    compile_function = tf.compile_function

    def spy(src, fname):
        fn = compile_function(src, fname)
        return lambda r, ops, **p: (seen.append(r is raw), fn(r, ops, **p))[1]

    monkeypatch.setattr(tf, "compile_function", spy)
    values, reasons, _ = _run("def f(raw, ops, w):\n    return ops.ts_z(raw['close'], w)\n", raw, {"w": 10})
    assert reasons == [] and values is not None and seen[-1] and seen.count(True) == 1


@pytest.mark.parametrize("body", [
    'ops.roll_mean(raw["close"], 20)',
    'ops.ts_z(ops.roll_mean(raw["volume"], 10), 30)',
    'ops.ewm(ops.pct_change(raw["close"], 1), 24)',
    'ops.xs_rank(ops.robust_z(raw["funding_rate"], 25))',
    'ops.event_ewm(np.where(np.abs(ops.ts_z(raw["close"], 20)) > 2.0, 1.0, 0.0), 6)',
    'ops.btc_lead_resid(ops.pct_change(raw["close"], 1), 1, 48, 1)',
])
def test_history_truncated_at_lookback_matches_full_history(body: str) -> None:
    """W(f) is enough history: values from t0 on agree (< 1e-9) between [0..T] and [t0 - W(f)..T]."""
    expr = _tensor(body)
    w = tf.lookback_bars(expr)
    assert 0 < w < 400
    panel = _panel(n_dates=1200, seed=11)
    dates = np.sort(panel["date"].unique())
    t0 = 700
    full = tf.factor_values(panel, expr)
    part = panel[panel["date"] >= dates[t0 - w]]
    cut = tf.factor_values(part, expr)
    keep = part.index[part["date"] >= dates[t0]]
    a, b = full.loc[keep].to_numpy(), cut.loc[keep].to_numpy()
    assert (np.isnan(a) == np.isnan(b)).all()
    assert np.nanmax(np.abs(a - b)) < 1e-9
    if "ewm" in body:  # IIR memory: W(f) is the 1e-12 tail bound, an upper bound rather than exact
        return
    # one bar less history is visibly not enough for these windowed factors
    short = tf.factor_values(panel[panel["date"] >= dates[t0 - w + 1]], expr)
    assert not np.allclose(full.loc[keep], short.loc[keep], rtol=1e-9, atol=1e-9, equal_nan=True)


def test_mutable_params_rejected_before_any_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """A list/dict param could carry state from the gate runs into the full-panel run: refused before either."""
    raw, _, _ = tf.panel_to_raw(_panel(120))
    ran = []
    monkeypatch.setattr(tf, "compile_function", lambda *a: ran.append(1) or (lambda r, ops, **p: r["close"]))
    src = "def f(raw, ops, memo):\n    memo.append(raw['close'].shape[0])\n    return raw['close']\n"
    values, reasons, _ = _run(src, raw, {"memo": []})
    assert values is None and reasons == ["unsafe_code"] and not ran
    with pytest.raises(ValueError):
        tf.encode(src, "f", {"memo": []})
    for ok in (True, 3, 2.5, "a", None):
        assert tf.check_params({"x": ok}) == {"x": ok}


def test_lookahead_detail_checks_tensor_factors() -> None:
    from agent_market.factor_lab.agent_probe import lookahead_detail

    assert lookahead_detail(_tensor('ops.ts_z(raw["close"], 20)')) == ""
    bad = tf.encode("def f(raw, ops):\n    import os\n    return raw['close']\n", "f", {})
    assert lookahead_detail(bad).startswith("tensor factor rejected")


def _wide_panel(n_dates: int, seed: int) -> pd.DataFrame:
    """16 pairs, heavy-tailed returns and volumes spanning many orders of magnitude, like the real panel."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="4h", tz="UTC")
    frames = []
    for j in range(16):
        close = 10.0 ** rng.uniform(-3, 4) * np.exp(np.cumsum(0.02 * rng.standard_t(2, n_dates)))
        frames.append(pd.DataFrame({"date": dates, "__pair__": f"P{j}/USDT:USDT", "close": close,
                                    "volume": 10.0 ** rng.uniform(2, 9) * rng.lognormal(0, 2, n_dates)}))
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("body", [
    'ops.ewm(raw["close"], 20) - ops.ewm(raw["close"], 40)',
    'ops.event_ewm(np.where(ops.xs_zscore(ops.pct_change(raw["close"], 1)) > 2.0, 1.0, 0.0), 6)',
    'ops.ts_z(ops.ewm(raw["volume"], 10), 48)',
    'ops.shift(raw["close"], 30) / raw["close"]',  # hand-written lag
])
def test_lookback_covers_iir_tails_on_a_wide_16_pair_panel(body: str) -> None:
    expr = _tensor(body)
    w = tf.lookback_bars(expr)
    if "ewm(raw[\"close\"], 40)" in body:
        assert w >= tf._iir_bars(1 - 2 / 41)  # noqa: SLF001 - the IIR tail, not the 40-bar span
    panel = _wide_panel(w + 400, seed=21)
    dates = np.sort(panel["date"].unique())
    t0 = w + 200
    full = tf.factor_values(panel, expr)
    part = panel[panel["date"] >= dates[t0 - w]]
    keep = part.index[part["date"] >= dates[t0]]
    a, b = full.loc[keep].to_numpy(), tf.factor_values(part, expr).loc[keep].to_numpy()
    assert (np.isnan(a) == np.isnan(b)).all()
    scale = np.nanmax(np.abs(a)) or 1.0
    assert np.nanmax(np.abs(a - b)) <= 1e-9 * max(1.0, scale)


def test_referenced_columns_resolves_unmodified_string_params_and_rejects_dynamic_raw_keys() -> None:
    from agent_market.factor_lab import mining
    from agent_market.factor_lab.agent_probe import lookahead_detail
    from agent_market.factor_lab.rank_portfolio_signals import factor_warmup_bars

    src = (
        "def vol_term(r, ops, a, b, w):\n"
        "    x = r[a]\n"
        "    y = r.get(b, r['close'])\n"
        "    return ops.xs_rank(ops.roll_mean(np.log((x + 1e-9) / (np.abs(y) + 1e-9)), w))\n"
    )
    expr = tf.encode(src, "vol_term", {"a": "feat_realized_vol_12", "b": "feat_realized_vol_96", "w": 24})
    assert tf.referenced_columns(expr) == {"feat_realized_vol_12", "feat_realized_vol_96", "close"}
    assert tf.lookback_bars(expr) == 23
    assert factor_warmup_bars(expr) == 23 + 96
    assert lookahead_detail(expr) == ""
    cfg = mining.MiningConfig(llm_filter_low_coverage=True, llm_min_feature_coverage=0.6, llm_min_feature_rows=300)
    stats = {
        "feat_realized_vol_12": {"coverage": 0.99, "finite_count": 1000, "std": 1.0},
        "feat_realized_vol_96": {"coverage": 0.20, "finite_count": 1000, "std": 1.0},
        "close": {"coverage": 1.0, "finite_count": 1000, "std": 1.0},
    }
    reason, detail = mining._feature_rejection_detail(  # noqa: SLF001
        expr, allowed_columns=set(stats), feature_stats=stats, cfg=cfg,
    )
    assert reason == "low_feature_coverage" and "feat_realized_vol_96" in detail

    raw, _, _ = tf.panel_to_raw(_panel(60))
    for bad_src, bad_params in (
        ("def f(raw, ops, a, b):\n    out = raw['close'] * 0.0\n    for c, w in ((a, 12), (b, 96)):\n        out = out + raw[c]\n    return out\n",
         {"a": "close", "b": "volume"}),
        ("def f(raw, ops, a):\n    c = a\n    c += '_12'\n    return raw[c]\n", {"a": "feat_realized_vol"}),
        ("def f(raw, ops, a):\n    a = raw[a]\n    return a\n", {"a": "close"}),
        ("def f(raw, ops, a):\n    return raw.get(a + '_30', raw['close'])\n", {"a": "rv"}),
        ("def f(raw, ops):\n    d = raw\n    return d['close']\n", {}),
        ("def f(raw, ops):\n    g = lambda k: raw[k]\n    return g('close')\n", {}),
        ("def f(raw, ops, a):\n    return raw[a]\n", {"a": 12}),
        ("def f(raw, ops, a):\n    return raw[a]\n", {"a": "__fwd_ret__"}),
        ("def f(raw, ops, a):\n    def g(a):\n        return raw[a]\n    return g('volume')\n", {"a": "close"}),
        ("def f(*a, **p):\n    return a[0]['close']\n", {}),
    ):
        values, reasons, _ = _run(bad_src, raw, bad_params)
        assert values is None and reasons == ["unsafe_code"], bad_src
        assert lookahead_detail(tf.encode(bad_src, "f", bad_params)).startswith("tensor factor rejected:")
