"""Experiment 3: purged walk-forward inside the pre-holdout period only (2024-12-25 .. 2026-06-12 20:00 UTC).

    PYTHONPATH=src python scripts/experiments/preholdout_panel.py              # fresh panel (once)
    PYTHONPATH=src python scripts/experiments/exp3_preholdout_splits.py values      # factor matrices -> cache
    PYTHONPATH=src python scripts/experiments/exp3_preholdout_splits.py truncation  # W(f) check at t0=2000
    PYTHONPATH=src python scripts/experiments/exp3_preholdout_splits.py analyze     # tables -> results.json

Splits: Search-Train | purge | Hidden-Select | purge | Inner-OOS, purge = label_period + embargo_bars bars.
A: probe sees Search-Train only, then a one-shot Hidden-Select filter; B: selection reads Hidden-Select metrics.
Lookback caps 240 / 360 / 720 bars (W = look-back + derived-column warmup); single-track vs dual-track (event
sleeve); 1,000-draw block sign-flip placebo; Deflated Sharpe over every distinct trial. Each split's book starts
flat and is flat on its last bar; the position entered at close[t] earns close[t+1] / close[t] and pays the
funding settled in (dates[t] + 4h, dates[t+1] + 4h]. Reads only the fresh pre-holdout panel and the truncated
funding copies (no row after the cut exists in either). At most two cores.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import ast  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import preholdout_panel  # noqa: E402
from agent_market.factor_lab import tensor_factor as tf  # noqa: E402
from agent_market.factor_lab.rank_portfolio_signals import expression_lookback_bars, factor_warmup_bars  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OPUS = Path("/home/ubuntu/repos/Agent_market-opus2yr/artifacts/factor_lab/mining")
CLAUDE16 = Path("/home/ubuntu/repos/Agent_market-claude-agent/artifacts/factor_lab/mining/claude16_4h_20261129")
ARM3 = Path("/home/ubuntu/repos/Agent_market/user_data/selected_factors_arm3_16coin_8h.json")
OUT = REPO / "artifacts/tensor_proto/exp3"
CUT = preholdout_panel.CUT
LABEL, EMBARGO = 6, 12
PURGE = LABEL + EMBARGO
BAR = pd.Timedelta(hours=4)
SPLITS = {"search_train": ("2024-12-25", "2025-10-31"), "hidden_select": ("2025-11-01", "2026-02-28"),
          "inner_oos": ("2026-03-01", "2026-06-12 20:00")}
COST = 0.0004 + 0.0003  # fee + slippage per unit of traded notional (the runs' MiningConfig)
REBALANCE = 2  # bars (8h)
CAPITAL = 10_000.0
K, CORR_MAX = 8, 0.7
HISTORIC_TRIALS = {"opus16": 22, "tensor_proto": 86, "claude16": 81}  # each run's all_evaluated_count
TRUNCATION_T0 = 2000


def _move_defaults(expr: str) -> str:
    """The same tensor function with its literal defaults moved into params (old runs predate the no-default rule)."""
    spec = tf.tensor_record(expr)
    tree, params = ast.parse(spec["source"]), dict(spec["params"])
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == spec["function"]:
            pos = node.args.posonlyargs + node.args.args
            for arg, d in zip(pos[len(pos) - len(node.args.defaults):], node.args.defaults):
                params.setdefault(arg.arg, ast.literal_eval(d))
            node.args.defaults = []
            for arg, d in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if d is not None:
                    params.setdefault(arg.arg, ast.literal_eval(d))
            node.args.kw_defaults = [None] * len(node.args.kwonlyargs)
    return tf.encode(ast.unparse(tree), spec["function"], params)


def candidates() -> list[dict]:
    rows = [{"src": "arm3", "name": r["name"], "expr": r["expression"]}
            for r in json.loads(ARM3.read_text())["factors"]]
    rows += [{"src": "opus16", "name": f"opus16_{i}", "expr": r["expression"]}
             for i, r in enumerate(json.loads((OPUS / "opus16_4h_2yr_20261130/latest.json").read_text())["survivors"])]
    frozen = json.loads((OPUS / "tensor_proto_opus_20261130/workflow/frozen_selection.json").read_text())["selected"]
    for i, r in enumerate(frozen):
        expr = _move_defaults(r["expression"])
        rows.append({"src": "tensor_proto", "name": f"tp{i}_{tf.tensor_record(expr)['function']}", "expr": expr})
        spec = tf.tensor_record(expr)
        for scale in (0.5, 2.0):  # a small parameter neighbourhood: what an agent would probe next
            params = {k: (max(1, int(round(v * scale))) if isinstance(v, int) and not isinstance(v, bool) else
                          v * scale if isinstance(v, float) else v) for k, v in spec["params"].items()}
            rows.append({"src": "tp_grid", "name": f"tp{i}x{scale:g}",
                         "expr": tf.encode(spec["source"], spec["function"], params)})
    # expressions only: that run's own metrics were measured on REAL_TEST3-period rows
    rows += [{"src": "claude16", "name": f"c16_{i}", "expr": r["expression"]}
             for i, r in enumerate(json.loads((CLAUDE16 / "workflow/holdout_factor_report.json").read_text())["factors"])]
    return rows


def load_panel() -> pd.DataFrame:
    panel, _ = preholdout_panel.load()
    return panel


def settled_funding(dates: pd.DatetimeIndex, pairs: list[str]) -> np.ndarray:
    """(T, N) sum of the funding rates settled in (dates[t] + 4h, dates[t+1] + 4h]: what the position entered at
    close[t] (bar t closes at dates[t] + 4h) and held to close[t+1] pays (longs pay a positive rate)."""
    out = np.zeros((len(dates), len(pairs)))
    ends = np.append(dates[1:], dates[-1] + BAR) + BAR
    starts = dates + BAR
    for j, pair in enumerate(pairs):
        path = preholdout_panel.DATA / "funding" / f"{pair.split(':')[0].replace('/', '_')}-funding.feather"
        f = pd.read_feather(path)
        at = pd.DatetimeIndex(pd.to_datetime(f["date"], utc=True))
        assert at.max() <= CUT, (path, at.max())
        cum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(f["funding_rate"].to_numpy(float)))])
        hi = at.searchsorted(ends, side="right")  # settlements at or before the holding period's end
        lo = at.searchsorted(starts, side="right")  # ... minus those at or before its start
        out[:, j] = cum[hi] - cum[lo]
    return out


def values() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    raw, t_codes, p_codes = tf.panel_to_raw(panel)
    shape = (len(raw["dates"]), len(raw["pairs"]))
    mats, meta = {}, []
    for i, c in enumerate(candidates()):
        v = tf.factor_values(panel, c["expr"]).to_numpy()
        m = np.full(shape, np.nan)
        m[t_codes, p_codes] = v
        mats[f"f{i}"] = m
        full_sample = (not tf.is_tensor(c["expr"])) and "zscore(" in c["expr"].replace(" ", "")
        meta.append({**c, "lookback": int(expression_lookback_bars(c["expr"])), "W": int(factor_warmup_bars(c["expr"])),
                     "full_sample_zscore": bool(full_sample)})
        print(i, c["name"], meta[-1]["lookback"], meta[-1]["W"], flush=True)
    close = np.full(shape, np.nan)
    close[t_codes, p_codes] = panel["close"].to_numpy()
    dates = pd.DatetimeIndex(raw["dates"])
    np.savez_compressed(OUT / "values.npz", close=close, funding=settled_funding(dates, list(raw["pairs"])),
                        dates=np.array([d.value for d in dates]), **mats)
    (OUT / "candidates.json").write_text(json.dumps(meta, indent=1))


def truncation() -> None:
    """[t0 - lookback .. T] against [0 .. T] from t0 on, every candidate on the real panel (derived columns are
    panel columns here, so the factor's own look-back is what the truncated history must cover)."""
    panel = load_panel()
    dates = np.sort(panel["date"].unique())
    rows = []
    for c in json.loads((OUT / "candidates.json").read_text()):
        w = c["lookback"]
        part = panel[panel["date"] >= dates[TRUNCATION_T0 - w]]
        keep = part.index[part["date"] >= dates[TRUNCATION_T0]]
        a = tf.factor_values(panel, c["expr"]).loc[keep].to_numpy()
        b = tf.factor_values(part, c["expr"]).loc[keep].to_numpy()
        nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
        both = np.isfinite(a) & np.isfinite(b)
        diff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        rows.append({"name": c["name"], "src": c["src"], "lookback": w, "max_abs_diff": diff, "nan_mismatch": nan_mismatch,
                     "ok": nan_mismatch == 0 and diff < 1e-9})
        print(rows[-1], flush=True)
    out = {"t0": TRUNCATION_T0, "t0_date": str(pd.Timestamp(dates[TRUNCATION_T0])), "n": len(rows),
           "n_ok": sum(r["ok"] for r in rows), "rows": rows}
    (OUT / "truncation.json").write_text(json.dumps(out, indent=1, allow_nan=False))


# ---------------------------------------------------------------------------------------------------------------

def _xs_rank_weights(f: np.ndarray) -> np.ndarray:
    """Dollar-neutral, gross-1 weights from cross-sectional ranks (NaN -> flat)."""
    r = pd.DataFrame(f).rank(axis=1, pct=True).to_numpy()
    r = r - np.nanmean(r, axis=1, keepdims=True)
    gross = np.nansum(np.abs(r), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(gross > 0, r / gross, 0.0)
    return np.nan_to_num(w)


class Book:
    def __init__(self, close: np.ndarray, funding: np.ndarray) -> None:
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = close[1:] / close[:-1] - 1.0  # entered at close[t], marked at close[t+1]
        self.ret = np.nan_to_num(np.vstack([ret, np.zeros((1, close.shape[1]))]))
        self.fund = funding

    def pnl(self, w: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Per-bar net USD of a book traded only on the bars of split ``m`` (one contiguous block): flat before
        its first bar, rebalanced every REBALANCE bars from there, closed out at the end, and flat on its last bar
        (no turnover, no funding there). Gross - fee/slippage on traded notional - settled funding."""
        out = np.zeros(len(w))
        held = np.flatnonzero(m)[:-1]
        if not len(held):
            return out
        ww = w[held][(np.arange(len(held)) // REBALANCE) * REBALANCE]
        turn = np.abs(np.diff(ww, axis=0, prepend=np.zeros((1, ww.shape[1])))).sum(axis=1)
        turn[-1] += np.abs(ww[-1]).sum()  # close-out at close[last held + 1]
        out[held] = CAPITAL * ((ww * self.ret[held]).sum(axis=1) - COST * turn - (ww * self.fund[held]).sum(axis=1))
        return out


def _mask(dates: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    return np.asarray((dates >= pd.Timestamp(start, tz="UTC")) & (dates <= pd.Timestamp(end, tz="UTC")))


def _purged(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    out, prev_end = {}, None
    for name, (s, e) in SPLITS.items():
        m = _mask(dates, s, e)
        if prev_end is not None:  # drop the first PURGE bars after the previous window's last bar
            first = np.flatnonzero(m)[0]
            m[first:min(len(m), prev_end + 1 + PURGE)] = False
        last = np.flatnonzero(m)[-1]
        if name != "inner_oos":  # labels of the last LABEL bars reach into the next window: drop them too
            m[last - LABEL + 1:last + 1] = False
        out[name] = m
        prev_end = int(np.flatnonzero(m)[-1]) if m.any() else last
    return out


def _ic(f: np.ndarray, fwd: np.ndarray, m: np.ndarray) -> float:
    a = pd.DataFrame(f[m]).rank(axis=1)
    b = pd.DataFrame(fwd[m]).rank(axis=1)
    ics = a.corrwith(b, axis=1).to_numpy()
    return float(np.nanmean(ics)) if np.isfinite(ics).any() else 0.0


def _sharpe(x: np.ndarray) -> float:
    return float(np.mean(x) / np.std(x)) if len(x) and np.std(x) > 0 else 0.0


def _select(pool: list[int], score: dict[int, float], series: dict[int, np.ndarray]) -> list[int]:
    chosen: list[int] = []
    for i in sorted(pool, key=lambda j: -score[j]):
        if score[i] <= 0 or len(chosen) >= K:
            continue
        if all(abs(np.corrcoef(series[i], series[j])[0, 1]) < CORR_MAX for j in chosen):
            chosen.append(i)
    return chosen


def _block_signflip_p(diff: np.ndarray, rng: np.random.Generator, draws: int = 1000, block: int = 42) -> float:
    """One-sided p of mean(diff) > 0 under random sign flips of week-long blocks (keeps autocorrelation)."""
    n_blocks = int(np.ceil(len(diff) / block))
    obs = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(draws, n_blocks))
    flipped = (np.repeat(signs, block, axis=1)[:, :len(diff)] * diff).mean(axis=1)
    return float((1 + np.sum(flipped >= obs)) / (draws + 1))


def _dsr(x: np.ndarray, sr_trials: np.ndarray, n_trials: int) -> dict:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014), per-bar Sharpe; trial variance from the trials' Sharpe
    on the search + selection windows (where the choice was made), not on the OOS window being judged."""
    sr = _sharpe(x)
    var = float(np.var(sr_trials, ddof=1)) if len(sr_trials) > 1 else 0.0
    g = 0.5772156649
    sr0 = np.sqrt(var) * ((1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    if np.std(x) == 0:  # an empty or all-flat book has no Sharpe to deflate
        return {"sr_per_bar": 0.0, "sr_annual": 0.0, "sr0_per_bar": round(sr0, 4), "dsr": None, "n_trials": n_trials}
    sk, ku = float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))
    z = (sr - sr0) * np.sqrt(len(x) - 1) / np.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr ** 2))
    return {"sr_per_bar": round(sr, 4), "sr_annual": round(sr * np.sqrt(6 * 365), 2), "sr0_per_bar": round(sr0, 4),
            "dsr": round(float(stats.norm.cdf(z)), 4), "n_trials": n_trials, "skew": round(sk, 2), "kurt": round(ku, 2)}


def analyze() -> None:
    z = np.load(OUT / "values.npz")
    meta = json.loads((OUT / "candidates.json").read_text())
    dates = pd.DatetimeIndex(pd.to_datetime(z["dates"], utc=True))
    assert dates.max() <= CUT
    book = Book(z["close"], z["funding"])
    fwd = np.full_like(z["close"], np.nan)  # LABEL-bar forward return, NaN where it would cross the cut
    fwd[:-LABEL] = z["close"][LABEL:] / z["close"][:-LABEL] - 1.0
    split = _purged(dates)
    mats = {i: z[f"f{i}"] for i in range(len(meta))}
    clean = [i for i, c in enumerate(meta) if not c["full_sample_zscore"]]  # look-ahead factors never enter a pool
    st, hs, oos = split["search_train"], split["hidden_select"], split["inner_oos"]
    res: dict = {"splits": {k: {"first": str(dates[m][0]), "last": str(dates[m][-1]), "bars": int(m.sum())}
                            for k, m in split.items()}, "purge_bars": PURGE}
    weights: dict[tuple[int, float], np.ndarray] = {}

    def w_of(i: int, s: float) -> np.ndarray:
        if (i, s) not in weights:
            weights[(i, s)] = _xs_rank_weights(s * mats[i])
        return weights[(i, s)]

    def run(i: int, s: float, m: np.ndarray) -> np.ndarray:
        return book.pnl(w_of(i, s), m)[m]

    def composite(ids: list[int], sign: dict[int, float], m: np.ndarray) -> np.ndarray:
        w = np.mean([w_of(i, sign[i]) for i in ids], axis=0) if ids else np.zeros_like(z["close"])
        return book.pnl(w, m)[m]

    def train_view(m: np.ndarray) -> tuple[dict, dict, callable]:
        """IC, sign and three-sub-window stability measured on the search window ``m`` only."""
        ic = {i: _ic(mats[i], fwd, m) for i in range(len(meta))}
        sign = {i: (1.0 if ic[i] >= 0 else -1.0) for i in ic}
        subs = []
        for idx in np.array_split(np.flatnonzero(m), 3):
            sub = np.zeros(len(dates), bool)
            sub[idx] = True
            subs.append(sub)

        def stable(i: int) -> bool:
            return all(np.sign(_ic(mats[i], fwd, s)) == np.sign(ic[i]) for s in subs)
        return ic, sign, stable

    def mode_a(pool: list[int], st_mask: np.ndarray) -> tuple[list[int], list[int], dict, dict]:
        ic, sign, stable = train_view(st_mask)
        series = {i: run(i, sign[i], st_mask) for i in pool}
        score = {i: float(series[i].sum()) if stable(i) else -1.0 for i in pool}
        pre = _select(pool, score, series)
        final, marginal = [], {}
        for i in pre:  # one-shot Hidden-Select filter: sign agreement and positive post-cost marginal dollars
            rest = [j for j in pre if j != i]
            marg = float(composite(rest + [i], sign, hs).sum() - composite(rest, sign, hs).sum())
            marginal[meta[i]["name"]] = round(marg, 1)
            if np.sign(_ic(mats[i], fwd, hs)) == np.sign(ic[i]) and marg > 0:
                final.append(i)
        return pre, final, sign, marginal

    def summary(ids: list[int], s: dict) -> dict:
        return {"n": len(ids), "factors": [meta[i]["name"] for i in ids],
                **{f"{k}_net_usd": round(float(composite(ids, s, m).sum()), 1) for k, m in split.items()},
                "oos_sharpe_annual": round(_sharpe(composite(ids, s, oos)) * np.sqrt(6 * 365), 2)}

    # --- A vs B ------------------------------------------------------------------------------------------------
    ic_st, sign, stable = train_view(st)
    pre_a, final_a, _, marg_a = mode_a(clean, st)
    hs_sign = {i: (1.0 if _ic(mats[i], fwd, hs) >= 0 else -1.0) for i in clean}
    hs_series = {i: run(i, hs_sign[i], hs) for i in clean}
    sel_b = _select(clean, {i: float(hs_series[i].sum()) for i in clean}, hs_series)
    res["A_train_only_then_one_shot_select"] = {**summary(final_a, sign), "before_select_filter": len(pre_a),
                                                "pre_select_marginal_usd": marg_a}
    res["A_train_only_without_select_filter"] = summary(pre_a, sign)
    res["B_validation_visible"] = summary(sel_b, hs_sign)

    # --- retrospective rejection --------------------------------------------------------------------------------
    def retro(src: str) -> dict:
        ids = [i for i, c in enumerate(meta) if c["src"] == src]
        flip_hs = [i for i in ids if np.sign(_ic(mats[i], fwd, hs)) != np.sign(ic_st[i])]
        unstable = [i for i in ids if not stable(i)]
        neg_st = [i for i in ids if run(i, sign[i], st).sum() <= 0]
        survive = [i for i in ids if i not in flip_hs and i not in unstable and i not in neg_st
                   and not meta[i]["full_sample_zscore"]]
        return {"n": len(ids), "full_sample_zscore_lookahead": sum(meta[i]["full_sample_zscore"] for i in ids),
                "unstable_train_subwindows": len(unstable), "nonpositive_train_net": len(neg_st),
                "train_vs_select_sign_flip": len(flip_hs), "survive_mode_A_gates": len(survive),
                "in_final_A": sum(1 for i in final_a if i in ids)}

    res["retro_rejection"] = {s: retro(s) for s in ("tensor_proto", "claude16", "opus16", "arm3")}

    # --- lookback caps ------------------------------------------------------------------------------------------
    caps = {}
    for cap in (240, 360, 720):
        pool = [i for i in clean if meta[i]["W"] <= cap]
        st_cap = st & np.asarray(dates >= dates[0] + BAR * cap)  # first bar with `cap` bars of history behind it
        _, fin, cap_sign, _ = mode_a(pool, st_cap)
        caps[cap] = {"eligible_factors": f"{len(pool)}/{len(clean)}",
                     "train_bars_retained": f"{int(st_cap.sum())}/{int(st.sum())}", **summary(fin, cap_sign)}
    res["lookback_caps"] = caps

    # --- single vs dual track -----------------------------------------------------------------------------------
    active = {i: float(np.mean(np.isfinite(mats[i]) & (mats[i] != 0))) for i in range(len(meta))}
    events = [i for i in clean if active[i] < 0.35]
    ev_ok = [i for i in events if run(i, sign[i], st).sum() > 0]  # the sleeve admits events by post-cost train dollars
    always = [i for i in pre_a if i not in events]  # Search-Train-only base book: final_a can be empty
    single = composite(sorted(set(always) | set(ev_ok)), sign, oos)
    dual = 0.75 * composite(always, sign, oos) + 0.25 * composite(ev_ok, sign, oos)
    diff = dual - single
    rng = np.random.default_rng(20261201)
    n_configs = 2 + 3 + 2  # A, B, three caps, two tracks
    # The opus16 / tensor_proto / claude16 candidates are already in their run's evaluated count: not again.
    new = [c for c in meta if c["src"] not in HISTORIC_TRIALS]
    n_trials = len(new) + sum(HISTORIC_TRIALS.values()) + n_configs
    sr_trials = np.array([_sharpe(np.concatenate([run(i, sign[i], st), run(i, sign[i], hs)])) for i in clean])
    res["tracks"] = {
        "always_on": [meta[i]["name"] for i in always], "event_factors": [meta[i]["name"] for i in events],
        "event_sleeve": [meta[i]["name"] for i in ev_ok],
        "single_oos_net_usd": round(float(single.sum()), 1), "dual_oos_net_usd": round(float(dual.sum()), 1),
        "marginal_dual_minus_single_usd": round(float(diff.sum()), 1),
        "placebo_block_signflip_p_one_sided": _block_signflip_p(diff, rng),
        "dsr_single": _dsr(single, sr_trials, n_trials), "dsr_dual": _dsr(dual, sr_trials, n_trials),
        "dsr_A": _dsr(composite(final_a, sign, oos), sr_trials, n_trials),
        "dsr_B": _dsr(composite(sel_b, hs_sign, oos), sr_trials, n_trials),
        "n_trials_breakdown": {"experiment_only_candidates": len(new), **HISTORIC_TRIALS, "configs": n_configs,
                               "candidates_already_in_historic_counts": len(meta) - len(new)},
    }
    res["W_by_factor"] = {c["name"]: {"lookback": c["lookback"], "W": c["W"]} for c in meta}
    text = json.dumps(res, indent=1, allow_nan=False)
    (OUT / "results.json").write_text(text)
    print(text)


def audit() -> None:
    """Read-only hygiene audit of historic factor artifacts on the pre-holdout panel (raw vs neutralized IC flip)."""
    from agent_market.factor_lab import agent_probe, mining
    from agent_market.factor_lab.tensor_kernel import TensorKernel

    panel, cfg = preholdout_panel.load()
    kernel = TensorKernel.build(panel, cfg)
    raw, _, _ = tf.panel_to_raw(panel)
    out = {}
    raw_tp = json.loads((OPUS / "tensor_proto_opus_20261130/workflow/frozen_selection.json").read_text())["selected"]
    tp_default_rejected = sum(agent_probe.lookahead_detail(r["expression"]) is not None for r in raw_tp)
    for src in ("arm3", "opus16", "tensor_proto", "claude16"):
        rows = [c for c in candidates() if c["src"] == src]
        lookahead, flips = 0, []
        for c in rows:
            if agent_probe.lookahead_detail(c["expr"]) is not None:
                lookahead += 1
            if tf.is_tensor(c["expr"]):
                spec = tf.tensor_record(c["expr"])
                mat = tf.compile_function(spec["source"], spec["function"])(raw, tf.OPS, **spec["params"])
                ev = kernel.score_many([mat])[0]
            else:
                ev = mining.eval_ic(panel, c["expr"], cfg)
            if agent_probe.ic_sign_flip(ev.get("raw_ic"), ev.get("neutralized_ic")):
                flips.append(c["name"])
        entry = {"n": len(rows), "lookahead": lookahead, "ic_sign_flip": len(flips), "flip_names": flips}
        if src == "tensor_proto":
            entry["rejected_with_default_args_before_move"] = tp_default_rejected
        out[src] = entry
    text = json.dumps(out, indent=1, allow_nan=False)
    (OUT / "audit.json").write_text(text)
    print(text)


if __name__ == "__main__":
    {"values": values, "truncation": truncation, "analyze": analyze, "audit": audit}[sys.argv[1]]()
