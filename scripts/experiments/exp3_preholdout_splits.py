"""Experiment 3: purged walk-forward inside the pre-holdout period only (2024-12-25 .. 2026-06-12 20:00 UTC).

    PYTHONPATH=src python scripts/experiments/exp3_preholdout_splits.py values   # factor matrices -> cache
    PYTHONPATH=src python scripts/experiments/exp3_preholdout_splits.py analyze  # tables -> results.json

Splits: Search-Train | purge | Hidden-Select | purge | Inner-OOS, purge = label_period + embargo_bars bars.
A: probe sees Search-Train only, then a one-shot Hidden-Select filter; B: selection reads Hidden-Select metrics.
Lookback caps 240 / 360 / 720 bars; single-track vs dual-track (event sleeve); 1,000-draw block sign-flip placebo;
Deflated Sharpe over every trial counted. Reads only the saved pre-holdout panel (no row after the cut exists in it).
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from agent_market.factor_lab import tensor_factor as tf
from agent_market.factor_lab.rank_portfolio_signals import expression_lookback_bars

REPO = Path(__file__).resolve().parents[2]
OPUS = Path("/home/ubuntu/repos/Agent_market-opus2yr/artifacts/factor_lab/mining")
CLAUDE16 = Path("/home/ubuntu/repos/Agent_market-claude-agent/artifacts/factor_lab/mining/claude16_4h_20261129")
ARM3 = Path("/home/ubuntu/repos/Agent_market/user_data/selected_factors_arm3_16coin_8h.json")
PANEL = OPUS / "tensor_proto_opus_20261130/workflow/pre_holdout_panel.feather"
OUT = REPO / "artifacts/tensor_proto/exp3"
CUT = pd.Timestamp("2026-06-12 20:00", tz="UTC")
LABEL, EMBARGO = 6, 12
PURGE = LABEL + EMBARGO
SPLITS = {"search_train": ("2024-12-25", "2025-10-31"), "hidden_select": ("2025-11-01", "2026-02-28"),
          "inner_oos": ("2026-03-01", "2026-06-12 20:00")}
COST = 0.0004 + 0.0003  # fee + slippage per unit of traded notional (the runs' MiningConfig)
REBALANCE = 2  # bars (8h)
CAPITAL = 10_000.0
K, CORR_MAX = 8, 0.7
HISTORIC_TRIALS = {"opus16_4h_2yr": 22, "tensor_proto_opus": 86, "claude16_4h": 81}  # all_evaluated_count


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
    panel = pd.read_feather(PANEL)
    panel["date"] = pd.to_datetime(panel["date"], utc=True)
    assert panel["date"].max() <= CUT, panel["date"].max()
    return panel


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
        w = tf.lookback_bars(c["expr"]) if tf.is_tensor(c["expr"]) else expression_lookback_bars(c["expr"])
        full_sample = (not tf.is_tensor(c["expr"])) and "zscore(" in c["expr"].replace(" ", "")
        meta.append({**c, "W": int(w), "full_sample_zscore": bool("zscore(" in c["expr"] and full_sample)})
        print(i, c["name"], w, flush=True)
    close = np.full(shape, np.nan)
    fund = np.full(shape, np.nan)
    close[t_codes, p_codes] = panel["close"].to_numpy()
    fund[t_codes, p_codes] = panel["funding_rate"].to_numpy()
    np.savez_compressed(OUT / "values.npz", close=close, funding=fund,
                        dates=np.array([d.value for d in raw["dates"]]), **mats)
    (OUT / "candidates.json").write_text(json.dumps(meta, indent=1))


# ---------------------------------------------------------------------------------------------------------------

def _xs_rank_weights(f: np.ndarray) -> np.ndarray:
    """Dollar-neutral, gross-1 weights from cross-sectional ranks (NaN -> flat)."""
    r = pd.DataFrame(f).rank(axis=1, pct=True).to_numpy()
    r = r - np.nanmean(r, axis=1, keepdims=True)
    gross = np.nansum(np.abs(r), axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(gross > 0, r / gross, 0.0)
    return np.nan_to_num(w)


def _hold(w: np.ndarray) -> np.ndarray:
    idx = (np.arange(len(w)) // REBALANCE) * REBALANCE
    return w[idx]


class Book:
    def __init__(self, close: np.ndarray, funding: np.ndarray, dates: pd.DatetimeIndex) -> None:
        self.ret = np.nan_to_num(close[1:] / close[:-1] - 1.0)  # bar t -> t+1
        self.ret = np.vstack([self.ret, np.zeros((1, close.shape[1]))])  # the last bar has no next bar: flat
        self.fund = np.where(np.isin(dates.hour, (0, 8, 16))[:, None], np.nan_to_num(funding), 0.0)
        self.dates = dates

    def pnl(self, w: np.ndarray) -> np.ndarray:
        """Per-bar net USD of a weight book held from bar t to t+1: gross - fee/slippage - funding (longs pay)."""
        w = _hold(w)
        turn = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1])))).sum(axis=1)
        return CAPITAL * ((w * self.ret).sum(axis=1) - COST * turn - (w * self.fund).sum(axis=1))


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
    return float(np.mean(x) / np.std(x)) if np.std(x) > 0 else 0.0


def _select(pool: list[int], score: dict[int, float], books: dict[int, np.ndarray], m: np.ndarray) -> list[int]:
    chosen: list[int] = []
    for i in sorted(pool, key=lambda j: -score[j]):
        if score[i] <= 0 or len(chosen) >= K:
            continue
        if all(abs(np.corrcoef(books[i][m], books[j][m])[0, 1]) < CORR_MAX for j in chosen):
            chosen.append(i)
    return chosen


def _composite(mats: dict[int, np.ndarray], ids: list[int], sign: dict[int, float]) -> np.ndarray:
    if not ids:
        return np.zeros_like(next(iter(mats.values())))
    return np.mean([_xs_rank_weights(sign[i] * mats[i]) for i in ids], axis=0)


def _block_signflip_p(diff: np.ndarray, rng: np.random.Generator, draws: int = 1000, block: int = 42) -> float:
    """One-sided p of mean(diff) > 0 under random sign flips of week-long blocks (keeps autocorrelation)."""
    n_blocks = int(np.ceil(len(diff) / block))
    obs = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(draws, n_blocks))
    flipped = (np.repeat(signs, block, axis=1)[:, :len(diff)] * diff).mean(axis=1)
    return float((1 + np.sum(flipped >= obs)) / (draws + 1))


def _dsr(x: np.ndarray, sr_trials: np.ndarray, n_trials: int) -> dict:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014), per-bar Sharpe."""
    sr = _sharpe(x)
    var = float(np.var(sr_trials, ddof=1)) if len(sr_trials) > 1 else 0.0
    g = 0.5772156649
    sr0 = np.sqrt(var) * ((1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    sk, ku = float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))
    z = (sr - sr0) * np.sqrt(len(x) - 1) / np.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr ** 2))
    return {"sr_per_bar": round(sr, 4), "sr_annual": round(sr * np.sqrt(6 * 365), 2), "sr0_per_bar": round(sr0, 4),
            "dsr": round(float(stats.norm.cdf(z)), 4), "n_trials": n_trials, "skew": round(sk, 2), "kurt": round(ku, 2)}


def analyze() -> None:
    z = np.load(OUT / "values.npz")
    meta = json.loads((OUT / "candidates.json").read_text())
    dates = pd.DatetimeIndex(pd.to_datetime(z["dates"], utc=True))
    assert dates.max() <= CUT
    book = Book(z["close"], z["funding"], dates)
    fwd = np.full_like(z["close"], np.nan)  # LABEL-bar forward return, NaN where it would cross the cut
    fwd[:-LABEL] = z["close"][LABEL:] / z["close"][:-LABEL] - 1.0
    split = _purged(dates)
    mats = {i: z[f"f{i}"] for i in range(len(meta))}
    clean = [i for i, c in enumerate(meta) if not c["full_sample_zscore"]]  # look-ahead factors never enter a pool
    st, hs, oos = split["search_train"], split["hidden_select"], split["inner_oos"]
    tri = np.array_split(np.flatnonzero(st), 3)
    res: dict = {"splits": {k: {"first": str(dates[m][0]), "last": str(dates[m][-1]), "bars": int(m.sum())}
                            for k, m in split.items()}, "purge_bars": PURGE}

    ic_st = {i: _ic(mats[i], fwd, st) for i in range(len(meta))}
    sign = {i: (1.0 if ic_st[i] >= 0 else -1.0) for i in ic_st}
    books = {i: book.pnl(_xs_rank_weights(sign[i] * mats[i])) for i in range(len(meta))}
    active = {i: float(np.mean(np.isfinite(mats[i]) & (mats[i] != 0))) for i in range(len(meta))}

    def stable(i: int) -> bool:
        subs = [np.zeros(len(dates), bool) for _ in tri]
        for s, idx in zip(subs, tri):
            s[idx] = True
        return all(np.sign(_ic(mats[i], fwd, s)) == np.sign(ic_st[i]) for s in subs)

    def mode_a(pool: list[int], st_mask: np.ndarray) -> tuple[list[int], list[int]]:
        score = {i: float(books[i][st_mask].sum()) if stable(i) else -1.0 for i in pool}
        pre = _select(pool, score, books, st_mask)
        final = []
        for i in pre:  # one-shot Hidden-Select filter: sign agreement and positive post-cost marginal dollars
            if np.sign(_ic(mats[i], fwd, hs)) != np.sign(ic_st[i]):
                continue
            rest = [j for j in pre if j != i]
            marginal = book.pnl(_composite(mats, rest + [i], sign))[hs].sum() - book.pnl(_composite(mats, rest, sign))[hs].sum()
            if marginal > 0:
                final.append(i)
        return pre, final

    def summary(ids: list[int], s: dict) -> dict:
        p = book.pnl(_composite(mats, ids, s))
        return {"n": len(ids), "factors": [meta[i]["name"] for i in ids],
                **{f"{k}_net_usd": round(float(p[m].sum()), 1) for k, m in split.items()},
                "oos_sharpe_annual": round(_sharpe(p[oos]) * np.sqrt(6 * 365), 2)}

    # --- A vs B ------------------------------------------------------------------------------------------------
    pre_a, final_a = mode_a(clean, st)
    hs_sign = {i: (1.0 if _ic(mats[i], fwd, hs) >= 0 else -1.0) for i in clean}
    hs_books = {i: book.pnl(_xs_rank_weights(hs_sign[i] * mats[i])) for i in clean}
    sel_b = _select(clean, {i: float(hs_books[i][hs].sum()) for i in clean}, hs_books, hs)
    res["A_train_only_then_one_shot_select"] = {**summary(final_a, sign), "before_select_filter": len(pre_a)}
    res["A_train_only_without_select_filter"] = summary(pre_a, sign)
    res["B_validation_visible"] = summary(sel_b, hs_sign)

    # --- retrospective rejection --------------------------------------------------------------------------------
    def retro(src: str) -> dict:
        ids = [i for i, c in enumerate(meta) if c["src"] == src]
        flip_hs = [i for i in ids if np.sign(_ic(mats[i], fwd, hs)) != np.sign(ic_st[i])]
        unstable = [i for i in ids if not stable(i)]
        neg_st = [i for i in ids if books[i][st].sum() <= 0]
        survive = [i for i in ids if i not in flip_hs and i not in unstable and i not in neg_st
                   and not meta[i]["full_sample_zscore"]]
        return {"n": len(ids), "full_sample_zscore_lookahead": sum(meta[i]["full_sample_zscore"] for i in ids),
                "unstable_train_subwindows": len(unstable), "nonpositive_train_net": len(neg_st),
                "train_vs_select_sign_flip": len(flip_hs), "survive_mode_A_gates": len(survive),
                "in_final_A": sum(1 for i in final_a if i in ids)}

    res["retro_rejection"] = {s: retro(s) for s in ("tensor_proto", "claude16", "opus16", "arm3")}

    # --- lookback caps ------------------------------------------------------------------------------------------
    caps = {}
    first_bar = dates[0]
    for cap in (240, 360, 720):
        pool = [i for i in clean if meta[i]["W"] <= cap]
        warm = first_bar + pd.Timedelta(hours=4 * cap)  # first bar with `cap` bars of history behind it
        st_cap = st & np.asarray(dates >= warm)
        _, fin = mode_a(pool, st_cap)
        caps[cap] = {"eligible_factors": f"{len(pool)}/{len(clean)}",
                     "train_bars_retained": f"{int(st_cap.sum())}/{int(st.sum())}", **summary(fin, sign)}
    res["lookback_caps"] = caps

    # --- single vs dual track -----------------------------------------------------------------------------------
    events = [i for i in clean if active[i] < 0.35]
    ev_ok = [i for i in events if books[i][st].sum() > 0]  # the sleeve admits events by post-cost train dollars
    always = [i for i in pre_a if i not in events]  # Search-Train-only base book: final_a can be empty
    single = book.pnl(_composite(mats, sorted(set(always) | set(ev_ok)), sign))
    dual = 0.75 * book.pnl(_composite(mats, always, sign)) + 0.25 * book.pnl(_composite(mats, ev_ok, sign))
    diff = (dual - single)[oos]
    rng = np.random.default_rng(20261201)
    n_configs = 2 + 3 + 2  # A, B, three caps, two tracks
    n_trials = len(meta) + sum(HISTORIC_TRIALS.values()) + n_configs
    sr_trials = np.array([_sharpe(books[i][oos]) for i in clean])
    res["tracks"] = {
        "always_on": [meta[i]["name"] for i in always], "event_factors": [meta[i]["name"] for i in events], "event_sleeve": [meta[i]["name"] for i in ev_ok],
        "single_oos_net_usd": round(float(single[oos].sum()), 1), "dual_oos_net_usd": round(float(dual[oos].sum()), 1),
        "marginal_dual_minus_single_usd": round(float(diff.sum()), 1),
        "placebo_block_signflip_p_one_sided": _block_signflip_p(diff, rng),
        "dsr_single": _dsr(single[oos], sr_trials, n_trials), "dsr_dual": _dsr(dual[oos], sr_trials, n_trials),
        "dsr_A": _dsr(book.pnl(_composite(mats, final_a, sign))[oos], sr_trials, n_trials),
        "n_trials_breakdown": {"experiment_candidates": len(meta), **HISTORIC_TRIALS, "configs": n_configs},
    }
    res["W_by_factor"] = {c["name"]: c["W"] for c in meta}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    {"values": values, "analyze": analyze}[sys.argv[1]]()
