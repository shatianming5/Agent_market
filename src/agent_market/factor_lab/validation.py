"""Factor validation: sub-period IC stability + random baseline + correlation."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .paths import KUCOIN_DIR, FEATURE_FILE, DEFAULT_PAIRS

_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path: sys.path.insert(0, _SRC)
from agent_market.freqai.expression_engine import safe_eval_expression
from .tensor_factor import factor_expression

from . import tensor_factor
from agent_market.freqai.features import apply_configured_features


def _spearman(x, y):
    mask = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 100: return float("nan")
    xa, ya = x[mask], y[mask]
    if xa.std() == 0 or ya.std() == 0: return float("nan")
    return float(xa.rank(method="average").corr(ya.rank(method="average")))


def _load_big():
    feat_cfg = json.loads(FEATURE_FILE.read_text(encoding="utf-8-sig"))
    frames = []
    for pair in DEFAULT_PAIRS:
        f = KUCOIN_DIR / f"{pair.replace('/', '_')}-1h.feather"
        if not f.exists(): continue
        df = pd.read_feather(f)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df = df.reset_index(drop=True)
        df = apply_configured_features(df, feat_cfg)
        df["__pair__"] = pair
        frames.append(df)
    big = pd.concat(frames, ignore_index=True)
    big["date"] = pd.to_datetime(big["date"], utc=True)
    big["__lbl__"] = (big.groupby("__pair__")["close"].shift(-12) / big["close"]) - 1.0
    return big


def _eval_period(big: pd.DataFrame, expr: str, start: str, end: str, label_col: str = "__lbl__"):
    ics = []
    # a tensor factor runs once on the whole (T, N) panel; a failure there is an error, not a skipped pair
    whole = tensor_factor.factor_values(big, expr) if tensor_factor.is_tensor(expr) else None
    for pair in big["__pair__"].drop_duplicates():
        sub = big.loc[big["__pair__"] == pair]
        if whole is not None:
            series = whole.loc[sub.index]
        else:
            try: series = safe_eval_expression(expr, sub)
            except Exception: continue
        m = ((sub["date"] >= pd.Timestamp(start, tz="UTC"))
             & (sub["date"] < pd.Timestamp(end, tz="UTC")))
        ic = _spearman(series[m.values], sub.loc[m, label_col])
        if not np.isnan(ic): ics.append(ic)
    return (float(np.mean(ics)) if ics else float("nan"),
            sum(1 for ic in ics if ic * (np.mean(ics) if ics else 0) > 0),
            len(ics))


def validate(
    expressions_file: Path,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    real_test3: Optional[Tuple[str, str]] = None,
) -> Dict:
    """Full validation: sub-period stability + random baseline over an explicit window."""
    if real_test3 is None:
        if not start or not end:
            raise ValueError("validate() requires explicit start and end (or real_test3=(start, end)); no DEFAULT_REAL_TEST3 fallback")
        real_test3 = (str(start), str(end))
    d = json.loads(Path(expressions_file).read_text(encoding="utf-8-sig"))
    exprs = d.get("expressions", [])
    if not exprs:
        return {"error": "no expressions"}

    print(f"[validate] loading features...")
    big = _load_big()
    return validate_panel(big, exprs, real_test3=real_test3)


def validate_panel(
    big: pd.DataFrame,
    exprs: List[Dict],
    *,
    real_test3: Tuple[str, str],
    label_col: str = "__lbl__",
    base_feats: Optional[Sequence[str]] = None,
    n_random: Optional[int] = None,
    window_role: str = "window",
) -> Dict:
    """Sub-period stability + random baseline on any panel (any timeframe/venue/pairs)."""
    if not isinstance(real_test3, (tuple, list)) or len(real_test3) != 2 or not real_test3[0] or not real_test3[1]:
        raise ValueError(f"validate_panel requires explicit (start, end) real_test3 window, got {real_test3!r}")
    rt_start, rt_end = real_test3
    s = pd.Timestamp(rt_start)
    e = pd.Timestamp(rt_end)
    if e <= s:
        raise ValueError(f"validate_panel requires start < end, got {real_test3!r}")
    from . import holdout_audit

    if holdout_audit._should_record_look():  # noqa: SLF001
        holdout_audit.record_window_look(
            "validate_panel",
            rt_start,
            rt_end,
            source="validation.validate_panel",
            fingerprint_payload={
                "n_factors": len(exprs),
                "expressions": [factor_expression(ex) for ex in exprs],
                "label_col": label_col,
                "window": [str(rt_start), str(rt_end)],
            },
            window_role=window_role,
            top_level=True,
        )
    cut1 = s + (e - s) / 3
    cut2 = s + 2 * (e - s) / 3
    _fmt = lambda d: d.strftime("%Y-%m-%d") if d == d.normalize() else d.isoformat()
    PERIODS = {
        f"Slice-1 {_fmt(s)[2:]}": (_fmt(s), _fmt(cut1)),
        f"Slice-2 {_fmt(cut1)[2:]}": (_fmt(cut1), _fmt(cut2)),
        f"Slice-3 {_fmt(cut2)[2:]}": (_fmt(cut2), _fmt(e)),
    }

    print(f"\n[validate] sub-period IC stability across {len(exprs)} factors")
    print(f"{'name':<6} ", end="")
    for name in PERIODS: print(f"{name:<14}", end="")
    print("consistent?")
    print("-" * 90)
    stable = 0; flipping = 0
    per_factor = {}
    for e in exprs:
        name = e.get("name", "?")
        signs = []
        row = f"{name:<6} "
        for label, (s, eend) in PERIODS.items():
            ic, _, _ = _eval_period(big, factor_expression(e), s, eend, label_col)
            per_factor.setdefault(name, {})[label] = ic
            if not np.isnan(ic):
                signs.append(1 if ic > 0 else -1)
            row += f"IC={ic:+.3f}    "
        per_factor.setdefault(name, {})["stable"] = len(signs) == 3 and len(set(signs)) == 1
        if per_factor[name]["stable"]:
            stable += 1; row += "✓ YES"
        else:
            flipping += 1; row += "✗ FLIPS"
        print(row)

    # Random baseline
    n_random = int(n_random or len(exprs))
    print(f"\n[validate] random baseline ({n_random} random factors)")
    rng = random.Random(42)
    base_feats = list(base_feats or ["rsi_14","adx_14","ema_pct_12","macd_diff","atr_norm_14",
                                     "ema_spread","di_spread","momentum_12","volume_ratio_20"])
    wrappers = ["z","sign","ema","tanh"]
    ops = ["+","-","*"]
    rnd_ics = []
    for _ in range(n_random):
        n = rng.randint(2, 3)
        feats = rng.sample(base_feats, min(n, len(base_feats)))
        terms = []
        for f in feats:
            w = rng.choice(wrappers + [None])
            if w == "ema": terms.append(f"ema({f}, 12)")
            elif w is None: terms.append(f)
            else: terms.append(f"{w}({f})")
        expr = terms[0]
        for t in terms[1:]:
            expr = f"({expr}) {rng.choice(ops)} ({t})"
        ic, _, _ = _eval_period(big, expr, rt_start, rt_end, label_col)
        if not np.isnan(ic): rnd_ics.append(abs(ic))

    # Use the FULL REAL_TEST3 region as the reference IC for each factor
    # (avoids measuring only the first slice — fairer comparison with random).
    factor_ics = []
    for name in per_factor:
        ic_full, _, _ = _eval_period(big, next(factor_expression(e) for e in exprs if e["name"] == name), rt_start, rt_end, label_col)
        per_factor[name]["full"] = ic_full
        if not np.isnan(ic_full): factor_ics.append(abs(ic_full))
    factor_ics = [x for x in factor_ics if not np.isnan(x)]

    summary = {
        "n_factors": len(exprs),
        "sign_stable": stable,
        "sign_flipping": flipping,
        "mean_abs_ic": float(np.mean(factor_ics)) if factor_ics else 0,
        "random_mean_ic": float(np.mean(rnd_ics)) if rnd_ics else 0,
        "n_random_valid": len(rnd_ics),  # random expressions that produced a usable IC
        "ic_lift_vs_random": float(np.mean(factor_ics) / (np.mean(rnd_ics) + 1e-9)) if rnd_ics and factor_ics else 0,
        "per_factor": per_factor,
        "periods": PERIODS,
    }
    print(f"\nSummary: {stable}/{len(exprs)} stable | mean |IC|={summary['mean_abs_ic']:.3f} "
          f"| random={summary['random_mean_ic']:.3f} | lift={summary['ic_lift_vs_random']:.2f}x")
    return summary
