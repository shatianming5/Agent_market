"""Per-loop external agent orchestration for the agentic factor workflow.

Each loop gets ``iterations/loop_XXXX/context/prepare.json`` plus ``prompt.md``
(with clean Search-Train structured JSON knowledge; N8 prose ``knowledge.md`` injection is disabled);
the agent (``claude`` CLI subprocess with ``cwd=loop_XXXX``, or the OpenAI-compatible API) probes ideas
with ``agent_probe`` and writes ``candidates.json``. Near-miss candidates get one directed repair through
``llm_miner_v2.build_refinement_prompt`` on the same agent channel.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from agent_market.factor_memory import FactorMemoryStore
from agent_market.freqai.expression_engine import allowed_expression_functions
from agent_market.freqai.llm_miner_v2 import FactorExample, build_refinement_prompt

from . import holdout_audit, mining, tensor_factor
from .knowledge import KNOWLEDGE_INJECTION_DISABLED, knowledge_injection_disabled
from .mining_state import CandidateRecord, MiningConfig

# Every channel is confined: `claude` by tool permissions (file tools stay in the loop directory, Bash runs only the
# probe, allowlisted environment), `openai` by having no tools. Permission confinement, not an OS sandbox.
AGENT_CHOICES = ("auto", "claude", "openai")
PROBE_PREFIX = f"{sys.executable} -m agent_market.factor_lab.agent_probe"
# Factor Lab evaluates expressions per-pair and performs cross-sectional ranking/neutralization downstream;
# exclude panel-grouped ops (full-sample on single-pair slices) and the full-sample `z` / `winsorize`; the probe
# rejects all of them as look-ahead (`agent_probe.lookahead_detail`).
_PER_PAIR_EXCLUDED_FUNCS = frozenset({"rank_xs", "zscore_xs", "corr_xs", "neutralize", "z", "winsorize"})
CANDIDATES_SCHEMA = {
    "candidates": [
        {"name": "short_id", "expression": "DSL expression over listed columns",
         "hypothesis": "economic mechanism", "orthogonality_claim": "why it is not an existing exposure/elite",
         "family": "one of the 7 families"},
    ],
}


def resolve_agent(cfg: MiningConfig) -> str:
    """Pick the agent channel or fail before any data work is done."""
    agent = str(cfg.agent or "auto").strip().lower()
    if agent not in AGENT_CHOICES:
        raise ValueError(f"unsupported --agent {agent!r}; choose from {', '.join(AGENT_CHOICES)}")
    if agent == "auto":
        if not shutil.which("claude"):
            raise RuntimeError(
                "agentic `mine` with `--agent auto` needs the `claude` CLI on PATH. Install it, or choose "
                "`--agent openai` (OpenAI-compatible API, no tools)."
            )
        agent = "claude"
    if agent == "claude" and not shutil.which("claude"):
        raise RuntimeError("Claude agent requires `claude` on PATH")
    return agent


def loop_dir(root: Path, loop: int) -> Path:
    return root / "iterations" / f"loop_{loop:04d}"


def probe_command(context_path: Path) -> str:
    return f'{PROBE_PREFIX} --context {context_path} --expr="<EXPR>"'


# Everything a factor card may show an agent. Cards a run may show are dated no later than its search cut
# (`val3[0]` minus the embargo), so their metrics are search-period ones: `gate_pass` (written by older runs only
# after REAL_TEST3 passed), `metrics.holdout_ic` and anything else a card carries never selects, orders or
# appears in a prompt.
PROMPT_CARD_FIELDS = ("card_id", "name", "expression", "hypothesis", "timeframe", "universe", "category_tags")
PROMPT_CARD_METRICS = ("weighted_score", "oos_ic", "neutralized_ic", "exposure_r2")


def tensor_probe_command(context_path: Path) -> str:
    return f"{PROBE_PREFIX} --context {context_path} --tensor-file candidates.py"


def memory_examples(store: FactorMemoryStore, cfg: MiningConfig) -> Dict[str, List[Dict[str, Any]]]:
    def score(card: Mapping[str, Any]) -> float:  # search-period fitness
        value = (card.get("metrics") or {}).get("weighted_score")
        return float(value) if isinstance(value, (int, float)) else 0.0

    # Only cards dated no later than this run's search cut (`val3[0]` minus the embargo): another tag's search
    # period can cover this run's VAL3 or REAL_TEST3, and a card that a VAL3 selection wrote is dated at the
    # pre-holdout cut. A card without `search_cut` (written before it existed) says nothing, so it is left out.
    cut = holdout_audit.search_cut(cfg)

    def before_cut(card: Mapping[str, Any]) -> bool:
        return bool(card.get("search_cut")) and pd.Timestamp(card["search_cut"]) <= cut

    cards = [c for c in store.factor_cards
             if str(c.get("timeframe") or "").strip() == str(cfg.timeframe).strip() and before_cut(c)]
    factor_cards = [
        {**{k: card.get(k) for k in PROMPT_CARD_FIELDS},
         "metrics": {k: v for k, v in (card.get("metrics") or {}).items() if k in PROMPT_CARD_METRICS}}
        for card in sorted(cards, key=score, reverse=True)[:5]
    ]
    avoid = []
    cards = store.query_failure_cards(top_n=len(store.failure_cards), timeframe=cfg.timeframe)
    # Older runs wrote REAL_TEST3 (stage "holdout") failure cards; they must never reach the agent.
    for card in [c for c in cards if (c.get("detail") or {}).get("stage") != "holdout" and before_cut(c)][:10]:
        detail = card.get("detail") or {}
        avoid.append({
            "expression": detail.get("expression", ""),
            "reasons": list(detail.get("reasons") or []),
            "stage": detail.get("stage", ""),
            "repair_recipe": card.get("repair_recipe") or {},
        })
    return {"factor_cards": factor_cards, "avoid_examples": avoid}


def write_context(
    ldir: Path,
    *,
    tag: str,
    loop: int,
    cfg: MiningConfig,
    panel_path: Path,
    panel_max_date: str,
    cut: str,
    allowed_columns: Sequence[str],
    feature_stats: Mapping[str, Mapping[str, Any]],
    usable_features: Sequence[str],
    survivors: Sequence[CandidateRecord],
    memory: Mapping[str, Any],
    rejection_stats: Mapping[str, int],
    clean_knowledge: Sequence[Mapping[str, Any]] = (),
    knowledge: str = "",
) -> Dict[str, Any]:
    del knowledge  # N8 prose knowledge.md injection is permanently disabled

    ctx_path = ldir / "context" / "prepare.json"
    elites = sorted(survivors, key=lambda c: mining._portfolio_key(c, "portfolio"), reverse=True)[:10]  # noqa: SLF001
    family_counts = mining._family_distribution(survivors)  # noqa: SLF001
    target = max(1, int(cfg.top_k) // len(mining.DEFAULT_FAMILIES))
    context = {
        "version": "factor-agent-loop-v2",
        "tag": tag,
        "loop": loop,
        "knowledge_injection_disabled": True,
        "probe_basis": str(getattr(cfg, "purify_basis", "lean_k2") or "lean_k2"),
        "max_warmup_bars": int(getattr(cfg, "max_warmup_bars", 360) or 360),
        "panel_path": str(panel_path),
        "panel_max_date": panel_max_date,
        "search_cut": cut,
        "label_period": int(cfg.label_period),
        "embargo_bars": int(cfg.embargo_bars),
        # No run config here: the probe reads it from the prepare stage's file, and VAL3 / REAL_TEST3 dates stay out.
        "train3": list(cfg.train3),
        "validation_windows": [list(w) for w in cfg.val_windows],  # inner TRAIN3 windows (the search view)
        "allowed_columns": sorted(allowed_columns),
        "allowed_functions": sorted(allowed_expression_functions() - _PER_PAIR_EXCLUDED_FUNCS),
        "feature_stats": {k: dict(v) for k, v in feature_stats.items()},
        "feature_dictionary": [
            {"name": c, "coverage": float(feature_stats.get(c, {}).get("coverage", 1.0) or 0.0),
             "rows": int(feature_stats.get(c, {}).get("finite_count", 0) or 0)}
            for c in usable_features
        ],
        "family_quota_gaps": {f: max(0, target - int(family_counts.get(f, 0))) for f in mining.DEFAULT_FAMILIES},
        "pool": [{"expression": c.expression, "family": c.primary_family, "neutralized_ic": c.neutralized_ic,
                  "oos_ic": c.oos_ic, "exposure_r2": c.exposure_r2, "hypothesis": c.hypothesis} for c in elites],
        "factor_cards": list(memory.get("factor_cards") or []),
        "avoid_examples": list(memory.get("avoid_examples") or []),
        "clean_knowledge": [dict(r) for r in clean_knowledge],
        "last_rejection_stats": dict(rejection_stats),
        "request_count": int(cfg.llm_per_loop or 6),
        "probe_command": probe_command(ctx_path),
        "candidates_path": str(ldir / "candidates.json"),
        "candidates_schema": CANDIDATES_SCHEMA,
    }
    if cfg.factor_kind == "tensor":
        context.update(
            factor_kind="tensor", probe_command=tensor_probe_command(ctx_path),
            candidates_path=str(ldir / "candidates.py"), ops_signatures=list(tensor_factor.OPS_SIGNATURES),
            np_functions=sorted(n for n in vars(tensor_factor.NP) if not n.startswith("_")),
            kernel_cache_dir=str(ldir.parents[1] / "workflow" / "tensor_kernel_cache"),
        )
    ctx_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_path.write_text(json.dumps(context, indent=2, default=str), encoding="utf-8")
    render = render_tensor_prompt if cfg.factor_kind == "tensor" else render_prompt
    (ldir / "prompt.md").write_text(render(context), encoding="utf-8")
    return context


def render_prompt(ctx: Mapping[str, Any], knowledge: str = "") -> str:
    del knowledge  # N8 prose knowledge.md injection is permanently disabled
    feats = ", ".join(f"{f['name']}(cov={f['coverage']:.2f})" for f in ctx["feature_dictionary"][:200])
    elites = "\n".join(f"- [{e['family']}] neutral_ic={e['neutralized_ic']:+.4f} {e['expression']}" for e in ctx["pool"]) or "- (none yet)"
    avoid = "\n".join(f"- {a['expression']}  reasons={a['reasons']}" for a in ctx["avoid_examples"]) or "- (none)"
    cards = "\n".join(f"- {c.get('expression')}" for c in ctx["factor_cards"]) or "- (none)"
    clean_entries = list(ctx.get("clean_knowledge") or [])[:8]
    clean_block = json.dumps(clean_entries, indent=2, default=str) if clean_entries else "[]"
    return f"""# Factor mining loop {ctx['loop']} (tag {ctx['tag']})

You are a quantitative researcher. Propose up to {ctx['request_count']} NEW, orthogonal alpha factors.
Data ends at {ctx['panel_max_date']} (search cut {ctx['search_cut']}); the validation window (VAL3) and the holdout are not available to you.
Labels are {ctx['label_period']}-bar forward returns. Evaluation uses {ctx.get('probe_basis', 'lean_k2')} cross-sectional purification on TRAIN3, validated on the last third of TRAIN3.
The probe enforces warmup_bars <= {ctx.get('max_warmup_bars', 360)}, canonical AST body dedup, XS Newey-West |t| >= 1.96 (maxlags=12), train/val sign consistency, and damped net hurdle (reb=12, lam=0.0).

## Allowed columns
open, high, low, close, volume, {feats}

## Allowed DSL functions (case-sensitive, evaluated per pair; cross-sectional ranking & exposure neutralization run automatically downstream — do NOT search outside this directory)
- Rolling / time-series: `roll_mean(x, w)` (alias `rolling_mean`), `roll_std(x, w)` (alias `rolling_std`), `rolling_sum(x, w)`, `rolling_max(x, w)`, `rolling_min(x, w)`, `ema(x, span)`, `decay_linear(x, w)`, `ts_z(x, w)`, `zscore(x, w)` (always pass 2 args `w`), `robust_z(x, w)`, `shift(x, n)` (`n >= 0` int), `diff(x, n)` (`n > 0` int), `pct_change(x, n)` (`n > 0` int)
- Elementwise / conditional: `clip(x, lo, hi)`, `ifelse(cond, a, b)`, `abs(x)`, `sign(x)`, `sqrt(x)`, `log(x)`, `log1p(x)`, `exp(x)`, `tanh(x)`
- Microstructure proxies: `fill_prob(offset, horizon)`, `impact_proxy(w)`, `queue_pos_proxy()`
- Operators: `+ - * / % ** // > >= < <= == !=` (numeric constants only; no keyword arguments; `rank_xs`/`zscore_xs`/`corr_xs`/`neutralize` (whatever their arguments), `z`, one-argument `zscore` and `winsorize` use the whole sample on per-pair slices and are rejected as look-ahead: use `ts_z(x, w)`)

## Family quota gaps (target count still missing)
{json.dumps(ctx['family_quota_gaps'])}

## Current elite pool (do not resubmit near-duplicates)
{elites}

## Factors selected by earlier runs (from memory)
{cards}

## Avoid these (failed before)
{avoid}

## Clean Search-Train causal knowledge (structured JSON ledger)
```json
{clean_block}
```

## Last loop rejection stats
{json.dumps(ctx['last_rejection_stats'])}

## Probe before you submit
Run each probe as a single standalone command from this directory (no `;`, `&&`, `||`, pipes, `python -c`, or shell loops; always use `--expr="..."` with `=` so leading `-` is never parsed as a flag):
    {ctx['probe_command']}
It prints JSON with passes, rejection_reasons, repair_hints, max_corr_to_pool and collision_expression.

## Deliverable
Write {ctx['candidates_path']} with exactly this JSON shape:
{json.dumps(ctx['candidates_schema'], indent=2)}
Optionally write analysis.md next to it. Do not write any other files.
"""


TENSOR_EXAMPLE = '''"""loop candidates"""
def vol_squeeze(raw, ops, w):
    r = ops.pct_change(raw["close"], 1)
    return ops.xs_rank(-ops.roll_std(r, w))

CANDIDATES = [
    {"fn": vol_squeeze, "name": "vol_squeeze", "family": "volatility",
     "hypothesis": "economic mechanism", "orthogonality_claim": "why it is not an existing exposure/elite",
     "params": [{"w": 12}, {"w": 48}]},
]
'''


def render_tensor_prompt(ctx: Mapping[str, Any], knowledge: str = "") -> str:
    """Tensor-mode prompt: same research brief as :func:`render_prompt`, (T, N) function contract instead of DSL."""
    del knowledge
    base = render_prompt(ctx)
    head = base[:base.index("## Allowed columns")]
    middle = base[base.index("## Family quota gaps"):base.index("## Probe before you submit")]
    feats = ", ".join(f"{f['name']}(cov={f['coverage']:.2f})" for f in ctx["feature_dictionary"][:200])
    return f"""{head}## Factor form: Python functions over (T, N) matrices
Each candidate is a top-level `def name(raw, ops, **params)` returning a float64 ndarray of shape (T, N):
T = bar dates (oldest first), N = pairs. Elite-pool and memory entries below may be DSL strings or
`tensor:{{...}}` records; both are factors.

`raw` (read-only; read only as `raw["<column>"]` or `raw[p]` for an unmodified string param `p`): each column is a (T, N) float64 matrix (NaN where a pair has no bar) for
open, high, low, close, volume, {feats};
plus `raw["pairs"]` (tuple of N names), `raw["btc_idx"]` / `raw["eth_idx"]` (column index or None), `raw["dates"]`.
Labels and forward returns are not in `raw`. `cg_taker_buy_usd` / `cg_taker_sell_usd` are Binance taker volume
priced at the bar's close (one exchange, so prefer unit-free forms such as `buy / (buy + sell)`).

`ops` (causal, NaN-aware, time ops run down each column, xs_ ops across each row):
{chr(10).join("- `ops." + s + "`" for s in ctx["ops_signatures"])}
`np` gives only: {", ".join(ctx["np_functions"])}.
Every parameter comes from `params` (no default values, no state kept between calls).
Allowed Python: assignments, arithmetic, comparisons, if/for/while, comprehensions, lambdas, and the builtins
abs, bool, dict, enumerate, float, int, len, list, max, min, range, round, sum, tuple, zip. No imports, no
attribute assignment, no try/with/class/global, no dunder names, no I/O.

Gates (each variant): AST whitelist; a {tensor_factor.DEFAULT_TIMEOUT_S:g}s wall-clock limit; warmup_bars <= {ctx.get('max_warmup_bars', 360)}; float (T, N) output
without inf; prefix invariance (the output before a cut must not change when rows after the cut change,
tested at three cuts including one at 90% of the rows, so no centred windows, negative shifts, full-sample normalisation or `np.roll` forward)
-> `lookahead_violation`; canonical AST body dedup; active_coverage_frac >= 0.85 (post-warmup active coverage); then XS Newey-West |t| >= 1.96, sign consistency, damped net hurdle, and pool correlation < 0.85.

Keep the lookback short: at most 360 bars in total, nested windows added up, so warm-up does not eat TRAIN3
rows. An ewm counts its whole decay tail (about 14 x span bars, so span <= 25; event_ewm about 40 x halflife,
so halflife <= 9). Avoid the slow recursive or cumulative columns feat_kama_pct_*, feat_psar_ratio and
feat_obv_delta_*: live, they need thousands of warm-up bars, more than an exchange returns in one candle fetch.

## Candidate file
Write `candidates.py` in this directory in exactly this form (top-level defs plus one CANDIDATES literal;
`params` is one dict or a list of dicts, each dict is a variant named `<name>_<i>`):
```python
{TENSOR_EXAMPLE}```

{middle}## Probe before you submit
Write candidates.py first, then run this single standalone command from this directory (no `;`, `&&`, `||`,
pipes, `python -c`, or shell loops):
    {ctx['probe_command']}
It prints a compact JSON table: one row per variant with passes, rejection_reasons, val_ic, train_ic,
neutralized_ic, xs_nw_tstat, damped_net_pnl_usd, warmup_bars, exposure_r2, sign_agree, turnover, active_frac, active_coverage_frac, max_corr_to_pool and collision_expression.
Edit candidates.py and probe again as often as you need.

## Deliverable
Leave {ctx['candidates_path']} holding at most {ctx['request_count']} variants in total.
Optionally write analysis.md next to it. Do not write any other files.
"""


def _run(cmd: List[str], cwd: Path, env: Mapping[str, str], cfg: MiningConfig) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), env=dict(env), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=max(120.0, float(cfg.stale_timeout) + 300.0), check=False,
    )


def run_agent(agent: str, workdir: Path, prompt: str, cfg: MiningConfig) -> str:
    """Run one agent turn in ``workdir``; returns the agent's text and saves agent_response.txt."""
    workdir.mkdir(parents=True, exist_ok=True)
    response = workdir / "agent_response.txt"
    if agent == "openai":
        from agent_market.freqai.llm import LLMConfig, request_completion

        llm_kwargs: Dict[str, Any] = {
            "provider": "openai_compatible",
            "timeout": cfg.llm_timeout,
            "retries": cfg.llm_retries,
        }
        if int(getattr(cfg, "llm_max_tokens", 0) or 0) > 0:
            llm_kwargs["max_tokens"] = int(cfg.llm_max_tokens)
        if str(getattr(cfg, "llm_reasoning_effort", "") or "").strip():
            llm_kwargs["reasoning_effort"] = str(cfg.llm_reasoning_effort).strip()
        llm = LLMConfig(**llm_kwargs)
        llm.model = cfg.agent_model or llm.model
        text, _meta = request_completion(prompt, llm)
        response.write_text(text, encoding="utf-8")
        return text
    if agent == "claude":
        cmd = ["claude", "-p", prompt, "--max-turns", str(int(cfg.max_turns)),
               # --restricted confines file tools to cwd and ignores user/project settings;
               # --safe-mode disables CLAUDE.md, skills, installed plugins, hooks, and MCP servers;
               # dontAsk denies every tool call not explicitly allowed below.
               "--restricted", "--safe-mode", "--strict-mcp-config", "--permission-mode", "dontAsk",
               "--tools", "Read,Write,Edit,Glob,Grep,Bash"]
        if cfg.agent_model:
            cmd += ["--model", cfg.agent_model]
        cmd += ["--allowedTools", "Read", "Write", "Edit", "Glob", "Grep", f"Bash({PROBE_PREFIX}:*)"]
        # Allowlisted env: Claude CLI auth needs only HOME (its credentials file); no tokens or API keys leak in.
        env = {
            k: v for k, v in os.environ.items()
            if k in {
                "HOME", "PATH", "LANG", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            } or k.startswith(("LC_", "AGENT_MARKET_"))
        }
        for _thr_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(_thr_var, "1")
        proc = _run(cmd, workdir, env, cfg)
        out_text = proc.stdout or ""
        response.write_text(out_text, encoding="utf-8")
        if proc.returncode != 0 and "Reached max turns" not in out_text:
            raise RuntimeError(f"claude CLI failed with exit code {proc.returncode}; see {response}")
        return out_text
    raise ValueError(f"unsupported agent {agent!r}; choose from claude, openai")


def _json_object(text: str, *, required_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """First JSON dict (optionally containing ``required_key``) in ```json fenced blocks, else in raw text."""
    text = text or ""
    decoder = json.JSONDecoder()
    for chunk in [*re.findall(r"```json\s*(.*?)```", text, re.DOTALL), text]:
        for match in re.finditer(r"\{", chunk):
            try:
                data, _ = decoder.raw_decode(chunk, match.start())
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and (required_key is None or required_key in data):
                return data
    return None


def read_candidates(path: Path, *, response_text: str = "") -> List[Dict[str, str]]:
    """Validate ``candidates.json`` (or, for the API channel, the JSON in the response)."""
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = _json_object(response_text, required_key="candidates")
        if payload is None:
            raise RuntimeError(f"agent did not write required {path}")
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    rows = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f'{path} must be {{"candidates": [...]}}')
    out = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not str(row.get("expression") or "").strip():
            raise ValueError(f"{path}: candidate #{i} needs a non-empty expression")
        out.append({k: str(row.get(k) or "").strip()
                    for k in ("name", "expression", "hypothesis", "orthogonality_claim", "family")})
    return out


def repair_near_miss(
    agent: str,
    ldir: Path,
    probe: Mapping[str, Any],
    candidate: Mapping[str, str],
    ctx: Mapping[str, Any],
    cfg: MiningConfig,
) -> Optional[Dict[str, str]]:
    """One directed residual repair of the best near-miss via build_refinement_prompt."""
    rdir = ldir / "repair"
    out_path = rdir / "repair.json"
    factor = FactorExample(
        name=candidate.get("name") or "near_miss",
        expression=str(probe["expression"]),
        category=str(probe.get("family") or "evolved"),
        abs_ic=abs(float(probe.get("raw_ic", 0.0))),
        oos_ic=float(probe.get("oos_ic", 0.0)),
        raw_ic=float(probe.get("raw_ic", 0.0)),
        neutralized_ic=float(probe.get("neutralized_ic", 0.0)),
        residual_ic_ratio=float(probe.get("residual_ic_ratio", 0.0)),
        exposure_r2=float(probe.get("exposure_r2", 0.0)),
        max_exposure_corr=float(probe.get("max_exposure_corr", 0.0)),
    )
    hints = probe.get("repair_hints") or {}
    critique = {
        "overfit_risk": "low" if int(probe.get("sign_agree", 0)) >= int(cfg.sign_gate) else "medium",
        "redundancy_with_library": f"max_corr_to_pool={float(probe.get('max_corr_to_pool', 0.0)):.2f}",
        "one_line_verdict": "strong raw signal rejected by " + ", ".join(probe.get("rejection_reasons") or []),
        # 4 = one generic hint + one per specific near-miss reason (exposure R2, residual ratio, IC sign flip)
        "revision_suggestion": " ".join(list(hints.get("mutation_hints") or [])[:4]),
    }
    glossary = ", ".join(f["name"] for f in ctx["feature_dictionary"][:200])
    prompt = build_refinement_prompt(factor=factor, critique=critique, feature_glossary=glossary)
    funcs = ", ".join(ctx.get("allowed_functions") or [])
    prompt += f"\n\nAllowed DSL functions (case-sensitive): {funcs}\nProbe with: {ctx['probe_command']}\nWrite the JSON object to {out_path}.\n"
    if not out_path.exists():
        text = run_agent(agent, rdir, prompt, cfg)
        data = _json_object(text) if not out_path.exists() else None
    else:
        data = None
    if out_path.exists():
        data = _json_object(out_path.read_text(encoding="utf-8"))
    (rdir / "refinement_prompt.md").write_text(prompt, encoding="utf-8")
    if not data or not str(data.get("expression") or "").strip():
        return None
    return {
        "name": str(data.get("name") or f"{factor.name}_repair"),
        "expression": str(data["expression"]).strip(),
        "hypothesis": str(data.get("rationale") or candidate.get("hypothesis") or ""),
        "orthogonality_claim": f"residual repair of {factor.expression}",
        "family": "",
    }
