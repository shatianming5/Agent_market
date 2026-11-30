"""Per-loop external agent orchestration for the agentic factor workflow.

Each loop gets ``iterations/loop_XXXX/context/prepare.json`` plus ``prompt.md``;
the agent (``opencode`` / ``hermes`` / ``claude`` CLI subprocess with ``cwd=loop_XXXX``, or
the OpenAI-compatible API) probes ideas with ``agent_probe`` and writes
``candidates.json``. Near-miss candidates get one directed repair through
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

from agent_market.factor_memory import FactorMemoryStore
from agent_market.freqai.expression_engine import allowed_expression_functions
from agent_market.freqai.llm_miner_v2 import FactorExample, build_refinement_prompt

from . import mining, tensor_factor
from .mining_state import CandidateRecord, MiningConfig
from .strategy_loop.config import (
    _hermes_cli_env,
    _hermes_model,
    _opencode_cli_env,
    _prepare_hermes_run_home,
)

AGENT_CHOICES = ("auto", "opencode", "hermes", "claude", "openai")
PROBE_PREFIX = f"{sys.executable} -m agent_market.factor_lab.agent_probe"
# Factor Lab evaluates expressions per-pair and performs cross-sectional ranking/neutralization downstream;
# exclude panel-grouped ops (constant/NaN on single-pair slices) and full-slice 1-arg `z` (non-rolling).
_PER_PAIR_EXCLUDED_FUNCS = frozenset({"rank_xs", "zscore_xs", "corr_xs", "neutralize", "z"})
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
        found = [name for name in ("opencode", "hermes") if shutil.which(name)]
        if not found:
            raise RuntimeError(
                "agentic `mine` needs an external agent CLI but neither `opencode` nor `hermes` is on PATH. "
                "Install one of them, pass `--agent claude` (Claude Code CLI) or `--agent openai` (OpenAI-compatible API), "
                "or pass `--legacy-loop` for the previous batch miner."
            )
        agent = found[0]
        # An opencode without a configured model falls through to hermes when hermes exists.
        if agent == "opencode" and "hermes" in found and not (cfg.agent_model or _opencode_cli_env().get("OPENCODE_MODEL")):
            agent = "hermes"
    if agent == "opencode":
        env = _opencode_cli_env()
        if not (cfg.agent_model or env.get("OPENCODE_MODEL")):
            raise RuntimeError("OpenCode agent needs --model or OPENCODE_MODEL")
        if not shutil.which("opencode") and (cfg.opencode_mode == "cli" or not env.get("OPENCODE_URL")):
            raise RuntimeError("OpenCode agent requires `opencode` on PATH (or OPENCODE_URL with --opencode-mode sdk)")
    if agent == "hermes" and not shutil.which("hermes"):
        raise RuntimeError("Hermes agent requires `hermes` on PATH")
    if agent == "claude" and not shutil.which("claude"):
        raise RuntimeError("Claude agent requires `claude` on PATH")
    return agent


def loop_dir(root: Path, loop: int) -> Path:
    return root / "iterations" / f"loop_{loop:04d}"


def probe_command(context_path: Path) -> str:
    return f'{PROBE_PREFIX} --context {context_path} --expr="<EXPR>"'


def tensor_probe_command(context_path: Path) -> str:
    return f"{PROBE_PREFIX} --context {context_path} --tensor-file candidates.py"


def memory_examples(store: FactorMemoryStore, cfg: MiningConfig) -> Dict[str, List[Dict[str, Any]]]:
    factor_cards = store.query_factor_cards(top_n=5, timeframe=cfg.timeframe, require_gate_pass=True)
    avoid = []
    cards = store.query_failure_cards(top_n=len(store.failure_cards), timeframe=cfg.timeframe)
    # Older runs wrote REAL_TEST3 (stage "holdout") failure cards; they must never reach the agent.
    for card in [c for c in cards if (c.get("detail") or {}).get("stage") != "holdout"][:10]:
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
) -> Dict[str, Any]:
    from dataclasses import asdict

    ctx_path = ldir / "context" / "prepare.json"
    elites = sorted(survivors, key=lambda c: mining._portfolio_key(c, "portfolio"), reverse=True)[:10]  # noqa: SLF001
    family_counts = mining._family_distribution(survivors)  # noqa: SLF001
    target = max(1, int(cfg.top_k) // len(mining.DEFAULT_FAMILIES))
    context = {
        "version": "factor-agent-loop-v1",
        "tag": tag,
        "loop": loop,
        "panel_path": str(panel_path),
        "panel_max_date": panel_max_date,
        "pre_holdout_cut": cut,
        "real_test3_start": cfg.real_test3[0],
        "label_period": int(cfg.label_period),
        "embargo_bars": int(cfg.embargo_bars),
        "config": asdict(cfg),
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


def render_prompt(ctx: Mapping[str, Any]) -> str:
    feats = ", ".join(f"{f['name']}(cov={f['coverage']:.2f})" for f in ctx["feature_dictionary"][:200])
    elites = "\n".join(f"- [{e['family']}] neutral_ic={e['neutralized_ic']:+.4f} {e['expression']}" for e in ctx["pool"]) or "- (none yet)"
    avoid = "\n".join(f"- {a['expression']}  reasons={a['reasons']}" for a in ctx["avoid_examples"]) or "- (none)"
    cards = "\n".join(f"- {c.get('expression')}" for c in ctx["factor_cards"]) or "- (none)"
    return f"""# Factor mining loop {ctx['loop']} (tag {ctx['tag']})

You are a quantitative researcher. Propose up to {ctx['request_count']} NEW, orthogonal alpha factors.
Data ends at {ctx['panel_max_date']} (pre-holdout cut {ctx['pre_holdout_cut']}); the holdout window is not available to you.
Labels are {ctx['label_period']}-bar forward returns. Evaluation is locked to TRAIN3 + VAL3 composite IC with exposure neutralization.

## Allowed columns
open, high, low, close, volume, {feats}

## Allowed DSL functions (case-sensitive, evaluated per pair; cross-sectional ranking & exposure neutralization run automatically downstream — do NOT search outside this directory)
- Rolling / time-series: `roll_mean(x, w)` (alias `rolling_mean`), `roll_std(x, w)` (alias `rolling_std`), `rolling_sum(x, w)`, `rolling_max(x, w)`, `rolling_min(x, w)`, `ema(x, span)`, `decay_linear(x, w)`, `ts_z(x, w)`, `zscore(x, w)` (always pass 2 args `w`), `robust_z(x, w)`, `shift(x, n)` (`n >= 0` int), `diff(x, n)` (`n > 0` int), `pct_change(x, n)` (`n > 0` int)
- Elementwise / conditional: `winsorize(x, p)` (`0 < p < 0.5`), `clip(x, lo, hi)`, `ifelse(cond, a, b)`, `abs(x)`, `sign(x)`, `sqrt(x)`, `log(x)`, `log1p(x)`, `exp(x)`, `tanh(x)`
- Microstructure proxies: `fill_prob(offset, horizon)`, `impact_proxy(w)`, `queue_pos_proxy()`
- Operators: `+ - * / % ** // > >= < <= == !=` (numeric constants only; no keyword arguments; `rank_xs`/`zscore_xs`/`corr_xs`/`neutralize` are disabled on per-pair slices)

## Family quota gaps (target count still missing)
{json.dumps(ctx['family_quota_gaps'])}

## Current elite pool (do not resubmit near-duplicates)
{elites}

## Validated factors from memory
{cards}

## Avoid these (failed before)
{avoid}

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
def vol_squeeze(raw, ops, w=20):
    r = ops.pct_change(raw["close"], 1)
    return ops.xs_rank(-ops.roll_std(r, w))

CANDIDATES = [
    {"fn": vol_squeeze, "name": "vol_squeeze", "family": "volatility",
     "hypothesis": "economic mechanism", "orthogonality_claim": "why it is not an existing exposure/elite",
     "params": [{"w": 12}, {"w": 48}]},
]
'''


def render_tensor_prompt(ctx: Mapping[str, Any]) -> str:
    """Tensor-mode prompt: same research brief as :func:`render_prompt`, (T, N) function contract instead of DSL."""
    base = render_prompt(ctx)
    head = base[:base.index("## Allowed columns")]
    middle = base[base.index("## Family quota gaps"):base.index("## Probe before you submit")]
    feats = ", ".join(f"{f['name']}(cov={f['coverage']:.2f})" for f in ctx["feature_dictionary"][:200])
    return f"""{head}## Factor form: Python functions over (T, N) matrices
Each candidate is a top-level `def name(raw, ops, **params)` returning a float64 ndarray of shape (T, N):
T = bar dates (oldest first), N = pairs. Elite-pool and memory entries below may be DSL strings or
`tensor:{{...}}` records; both are factors.

`raw` (read-only): `raw["<column>"]` is a (T, N) float64 matrix (NaN where a pair has no bar) for
open, high, low, close, volume, {feats};
plus `raw["pairs"]` (tuple of N names), `raw["btc_idx"]` / `raw["eth_idx"]` (column index or None), `raw["dates"]`.
Labels and forward returns are not in `raw`. `cg_taker_buy_usd` / `cg_taker_sell_usd` look coin-denominated,
not USD: use them only in unit-free forms such as `buy / (buy + sell)`.

`ops` (causal, NaN-aware, time ops run down each column, xs_ ops across each row):
{chr(10).join("- `ops." + s + "`" for s in ctx["ops_signatures"])}
`np` gives only: {", ".join(ctx["np_functions"])}.
Allowed Python: assignments, arithmetic, comparisons, if/for/while, comprehensions, lambdas, and the builtins
abs, bool, dict, enumerate, float, int, len, list, max, min, range, round, sum, tuple, zip. No imports, no
attribute assignment, no try/with/class/global, no dunder names, no I/O.

Gates (each variant): AST whitelist; a {tensor_factor.DEFAULT_TIMEOUT_S:g}s wall-clock limit; float (T, N) output
without inf; prefix invariance (the output before a cut must not change when rows after the cut change,
tested at two cuts, so no centred windows, negative shifts, full-sample normalisation or `np.roll` forward)
-> `lookahead_violation`; then the same IC / sign / fitness / exposure / pool-correlation gates as DSL factors.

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
neutralized_ic, exposure_r2, sign_agree, turnover, active_frac, max_corr_to_pool and collision_expression.
Edit candidates.py and probe again as often as you need.

## Deliverable
Leave {ctx['candidates_path']} holding at most {ctx['request_count']} variants in total. Optionally write
analysis.md next to it. Do not write any other files.
"""


def _run(cmd: List[str], cwd: Path, env: Mapping[str, str], cfg: MiningConfig) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), env=dict(env), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=max(120.0, float(cfg.stale_timeout) + 300.0), check=False,
    )


def run_agent(agent: str, workdir: Path, prompt: str, cfg: MiningConfig, *, run_id: str) -> str:
    """Run one agent turn in ``workdir``; returns the agent's text and saves agent_response.txt."""
    workdir.mkdir(parents=True, exist_ok=True)
    response = workdir / "agent_response.txt"
    if agent == "openai":
        from agent_market.freqai.llm import LLMConfig, request_completion

        llm = LLMConfig(provider="openai_compatible", timeout=cfg.llm_timeout, retries=cfg.llm_retries)
        llm.model = cfg.agent_model or llm.model
        text, _meta = request_completion(prompt, llm)
        response.write_text(text, encoding="utf-8")
        return text
    if agent == "hermes":
        env = _hermes_cli_env()
        home = _prepare_hermes_run_home(run_id, env)
        effort = str(cfg.hermes_reasoning_effort or env.get("HERMES_REASONING_EFFORT") or "").strip().lower()
        if effort:
            proc = _run(["hermes", "config", "set", "agent.reasoning_effort", effort], workdir, env, cfg)
            if proc.returncode != 0:
                response.write_text(proc.stdout or "", encoding="utf-8")
                raise RuntimeError(f"Hermes config failed with exit code {proc.returncode}; see {response}")
        cmd = ["hermes", "chat", "-Q", "--toolsets", str(cfg.hermes_toolsets or "terminal,file"),
               "--max-turns", str(int(cfg.max_turns)), "--source", "factor-mining"]
        model = _hermes_model(cfg.agent_model, env)
        if model:
            cmd += ["-m", model]
        provider = str(cfg.hermes_provider or env.get("HERMES_PROVIDER") or "").strip()
        if provider:
            cmd += ["--provider", provider]
        if cfg.hermes_yolo:
            cmd.append("--yolo")
        proc = _run(cmd + ["-q", prompt], workdir, env, cfg)
        text = f"Hermes HERMES_HOME={home}\n" + (proc.stdout or "")
        response.write_text(text, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"Hermes CLI failed with exit code {proc.returncode}; see {response}")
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
        env = {k: v for k, v in os.environ.items()
               if k in {"HOME", "PATH", "LANG", "PYTHONPATH"} or k.startswith(("LC_", "AGENT_MARKET_"))}
        proc = _run(cmd, workdir, env, cfg)
        out_text = proc.stdout or ""
        response.write_text(out_text, encoding="utf-8")
        if proc.returncode != 0 and "Reached max turns" not in out_text:
            raise RuntimeError(f"claude CLI failed with exit code {proc.returncode}; see {response}")
        return out_text
    env = _opencode_cli_env()
    model = cfg.agent_model or env.get("OPENCODE_MODEL", "")
    if cfg.opencode_mode in {"sdk", "auto"}:
        try:
            from agent_market.strategy_miner.agent_adapter import StrategyAgent

            sdk = StrategyAgent(workspace=workdir, provider="opencode", model=model,
                                max_turns=int(cfg.max_turns), stale_timeout=float(cfg.stale_timeout))
            try:
                text = sdk.run_result(prompt).assistant_text or ""
            finally:
                sdk.close()
            response.write_text(text, encoding="utf-8")
            return text
        except Exception:
            if cfg.opencode_mode == "sdk" or not shutil.which("opencode"):
                raise
    proc = _run(["opencode", "run", "-m", model, prompt], workdir, env, cfg)
    response.write_text(proc.stdout or "", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"opencode CLI failed with exit code {proc.returncode}; see {response}")
    return proc.stdout or ""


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
    *,
    run_id: str,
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
        "revision_suggestion": " ".join(list(hints.get("mutation_hints") or [])[:3]),
    }
    glossary = ", ".join(f["name"] for f in ctx["feature_dictionary"][:200])
    prompt = build_refinement_prompt(factor=factor, critique=critique, feature_glossary=glossary)
    funcs = ", ".join(ctx.get("allowed_functions") or [])
    prompt += f"\n\nAllowed DSL functions (case-sensitive): {funcs}\nProbe with: {ctx['probe_command']}\nWrite the JSON object to {out_path}.\n"
    if not out_path.exists():
        text = run_agent(agent, rdir, prompt, cfg, run_id=run_id)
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
