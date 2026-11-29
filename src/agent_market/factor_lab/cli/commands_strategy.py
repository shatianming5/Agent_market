"""factor_lab CLI handlers: strategy-loop, strategy-loop-eval/replay/doctor."""
from __future__ import annotations

import json

from agent_market.factor_lab import strategy_loop


def _apply_strategy_loop_formal_preset(args) -> None:
    if not getattr(args, "formal", False):
        return
    args.eval_mode = strategy_loop.EVAL_TWO_STAGE
    args.score_mode = strategy_loop.SCORE_COMPOSITE
    args.promote_policy = strategy_loop.PROMOTE_FINAL
    args.validation_protocol = strategy_loop.VALIDATION_TRIPLE_HOLDOUT
    if getattr(args, "verify_policy", strategy_loop.VERIFY_NONE) != strategy_loop.VERIFY_ALL:
        args.verify_policy = strategy_loop.VERIFY_PARETO
    if getattr(args, "lean_gate_mode", strategy_loop.LEAN_GATE_OFF) not in {
        strategy_loop.LEAN_GATE_PARETO,
        strategy_loop.LEAN_GATE_ALL,
    }:
        args.lean_gate_mode = strategy_loop.LEAN_GATE_FINAL


def cmd_strategy_loop(args):
    _apply_strategy_loop_formal_preset(args)
    if args.resume and not args.run_id:
        raise SystemExit("--run-id is required with --resume")
    # Codex review R1-#1 + R2 refinement: preflight the chosen agent CLI
    # BEFORE allocating run artifacts. The check branches on `opencode_mode`:
    #   * cli    — require local `opencode` / `hermes` binary
    #   * server — require `OPENCODE_URL` env (no local binary needed)
    #   * auto   — either is acceptable
    # Otherwise the failure surfaces deep inside _run_hermes_cli / opencode
    # invocation, leaving partial state and confusing log output on remote
    # 138 / minimal-CLI environments.
    import os as _os
    import shutil as _shutil
    agent_cli = (args.agent or "").strip().lower()
    opencode_mode = (getattr(args, "opencode_mode", "cli") or "cli").strip().lower()
    if agent_cli == "hermes":
        if _shutil.which("hermes") is None:
            raise SystemExit(
                "strategy-loop preflight: --agent hermes requires `hermes` on PATH. "
                "Install it or pick a different --agent."
            )
    elif agent_cli == "openai":
        llm_env = strategy_loop._openai_compatible_env()
        if not str(llm_env.get("OPENAI_API_KEY") or llm_env.get("LLM_API_KEY") or "").strip():
            raise SystemExit(
                "strategy-loop preflight: --agent openai requires OPENAI_API_KEY or LLM_API_KEY."
            )
        if not strategy_loop._openai_compatible_model(args.model, llm_env):
            raise SystemExit(
                "strategy-loop preflight: --agent openai requires --model, LLM_MODEL, or OPENAI_MODEL."
            )
    elif agent_cli == "opencode":
        has_bin = _shutil.which("opencode") is not None
        has_url = bool(_os.environ.get("OPENCODE_URL"))
        if opencode_mode == "cli" and not has_bin:
            raise SystemExit(
                "strategy-loop preflight: --agent opencode --opencode-mode cli "
                "requires `opencode` on PATH. Install it or use --opencode-mode "
                "{server,auto} with OPENCODE_URL set."
            )
        if opencode_mode == "server" and not has_url:
            raise SystemExit(
                "strategy-loop preflight: --agent opencode --opencode-mode server "
                "requires the OPENCODE_URL environment variable."
            )
        if opencode_mode == "auto" and not (has_bin or has_url):
            raise SystemExit(
                "strategy-loop preflight: --agent opencode --opencode-mode auto "
                "requires EITHER `opencode` on PATH OR OPENCODE_URL env var."
            )
    result = strategy_loop.run_strategy_loop(
        tag=args.tag,
        venue=args.venue,
        agent=args.agent,
        model=args.model,
        risk_profile=args.risk_profile,
        timeframe=args.timeframe,
        data_venue=args.data_venue,
        evaluation_lane=args.lane,
        max_iterations=args.max_iterations,
        timerange=args.timerange,
        run_id=args.run_id,
        resume=args.resume,
        n=args.n,
        max_turns=args.max_turns,
        stale_timeout=args.stale_timeout,
        max_retries=args.max_retries,
        promote=not args.no_promote,
        candidate_type=args.candidate_type,
        opencode_mode=args.opencode_mode,
        hermes_provider=args.hermes_provider,
        hermes_toolsets=args.hermes_toolsets,
        hermes_reasoning_effort=args.hermes_reasoning_effort,
        hermes_yolo=args.hermes_yolo,
        candidate_state=args.candidate_state,
        recompute_corr=False if args.no_corr_recompute else None,
        baseline_profile=args.baseline_profile,
        eval_mode=args.eval_mode,
        score_mode=args.score_mode,
        promote_policy=args.promote_policy,
        validation_protocol=args.validation_protocol,
        search_timerange=args.search_timerange,
        validation_timerange=args.validation_timerange,
        blind_timerange=args.blind_timerange,
        verify_policy=args.verify_policy,
        pareto_size_per_axis=args.pareto_size_per_axis,
        benchmark_suite=args.benchmark_suite,
        lean_gate_mode=args.lean_gate_mode,
        lean_bin=args.lean_bin,
        lean_timeout=args.lean_timeout,
        lean_required_status=args.lean_required_status,
        lean_data_root=args.lean_data_root,
        score_lean_weight=args.score_lean_weight,
    )
    print(json.dumps(result, indent=2, default=str))


def cmd_strategy_loop_eval(args):
    result = strategy_loop.evaluate_candidate(
        args.candidate,
        tag=args.tag,
        venue=args.venue,
        risk_profile=args.risk_profile,
        timeframe=args.timeframe,
        data_venue=args.data_venue,
        evaluation_lane=args.lane,
        timerange=args.timerange,
        n=args.n,
        run_id=args.run_id,
        promote=args.promote,
        candidate_state=args.candidate_state,
        recompute_corr=False if args.no_corr_recompute else None,
        baseline_profile=args.baseline_profile,
        eval_mode=args.eval_mode,
        score_mode=args.score_mode,
        promote_policy=args.promote_policy,
        validation_protocol=args.validation_protocol,
        search_timerange=args.search_timerange,
        validation_timerange=args.validation_timerange,
        blind_timerange=args.blind_timerange,
        verify_policy=args.verify_policy,
        pareto_size_per_axis=args.pareto_size_per_axis,
        benchmark_suite=args.benchmark_suite,
        lean_gate_mode=args.lean_gate_mode,
        lean_bin=args.lean_bin,
        lean_timeout=args.lean_timeout,
        lean_required_status=args.lean_required_status,
        lean_data_root=args.lean_data_root,
    )
    print(json.dumps(result, indent=2, default=str))


def cmd_strategy_loop_replay(args):
    result = strategy_loop.replay_optimized_profile(
        tag=args.tag,
        baseline_profile=args.baseline_profile,
        venue=args.venue,
        risk_profile=args.risk_profile,
        timerange=args.timerange,
        include_freqtrade=not args.skip_freqtrade,
    )
    print(json.dumps(result, indent=2, default=str))


def cmd_strategy_loop_doctor(args):
    result = strategy_loop.doctor_strategy_loop_run(
        args.run_id,
        strict_formal=not args.no_strict_formal,
        write=not args.no_write,
    )
    print(json.dumps(result, indent=2, default=str))
    if not args.no_fail and not result.get("ok"):
        raise SystemExit(1)
