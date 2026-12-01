"""StrategyLoopRunner and the run/evaluate/replay entry points.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from agent_market import paths as repo_paths
from agent_market.backtest_results import build_backtest_summary
from agent_market.factor_lab import rank_portfolio
from . import config as config_mod
from .config import (
    AGENT_HERMES, AGENT_OPENAI, AGENT_OPENCODE, CANDIDATE_RANK_PROFILE, EVAL_FREQTRADE,
    EVAL_RESEARCH, EVAL_TWO_STAGE, FAILED_ITERATION_SCORE, FIXED_FREQTRADE_CONFIG,
    FIXED_FREQTRADE_STRATEGY,
    LOOP_COMPLETED, LOOP_RUNNING, LOOP_STOPPED_STAGNATED, PHASE_ANALYSIS, PHASE_BACKTEST,
    PHASE_CODE_GEN, PHASE_COMPLETE, PHASE_EVALUATION, PHASE_PREPARE,
    PHASE_SIGNAL_EXPORT, PROMOTE_FINAL, PROMOTE_IMMEDIATE, RECURSIVE_ANALYSIS_STARTUP_CANDLES,
    SCORE_RESEARCH, STAGNATION_EXPLORE_AFTER, STAGNATION_STOP_AFTER, STRUCTURAL_RANK_KEYS,
    StrategyLoopConfig, StrategyLoopState, VALIDATION_SINGLE, VALIDATION_TRIPLE_HOLDOUT,
    VERIFICATION_FAILED, VERIFICATION_INCONCLUSIVE, VERIFICATION_PASSED, VERIFICATION_PENDING,
    VERIFY_ALL, VERIFY_BEST, VERIFY_NONE, VERIFY_PARETO, _as_repo_meta, _filter_state_for_timeframe,
    _fixed_freqtrade_timeframe, _hermes_cli_env, _hermes_model, _is_stagnation_recovery_candidate,
    _json_object_from_text, _next_phase, _openai_compatible_env, _openai_compatible_model,
    _opencode_cli_env, _prepare_hermes_run_home, _stagnation_grace_count, _temporary_environ,
    _write_fixed_freqtrade_override, checkpoint_path, iteration_dir, leaderboard_path,
    load_checkpoint, load_json, loop_root, make_run_id, parse_timerange, rank_profile_signature,
    save_checkpoint, scaled_gate_values, validation_protocol_summary, write_json,
)
from .repair import (
    _compact_signal_fingerprint, _row_rank_profile, _row_stage_signal_fingerprint,
    _signal_behavior_duplicate, _stage_signal_fingerprint_from_window,
    build_rank_profile_repair_queue,
)
from .artifacts import (
    _artifact_ref, _artifact_refs_for_iteration, _baseline_rank_profile, _copytree_replace,
    _load_optimized_baseline, _rebase_repo_paths, build_iteration_manifest,
    build_run_manifest, refresh_iteration_manifest_artifact_refs,
    write_strategy_loop_registry_entry,
)
from .scoring import (
    _leaderboard_row_from_evaluation, _row_signature,
    _stage_window_metrics, build_pareto_pool, combine_verification_status,
    parse_lookahead_csv, parse_recursive_output, score_backtest_result,
    score_strategy_loop_backtest, score_triple_holdout_backtest, validate_candidate,
)
from .context import (
    _compact_direct_agent_context, _postprocess_agent_rank_profile_payload, _rank_kwargs,
    prepare_context,
)
from .doctor import (
    _is_strict_formal_config, _stale_run_manifest_git_detail,
)
from .prompts import (
    _failure_message, _truncate_text, promote_candidate, render_agent_prompt,
)


class StrategyLoopRunner:
    def __init__(self, config: StrategyLoopConfig) -> None:
        if not config.run_id:
            config.run_id = make_run_id(config.tag)
        requested_max_iterations = int(config.max_iterations)
        self.config = config
        self.state = StrategyLoopState(run_id=config.run_id)
        if config.resume:
            saved_gate = str((load_json(checkpoint_path(config.run_id), {}).get("config") or {}).get("lean_gate_mode") or "off")
            if saved_gate.lower() != "off":  # a checkpoint from a build that still had the LEAN gate
                raise ValueError(
                    f"run {config.run_id} was started with the LEAN gate on ({saved_gate}). This build has no LEAN gate, "
                    "so a resume would promote without the gate the run was configured with. Start a new run."
                )
            loaded_config, loaded_state = load_checkpoint(config.run_id)
            if config.benchmark_suite:
                if loaded_config.benchmark_suite and config.benchmark_suite != loaded_config.benchmark_suite:
                    raise ValueError("cannot change the frozen benchmark_suite when resuming a run")
                loaded_config.benchmark_suite = config.benchmark_suite
            for key in (
                "model",
                "agent",
                "max_iterations",
                "max_turns",
                "stale_timeout",
                "max_retries",
                "promote",
                "candidate_type",
                "opencode_mode",
                "hermes_provider",
                "hermes_toolsets",
                "hermes_reasoning_effort",
                "hermes_yolo",
                "eval_mode",
                "score_mode",
                "promote_policy",
                "validation_protocol",
                "search_timerange",
                "validation_timerange",
                "blind_timerange",
                "verify_policy",
                "pareto_size_per_axis",
            ):
                setattr(loaded_config, key, getattr(config, key))
            loaded_config.resume = True
            self.config = loaded_config
            self.state = loaded_state
            self.config.run_id = self.state.run_id
            stale_git_detail = _stale_run_manifest_git_detail(self.config.run_id)
            if _is_strict_formal_config(self.config) and stale_git_detail and os.getenv("AGENT_MARKET_ALLOW_STALE_FORMAL_RESUME") != "1":
                raise ValueError(
                    "refusing to resume strict formal strategy-loop run with stale controller commit: "
                    f"run_manifest_commit={stale_git_detail.get('run_manifest_commit')} "
                    f"current_commit={stale_git_detail.get('current_commit')}. "
                    "Start a fresh run, or set AGENT_MARKET_ALLOW_STALE_FORMAL_RESUME=1 only for artifact forensics."
                )
            if self.state.status == LOOP_STOPPED_STAGNATED and requested_max_iterations > self.state.iteration:
                if self.state.phase == PHASE_COMPLETE:
                    self.state.iteration += 1
                    self.state.phase = PHASE_PREPARE
                self.state.status = LOOP_RUNNING
                self.state.stopped_reason = ""
                if self.state.no_composite_improvement_count >= STAGNATION_STOP_AFTER:
                    self.state.no_composite_improvement_count = _stagnation_grace_count()
                self.state.exploration_mode = "structured"
                self.state.final_blind_status = None
                self.state.final_promotion = None
            elif self.state.status == LOOP_COMPLETED and requested_max_iterations >= self.state.iteration:
                self.state.status = LOOP_RUNNING
                self.state.stopped_reason = ""
                self.state.final_blind_status = None
                self.state.final_promotion = None

    def run(self) -> dict[str, Any]:
        root = loop_root(self.config.run_id)
        root.mkdir(parents=True, exist_ok=True)
        self._write_run_manifest()
        save_checkpoint(self.config, self.state)

        while self.state.iteration <= self.config.max_iterations:
            self._run_iteration()
            if self.state.status == LOOP_STOPPED_STAGNATED:
                save_checkpoint(self.config, self.state)
                break
            self.state.iteration += 1
            self.state.phase = PHASE_PREPARE
            save_checkpoint(self.config, self.state)
        if self.state.status == LOOP_RUNNING:
            self.state.status = LOOP_COMPLETED
        self.state.final_promotion = self._finalize_promotion()
        registry_path = ""
        try:
            registry_path = _as_repo_meta(
                write_strategy_loop_registry_entry(
                    self.config,
                    self.state,
                    final_promotion=self.state.final_promotion,
                )
            )
        except Exception:
            registry_path = ""
        save_checkpoint(self.config, self.state)
        return {
            "run_id": self.config.run_id,
            "checkpoint": _as_repo_meta(checkpoint_path(self.config.run_id)),
            "leaderboard": _as_repo_meta(leaderboard_path(self.config.run_id)),
            "best_candidate": self.state.best_candidate,
            "best_score": self.state.best_score,
            "status": self.state.status,
            "stopped_reason": self.state.stopped_reason,
            "validation_protocol": validation_protocol_summary(self.config),
            "pareto_pool": _as_repo_meta(loop_root(self.config.run_id) / "pareto_pool.json"),
            "final_promotion": self.state.final_promotion,
            "run_registry": registry_path,
        }

    def _run_iteration(self) -> None:
        idir = iteration_dir(self.config.run_id, self.state.iteration)
        idir.mkdir(parents=True, exist_ok=True)
        while self.state.phase != PHASE_COMPLETE:
            phase = self.state.phase
            try:
                if phase == PHASE_PREPARE:
                    self._prepare(idir)
                elif phase == PHASE_CODE_GEN:
                    self._code_gen(idir)
                elif phase == PHASE_SIGNAL_EXPORT:
                    self._signal_export(idir)
                elif phase == PHASE_BACKTEST:
                    self._backtest(idir)
                elif phase == PHASE_EVALUATION:
                    self._evaluation(idir)
                elif phase == PHASE_ANALYSIS:
                    self._analysis(idir)
                else:
                    self.state.phase = PHASE_COMPLETE
            except Exception as exc:
                self._record_iteration_failure(idir, phase, exc)
                self.state.phase = PHASE_COMPLETE
            if self.state.phase != PHASE_COMPLETE:
                self.state.phase = _next_phase(self.state.phase)
            save_checkpoint(self.config, self.state)

    def _prepare(self, idir: Path) -> None:
        context = prepare_context(self.config, self.config.run_id, self.state.iteration)
        ctx_path = idir / "context" / "prepare.json"
        write_json(ctx_path, context)

    def _code_gen(self, idir: Path) -> None:
        candidate_path = idir / "candidate.json"
        if candidate_path.exists():
            candidate = validate_candidate(candidate_path, default_n=self.config.n)
            self._validate_unique_candidate(candidate)
            self._record_candidate_path(candidate_path)
            return

        if self._seed_initial_baseline_candidate(idir, candidate_path):
            return
        if self._seed_rank_profile_repair_candidate(idir, candidate_path):
            return

        prompt = render_agent_prompt(idir / "context" / "prepare.json", candidate_type=self.config.candidate_type)
        if self.config.agent == AGENT_HERMES:
            self._run_hermes_cli(idir, prompt)
            candidate = validate_candidate(candidate_path, default_n=self.config.n)
            self._validate_unique_candidate(candidate)
            self._record_candidate_path(candidate_path)
            return
        if self.config.agent == AGENT_OPENAI:
            self._run_openai_compatible_agent(idir, prompt)
            try:
                candidate = validate_candidate(candidate_path, default_n=self.config.n)
                self._validate_unique_candidate(candidate)
            except ValueError as exc:
                if not self._repair_openai_compatible_candidate_contract(idir, exc):
                    raise
                candidate = validate_candidate(candidate_path, default_n=self.config.n)
                self._validate_unique_candidate(candidate)
            self._record_candidate_path(candidate_path)
            return
        if self.config.agent != AGENT_OPENCODE:
            raise ValueError(f"unsupported strategy-loop agent: {self.config.agent!r}")

        opencode_env = _opencode_cli_env()
        if not (self.config.model or opencode_env.get("OPENCODE_MODEL")):
            raise RuntimeError("OpenCode unavailable: set --model or OPENCODE_MODEL before running strategy-loop")
        has_opencode_url = bool(opencode_env.get("OPENCODE_URL"))
        has_opencode_cli = shutil.which("opencode") is not None
        if self.config.opencode_mode == "cli" and not has_opencode_cli:
            raise RuntimeError("OpenCode CLI mode requires `opencode` on PATH")
        if not (has_opencode_url or has_opencode_cli):
            raise RuntimeError("OpenCode unavailable: `opencode` CLI is not on PATH and OPENCODE_URL is not set")

        if self.config.opencode_mode == "cli":
            self._run_opencode_cli(idir, prompt, env=opencode_env)
            candidate = validate_candidate(candidate_path, default_n=self.config.n)
            self._validate_unique_candidate(candidate)
            self._record_candidate_path(candidate_path)
            return

        try:
            from agent_market.strategy_miner.agent_adapter import StrategyAgent
        except Exception as exc:
            raise RuntimeError("StrategyAgent/OpenCode dependencies are unavailable") from exc

        agent = StrategyAgent(
            workspace=idir,
            provider="opencode",
            model=self.config.model,
            max_turns=self.config.max_turns,
            stale_timeout=self.config.stale_timeout,
            max_retries=self.config.max_retries,
        )
        try:
            try:
                result = agent.run_result(prompt)
            except Exception:
                if self.config.opencode_mode != "auto":
                    raise
                if not has_opencode_cli:
                    raise RuntimeError("OpenCode auto mode could not fall back to CLI because `opencode` is not on PATH")
                self._run_opencode_cli(idir, prompt, env=opencode_env)
                result = None
            if result is None:
                candidate = validate_candidate(candidate_path, default_n=self.config.n)
                self._validate_unique_candidate(candidate)
                self._record_candidate_path(candidate_path)
                return
            usage = result.usage or {}
            if usage:
                self.state.token_cost[str(self.state.iteration)] = usage
            (idir / "agent_response.txt").write_text(result.assistant_text or "", encoding="utf-8")
        finally:
            agent.close()

        if not candidate_path.exists():
            raise RuntimeError(f"agent did not write required candidate.json in {idir}")
        candidate = validate_candidate(candidate_path, default_n=self.config.n)
        self._validate_unique_candidate(candidate)
        self._record_candidate_path(candidate_path)

    def _seed_initial_baseline_candidate(self, idir: Path, candidate_path: Path) -> bool:
        if self.state.iteration != 1 or self.config.candidate_type != CANDIDATE_RANK_PROFILE:
            return False
        baseline = _load_optimized_baseline(self.config)
        profile = baseline.get("rank_profile")
        if not baseline.get("available") or not isinstance(profile, Mapping) or not profile:
            return False

        candidate = {
            "candidate_type": CANDIDATE_RANK_PROFILE,
            "name": "optimized_baseline_replay",
            "description": "First-iteration replay of optimized_profile.json before nearby ablations.",
            "rank_profile": dict(profile),
            "metadata": {
                "source": "optimized_baseline",
                "search_mode": "local_exploit",
                "parent_anchor": "optimized_baseline",
                "hypothesis_family": "baseline_replay",
                "expected_tradeoff": "no change; establishes reproducible baseline metrics",
                "baseline_profile": baseline.get("path"),
                "baseline_label": baseline.get("label"),
                "policy": "reproduce optimized baseline before one-factor-at-a-time ablation",
            },
        }
        write_json(candidate_path, candidate)
        (idir / "agent_response.txt").write_text(
            f"Seeded optimized baseline candidate before invoking {self.config.agent}.\n",
            encoding="utf-8",
        )
        normalized = validate_candidate(candidate_path, default_n=self.config.n)
        self._validate_unique_candidate(normalized)
        self._record_candidate_path(candidate_path)
        return True

    def _seed_rank_profile_repair_candidate(self, idir: Path, candidate_path: Path) -> bool:
        if self.state.iteration <= 1 or self.config.candidate_type != CANDIDATE_RANK_PROFILE:
            return False
        if not self.state.score_history:
            return False
        baseline = _baseline_rank_profile(self.config)
        candidates = build_rank_profile_repair_queue(
            baseline,
            self.config,
            rows=[row for row in self.state.score_history if isinstance(row, Mapping)],
            structured=self.state.exploration_mode == "structured",
        )
        for candidate in candidates:
            try:
                self._validate_unique_candidate(candidate)
            except ValueError:
                continue
            write_json(candidate_path, candidate)
            profile = candidate.get("rank_profile") if isinstance(candidate.get("rank_profile"), Mapping) else {}
            changes = (candidate.get("metadata") or {}).get("changed_keys") if isinstance(candidate.get("metadata"), Mapping) else []
            parent = (candidate.get("metadata") or {}).get("parent_anchor") if isinstance(candidate.get("metadata"), Mapping) else ""
            analysis = [
                f"# {candidate.get('name')}",
                "",
                "Controller-generated rank-profile repair candidate.",
                "",
                f"- Parent: {parent or 'history'}",
                f"- Changed keys: {changes}",
                f"- Expected tradeoff: {(candidate.get('metadata') or {}).get('expected_tradeoff') if isinstance(candidate.get('metadata'), Mapping) else ''}",
                f"- Signature: {rank_profile_signature(profile, default_n=self.config.n) if profile else ''}",
            ]
            (idir / "analysis.md").write_text("\n".join(analysis) + "\n", encoding="utf-8")
            (idir / "agent_response.txt").write_text(
                "Seeded controller rank-profile repair candidate before invoking the LLM.\n",
                encoding="utf-8",
            )
            normalized = validate_candidate(candidate_path, default_n=self.config.n)
            self._record_candidate_path(candidate_path)
            self._validate_unique_candidate(normalized)
            return True
        return False

    def _run_openai_compatible_agent(self, idir: Path, prompt: str) -> None:
        env = _openai_compatible_env()
        api_key = str(env.get("OPENAI_API_KEY") or env.get("LLM_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("OpenAI-compatible agent requires OPENAI_API_KEY or LLM_API_KEY")
        model = _openai_compatible_model(self.config.model, env)
        if not model:
            raise RuntimeError("OpenAI-compatible agent requires --model, LLM_MODEL, or OPENAI_MODEL")
        base_url = (
            str(env.get("OPENAI_BASE_URL") or env.get("LLM_BASE_URL") or env.get("OPENAI_API_BASE") or "https://api.openai.com/v1")
            .strip()
            .rstrip("/")
        )
        if not base_url:
            base_url = "https://api.openai.com/v1"

        try:
            from agent_market.strategy_miner.agent_adapter import StrategyAgent
        except Exception as exc:
            raise RuntimeError("StrategyAgent/OpenAI-compatible dependencies are unavailable") from exc

        context_path = idir / "context" / "prepare.json"
        if context_path.exists():
            context_payload = load_json(context_path, {})
            if not isinstance(context_payload, Mapping):
                context_payload = {}
        else:
            context_payload = {}
        context_text = json.dumps(
            _compact_direct_agent_context(context_payload),
            indent=2,
            sort_keys=True,
            default=str,
        )
        direct_prompt = (
            "You are running through the direct OpenAI-compatible strategy-loop adapter. "
            "You do not have filesystem tools. Do not emit tool calls. Use the inline "
            "compact prepare context below as the source of truth, even if the original "
            "instruction mentions reading files.\n\n"
            f"Original instruction:\n{prompt}\n\n"
            f"Inline compact prepare context JSON:\n```json\n{context_text}\n```\n\n"
            "Return exactly one compact JSON object that can be saved as candidate.json. "
            "Keep description and metadata strings concise, under 160 characters each. "
            "Do not include markdown fences or commentary."
        )
        with _temporary_environ(env):
            agent = StrategyAgent(
                workspace=idir,
                provider="openai",
                model=model,
                base_url=base_url,
                max_turns=self.config.max_turns,
                stale_timeout=self.config.stale_timeout,
                max_retries=self.config.max_retries,
            )
            try:
                result = agent.run_result(direct_prompt)
                assistant_text = getattr(result, "assistant_text", "") or ""
                usage = getattr(result, "usage", None) or {}
                payload = _json_object_from_text(assistant_text)
                if payload is None and self.config.max_retries > 0:
                    repair_prompt = (
                        "Your previous answer was not valid complete JSON for candidate.json. "
                        "Return one minified JSON object only. No markdown fences, no commentary, "
                        "no trailing text. Required top-level keys: candidate_type, name, "
                        "description, metadata, rank_profile. Keep every string short.\n\n"
                        f"Previous invalid answer:\n{assistant_text[:4000]}"
                    )
                    repair_result = agent.run_result(repair_prompt)
                    repair_text = getattr(repair_result, "assistant_text", "") or ""
                    repair_usage = getattr(repair_result, "usage", None) or {}
                    assistant_text = f"{assistant_text}\n\n--- JSON repair attempt ---\n{repair_text}"
                    if repair_usage:
                        usage = dict(usage)
                        usage["repair"] = repair_usage
                    payload = _json_object_from_text(repair_text)
            finally:
                agent.close()

        if usage:
            self.state.token_cost[str(self.state.iteration)] = usage
        (idir / "agent_response.txt").write_text(assistant_text, encoding="utf-8")
        if payload is None:
            raise RuntimeError("OpenAI-compatible agent did not return a JSON candidate")
        if "candidate_type" not in payload and isinstance(payload.get("candidate"), Mapping):
            payload = dict(payload["candidate"])
        payload = _postprocess_agent_rank_profile_payload(
            payload,
            self.config,
            structured=self.state.exploration_mode == "structured",
        )
        write_json(idir / "candidate.json", payload)

    def _repair_openai_compatible_candidate_contract(self, idir: Path, error: Exception) -> bool:
        if self.config.agent != AGENT_OPENAI or self.config.max_retries <= 0:
            return False
        candidate_path = idir / "candidate.json"
        if not candidate_path.exists():
            return False

        env = _openai_compatible_env()
        api_key = str(env.get("OPENAI_API_KEY") or env.get("LLM_API_KEY") or "").strip()
        if not api_key:
            return False
        model = _openai_compatible_model(self.config.model, env)
        if not model:
            return False
        base_url = (
            str(env.get("OPENAI_BASE_URL") or env.get("LLM_BASE_URL") or env.get("OPENAI_API_BASE") or "https://api.openai.com/v1")
            .strip()
            .rstrip("/")
        ) or "https://api.openai.com/v1"

        try:
            from agent_market.strategy_miner.agent_adapter import StrategyAgent
        except Exception:
            return False

        current_candidate = load_json(candidate_path, {})
        context_payload = load_json(idir / "context" / "prepare.json", {}) if (idir / "context" / "prepare.json").exists() else {}
        compact_context = _compact_direct_agent_context(context_payload) if isinstance(context_payload, Mapping) else {}
        loop_memory = compact_context.get("loop_memory") if isinstance(compact_context.get("loop_memory"), Mapping) else {}
        repair_context = {
            "contract_error": str(error),
            "current_candidate": current_candidate,
            "structured_mode": self.state.exploration_mode == "structured",
            "structural_rank_keys": sorted(STRUCTURAL_RANK_KEYS),
            "optimized_baseline": compact_context.get("optimized_baseline"),
            "allowed_rank_profile_keys": compact_context.get("allowed_rank_profile_keys"),
            "allowed_rank_profile_enum_values": compact_context.get("allowed_rank_profile_enum_values"),
            "loop_memory": {
                key: loop_memory.get(key)
                for key in (
                    "stagnation",
                    "previous_failure",
                    "avoid_repeating_rank_profiles",
                    "avoid_repeating_rank_profile_signatures",
                    "recent_score_history",
                )
                if key in loop_memory
            },
        }
        repair_prompt = (
            "The candidate.json you produced failed the strategy-loop controller contract. "
            "Return exactly one corrected compact JSON object for candidate.json. No markdown, no commentary.\n\n"
            "Requirements:\n"
            "- candidate_type must be rank_profile.\n"
            "- Preserve the full candidate_state path from optimized_baseline unless deliberately changing to an existing factor state.\n"
            "- If structured_mode is true, metadata.search_mode must be structured_explore.\n"
            "- If structured_mode is true, change at least one structural rank key versus the baseline/best anchor.\n"
            "- Do not repeat avoid_repeating_rank_profiles or their recent quantized signatures.\n"
            "- Keep description and metadata strings under 160 characters.\n\n"
            f"Repair context JSON:\n```json\n{json.dumps(repair_context, indent=2, sort_keys=True, default=str)}\n```"
        )
        assistant_text = ""
        usage: dict[str, Any] = {}
        with _temporary_environ(env):
            agent = StrategyAgent(
                workspace=idir,
                provider="openai",
                model=model,
                base_url=base_url,
                max_turns=1,
                stale_timeout=self.config.stale_timeout,
                max_retries=0,
            )
            try:
                result = agent.run_result(repair_prompt)
                assistant_text = getattr(result, "assistant_text", "") or ""
                usage = getattr(result, "usage", None) or {}
            except Exception as exc:
                response_path = idir / "agent_response.txt"
                previous = response_path.read_text(encoding="utf-8") if response_path.exists() else ""
                response_path.write_text(
                    previous
                    + "\n\n--- contract repair attempt failed ---\n"
                    + f"{type(exc).__name__}: {exc}\n",
                    encoding="utf-8",
                )
                return False
            finally:
                agent.close()

        response_path = idir / "agent_response.txt"
        previous = response_path.read_text(encoding="utf-8") if response_path.exists() else ""
        response_path.write_text(
            previous + "\n\n--- contract repair attempt ---\n" + assistant_text,
            encoding="utf-8",
        )
        payload = _json_object_from_text(assistant_text)
        if payload is None:
            return False
        if "candidate_type" not in payload and isinstance(payload.get("candidate"), Mapping):
            payload = dict(payload["candidate"])
        payload = _postprocess_agent_rank_profile_payload(
            payload,
            self.config,
            structured=self.state.exploration_mode == "structured",
        )
        write_json(candidate_path, payload)
        if usage:
            token_usage = dict(self.state.token_cost.get(str(self.state.iteration)) or {})
            token_usage["contract_repair"] = usage
            self.state.token_cost[str(self.state.iteration)] = token_usage
        return True

    def _run_hermes_cli(self, idir: Path, prompt: str, *, env: Optional[Mapping[str, str]] = None) -> None:
        if shutil.which("hermes") is None:
            raise RuntimeError("Hermes CLI mode requires `hermes` on PATH")
        hermes_env = _hermes_cli_env(env)
        hermes_home = _prepare_hermes_run_home(self.config.run_id, hermes_env)
        effort = str(self.config.hermes_reasoning_effort or hermes_env.get("HERMES_REASONING_EFFORT") or "").strip().lower()
        if effort:
            cfg_cmd = ["hermes", "config", "set", "agent.reasoning_effort", effort]
            cfg_proc = subprocess.run(
                cfg_cmd,
                cwd=str(idir),
                env=hermes_env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=60.0,
                check=False,
            )
            if cfg_proc.returncode != 0:
                (idir / "agent_response.txt").write_text(cfg_proc.stdout or "", encoding="utf-8")
                raise RuntimeError(f"Hermes config failed with exit code {cfg_proc.returncode}; see {idir / 'agent_response.txt'}")
        cmd = [
            "hermes",
            "chat",
            "-Q",
            "--toolsets",
            str(self.config.hermes_toolsets or "terminal,file"),
            "--max-turns",
            str(int(self.config.max_turns)),
            "--source",
            "strategy-loop",
        ]
        model = _hermes_model(self.config.model, hermes_env)
        if model:
            cmd.extend(["-m", model])
        provider = str(self.config.hermes_provider or hermes_env.get("HERMES_PROVIDER") or "").strip()
        if provider:
            cmd.extend(["--provider", provider])
        if self.config.hermes_yolo:
            cmd.append("--yolo")
        cmd.extend(["-q", prompt])
        proc = subprocess.run(
            cmd,
            cwd=str(idir),
            env=hermes_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=max(120.0, float(self.config.stale_timeout) + 300.0),
            check=False,
        )
        prefix = f"Hermes HERMES_HOME={hermes_home}\n" + (f"Hermes reasoning_effort={effort}\n" if effort else "")
        (idir / "agent_response.txt").write_text(prefix + (proc.stdout or ""), encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"Hermes CLI failed with exit code {proc.returncode}; see {idir / 'agent_response.txt'}")

    def _run_opencode_cli(self, idir: Path, prompt: str, *, env: Optional[Mapping[str, str]] = None) -> None:
        opencode_env = _opencode_cli_env(env)
        cmd = ["opencode", "run", "-m", self.config.model or opencode_env.get("OPENCODE_MODEL", ""), prompt]
        proc = subprocess.run(
            cmd,
            cwd=str(idir),
            env=opencode_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=max(120.0, float(self.config.stale_timeout) + 300.0),
            check=False,
        )
        (idir / "agent_response.txt").write_text(proc.stdout or "", encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"opencode CLI failed with exit code {proc.returncode}; see {idir / 'agent_response.txt'}")

    def _signal_export(self, idir: Path) -> None:
        out = idir / "signal_export.json"
        if out.exists():
            return
        candidate = validate_candidate(idir / "candidate.json", default_n=self.config.n)
        factor_state, _ = config_mod._resolve_factor_state(self.config.tag)
        factor_state = _filter_state_for_timeframe(factor_state, self.config.timeframe, idir)
        effective_tag = self._effective_rank_tag(idir)
        export_timerange = self.config.search_timerange if self.config.validation_protocol != VALIDATION_SINGLE else self.config.timerange
        start, end = parse_timerange(export_timerange)
        rank_profile = dict(candidate.get("rank_profile") or {})
        if factor_state is not None:
            rank_profile["candidate_state"] = str(factor_state)
        kwargs = _rank_kwargs(
            rank_profile,
            self.config,
            candidate_state=factor_state,
            tag=effective_tag,
            start=start,
            end=end,
        )
        summary = rank_portfolio.rank_export(**kwargs)
        summary["effective_tag"] = effective_tag
        summary["base_tag"] = self.config.tag
        summary["timerange"] = export_timerange
        summary["stage"] = "search" if self.config.validation_protocol != VALIDATION_SINGLE else "single"
        summary["rank_kwargs"] = kwargs
        write_json(out, summary)

    def _backtest(self, idir: Path) -> None:
        out = idir / "backtest.json"
        if out.exists():
            return
        candidate = validate_candidate(idir / "candidate.json", default_n=self.config.n)
        if self.config.validation_protocol != VALIDATION_SINGLE:
            result = self._run_triple_holdout_backtest(idir, candidate)
            write_json(out, result)
            return
        result = self._run_window_backtest(
            idir,
            candidate,
            stage="single",
            timerange=self.config.timerange,
            run_freqtrade=self.config.eval_mode == EVAL_FREQTRADE,
        )
        if self.config.eval_mode == EVAL_FREQTRADE:
            stage_a = {"constraints_ok": True, "score": 0, "violations": []}
        else:
            stage_a = score_backtest_result(
                result,
                min_trades=self.config.min_trades,
                max_drawdown_pct=self.config.max_drawdown_pct,
                min_profit_over_dd=self.config.min_profit_over_dd,
                target_profit_pct=self.config.target_profit_pct,
            )
        result["stage_a"] = {
            "constraints_ok": stage_a["constraints_ok"],
            "score": stage_a["score"],
            "violations": stage_a["violations"],
        }
        if self.config.eval_mode in {EVAL_TWO_STAGE, EVAL_FREQTRADE}:
            if self.config.eval_mode == EVAL_FREQTRADE or bool(stage_a.get("constraints_ok")):
                result["freqtrade_backtest"] = self._run_fixed_freqtrade_backtest(
                    idir,
                    result,
                    timerange=self.config.timerange,
                    stage="single",
                )
            else:
                result["freqtrade_backtest"] = {
                    "ok": False,
                    "skipped": True,
                    "reason": "Stage A research gates failed",
                    "stage_a_violations": stage_a.get("violations") or [],
                }
        write_json(out, result)

    def _run_window_backtest(
        self,
        idir: Path,
        candidate: Mapping[str, Any],
        *,
        stage: str,
        timerange: str,
        run_freqtrade: bool = False,
    ) -> dict[str, Any]:
        start, end = parse_timerange(timerange)
        factor_state, _ = config_mod._resolve_factor_state(self.config.tag)
        kwargs = _rank_kwargs(
            candidate.get("rank_profile") or {},
            self.config,
            candidate_state=factor_state,
            tag=f"{self._effective_rank_tag(idir)}_{stage}",
            start=start,
            end=end,
        )
        if self.config.eval_mode == EVAL_FREQTRADE:
            result = rank_portfolio.rank_export(**kwargs)
        else:
            result = rank_portfolio.rank_backtest(**kwargs)
        result["base_tag"] = self.config.tag
        result["stage"] = stage
        result["timerange"] = timerange
        result["candidate"] = candidate
        result["rank_kwargs"] = kwargs
        result["research_backtest"] = {
            key: result.get(key)
            for key in (
                "total_return_pct",
                "max_drawdown_pct",
                "profit_over_max_drawdown",
                "trades",
                "simulated_liquidations",
                "liquidation_rejects",
                "avg_turnover",
            )
            if key in result
        }
        if run_freqtrade:
            result["freqtrade_backtest"] = self._run_fixed_freqtrade_backtest(
                idir,
                result,
                timerange=timerange,
                stage=stage,
            )
        return result

    def _run_triple_holdout_backtest(self, idir: Path, candidate: Mapping[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "validation_protocol": validation_protocol_summary(self.config),
            "base_tag": self.config.tag,
            "candidate": candidate,
            "stages": {},
        }
        search = self._run_window_backtest(
            idir,
            candidate,
            stage="search",
            timerange=self.config.search_timerange,
            run_freqtrade=False,
        )
        if self.config.eval_mode == EVAL_FREQTRADE:
            search_eval = {"constraints_ok": True, "score": 0, "violations": []}
        else:
            search_eval = score_backtest_result(
                search,
                **{
                    key: scaled_gate_values(self.config, self.config.search_timerange)[key]
                    for key in ("min_trades", "max_drawdown_pct", "min_profit_over_dd", "target_profit_pct")
                },
            )
        search["stage_a"] = {
            "constraints_ok": search_eval["constraints_ok"],
            "score": search_eval["score"],
            "violations": search_eval["violations"],
        }
        result["stages"]["search"] = search
        if not search_eval["constraints_ok"]:
            result["validation_skipped"] = {
                "reason": "search gates failed",
                "violations": search_eval["violations"],
            }
            return result

        validation = self._run_window_backtest(
            idir,
            candidate,
            stage="validation",
            timerange=self.config.validation_timerange,
            run_freqtrade=False,
        )
        validation_gate_values = scaled_gate_values(self.config, self.config.validation_timerange)
        if self.config.eval_mode == EVAL_FREQTRADE:
            validation_stage_a = {"constraints_ok": True, "score": 0, "violations": []}
        else:
            validation_stage_a = score_backtest_result(
                validation,
                min_trades=validation_gate_values["min_trades"],
                max_drawdown_pct=validation_gate_values["max_drawdown_pct"],
                min_profit_over_dd=validation_gate_values["min_profit_over_dd"],
                target_profit_pct=validation_gate_values["target_profit_pct"],
            )
        validation["stage_a"] = {
            "constraints_ok": validation_stage_a["constraints_ok"],
            "score": validation_stage_a["score"],
            "violations": validation_stage_a["violations"],
        }
        if self.config.eval_mode in {EVAL_TWO_STAGE, EVAL_FREQTRADE}:
            if self.config.eval_mode == EVAL_FREQTRADE or validation_stage_a["constraints_ok"]:
                validation["freqtrade_backtest"] = self._run_fixed_freqtrade_backtest(
                    idir,
                    validation,
                    timerange=self.config.validation_timerange,
                    stage="validation",
                )
            else:
                validation["freqtrade_backtest"] = {
                    "ok": False,
                    "skipped": True,
                    "reason": "Validation research gates failed",
                    "stage_a_violations": validation_stage_a.get("violations") or [],
                }
        result["stages"]["validation"] = validation
        return result

    def _run_fixed_freqtrade_backtest(
        self,
        idir: Path,
        research_result: Mapping[str, Any],
        *,
        timerange: Optional[str] = None,
        stage: str = "single",
    ) -> dict[str, Any]:
        signals_value = research_result.get("signals")
        if isinstance(signals_value, Mapping):
            signals_raw = str(signals_value.get("all") or "")
        else:
            signals_raw = str(signals_value or "")
        # In EVAL_FREQTRADE mode research_backtest is skipped, so signals come from signal_export.json
        if not signals_raw:
            se_path = idir / "signal_export.json"
            if se_path.exists():
                try:
                    se = json.loads(se_path.read_text(encoding="utf-8"))
                    sigs = se.get("signals")
                    if isinstance(sigs, dict):
                        signals_raw = str(sigs.get("all") or "")
                    elif isinstance(sigs, str):
                        signals_raw = sigs
                except Exception:
                    pass
        signals_path = Path(signals_raw).expanduser() if signals_raw else Path()
        signal_dir = signals_path.parent if signals_path.exists() else None
        if signal_dir is None:
            return {"ok": False, "error": f"rank signals not found: {signals_raw}"}

        config_path = repo_paths.resolve_repo_path(FIXED_FREQTRADE_CONFIG)
        if not config_path.exists():
            fallback = repo_paths.REPO_ROOT / FIXED_FREQTRADE_CONFIG
            config_path = fallback if fallback.exists() else config_path
        strategy_dir = repo_paths.user_data_root() / "strategies"
        if not (strategy_dir / f"{FIXED_FREQTRADE_STRATEGY}.py").exists():
            fallback_dir = repo_paths.REPO_ROOT / "user_data" / "strategies"
            strategy_dir = fallback_dir if (fallback_dir / f"{FIXED_FREQTRADE_STRATEGY}.py").exists() else strategy_dir
        if not config_path.exists():
            return {"ok": False, "error": f"fixed Freqtrade config not found: {config_path}"}
        if not (strategy_dir / f"{FIXED_FREQTRADE_STRATEGY}.py").exists():
            return {"ok": False, "error": f"fixed Freqtrade strategy not found in: {strategy_dir}"}

        override_path = _write_fixed_freqtrade_override(
            idir / f"freqtrade_override_{stage}.json",
            self.config,
            signal_dir,
        )

        cmd = [
            sys.executable,
            str(repo_paths.REPO_ROOT / "scripts" / "freqtrade_cli.py"),
            "backtesting",
            "--cache",
            "none",
            "--config",
            str(config_path),
        ]
        if override_path is not None:
            cmd += ["--config", str(override_path)]
        cmd += [
            "--strategy",
            FIXED_FREQTRADE_STRATEGY,
            "--strategy-path",
            str(strategy_dir),
            "--timerange",
            str(timerange or self.config.timerange),
        ]
        env = dict(os.environ)
        env["RP_SIGNAL_DIR"] = str(signal_dir)
        env["RP_TAG"] = str(research_result.get("tag") or self.config.tag)
        env["RP_TIMEFRAME"] = _fixed_freqtrade_timeframe(self.config)
        start_time = time.time() - 5.0
        log_name = "freqtrade_backtest.log" if stage in {"", "single"} else f"freqtrade_{stage}.log"
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_paths.REPO_ROOT),
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=max(300.0, float(self.config.stale_timeout) + 300.0),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            (idir / log_name).write_text(str(exc), encoding="utf-8")
            return {"ok": False, "error": f"freqtrade backtesting timed out after {exc.timeout}s"}
        (idir / log_name).write_text(proc.stdout or "", encoding="utf-8")
        command_meta = {
            "command": cmd,
            "signal_dir": _as_repo_meta(signal_dir),
            "timerange": str(timerange or self.config.timerange),
            "stage": stage,
            "strategy": FIXED_FREQTRADE_STRATEGY,
            "config": _as_repo_meta(config_path),
        }
        if proc.returncode != 0:
            return {
                "ok": False,
                "error": f"freqtrade backtesting failed with exit code {proc.returncode}",
                **command_meta,
            }

        results_dir = repo_paths.user_data_root() / "backtest_results"
        if not results_dir.exists():
            results_dir = repo_paths.REPO_ROOT / "user_data" / "backtest_results"
        zips = [
            p
            for p in results_dir.glob("backtest-result-*.zip")
            if p.stat().st_mtime >= start_time
        ] if results_dir.exists() else []
        zips.sort(key=lambda p: p.stat().st_mtime)
        if not zips:
            return {"ok": False, "error": f"no Freqtrade backtest result zip found in {results_dir}", **command_meta}

        zip_path = zips[-1]
        try:
            summary = build_backtest_summary(zip_path)
        except Exception as exc:
            return {"ok": False, "error": f"failed to parse Freqtrade result {zip_path}: {exc}", **command_meta}
        profit_pct = float(summary.get("profit_total_pct") or 0.0)
        max_dd_pct = float(summary.get("max_drawdown_pct") or summary.get("max_drawdown_account") or 0.0)
        metrics = {
            "ok": True,
            "profit_pct": profit_pct,
            "max_drawdown_pct": max_dd_pct,
            "profit_over_max_drawdown": profit_pct / max(max_dd_pct, 1e-9),
            "trades": int(summary.get("trades") or 0),
            "backtest_zip": _as_repo_meta(zip_path),
        }
        return {
            "ok": True,
            "metrics": metrics,
            "summary": summary,
            "monthly_profit": summary.get("monthly_profit"),
            "daily_profit": summary.get("daily_profit"),
            "drawdown_start": summary.get("drawdown_start"),
            "drawdown_end": summary.get("drawdown_end"),
            "drawdown_high": summary.get("drawdown_high"),
            "drawdown_low": summary.get("drawdown_low"),
            **command_meta,
        }

    def _evaluation(self, idir: Path) -> None:
        out = idir / "evaluation.json"
        if out.exists():
            evaluation = load_json(out, {})
        else:
            backtest = load_json(idir / "backtest.json", {})
            if self.config.validation_protocol == VALIDATION_SINGLE:
                evaluation = score_strategy_loop_backtest(backtest, self.config)
            else:
                evaluation = score_triple_holdout_backtest(backtest, self.config)
            candidate = validate_candidate(idir / "candidate.json", default_n=self.config.n)
            signature = self._candidate_signature(candidate)
            evaluation["iteration"] = self.state.iteration
            evaluation["candidate"] = candidate
            evaluation["candidate_path"] = _as_repo_meta(idir / "candidate.json")
            evaluation["parameter_signature"] = signature
            if self.config.validation_protocol == VALIDATION_SINGLE:
                freqtrade = backtest.get("freqtrade_backtest") if isinstance(backtest.get("freqtrade_backtest"), Mapping) else {}
            else:
                stages = backtest.get("stages") if isinstance(backtest.get("stages"), Mapping) else {}
                validation = stages.get("validation") if isinstance(stages.get("validation"), Mapping) else {}
                freqtrade = validation.get("freqtrade_backtest") if isinstance(validation.get("freqtrade_backtest"), Mapping) else {}
            evaluation["freqtrade_backtest"] = freqtrade
            evaluation["validation_protocol"] = validation_protocol_summary(self.config)
            evaluation["verification_status"] = VERIFICATION_PASSED if self.config.validation_protocol == VALIDATION_SINGLE else VERIFICATION_PENDING
            evaluation["promotion_eligible"] = bool(evaluation.get("constraints_ok")) and self.config.validation_protocol == VALIDATION_SINGLE
            self._apply_behavior_novelty_gate(evaluation)
            score = float(evaluation.get("score") or float("-inf"))
            if score > self.state.best_score:
                if self.config.validation_protocol == VALIDATION_SINGLE:
                    promotion = promote_candidate(candidate, evaluation, self.config, iter_dir=idir)
                else:
                    promotion = {
                        "promoted": False,
                        "artifacts": {},
                        "reason": "triple_holdout promotion deferred until blind finalization",
                    }
                best_dir = loop_root(self.config.run_id) / "best"
                promotion.setdefault("artifacts", {})["best_dir"] = _as_repo_meta(best_dir)
            else:
                promotion = {
                    "promoted": False,
                    "artifacts": {},
                    "reason": f"score did not exceed current best ({self.state.best_score:.6g})",
                }
            evaluation["promotion"] = promotion
            evaluation["artifact_refs"] = _artifact_refs_for_iteration(idir, exclude={"evaluation.json", "manifest.json"})
            write_json(out, evaluation)
            write_json(idir / "manifest.json", build_iteration_manifest(idir, self.config, candidate, evaluation))
            if score > self.state.best_score:
                self._sync_best_snapshot_from_iteration(idir)

        row = _leaderboard_row_from_evaluation(evaluation, self.config.run_id, iteration=self.state.iteration)
        self._append_leaderboard(row)
        score = float(evaluation.get("score") or float("-inf"))
        if score > self.state.best_score:
            self.state.best_score = score
            self.state.best_candidate = row
        self.state.score_history = [
            r
            for r in self.state.score_history
            if not (r.get("run_id") == row.get("run_id") and int(r.get("iteration") or -1) == int(row.get("iteration") or -2))
        ]
        self.state.score_history.append(row)
        self._update_stagnation(evaluation)
        self._refresh_pareto_pool()
        self._maybe_verify_iteration_candidate(idir, row, evaluation)

    def _is_current_best_iteration_dir(self, idir: Path) -> bool:
        best = self.state.best_candidate if isinstance(self.state.best_candidate, Mapping) else {}
        raw_candidate = str(best.get("candidate_path") or "").strip()
        if not raw_candidate:
            return False
        try:
            return repo_paths.resolve_repo_path(raw_candidate).parent.resolve() == idir.resolve()
        except Exception:
            return False

    def _sync_best_snapshot_from_iteration(self, idir: Path) -> None:
        best_dir = loop_root(self.config.run_id) / "best"
        if best_dir.resolve() == idir.resolve():
            return
        _copytree_replace(idir, best_dir)
        for name in ("evaluation.json", "verification.json"):
            path = best_dir / name
            payload = load_json(path, None)
            if isinstance(payload, (dict, list)):
                write_json(path, _rebase_repo_paths(payload, source_dir=idir, target_dir=best_dir))
        candidate_payload = load_json(best_dir / "candidate.json", {})
        candidate = candidate_payload if isinstance(candidate_payload, Mapping) else {}
        evaluation_payload = load_json(best_dir / "evaluation.json", {})
        if isinstance(evaluation_payload, Mapping):
            evaluation = dict(evaluation_payload)
            evaluation["artifact_refs"] = _artifact_refs_for_iteration(best_dir, exclude={"evaluation.json", "manifest.json"})
            write_json(best_dir / "evaluation.json", evaluation)
            write_json(best_dir / "manifest.json", build_iteration_manifest(best_dir, self.config, candidate, evaluation))

    def _analysis(self, idir: Path) -> None:
        path = idir / "analysis.md"
        if path.exists():
            refresh_iteration_manifest_artifact_refs(idir, self.config)
            if self._is_current_best_iteration_dir(idir):
                self._sync_best_snapshot_from_iteration(idir)
            return
        evaluation = load_json(idir / "evaluation.json", {})
        lines = [
            f"# Iteration {self.state.iteration} Analysis",
            "",
            f"Score: {evaluation.get('score')}",
            f"Constraints OK: {evaluation.get('constraints_ok')}",
            f"Violations: {evaluation.get('violations') or []}",
            "",
            "Score Components:",
        ]
        components = evaluation.get("score_components") or {}
        if isinstance(components, Mapping):
            for key in sorted(components):
                lines.append(f"- {key}: {components[key]}")
        lines.extend([
            "",
            "Metrics (Rank Backtest):",
        ])
        metrics = evaluation.get("metrics") or {}
        if isinstance(metrics, Mapping):
            for key in sorted(metrics):
                lines.append(f"- {key}: {metrics[key]}")
        freqtrade = evaluation.get("freqtrade_backtest") if isinstance(evaluation.get("freqtrade_backtest"), Mapping) else {}
        if freqtrade:
            lines.extend(["", "Freqtrade Stage:"])
            lines.append(f"- ok: {freqtrade.get('ok')}")
            if freqtrade.get("skipped"):
                lines.append(f"- skipped: {freqtrade.get('reason')}")
            ft_metrics = freqtrade.get("metrics") if isinstance(freqtrade.get("metrics"), Mapping) else {}
            for key in sorted(ft_metrics):
                lines.append(f"- {key}: {ft_metrics[key]}")
        lines.extend(
            [
                "",
                "Next iteration guidance:",
                "- Preserve hard risk gates before increasing leverage or turnover.",
            ]
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        refresh_iteration_manifest_artifact_refs(idir, self.config, evaluation=evaluation if isinstance(evaluation, Mapping) else None)
        if self._is_current_best_iteration_dir(idir):
            self._sync_best_snapshot_from_iteration(idir)

    def _effective_rank_tag(self, idir: Path) -> str:
        return f"{self.config.tag}__loop_{self.config.run_id}_{idir.name}"

    def _candidate_signature(self, candidate: Mapping[str, Any]) -> str:
        if str(candidate.get("candidate_type")) != CANDIDATE_RANK_PROFILE:
            return ""
        profile = candidate.get("rank_profile") if isinstance(candidate.get("rank_profile"), Mapping) else {}
        if not profile:
            return ""
        return rank_profile_signature(profile, default_n=self.config.n)

    def _validate_unique_candidate(self, candidate: Mapping[str, Any]) -> None:
        signature = self._candidate_signature(candidate)
        if not signature:
            return
        for row in self.state.score_history:
            if not isinstance(row, Mapping):
                continue
            if _row_signature(row) == signature:
                iteration = row.get("iteration")
                raise ValueError(f"near-duplicate rank_profile signature already tried in iteration {iteration}: {signature}")
        if self.state.exploration_mode == "structured":
            metadata = candidate.get("metadata") if isinstance(candidate.get("metadata"), Mapping) else {}
            if str(metadata.get("search_mode") or "").strip().lower() != "structured_explore":
                raise ValueError("structured exploration requires metadata.search_mode=structured_explore")
            profile = candidate.get("rank_profile") if isinstance(candidate.get("rank_profile"), Mapping) else {}
            if not self._has_structural_rank_change(profile):
                raise ValueError("insufficient structural change for structured exploration")

    def _has_structural_rank_change(self, profile: Mapping[str, Any]) -> bool:
        if not profile:
            return False
        anchors: list[Mapping[str, Any]] = []
        if isinstance(self.state.best_candidate, Mapping):
            best_profile = _row_rank_profile(self.state.best_candidate)
            if best_profile:
                anchors.append(best_profile)
        baseline = _baseline_rank_profile(self.config)
        if baseline:
            anchors.append(baseline)
        if not anchors:
            return any(key in profile for key in STRUCTURAL_RANK_KEYS)
        for anchor in anchors:
            for key in STRUCTURAL_RANK_KEYS:
                if key in profile and profile.get(key) != anchor.get(key):
                    return True
        return False

    def _record_candidate_path(self, path: Path) -> None:
        rendered = _as_repo_meta(path)
        if rendered not in self.state.candidate_paths:
            self.state.candidate_paths.append(rendered)

    def _write_run_manifest(self) -> None:
        manifest_path = loop_root(self.config.run_id) / "manifest.json"
        if manifest_path.exists():
            return
        write_json(manifest_path, build_run_manifest(self.config))

    def _prior_blind_validation_fingerprints(self) -> list[dict[str, Any]]:
        status = self.state.final_blind_status if isinstance(self.state.final_blind_status, Mapping) else {}
        if not status:
            status_path = loop_root(self.config.run_id) / "final_blind_status.json"
            if status_path.exists():
                loaded = load_json(status_path, {})
                status = loaded if isinstance(loaded, Mapping) else {}
        finalists = status.get("finalists") if isinstance(status.get("finalists"), list) else []
        fingerprints: list[dict[str, Any]] = []
        for item in finalists:
            if not isinstance(item, Mapping):
                continue
            finalist = item.get("finalist") if isinstance(item.get("finalist"), Mapping) else {}
            fp = _row_stage_signal_fingerprint(finalist, "validation")
            if fp:
                fingerprints.append(fp)
        return fingerprints

    def _signal_fingerprints_for_evaluation(self, evaluation: Mapping[str, Any]) -> dict[str, Any]:
        windows = evaluation.get("window_metrics") if isinstance(evaluation.get("window_metrics"), Mapping) else {}
        fingerprints: dict[str, Any] = {}
        for stage in ("search", "validation"):
            window = windows.get(stage) if isinstance(windows.get(stage), Mapping) else {}
            fp = _stage_signal_fingerprint_from_window(window) if window else {}
            if fp:
                fingerprints[stage] = fp
                try:
                    window["signal_fingerprint"] = _compact_signal_fingerprint(fp)  # type: ignore[index]
                except Exception:
                    pass
        return fingerprints

    def _apply_behavior_novelty_gate(self, evaluation: dict[str, Any]) -> None:
        if self.config.validation_protocol == VALIDATION_SINGLE:
            return
        fingerprints = self._signal_fingerprints_for_evaluation(evaluation)
        if fingerprints:
            evaluation["signal_fingerprints"] = {
                stage: _compact_signal_fingerprint(fp)
                for stage, fp in fingerprints.items()
                if isinstance(fp, Mapping)
            }
        validation_fp = fingerprints.get("validation") if isinstance(fingerprints.get("validation"), Mapping) else {}
        search_fp = fingerprints.get("search") if isinstance(fingerprints.get("search"), Mapping) else {}

        def nearest_duplicate(
            stage: str,
            fp: Mapping[str, Any],
            prior_rows: Sequence[Mapping[str, Any]],
        ) -> Optional[dict[str, Any]]:
            for prior in prior_rows:
                prior_fp = _row_stage_signal_fingerprint(prior, stage)
                duplicate = _signal_behavior_duplicate(fp, prior_fp)
                if duplicate is None:
                    continue
                return {
                    **duplicate,
                    "iteration": prior.get("iteration"),
                    "candidate_path": prior.get("candidate_path"),
                    "active_rows": prior_fp.get("active_rows"),
                    "active_days": prior_fp.get("active_days"),
                    "active_pairs": prior_fp.get("active_pairs"),
                    "action_signature": prior_fp.get("action_signature"),
                    "path_signature": prior_fp.get("path_signature"),
                }
            return None

        novelty: dict[str, Any] = {
            "status": "recorded" if validation_fp else "unavailable",
            "stage": "validation",
            "reason": "validation signal fingerprint recorded" if validation_fp else "validation signal fingerprint unavailable",
        }
        if not validation_fp:
            if search_fp:
                nearest = nearest_duplicate("search", search_fp, self.state.score_history)
                if nearest is not None:
                    novelty = {
                        "status": str(nearest.get("status") or "near_duplicate"),
                        "stage": "search",
                        "reason": nearest.get("reason") or "near-duplicate search signal path",
                        "fingerprint": _compact_signal_fingerprint(search_fp),
                        "nearest": nearest,
                    }
                else:
                    novelty = {
                        "status": "recorded",
                        "stage": "search",
                        "reason": "search signal fingerprint recorded",
                        "fingerprint": _compact_signal_fingerprint(search_fp),
                    }
            evaluation["behavior_novelty"] = novelty
            evaluation.setdefault("pareto_eligible", True)
            return
        if not bool(evaluation.get("constraints_ok")):
            nearest = nearest_duplicate("validation", validation_fp, self.state.score_history)
            if nearest is None:
                novelty["status"] = "not_applicable"
                novelty["reason"] = "validation hard gates did not pass"
                novelty["fingerprint"] = _compact_signal_fingerprint(validation_fp)
            else:
                novelty = {
                    "status": str(nearest.get("status") or "near_duplicate"),
                    "stage": "validation",
                    "reason": nearest.get("reason") or "near-duplicate validation signal path",
                    "fingerprint": _compact_signal_fingerprint(validation_fp),
                    "nearest": nearest,
                    "gate_status": "failed",
                }
            evaluation["behavior_novelty"] = novelty
            evaluation.setdefault("pareto_eligible", True)
            components = evaluation.setdefault("score_components", {})
            if isinstance(components, dict):
                components["behavior_novelty_status"] = novelty["status"]
                components["behavior_novelty_reason"] = novelty["reason"]
            return

        prior_rows: list[Mapping[str, Any]] = []
        for row in self.state.score_history:
            if isinstance(row, Mapping) and bool(row.get("constraints_ok")):
                prior_rows.append(row)
        for fp in self._prior_blind_validation_fingerprints():
            prior_rows.append(
                {
                    "iteration": "prior_blind_finalist",
                    "candidate_path": "final_blind_status.json",
                    "signal_fingerprints": {"validation": fp},
                    "constraints_ok": True,
                }
            )

        nearest = nearest_duplicate("validation", validation_fp, prior_rows)

        if nearest is None:
            novelty["status"] = "novel"
            novelty["reason"] = "validation signal path differs from prior validation-passed and blind-finalist paths"
            novelty["fingerprint"] = _compact_signal_fingerprint(validation_fp)
            evaluation["behavior_novelty"] = novelty
            evaluation["pareto_eligible"] = True
            return

        novelty = {
            "status": str(nearest.get("status") or "near_duplicate"),
            "stage": "validation",
            "reason": nearest.get("reason") or "near-duplicate validation signal path",
            "fingerprint": _compact_signal_fingerprint(validation_fp),
            "nearest": nearest,
        }
        evaluation["behavior_novelty"] = novelty
        evaluation["pareto_eligible"] = False
        violation = (
            "behavior_novelty: validation signal path near-duplicate "
            f"of iteration {nearest.get('iteration')} ({novelty['reason']})"
        )
        violations = list(evaluation.get("violations") or [])
        if violation not in violations:
            violations.append(violation)
        evaluation["violations"] = violations
        prior_reason = str(evaluation.get("promotion_reason") or "").strip()
        suffix = "excluded from Pareto/blind by behavior novelty gate"
        evaluation["promotion_reason"] = f"{prior_reason}; {suffix}" if prior_reason else suffix
        components = evaluation.setdefault("score_components", {})
        if isinstance(components, dict):
            components["behavior_novelty_status"] = novelty["status"]
            components["behavior_novelty_reason"] = novelty["reason"]

    def _refresh_pareto_pool(self) -> dict[str, Any]:
        pool = build_pareto_pool(
            self.state.score_history,
            size_per_axis=self.config.pareto_size_per_axis,
            excluded_signal_fingerprints=self._prior_blind_validation_fingerprints(),
        )
        self.state.pareto_pool = pool
        write_json(loop_root(self.config.run_id) / "pareto_pool.json", pool)
        axes_by_identity: dict[str, list[str]] = {}
        for finalist in pool.get("finalists") or []:
            if not isinstance(finalist, Mapping):
                continue
            ident = str(finalist.get("parameter_signature") or finalist.get("candidate_path") or finalist.get("iteration"))
            axes_by_identity[ident] = list(finalist.get("pareto_axes") or [])
        for row in self.state.score_history:
            ident = str(row.get("parameter_signature") or row.get("candidate_path") or row.get("iteration"))
            if ident in axes_by_identity:
                row["pareto_axes"] = axes_by_identity[ident]
        leaderboard = load_json(leaderboard_path(self.config.run_id), {"version": "factor-strategy-loop-leaderboard-v1", "rows": []})
        rows = list(leaderboard.get("rows") or [])
        for row in rows:
            ident = str(row.get("parameter_signature") or row.get("candidate_path") or row.get("iteration"))
            row["pareto_axes"] = axes_by_identity.get(ident, [])
        leaderboard["rows"] = rows
        write_json(leaderboard_path(self.config.run_id), leaderboard)
        return pool

    def _maybe_verify_iteration_candidate(self, idir: Path, row: dict[str, Any], evaluation: dict[str, Any]) -> None:
        if self.config.validation_protocol == VALIDATION_SINGLE or self.config.verify_policy == VERIFY_NONE:
            return
        should_verify = self.config.verify_policy == VERIFY_ALL
        if self.config.verify_policy == VERIFY_BEST and self.state.best_candidate is row:
            should_verify = True
        if self.config.verify_policy == VERIFY_PARETO and row.get("pareto_axes"):
            should_verify = True
        if not should_verify:
            return
        backtest = load_json(idir / "backtest.json", {})
        stages = backtest.get("stages") if isinstance(backtest, Mapping) and isinstance(backtest.get("stages"), Mapping) else {}
        validation = stages.get("validation") if isinstance(stages.get("validation"), Mapping) else {}
        if not validation:
            return
        verification = self._run_validation_gates(
            idir,
            validation,
            timerange=self.config.validation_timerange,
            gate_label="validation",
        )
        status = str(verification.get("status") or VERIFICATION_PENDING)
        evaluation["verification"] = verification
        evaluation["verification_status"] = status
        evaluation["promotion_eligible"] = False
        evaluation["artifact_refs"] = _artifact_refs_for_iteration(idir, exclude={"evaluation.json", "manifest.json"})
        write_json(idir / "evaluation.json", evaluation)
        write_json(idir / "manifest.json", build_iteration_manifest(idir, self.config, evaluation.get("candidate") or {}, evaluation))
        row["verification_status"] = status
        row["promotion_eligible"] = False
        row["artifact_refs"] = evaluation["artifact_refs"]
        self._append_leaderboard(row)

    def _update_stagnation(self, evaluation: Mapping[str, Any]) -> None:
        components = evaluation.get("score_components") if isinstance(evaluation.get("score_components"), Mapping) else {}
        if not components:
            return
        try:
            composite = float(components.get("composite_score"))
        except (TypeError, ValueError):
            return
        if not math.isfinite(composite):
            return
        self.state.valid_candidate_count += 1
        if composite > self.state.best_composite_score + 1e-9:
            self.state.best_composite_score = composite
            self.state.no_composite_improvement_count = 0
            self.state.exploration_mode = "local"
            return
        if (
            _is_stagnation_recovery_candidate(evaluation)
            and self.state.no_composite_improvement_count >= STAGNATION_STOP_AFTER - 1
        ):
            self.state.no_composite_improvement_count = _stagnation_grace_count()
            self.state.exploration_mode = "structured"
        self.state.no_composite_improvement_count += 1
        if self.state.no_composite_improvement_count >= STAGNATION_EXPLORE_AFTER:
            self.state.exploration_mode = "structured"
        if self.state.no_composite_improvement_count >= STAGNATION_STOP_AFTER:
            self.state.status = LOOP_STOPPED_STAGNATED
            self.state.stopped_reason = (
                f"{self.state.no_composite_improvement_count} valid candidates without composite improvement"
            )

    def _freqtrade_validation_base(self, stage_result: Mapping[str, Any]) -> tuple[Optional[Path], Optional[Path], Optional[Path]]:
        signals_raw = str(stage_result.get("signals") or "")
        signal_dir: Optional[Path] = None
        if signals_raw:
            signals_path = Path(signals_raw).expanduser()
            if signals_path.exists():
                signal_dir = signals_path.parent
        config_path = repo_paths.resolve_repo_path(FIXED_FREQTRADE_CONFIG)
        if not config_path.exists():
            fallback = repo_paths.REPO_ROOT / FIXED_FREQTRADE_CONFIG
            config_path = fallback if fallback.exists() else config_path
        strategy_dir = repo_paths.user_data_root() / "strategies"
        if not (strategy_dir / f"{FIXED_FREQTRADE_STRATEGY}.py").exists():
            fallback_dir = repo_paths.REPO_ROOT / "user_data" / "strategies"
            strategy_dir = fallback_dir if (fallback_dir / f"{FIXED_FREQTRADE_STRATEGY}.py").exists() else strategy_dir
        return signal_dir, config_path if config_path.exists() else None, strategy_dir if (strategy_dir / f"{FIXED_FREQTRADE_STRATEGY}.py").exists() else None

    def _run_validation_gates(
        self,
        idir: Path,
        stage_result: Mapping[str, Any],
        *,
        timerange: str,
        gate_label: str,
    ) -> dict[str, Any]:
        gate_dir = idir / "validation_gates" / gate_label
        gate_dir.mkdir(parents=True, exist_ok=True)
        signal_dir, config_path, strategy_dir = self._freqtrade_validation_base(stage_result)
        if signal_dir is None or config_path is None or strategy_dir is None:
            result = {
                "status": VERIFICATION_INCONCLUSIVE,
                "lookahead": {"status": VERIFICATION_INCONCLUSIVE, "violations": ["missing signal/config/strategy inputs"]},
                "recursive": {"status": VERIFICATION_INCONCLUSIVE, "violations": ["missing signal/config/strategy inputs"]},
                "artifacts": {"dir": _as_repo_meta(gate_dir)},
            }
            write_json(idir / "verification.json", result)
            return result

        env = dict(os.environ)
        env["RP_SIGNAL_DIR"] = str(signal_dir)
        env["RP_TAG"] = str(stage_result.get("tag") or self.config.tag)
        env["RP_TIMEFRAME"] = _fixed_freqtrade_timeframe(self.config)
        override_path = _write_fixed_freqtrade_override(
            gate_dir / f"freqtrade_override_{gate_label}.json",
            self.config,
            signal_dir,
        )
        lookahead_csv = gate_dir / "lookahead.csv"
        lookahead_cmd = [
            sys.executable,
            str(repo_paths.REPO_ROOT / "scripts" / "freqtrade_cli.py"),
            "lookahead-analysis",
            "--config",
            str(config_path),
            "--config",
            str(override_path),
            "--strategy",
            FIXED_FREQTRADE_STRATEGY,
            "--strategy-path",
            str(strategy_dir),
            "--timerange",
            timerange,
            "--minimum-trade-amount",
            str(scaled_gate_values(self.config, timerange)["min_trades"]),
            "--lookahead-analysis-exportfilename",
            str(lookahead_csv),
        ]
        recursive_log = gate_dir / "recursive.log"
        recursive_cmd = [
            sys.executable,
            str(repo_paths.REPO_ROOT / "scripts" / "freqtrade_cli.py"),
            "recursive-analysis",
            "--config",
            str(config_path),
            "--config",
            str(override_path),
            "--strategy",
            FIXED_FREQTRADE_STRATEGY,
            "--strategy-path",
            str(strategy_dir),
            "--timerange",
            timerange,
            "--startup-candle",
            *RECURSIVE_ANALYSIS_STARTUP_CANDLES,
        ]

        try:
            lookahead_proc = subprocess.run(
                lookahead_cmd,
                cwd=str(repo_paths.REPO_ROOT),
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=max(300.0, float(self.config.stale_timeout) + 300.0),
                check=False,
            )
            (gate_dir / "lookahead.log").write_text(lookahead_proc.stdout or "", encoding="utf-8")
        except subprocess.TimeoutExpired as exc:
            lookahead_proc = subprocess.CompletedProcess(lookahead_cmd, 124, stdout=str(exc))
            (gate_dir / "lookahead.log").write_text(str(exc), encoding="utf-8")
        min_gate_trades = int(scaled_gate_values(self.config, timerange)["min_trades"])
        lookahead = parse_lookahead_csv(
            lookahead_csv,
            strategy=FIXED_FREQTRADE_STRATEGY,
            min_trades=min_gate_trades,
            log_path=gate_dir / "lookahead.log",
        )
        if lookahead_proc.returncode != 0:
            lookahead["status"] = VERIFICATION_FAILED
            lookahead.setdefault("violations", []).append(f"lookahead command exited {lookahead_proc.returncode}")

        try:
            recursive_proc = subprocess.run(
                recursive_cmd,
                cwd=str(repo_paths.REPO_ROOT),
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=max(300.0, float(self.config.stale_timeout) + 300.0),
                check=False,
            )
            recursive_log.write_text(recursive_proc.stdout or "", encoding="utf-8")
        except subprocess.TimeoutExpired as exc:
            recursive_proc = subprocess.CompletedProcess(recursive_cmd, 124, stdout=str(exc))
            recursive_log.write_text(str(exc), encoding="utf-8")
        recursive = parse_recursive_output(recursive_log)
        if recursive_proc.returncode != 0:
            recursive["status"] = VERIFICATION_INCONCLUSIVE
            recursive.setdefault("violations", []).append(f"recursive command exited {recursive_proc.returncode}")

        result = {
            "status": combine_verification_status({"lookahead": lookahead, "recursive": recursive}),
            "lookahead": lookahead,
            "recursive": recursive,
            "commands": {"lookahead": lookahead_cmd, "recursive": recursive_cmd},
            "artifacts": {
                "dir": _as_repo_meta(gate_dir),
                "freqtrade_override": _as_repo_meta(override_path),
                "lookahead_csv": _as_repo_meta(lookahead_csv),
                "lookahead_log": _as_repo_meta(gate_dir / "lookahead.log"),
                "recursive_log": _as_repo_meta(recursive_log),
            },
        }
        write_json(idir / "verification.json", result)
        return result

    def _run_frozen_benchmark(
        self,
        idir: Path,
        selection: Mapping[str, Any],
        holdout: Mapping[str, Any],
    ) -> dict[str, Any]:
        from agent_market.strategy_miner._benchmark import benchmark_unavailable, evaluate_benchmark_gate
        from agent_market.strategy_miner.dtypes import StrategyCandidate

        try:
            if not self.config.benchmark_suite:
                raise ValueError("benchmark_suite is not configured")
            selection_ft = selection.get("freqtrade_backtest") or {}
            holdout_ft = holdout.get("freqtrade_backtest") or {}
            if selection_ft.get("ok") is not True or holdout_ft.get("ok") is not True:
                raise ValueError("selection and blind Freqtrade backtest evidence are required")
            selection_summary = selection_ft["summary"]
            holdout_summary = holdout_ft["summary"]
            selection_profit = float(selection_summary["profit_total_pct"])
            holdout_profit = float(holdout_summary["profit_total_pct"])
            command = holdout_ft["command"]
            strategy_name = command[command.index("--strategy") + 1]
            strategy_dir = repo_paths.resolve_repo_path(command[command.index("--strategy-path") + 1])
            strategy_path = strategy_dir / f"{strategy_name}.py"
            candidate = StrategyCandidate(
                name=strategy_name,
                code=strategy_path.read_text(encoding="utf-8"),
                strategy_path=strategy_path,
                iteration=self.state.iteration,
                backtest_summary=dict(selection_summary),
            )
            verdict = evaluate_benchmark_gate(
                candidate,
                suite_path=self.config.benchmark_suite,
                holdout_result={
                    "holdout_timerange": self.config.blind_timerange,
                    "holdout_summary": dict(holdout_summary),
                    "selection_profit_pct": selection_profit,
                    "holdout_profit_pct": holdout_profit,
                    "delta_pct": abs(selection_profit - holdout_profit),
                },
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            verdict = benchmark_unavailable(self.config.benchmark_suite, f"{type(exc).__name__}: {exc}")
        write_json(idir / "benchmark_verdict.json", verdict)
        return verdict

    def _deepresearch_sidecar(self, final_status: Mapping[str, Any]) -> dict[str, Any]:
        root = repo_paths.artifacts_root() / "strategy_deepresearch" / self.config.run_id
        root.mkdir(parents=True, exist_ok=True)
        findings: list[dict[str, Any]] = []
        if self.config.validation_protocol != VALIDATION_TRIPLE_HOLDOUT:
            findings.append({"severity": "HIGH", "message": "formal promotion did not use triple_holdout"})
        if str((final_status.get("selected") or {}).get("verification_status") or "") != VERIFICATION_PASSED:
            findings.append({"severity": "BLOCKER", "message": "selected candidate did not pass lookahead/recursive gates"})
        if not bool((final_status.get("selected") or {}).get("blind_final")):
            findings.append({"severity": "BLOCKER", "message": "selected candidate is not backed by blind evaluation"})
        if ((final_status.get("selected") or {}).get("benchmark") or {}).get("passed") is not True:
            findings.append({"severity": "BLOCKER", "message": "selected candidate lacks passed frozen benchmark evidence"})
        status = VERIFICATION_FAILED if any(f.get("severity") in {"BLOCKER", "HIGH"} for f in findings) else VERIFICATION_PASSED
        context = {
            "run_id": self.config.run_id,
            "validation_protocol": validation_protocol_summary(self.config),
            "leaderboard": _as_repo_meta(leaderboard_path(self.config.run_id)),
            "pareto_pool": _as_repo_meta(loop_root(self.config.run_id) / "pareto_pool.json"),
            "final_status": final_status,
            "findings": findings,
            "status": status,
        }
        write_json(root / "context.json", context)
        write_json(root / "sources.json", {"sources": [], "note": "local artifact audit only; no external sources used"})
        review = [
            "# Strategy Research Review",
            "",
            f"Run id: `{self.config.run_id}`",
            f"Status: `{status}`",
            "",
            "## Findings",
        ]
        if findings:
            review.extend(f"- {item['severity']}: {item['message']}" for item in findings)
        else:
            review.append("- No BLOCKER/HIGH findings in the controller-side audit artifacts.")
        review.extend([
            "",
            "## Evidence",
            f"- Leaderboard: `{_as_repo_meta(leaderboard_path(self.config.run_id))}`",
            f"- Pareto pool: `{_as_repo_meta(loop_root(self.config.run_id) / 'pareto_pool.json')}`",
            f"- Final blind status: `{_as_repo_meta(loop_root(self.config.run_id) / 'final_blind_status.json')}`",
        ])
        review_path = root / "strategy_research_review.md"
        review_path.write_text("\n".join(review) + "\n", encoding="utf-8")
        protocol = validation_protocol_summary(self.config)
        protocol_doc = [
            "# Validation Protocol",
            "",
            f"Run id: `{self.config.run_id}`",
            "",
            "## Windows",
        ]
        for stage, payload in (protocol.get("windows") or {}).items():
            protocol_doc.append(f"- {stage}: `{payload.get('timerange')}` gates={payload.get('gates')}")
        protocol_doc.extend([
            "",
            "## Promotion Rule",
            "- Search generates and filters candidates.",
            "- Validation ranks leaderboard/Pareto candidates.",
            "- Blind holdout is run only for Pareto finalists.",
            "- Promotion requires blind selected gates plus lookahead/recursive verification status `passed`.",
            "- Promotion also requires an executed frozen benchmark pack with status `passed`.",
        ])
        protocol_path = root / "validation_protocol.md"
        protocol_path.write_text("\n".join(protocol_doc) + "\n", encoding="utf-8")
        return {
            "status": status,
            "artifacts": {
                "context": _as_repo_meta(root / "context.json"),
                "sources": _as_repo_meta(root / "sources.json"),
                "review": _as_repo_meta(review_path),
                "protocol": _as_repo_meta(protocol_path),
            },
            "artifact_refs": {
                "context": _artifact_ref(root / "context.json"),
                "sources": _artifact_ref(root / "sources.json"),
                "review": _artifact_ref(review_path),
                "protocol": _artifact_ref(protocol_path),
            },
            "findings": findings,
        }

    def _finalize_promotion(self) -> Optional[dict[str, Any]]:
        if not self.config.promote or self.config.promote_policy != PROMOTE_FINAL:
            return None
        if self.config.validation_protocol != VALIDATION_SINGLE:
            return self._finalize_triple_holdout()
        best_dir = loop_root(self.config.run_id) / "best"
        candidate_path = best_dir / "candidate.json"
        evaluation_path = best_dir / "evaluation.json"
        if not candidate_path.exists() or not evaluation_path.exists():
            return {"promoted": False, "artifacts": {}, "reason": "no run-local best candidate available"}
        candidate = validate_candidate(candidate_path, default_n=self.config.n)
        evaluation = load_json(evaluation_path, {})
        if not isinstance(evaluation, Mapping):
            return {"promoted": False, "artifacts": {}, "reason": "best evaluation.json is invalid"}
        evaluation = dict(evaluation)
        promotion = promote_candidate(candidate, evaluation, self.config, iter_dir=best_dir, final=True)
        final_path = loop_root(self.config.run_id) / "final_promotion.json"
        write_json(final_path, promotion)
        updated = dict(evaluation)
        updated["final_promotion"] = promotion
        write_json(evaluation_path, updated)
        if isinstance(self.state.best_candidate, dict):
            self.state.best_candidate["final_promotion"] = promotion
        return promotion

    def _finalize_triple_holdout(self) -> dict[str, Any]:
        pool = self._refresh_pareto_pool()
        finalists = pool.get("finalists") if isinstance(pool.get("finalists"), list) else []
        if not finalists:
            from agent_market.strategy_miner._benchmark import benchmark_unavailable

            write_json(
                loop_root(self.config.run_id) / "benchmark_verdict.json",
                benchmark_unavailable(self.config.benchmark_suite, "no Pareto finalists available for benchmark evaluation"),
            )
            promotion = {"promoted": False, "artifacts": {}, "reason": "no Pareto finalists available"}
            status = {
                "promoted": False,
                "promotion": promotion,
                "selected": None,
                "finalists": [],
            }
            self.state.final_blind_status = status
            write_json(loop_root(self.config.run_id) / "final_blind_status.json", status)
            write_json(loop_root(self.config.run_id) / "final_promotion.json", promotion)
            return promotion

        final_rows: list[dict[str, Any]] = []
        for finalist in finalists:
            if not isinstance(finalist, Mapping):
                continue
            candidate_path_raw = str(finalist.get("candidate_path") or "")
            if not candidate_path_raw:
                continue
            candidate_path = repo_paths.resolve_repo_path(candidate_path_raw)
            if not candidate_path.exists():
                final_rows.append({"finalist": finalist, "ok": False, "reason": f"candidate missing: {candidate_path_raw}"})
                continue
            try:
                candidate = validate_candidate(candidate_path, default_n=self.config.n)
            except Exception as exc:
                final_rows.append({"finalist": finalist, "ok": False, "reason": f"candidate invalid: {exc}"})
                continue
            iteration_value = finalist.get("iteration") or candidate_path.parent.name
            blind_dir = loop_root(self.config.run_id) / f"blind_{str(iteration_value).replace('/', '_')}"
            blind_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate_path, blind_dir / "candidate.json")
            blind_result = self._run_window_backtest(
                blind_dir,
                candidate,
                stage="blind",
                timerange=self.config.blind_timerange,
                run_freqtrade=False,
            )
            blind_gate_values = scaled_gate_values(self.config, self.config.blind_timerange)
            blind_stage_a = score_backtest_result(
                blind_result,
                min_trades=blind_gate_values["min_trades"],
                max_drawdown_pct=blind_gate_values["max_drawdown_pct"],
                min_profit_over_dd=blind_gate_values["min_profit_over_dd"],
                target_profit_pct=blind_gate_values["target_profit_pct"],
            )
            blind_result["stage_a"] = {
                "constraints_ok": blind_stage_a["constraints_ok"],
                "score": blind_stage_a["score"],
                "violations": blind_stage_a["violations"],
            }
            if self.config.eval_mode in {EVAL_TWO_STAGE, EVAL_FREQTRADE}:
                if self.config.eval_mode == EVAL_FREQTRADE or blind_stage_a["constraints_ok"]:
                    blind_result["freqtrade_backtest"] = self._run_fixed_freqtrade_backtest(
                        blind_dir,
                        blind_result,
                        timerange=self.config.blind_timerange,
                        stage="blind",
                    )
                else:
                    blind_result["freqtrade_backtest"] = {
                        "ok": False,
                        "skipped": True,
                        "reason": "Blind research gates failed",
                        "stage_a_violations": blind_stage_a.get("violations") or [],
                    }
            write_json(blind_dir / "backtest.json", blind_result)
            blind_eval = score_strategy_loop_backtest(blind_result, self.config, gates=blind_gate_values)
            blind_eval["iteration"] = finalist.get("iteration")
            blind_eval["candidate"] = candidate
            blind_eval["candidate_path"] = _as_repo_meta(blind_dir / "candidate.json")
            blind_eval["source_candidate_path"] = candidate_path_raw
            blind_eval["parameter_signature"] = finalist.get("parameter_signature") or self._candidate_signature(candidate)
            blind_eval["window_metrics"] = {
                "blind": _stage_window_metrics(blind_result, blind_eval),
            }
            blind_eval["selected_window"] = "blind"
            blind_eval["blind_final"] = True
            validation_stage: Mapping[str, Any] = blind_result
            benchmark_selection: Mapping[str, Any] = {}
            source_backtest = load_json(candidate_path.parent / "backtest.json", {})
            if isinstance(source_backtest, Mapping):
                stages = source_backtest.get("stages") if isinstance(source_backtest.get("stages"), Mapping) else {}
                if isinstance(stages.get("validation"), Mapping):
                    validation_stage = stages["validation"]
                    benchmark_selection = stages["validation"]

            if self.config.verify_policy == VERIFY_NONE:
                verification = {"status": VERIFICATION_PENDING, "reason": "verify_policy=none"}
            else:
                verification = self._run_validation_gates(
                    blind_dir,
                    validation_stage,
                    timerange=self.config.validation_timerange,
                    gate_label="final_validation",
                )
            verification_status = str(verification.get("status") or VERIFICATION_PENDING)
            blind_eval["verification"] = verification
            blind_eval["verification_status"] = verification_status
            base_promotion_eligible = bool(blind_eval.get("constraints_ok")) and verification_status == VERIFICATION_PASSED
            blind_eval["promotion_eligible"] = base_promotion_eligible
            benchmark = self._run_frozen_benchmark(blind_dir, benchmark_selection, blind_result)
            blind_eval["benchmark"] = benchmark
            blind_eval["promotion_eligible"] = blind_eval["promotion_eligible"] and benchmark.get("passed") is True
            blind_eval["promotion_reason"] = (
                "blind window, verification, and frozen benchmark gates passed"
                if blind_eval["promotion_eligible"]
                else (
                    f"blind/verification failed: {blind_eval.get('violations') or []}; "
                    f"verification={verification_status}; benchmark={benchmark['status']}"
                )
            )
            blind_eval["artifact_refs"] = _artifact_refs_for_iteration(blind_dir, exclude={"evaluation.json", "manifest.json"})
            write_json(blind_dir / "evaluation.json", blind_eval)
            write_json(blind_dir / "manifest.json", build_iteration_manifest(blind_dir, self.config, candidate, blind_eval))
            final_rows.append(
                {
                    "finalist": finalist,
                    "blind_dir": _as_repo_meta(blind_dir),
                    "score": blind_eval.get("score"),
                    "constraints_ok": blind_eval.get("constraints_ok"),
                    "verification_status": verification_status,
                    "promotion_eligible": blind_eval["promotion_eligible"],
                    "blind_final": True,
                    "evaluation": blind_eval,
                }
            )

        eligible = [row for row in final_rows if row.get("promotion_eligible")]
        selected: Optional[dict[str, Any]] = None
        if eligible:
            eligible.sort(key=lambda row: float(row.get("score") or float("-inf")), reverse=True)
            selected = eligible[0]
            promotion = {
                "promoted": False,
                "artifacts": {},
                "reason": "pending deepresearch audit",
            }
        else:
            promotion = {
                "promoted": False,
                "artifacts": {},
                "reason": "no Pareto finalist passed blind holdout and verification gates",
            }
        final_status = {
            "promoted": promotion.get("promoted"),
            "promotion": promotion,
            "selected": selected["evaluation"] if selected else None,
            "finalists": final_rows,
        }
        benchmarks = [row["evaluation"]["benchmark"] for row in final_rows if "evaluation" in row]
        all_benchmarks_passed = bool(benchmarks) and all(item.get("passed") is True for item in benchmarks)
        benchmark_verdict = selected["evaluation"]["benchmark"] if selected else {
            "passed": all_benchmarks_passed,
            "status": "insufficient_evidence" if not benchmarks or any(
                item.get("status") == "insufficient_evidence" for item in benchmarks
            ) else ("passed" if all_benchmarks_passed else "failed"),
            "finalists": benchmarks,
            "reason": "benchmark outcomes for evaluated finalists; other promotion gates are separate",
        }
        write_json(loop_root(self.config.run_id) / "benchmark_verdict.json", benchmark_verdict)
        audit = self._deepresearch_sidecar(final_status)
        if selected and audit.get("status") == VERIFICATION_PASSED:
            selected_eval = selected["evaluation"]
            selected_candidate = selected_eval["candidate"]
            selected_dir = repo_paths.resolve_repo_path(str(selected["blind_dir"]))
            final_status["promotion"] = promote_candidate(selected_candidate, selected_eval, self.config, iter_dir=selected_dir, final=True)
            final_status["promoted"] = bool(final_status["promotion"].get("promoted"))
        elif selected:
            final_status["promotion"] = {"promoted": False, "artifacts": {}, "reason": "deepresearch BLOCKER/HIGH finding blocks promotion"}
            final_status["promoted"] = False
        final_status["deepresearch"] = audit
        self.state.final_blind_status = final_status
        write_json(loop_root(self.config.run_id) / "final_blind_status.json", final_status)
        write_json(loop_root(self.config.run_id) / "final_promotion.json", final_status["promotion"])
        return final_status["promotion"]

    def _append_leaderboard(self, row: Mapping[str, Any]) -> None:
        path = leaderboard_path(self.config.run_id)
        payload = load_json(path, {"version": "factor-strategy-loop-leaderboard-v1", "rows": []})
        rows = list(payload.get("rows") or [])
        rows = [
            r
            for r in rows
            if not (r.get("run_id") == row.get("run_id") and int(r.get("iteration") or -1) == int(row.get("iteration") or -2))
        ]
        rows.append(dict(row))
        payload["rows"] = rows
        write_json(path, payload)

    def _record_iteration_failure(self, idir: Path, phase: str, exc: Exception) -> None:
        message = _failure_message(phase, exc)
        traceback_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        error = {
            "run_id": self.config.run_id,
            "iteration": self.state.iteration,
            "phase": phase,
            "error_type": exc.__class__.__name__,
            "message": _truncate_text(str(exc), limit=1000),
            "traceback": _truncate_text(traceback_text, limit=4000),
        }
        write_json(idir / "error.json", error)

        raw_candidate = load_json(idir / "candidate.json", None)
        if (idir / "candidate.json").exists():
            self._record_candidate_path(idir / "candidate.json")
        parameter_signature = ""
        if isinstance(raw_candidate, Mapping) and isinstance(raw_candidate.get("rank_profile"), Mapping):
            try:
                parameter_signature = rank_profile_signature(raw_candidate["rank_profile"], default_n=self.config.n)
            except Exception:
                parameter_signature = ""
        evaluation = {
            "score": FAILED_ITERATION_SCORE,
            "constraints_ok": False,
            "metrics": {},
            "research_metrics": {},
            "freqtrade_metrics": {},
            "window_metrics": {},
            "verification_status": VERIFICATION_FAILED,
            "promotion_eligible": False,
            "artifact_refs": _artifact_refs_for_iteration(idir),
            "score_components": {
                "score_mode": self.config.score_mode,
                "research_score": FAILED_ITERATION_SCORE,
                "freqtrade_score": FAILED_ITERATION_SCORE,
                "composite_score": FAILED_ITERATION_SCORE,
                "selection_reason": message,
            },
            "violations": [message],
            "promotion_reason": message,
            "candidate": raw_candidate if isinstance(raw_candidate, Mapping) else None,
            "candidate_path": _as_repo_meta(idir / "candidate.json") if (idir / "candidate.json").exists() else None,
            "parameter_signature": parameter_signature,
            "promotion": {"promoted": False, "artifacts": {}, "reason": message},
        }
        write_json(idir / "evaluation.json", evaluation)
        write_json(
            idir / "manifest.json",
            build_iteration_manifest(idir, self.config, raw_candidate if isinstance(raw_candidate, Mapping) else {}, evaluation),
        )

        row = {
            "run_id": self.config.run_id,
            "iteration": self.state.iteration,
            "candidate_path": evaluation.get("candidate_path"),
            "candidate": evaluation.get("candidate"),
            "parameters": (evaluation.get("candidate") or {}).get("rank_profile") if isinstance(evaluation.get("candidate"), dict) else {},
            "strategy_path": (evaluation.get("candidate") or {}).get("strategy_path") if isinstance(evaluation.get("candidate"), dict) else None,
            "score": FAILED_ITERATION_SCORE,
            "score_components": evaluation["score_components"],
            "constraints_ok": False,
            "metrics": {},
            "research_metrics": {},
            "freqtrade_metrics": {},
            "window_metrics": {},
            "verification_status": VERIFICATION_FAILED,
            "promotion_eligible": False,
            "artifact_refs": evaluation.get("artifact_refs") or {},
            "parameter_signature": parameter_signature,
            "violations": [message],
            "diagnostics": message,
            "promotion": evaluation["promotion"],
        }
        self._append_leaderboard(row)
        self.state.score_history = [
            r
            for r in self.state.score_history
            if not (r.get("run_id") == row.get("run_id") and int(r.get("iteration") or -1) == int(row.get("iteration") or -2))
        ]
        self.state.score_history.append(row)


def run_strategy_loop(**kwargs: Any) -> dict[str, Any]:
    config = StrategyLoopConfig.from_args(**kwargs)
    runner = StrategyLoopRunner(config)
    return runner.run()


def evaluate_candidate(
    candidate_path: str | Path,
    *,
    tag: str = rank_portfolio.DEFAULT_TAG,
    venue: str = "okx",
    risk_profile: str = "aggressive",
    timeframe: str = "1h",
    data_venue: str = "auto",
    evaluation_lane: str = "auto",
    timerange: Optional[str] = None,
    n: int = 50,
    run_id: Optional[str] = None,
    promote: bool = False,
    candidate_state: Optional[str] = None,
    recompute_corr: Optional[bool] = None,
    baseline_profile: Optional[str] = None,
    eval_mode: str = EVAL_RESEARCH,
    score_mode: str = SCORE_RESEARCH,
    promote_policy: str = PROMOTE_IMMEDIATE,
    validation_protocol: str = VALIDATION_SINGLE,
    search_timerange: Optional[str] = None,
    validation_timerange: Optional[str] = None,
    blind_timerange: Optional[str] = None,
    verify_policy: Optional[str] = None,
    pareto_size_per_axis: int = 3,
    benchmark_suite: str = "",
) -> dict[str, Any]:
    config = StrategyLoopConfig.from_args(
        tag=tag,
        venue=venue,
        risk_profile=risk_profile,
        timeframe=timeframe,
        data_venue=data_venue,
        evaluation_lane=evaluation_lane,
        timerange=timerange,
        n=n,
        run_id=run_id or make_run_id(f"{tag}_eval"),
        max_iterations=1,
        promote=promote,
        candidate_state=candidate_state,
        recompute_corr=recompute_corr,
        baseline_profile=baseline_profile,
        eval_mode=eval_mode,
        score_mode=score_mode,
        promote_policy=promote_policy,
        validation_protocol=validation_protocol,
        search_timerange=search_timerange,
        validation_timerange=validation_timerange,
        blind_timerange=blind_timerange,
        verify_policy=verify_policy,
        pareto_size_per_axis=pareto_size_per_axis,
        benchmark_suite=benchmark_suite,
    )
    candidate = validate_candidate(candidate_path, default_n=config.n)
    idir = Path(candidate_path).resolve().parent
    runner = StrategyLoopRunner(config)
    if config.validation_protocol == VALIDATION_SINGLE:
        backtest = runner._run_window_backtest(
            idir,
            candidate,
            stage="single",
            timerange=config.timerange,
            run_freqtrade=False,
        )
        if config.eval_mode == EVAL_FREQTRADE:
            stage_a = {"constraints_ok": True, "score": 0, "violations": []}
        else:
            stage_a = score_backtest_result(
                backtest,
                min_trades=config.min_trades,
                max_drawdown_pct=config.max_drawdown_pct,
                min_profit_over_dd=config.min_profit_over_dd,
                target_profit_pct=config.target_profit_pct,
            )
        backtest["stage_a"] = {
            "constraints_ok": stage_a["constraints_ok"],
            "score": stage_a["score"],
            "violations": stage_a["violations"],
        }
        if config.eval_mode in {EVAL_TWO_STAGE, EVAL_FREQTRADE}:
            if config.eval_mode == EVAL_FREQTRADE or bool(stage_a.get("constraints_ok")):
                backtest["freqtrade_backtest"] = runner._run_fixed_freqtrade_backtest(idir, backtest, timerange=config.timerange, stage="single")
            else:
                backtest["freqtrade_backtest"] = {
                    "ok": False,
                    "skipped": True,
                    "reason": "Stage A research gates failed",
                    "stage_a_violations": stage_a.get("violations") or [],
                }
        evaluation = score_strategy_loop_backtest(backtest, config)
        freqtrade = backtest.get("freqtrade_backtest") if isinstance(backtest.get("freqtrade_backtest"), Mapping) else {}
    else:
        backtest = runner._run_triple_holdout_backtest(idir, candidate)
        evaluation = score_triple_holdout_backtest(backtest, config)
        stages = backtest.get("stages") if isinstance(backtest.get("stages"), Mapping) else {}
        validation = stages.get("validation") if isinstance(stages.get("validation"), Mapping) else {}
        freqtrade = validation.get("freqtrade_backtest") if isinstance(validation.get("freqtrade_backtest"), Mapping) else {}
    write_json(idir / "backtest.json", backtest)
    evaluation["iteration"] = 1
    evaluation["candidate"] = candidate
    evaluation["candidate_path"] = _as_repo_meta(Path(candidate_path))
    evaluation["parameter_signature"] = (
        rank_profile_signature(candidate.get("rank_profile") or {}, default_n=config.n)
        if str(candidate.get("candidate_type")) == CANDIDATE_RANK_PROFILE
        else ""
    )
    evaluation["freqtrade_backtest"] = freqtrade
    evaluation["validation_protocol"] = validation_protocol_summary(config)
    evaluation["verification_status"] = VERIFICATION_PASSED if config.validation_protocol == VALIDATION_SINGLE else VERIFICATION_PENDING
    evaluation["promotion_eligible"] = bool(evaluation.get("constraints_ok")) and config.validation_protocol == VALIDATION_SINGLE
    evaluation["promotion"] = promote_candidate(candidate, evaluation, config, iter_dir=idir)
    evaluation["artifact_refs"] = _artifact_refs_for_iteration(idir, exclude={"evaluation.json", "manifest.json"})
    write_json(idir / "evaluation.json", evaluation)
    write_json(idir / "manifest.json", build_iteration_manifest(idir, config, candidate, evaluation))
    return evaluation


def replay_optimized_profile(
    *,
    tag: str = rank_portfolio.DEFAULT_TAG,
    baseline_profile: Optional[str] = None,
    venue: str = "okx",
    risk_profile: str = "aggressive",
    timerange: Optional[str] = None,
    include_freqtrade: bool = True,
) -> dict[str, Any]:
    config = StrategyLoopConfig.from_args(
        tag=tag,
        venue=venue,
        risk_profile=risk_profile,
        timerange=timerange,
        baseline_profile=baseline_profile,
        eval_mode=EVAL_TWO_STAGE if include_freqtrade else EVAL_RESEARCH,
        candidate_type=CANDIDATE_RANK_PROFILE,
    )
    baseline = _load_optimized_baseline(config)
    if not baseline.get("available"):
        raise FileNotFoundError(f"optimized baseline profile not found for tag={tag}: {baseline.get('path')}")
    profile = baseline.get("rank_profile") if isinstance(baseline.get("rank_profile"), Mapping) else {}
    run_id = make_run_id(f"{tag}_replay")
    config.run_id = run_id
    factor_state, _ = config_mod._resolve_factor_state(config.tag)
    kwargs = _rank_kwargs(profile, config, candidate_state=factor_state, tag=config.tag)
    actual_research = rank_portfolio.rank_backtest(**kwargs)
    expected_research = baseline.get("expected_research") if isinstance(baseline.get("expected_research"), Mapping) else {}
    research_keys = ("total_return_pct", "max_drawdown_pct", "profit_over_max_drawdown", "trades", "simulated_liquidations", "liquidation_rejects")
    result: dict[str, Any] = {
        "tag": tag,
        "baseline_profile": baseline.get("path"),
        "rank_kwargs": kwargs,
        "expected": {
            "research": expected_research,
            "freqtrade": baseline.get("expected_freqtrade") if isinstance(baseline.get("expected_freqtrade"), Mapping) else {},
        },
        "actual": {
            "research": {key: actual_research.get(key) for key in research_keys if key in actual_research},
        },
        "delta": {
            "research": {
                key: {
                    "expected": expected_research.get(key),
                    "actual": actual_research.get(key),
                    "delta": (float(actual_research.get(key) or 0.0) - float(expected_research.get(key) or 0.0))
                    if isinstance(actual_research.get(key), (int, float)) or isinstance(expected_research.get(key), (int, float))
                    else None,
                }
                for key in research_keys
                if key in expected_research or key in actual_research
            }
        },
    }
    if include_freqtrade:
        runner = StrategyLoopRunner(config)
        replay_dir = iteration_dir(run_id, 1)
        replay_dir.mkdir(parents=True, exist_ok=True)
        actual_freqtrade = runner._run_fixed_freqtrade_backtest(replay_dir, actual_research)
        result["actual"]["freqtrade"] = actual_freqtrade.get("metrics") if isinstance(actual_freqtrade.get("metrics"), Mapping) else actual_freqtrade
    return result
