"""Optimized baseline profile loading, artifact refs, run/iteration manifests and the strategy loop run registry.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from agent_market import paths as repo_paths
from agent_market.factor_lab.timeframes import normalize_timeframe
from .config import (
    FIXED_FREQTRADE_CONFIG, FIXED_FREQTRADE_STRATEGY, RANK_PROFILE_KEYS, StrategyLoopConfig,
    StrategyLoopState, _as_repo_meta, checkpoint_path, leaderboard_path, load_json, loop_root,
    normalize_rank_profile, strategy_loop_registry_path, validation_protocol_summary, write_json,
)


def _default_baseline_profile_path(tag: str) -> Path:
    primary = repo_paths.artifacts_root() / "rank_portfolio" / tag / "optimized_profile.json"
    if primary.exists():
        return primary
    return repo_paths.REPO_ROOT / "artifacts" / "rank_portfolio" / tag / "optimized_profile.json"


def _resolve_baseline_profile_path(config: StrategyLoopConfig) -> Optional[Path]:
    raw = str(config.baseline_profile_path or "").strip()
    path = repo_paths.resolve_repo_path(raw) if raw else _default_baseline_profile_path(config.tag)
    return path if path.exists() else None


def _extract_optimized_rank_profile(payload: Mapping[str, Any]) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    raw_profile = payload.get("rank_profile")
    if isinstance(raw_profile, Mapping):
        profile.update({str(k): v for k, v in raw_profile.items() if str(k) in RANK_PROFILE_KEYS or str(k) == "score_threshold"})

    candidate = payload.get("candidate")
    if isinstance(candidate, Mapping) and isinstance(candidate.get("rank_profile"), Mapping):
        profile.update({str(k): v for k, v in candidate["rank_profile"].items() if str(k) in RANK_PROFILE_KEYS or str(k) == "score_threshold"})

    risk = payload.get("risk")
    if isinstance(risk, Mapping):
        for key, value in risk.items():
            key_s = "min_abs_score_z" if str(key) == "score_threshold" else str(key)
            if key_s in RANK_PROFILE_KEYS:
                profile[key_s] = value

    selection = payload.get("selection")
    if isinstance(selection, Mapping):
        if selection.get("n") is not None:
            profile["n"] = selection.get("n")
        if selection.get("recompute_corr") is not None:
            profile["recompute_corr"] = selection.get("recompute_corr")

    if payload.get("candidate_state"):
        profile["candidate_state"] = payload.get("candidate_state")

    return normalize_rank_profile(profile) if profile else {}


def _load_optimized_baseline(config: StrategyLoopConfig) -> dict[str, Any]:
    path = _resolve_baseline_profile_path(config)
    if path is None:
        return {"available": False, "path": _as_repo_meta(_default_baseline_profile_path(config.tag))}
    payload = load_json(path, {})
    if not isinstance(payload, Mapping):
        return {"available": False, "path": _as_repo_meta(path), "error": "optimized_profile.json is not an object"}
    rank_profile = _extract_optimized_rank_profile(payload)
    return {
        "available": True,
        "path": _as_repo_meta(path),
        "artifact_ref": _artifact_ref(path),
        "label": "state_0149 + no_corr_recompute + filters" if "state_0149" in str(rank_profile.get("candidate_state", "")) else "optimized_profile.json",
        "rank_profile": rank_profile,
        "expected_research": payload.get("research_backtest") if isinstance(payload.get("research_backtest"), Mapping) else {},
        "expected_freqtrade": payload.get("freqtrade_backtest") if isinstance(payload.get("freqtrade_backtest"), Mapping) else {},
        "commands": payload.get("commands") if isinstance(payload.get("commands"), Mapping) else {},
        "notes": payload.get("notes") if isinstance(payload.get("notes"), list) else [],
    }


def _diff_values(expected: Mapping[str, Any], actual: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for key in keys:
        if key not in expected and key not in actual:
            continue
        exp = expected.get(key)
        act = actual.get(key)
        if exp != act:
            diff[key] = {"baseline": exp, "latest": act}
    return diff


def _baseline_rank_profile(config: StrategyLoopConfig) -> dict[str, Any]:
    baseline = _load_optimized_baseline(config)
    profile = baseline.get("rank_profile")
    return dict(profile) if isinstance(profile, Mapping) else {}


def _copytree_replace(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _rebase_repo_path_value(value: str, *, source_dir: Path, target_dir: Path) -> str:
    raw = str(value)
    text = raw.strip()
    if not text:
        return raw
    try:
        source = source_dir.resolve()
        target = target_dir.resolve()
        resolved = repo_paths.resolve_repo_path(text).resolve()
        rel = resolved.relative_to(source)
    except Exception:
        return raw
    mapped = target / rel
    return str(mapped) if Path(text).is_absolute() else _as_repo_meta(mapped)


def _rebase_repo_paths(value: Any, *, source_dir: Path, target_dir: Path) -> Any:
    if isinstance(value, str):
        return _rebase_repo_path_value(value, source_dir=source_dir, target_dir=target_dir)
    if isinstance(value, list):
        return [_rebase_repo_paths(item, source_dir=source_dir, target_dir=target_dir) for item in value]
    if isinstance(value, dict):
        return {
            key: _rebase_repo_paths(item, source_dir=source_dir, target_dir=target_dir)
            for key, item in value.items()
        }
    return value


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _cached_sha256(path: Path) -> str:
    resolved = path.resolve()
    stat = resolved.stat()
    cache_root = repo_paths.artifacts_root() / "data_manifest_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_name = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest() + ".json"
    cache_path = cache_root / cache_name
    cached = load_json(cache_path, {})
    if (
        isinstance(cached, Mapping)
        and cached.get("path") == str(resolved)
        and int(cached.get("size") or -1) == int(stat.st_size)
        and int(cached.get("mtime_ns") or -1) == int(stat.st_mtime_ns)
        and cached.get("sha256")
    ):
        return str(cached["sha256"])
    digest = _sha256_file(resolved)
    write_json(
        cache_path,
        {
            "path": str(resolved),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "sha256": digest,
        },
    )
    return digest


def _artifact_ref(path: Path) -> dict[str, Any]:
    resolved = repo_paths.resolve_repo_path(path) if not path.is_absolute() else path
    ref: dict[str, Any] = {"path": _as_repo_meta(resolved)}
    try:
        if resolved.is_file():
            ref["sha256"] = _cached_sha256(resolved)
            ref["bytes"] = int(resolved.stat().st_size)
        elif resolved.is_dir():
            ref["kind"] = "directory"
    except OSError as exc:
        ref["error"] = str(exc)
    return ref


_ITERATION_CORE_ARTIFACTS = (
    "candidate.json",
    "signal_export.json",
    "backtest.json",
    "evaluation.json",
    "verification.json",
    "benchmark_verdict.json",
    "lean_gate.json",
    "manifest.json",
)
_ITERATION_AUDIT_ARTIFACTS = (
    "agent_response.txt",
    "analysis.md",
    "error.json",
    "freqtrade_backtest.log",
    "freqtrade_search.log",
    "freqtrade_validation.log",
    "freqtrade_blind.log",
    "freqtrade_final.log",
    "freqtrade_override_single.json",
    "freqtrade_override_search.json",
    "freqtrade_override_validation.json",
    "freqtrade_override_blind.json",
    "freqtrade_override_final.json",
    "lean_analysis.json",
    "lean_analysis.md",
    "lean_analysis_hermes.txt",
)
_ITERATION_CONTEXT_ARTIFACTS = (
    "prepare.json",
    "lean_analysis_prompt.json",
)
_BEST_LOCAL_ARTIFACT_REF_KEYS = {
    *[name for name in _ITERATION_CORE_ARTIFACTS if name != "manifest.json"],
    *_ITERATION_AUDIT_ARTIFACTS,
    *[f"context/{name}" for name in _ITERATION_CONTEXT_ARTIFACTS],
}
_CANDIDATE_INPUT_ARTIFACT_REF_KEYS = {
    "rank_profile_candidate_state",
    "metadata_baseline_profile",
}
_RANK_PORTFOLIO_SIDECAR_ARTIFACTS = (
    "rank_export.json",
    "backtest.json",
    "selected_factors.json",
    "sweep.json",
    "optimized_profile.json",
)


def _maybe_artifact_ref_for_existing_file(raw: Any) -> Optional[dict[str, Any]]:
    text = str(raw or "").strip()
    if not text:
        return None
    path = repo_paths.resolve_repo_path(text)
    if not path.is_file():
        return None
    return _artifact_ref(path)


def _artifact_key_token(raw: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "").strip()).strip("_")
    return token or "unknown"


def _rank_sidecar_key_name(name: str) -> str:
    stem = name.removesuffix(".json")
    return stem.removeprefix("rank_")


def _rank_payload_signal_paths(payload: Mapping[str, Any]) -> dict[str, Path]:
    signals = payload.get("signals")
    paths: dict[str, Path] = {}
    if isinstance(signals, Mapping):
        if signals.get("all"):
            paths["signals"] = repo_paths.resolve_repo_path(str(signals["all"]))
        per_pair = signals.get("per_pair") if isinstance(signals.get("per_pair"), Mapping) else {}
        for _pair, raw in sorted(per_pair.items(), key=lambda item: str(item[0])):
            if not raw:
                continue
            path = repo_paths.resolve_repo_path(str(raw))
            token = _artifact_key_token(path.stem)
            paths[f"signal_file_{token}"] = path
    elif isinstance(signals, str) and signals.strip():
        paths["signals"] = repo_paths.resolve_repo_path(signals)
    all_signal = paths.get("signals")
    if all_signal is not None and all_signal.parent.is_dir():
        for path in sorted(all_signal.parent.glob("*.feather")):
            if path.name == all_signal.name:
                continue
            paths.setdefault(f"signal_file_{_artifact_key_token(path.stem)}", path)
    return paths


def _rank_payload_roots(payload: Mapping[str, Any], signal_paths: Mapping[str, Path]) -> list[Path]:
    roots: list[Path] = []

    def add_root(path: Path) -> None:
        key = _as_repo_meta(path)
        if key not in {_as_repo_meta(item) for item in roots}:
            roots.append(path)

    selected_ref = _maybe_artifact_ref_for_existing_file(payload.get("selected_factors"))
    if selected_ref is not None:
        raw = str(selected_ref.get("path") or "").strip()
        if raw:
            add_root(repo_paths.resolve_repo_path(raw).parent)
    for path in signal_paths.values():
        parent = path.parent
        if parent.name == "signals":
            add_root(parent.parent)
        else:
            add_root(parent)
    return roots


def _add_rank_payload_artifact_refs(refs: dict[str, Any], prefix: str, payload: Mapping[str, Any]) -> None:
    signal_paths = _rank_payload_signal_paths(payload)
    all_signal = signal_paths.get("signals")
    if all_signal is not None:
        refs[f"{prefix}_signals"] = _artifact_ref(all_signal)
        refs[f"{prefix}_signal_dir"] = {"path": _as_repo_meta(all_signal.parent), "kind": "directory"}
    for key, path in signal_paths.items():
        if key == "signals":
            continue
        refs[f"{prefix}_{key}"] = _artifact_ref(path)

    for root in _rank_payload_roots(payload, signal_paths):
        refs[f"{prefix}_rank_dir"] = {"path": _as_repo_meta(root), "kind": "directory"}
        for name in _RANK_PORTFOLIO_SIDECAR_ARTIFACTS:
            path = root / name
            if path.is_file():
                refs[f"{prefix}_rank_{_rank_sidecar_key_name(name)}"] = _artifact_ref(path)


def _is_rank_portfolio_artifact_ref_key(key: str) -> bool:
    rank_sidecar_suffixes = tuple(f"_rank_{_rank_sidecar_key_name(name)}" for name in _RANK_PORTFOLIO_SIDECAR_ARTIFACTS)
    return (
        key.endswith(rank_sidecar_suffixes)
        or key.endswith("_rank_dir")
        or "_signal_file_" in key
    )


def _rank_stage_sources_from_backtest(backtest: Any) -> list[tuple[str, Mapping[str, Any]]]:
    stage_sources: list[tuple[str, Mapping[str, Any]]] = []
    if not isinstance(backtest, Mapping):
        return stage_sources
    stages = backtest.get("stages") if isinstance(backtest.get("stages"), Mapping) else {}
    for stage_name, stage_payload in stages.items():
        if isinstance(stage_payload, Mapping):
            stage_sources.append((str(stage_name), stage_payload))
    if not stage_sources:
        stage_sources.append(("single", backtest))
    return stage_sources


def _rank_audit_expected_artifact_refs(idir: Path) -> dict[str, Any]:
    refs: dict[str, Any] = {}
    signal_export = load_json(idir / "signal_export.json", {})
    if isinstance(signal_export, Mapping):
        _add_rank_payload_artifact_refs(refs, "signal_export", signal_export)
    backtest = load_json(idir / "backtest.json", {})
    for stage_name, payload in _rank_stage_sources_from_backtest(backtest):
        _add_rank_payload_artifact_refs(refs, stage_name, payload)
    return {
        key: ref
        for key, ref in refs.items()
        if _is_rank_portfolio_artifact_ref_key(key)
        or key.endswith("_signals")
        or key.endswith("_signal_dir")
    }


def _add_lean_project_artifact_refs(refs: dict[str, Any], raw_project: Any) -> None:
    if not raw_project:
        return
    project = repo_paths.resolve_repo_path(str(raw_project))
    if not project.is_dir():
        return
    for key, relative in (
        ("lean_project_main_py", "main.py"),
        ("lean_project_config_json", "config.json"),
        ("lean_project_manifest_json", "manifest.json"),
        ("lean_project_backtest_run_json", "lean_backtest_run.json"),
        ("lean_project_signals_csv", "data/signals.csv"),
        ("lean_project_funding_csv", "data/funding.csv"),
    ):
        path = project / relative
        if path.is_file():
            refs[key] = _artifact_ref(path)
    ohlcv_dir = project / "data" / "ohlcv"
    if ohlcv_dir.is_dir():
        for path in sorted(ohlcv_dir.glob("*.csv")):
            refs[f"lean_project_ohlcv_{_artifact_key_token(path.stem)}"] = _artifact_ref(path)


def _add_lean_result_artifact_refs(refs: dict[str, Any], raw_result: Any) -> None:
    if not raw_result:
        return
    result = repo_paths.resolve_repo_path(str(raw_result))
    result_dir = result.parent if result.is_file() else result
    if not result_dir.is_dir():
        return
    refs["lean_result_dir"] = {"path": _as_repo_meta(result_dir), "kind": "directory"}
    for path in sorted(item for item in result_dir.iterdir() if item.is_file()):
        if path.name == "__pycache__":
            continue
        token = _artifact_key_token(path.stem if path.suffix else path.name)
        refs[f"lean_result_file_{token}"] = _artifact_ref(path)


def _is_lean_project_artifact_ref_key(key: str) -> bool:
    return key.startswith("lean_project_") or key.startswith("lean_result_file_") or key == "lean_result_dir"


def _artifact_refs_for_iteration(idir: Path, *, exclude: Optional[set[str]] = None) -> dict[str, Any]:
    excluded = exclude or set()
    refs: dict[str, Any] = {}
    for name in (*_ITERATION_CORE_ARTIFACTS, *_ITERATION_AUDIT_ARTIFACTS):
        if name in excluded:
            continue
        path = idir / name
        if path.exists():
            refs[name] = _artifact_ref(path)
    for name in _ITERATION_CONTEXT_ARTIFACTS:
        key = f"context/{name}"
        if key in excluded or name in excluded:
            continue
        path = idir / "context" / name
        if path.exists():
            refs[key] = _artifact_ref(path)
    candidate_payload = load_json(idir / "candidate.json", {})
    if isinstance(candidate_payload, Mapping):
        rank_profile = candidate_payload.get("rank_profile") if isinstance(candidate_payload.get("rank_profile"), Mapping) else {}
        candidate_state_ref = _maybe_artifact_ref_for_existing_file(rank_profile.get("candidate_state") if rank_profile else None)
        if candidate_state_ref is not None:
            refs["rank_profile_candidate_state"] = candidate_state_ref
        metadata = candidate_payload.get("metadata") if isinstance(candidate_payload.get("metadata"), Mapping) else {}
        baseline_ref = _maybe_artifact_ref_for_existing_file(metadata.get("baseline_profile") if metadata else None)
        if baseline_ref is not None:
            refs["metadata_baseline_profile"] = baseline_ref
    lean_gate = load_json(idir / "lean_gate.json", {})
    lean_artifacts = lean_gate.get("artifacts") if isinstance(lean_gate, Mapping) and isinstance(lean_gate.get("artifacts"), Mapping) else {}
    for key, raw in lean_artifacts.items():
        if key == "dir":
            continue
        if not raw:
            continue
        path = repo_paths.resolve_repo_path(str(raw))
        if path.exists():
            refs[f"lean_{key}"] = _artifact_ref(path)
    if lean_artifacts.get("dir"):
        refs["lean_gate_dir"] = {"path": str(lean_artifacts["dir"]), "kind": "directory"}
    _add_lean_project_artifact_refs(refs, lean_artifacts.get("lean_project"))
    _add_lean_result_artifact_refs(refs, lean_artifacts.get("lean_result"))
    verification = load_json(idir / "verification.json", {})
    verification_artifacts = (
        verification.get("artifacts")
        if isinstance(verification, Mapping) and isinstance(verification.get("artifacts"), Mapping)
        else {}
    )
    for key, raw in verification_artifacts.items():
        if key == "dir":
            continue
        if not raw:
            continue
        path = repo_paths.resolve_repo_path(str(raw))
        if path.exists():
            refs[f"verification_{key}"] = _artifact_ref(path)
    if verification_artifacts.get("dir"):
        refs["verification_dir"] = {"path": str(verification_artifacts["dir"]), "kind": "directory"}
    signal_export = load_json(idir / "signal_export.json", {})
    if isinstance(signal_export, Mapping):
        _add_rank_payload_artifact_refs(refs, "signal_export", signal_export)
    backtest = load_json(idir / "backtest.json", {})
    for stage_name, payload in _rank_stage_sources_from_backtest(backtest):
        _add_rank_payload_artifact_refs(refs, stage_name, payload)
        freqtrade = payload.get("freqtrade_backtest") if isinstance(payload.get("freqtrade_backtest"), Mapping) else {}
        metrics = freqtrade.get("metrics") if isinstance(freqtrade.get("metrics"), Mapping) else {}
        if metrics.get("backtest_zip"):
            refs[f"{stage_name}_freqtrade_zip"] = _artifact_ref(repo_paths.resolve_repo_path(str(metrics["backtest_zip"])))
    return refs


def _run_capture(cmd: Sequence[str], *, cwd: Optional[Path] = None, timeout: float = 10.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd or repo_paths.REPO_ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        return {"ok": False, "error": str(exc), "command": list(cmd)}
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "stdout": (proc.stdout or "").strip(), "command": list(cmd)}


def _git_provenance() -> dict[str, Any]:
    return {
        "commit": _run_capture(["git", "rev-parse", "HEAD"], timeout=5.0).get("stdout"),
        "dirty_files": (_run_capture(["git", "status", "--short"], timeout=5.0).get("stdout") or "").splitlines(),
    }


def _pair_universe_from_config(config_path: Path) -> list[str]:
    payload = load_json(config_path, {})
    if not isinstance(payload, Mapping):
        return []
    pairlists = payload.get("pairlists") if isinstance(payload.get("pairlists"), list) else []
    pairs: list[str] = []
    for item in pairlists:
        if isinstance(item, Mapping) and isinstance(item.get("pair_whitelist"), list):
            pairs.extend(str(p) for p in item["pair_whitelist"])
    if not pairs and isinstance(payload.get("exchange"), Mapping):
        exchange = payload["exchange"]
        if isinstance(exchange.get("pair_whitelist"), list):
            pairs.extend(str(p) for p in exchange["pair_whitelist"])
    return sorted(dict.fromkeys(pairs))


def _data_files_for_pairs(pairs: Sequence[str], *, timeframe: str = "1h", venue: str = "okx") -> list[Path]:
    venue_s = str(venue or "okx").strip().lower()
    root = repo_paths.user_data_root() / "data" / venue_s / "futures"
    if venue_s == "okx" and not root.exists():
        root = repo_paths.REPO_ROOT / "user_data" / "data" / "okx" / "futures"
    out: list[Path] = []
    tf = normalize_timeframe(timeframe)
    for pair in pairs:
        base = str(pair).split(":", 1)[0].replace("/", "_")
        futures_base = f"{base}_USDT" if base.endswith("_USDT") else base
        for pattern in (
            f"{futures_base}-{tf}-futures.feather",
            f"{base}-{tf}-futures.feather",
            f"{futures_base}-*-futures.feather",
            f"{base}-*-futures.feather",
            f"{futures_base}-funding_rate.feather",
            f"{base}-funding_rate.feather",
            f"{futures_base}-mark-*.feather",
            f"{base}-mark-*.feather",
        ):
            out.extend(sorted(root.glob(pattern)))
    return sorted(dict.fromkeys(out))


def build_run_manifest(config: StrategyLoopConfig) -> dict[str, Any]:
    config_path = repo_paths.resolve_repo_path(FIXED_FREQTRADE_CONFIG)
    if not config_path.exists():
        fallback = repo_paths.REPO_ROOT / FIXED_FREQTRADE_CONFIG
        config_path = fallback if fallback.exists() else config_path
    strategy_path = repo_paths.user_data_root() / "strategies" / f"{FIXED_FREQTRADE_STRATEGY}.py"
    if not strategy_path.exists():
        strategy_path = repo_paths.REPO_ROOT / "user_data" / "strategies" / f"{FIXED_FREQTRADE_STRATEGY}.py"
    pairs = _pair_universe_from_config(config_path)
    data_refs = [_artifact_ref(path) for path in _data_files_for_pairs(pairs, timeframe=config.timeframe, venue=config.venue)]
    return {
        "version": "factor-strategy-loop-run-manifest-v1",
        "created_at": time.time(),
        "run_id": config.run_id,
        "git": _git_provenance(),
        "cli_args": asdict(config),
        "validation_protocol": validation_protocol_summary(config),
        "lean_gate": {
            "mode": config.lean_gate_mode,
            "lean_bin": config.lean_bin,
            "lean_timeout": config.lean_timeout,
            "required_status": config.lean_required_status,
            "data_root": config.lean_data_root,
        },
        "pair_universe": pairs,
        "freqtrade_version": _run_capture([sys.executable, str(repo_paths.REPO_ROOT / "scripts" / "freqtrade_cli.py"), "--version"], timeout=15.0),
        "config_path": _artifact_ref(config_path) if config_path.exists() else {"path": _as_repo_meta(config_path), "missing": True},
        "strategy_path": _artifact_ref(strategy_path) if strategy_path.exists() else {"path": _as_repo_meta(strategy_path), "missing": True},
        "cost_settings": {
            "fee": "from freqtrade config/backtest command",
            "slippage": "rank_portfolio RiskConfig.slippage",
            "funding": "exchange data files when present",
        },
        "baseline_profile": _load_optimized_baseline(config),
        "data_files": data_refs,
    }


def build_iteration_manifest(
    idir: Path,
    config: StrategyLoopConfig,
    candidate: Mapping[str, Any],
    evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    backtest = load_json(idir / "backtest.json", {})
    refs = _artifact_refs_for_iteration(idir, exclude={"manifest.json"})
    return {
        "version": "factor-strategy-loop-iteration-manifest-v1",
        "created_at": time.time(),
        "run_id": config.run_id,
        "iteration": evaluation.get("iteration"),
        "git": _git_provenance(),
        "candidate_signature": evaluation.get("parameter_signature"),
        "timeframe": config.timeframe,
        "data_venue": config.data_venue,
        "evaluation_lane": config.evaluation_lane,
        "rank_params": candidate.get("rank_profile") if isinstance(candidate.get("rank_profile"), Mapping) else {},
        "validation_protocol": validation_protocol_summary(config),
        "stage_signal_dirs": {
            key.removesuffix("_signal_dir"): ref
            for key, ref in refs.items()
            if key.endswith("_signal_dir")
        },
        "freqtrade_zips": {
            key.removesuffix("_freqtrade_zip"): ref
            for key, ref in refs.items()
            if key.endswith("_freqtrade_zip")
        },
        "lookahead_recursive_artifacts": {
            "verification": refs.get("verification.json"),
            "freqtrade_override": refs.get("verification_freqtrade_override"),
            "lookahead_csv": refs.get("verification_lookahead_csv"),
            "lookahead_log": refs.get("verification_lookahead_log"),
            "recursive_log": refs.get("verification_recursive_log"),
        },
        "candidate_input_artifacts": {
            key: refs[key]
            for key in sorted(_CANDIDATE_INPUT_ARTIFACT_REF_KEYS)
            if key in refs
        },
        "rank_portfolio_artifacts": {
            key: ref
            for key, ref in sorted(refs.items())
            if _is_rank_portfolio_artifact_ref_key(key)
        },
        "lean_gate": {
            "status": (evaluation.get("lean_gate") or {}).get("status") if isinstance(evaluation.get("lean_gate"), Mapping) else None,
            "comparison_status": (evaluation.get("lean_gate") or {}).get("comparison_status") if isinstance(evaluation.get("lean_gate"), Mapping) else None,
            "comparison_json": refs.get("lean_comparison_json"),
            "lean_project": refs.get("lean_lean_project"),
            "lean_result": refs.get("lean_lean_result"),
        },
        "lean_project_artifacts": {
            key: ref
            for key, ref in sorted(refs.items())
            if _is_lean_project_artifact_ref_key(key)
        },
        "artifact_refs": refs,
        "window_metrics": evaluation.get("window_metrics") or {},
        "signal_fingerprints": evaluation.get("signal_fingerprints") or {},
        "behavior_novelty": evaluation.get("behavior_novelty") or {},
        "pareto_eligible": evaluation.get("pareto_eligible"),
        "backtest_shape": {
            "keys": sorted(backtest.keys()) if isinstance(backtest, Mapping) else [],
        },
    }


def refresh_iteration_manifest_artifact_refs(
    idir: Path,
    config: StrategyLoopConfig,
    *,
    candidate: Optional[Mapping[str, Any]] = None,
    evaluation: Optional[Mapping[str, Any]] = None,
) -> None:
    """Rewrite only manifest.json so late audit sidecars are hash-bound."""
    evaluation_payload: Mapping[str, Any]
    if evaluation is not None:
        evaluation_payload = evaluation
    else:
        loaded_evaluation = load_json(idir / "evaluation.json", {})
        evaluation_payload = loaded_evaluation if isinstance(loaded_evaluation, Mapping) else {}
    if not evaluation_payload:
        return
    candidate_payload: Mapping[str, Any] = candidate if isinstance(candidate, Mapping) else {}
    if not candidate_payload:
        loaded_candidate = load_json(idir / "candidate.json", {})
        candidate_payload = loaded_candidate if isinstance(loaded_candidate, Mapping) else {}
    write_json(idir / "manifest.json", build_iteration_manifest(idir, config, candidate_payload, evaluation_payload))


def strategy_loop_retention_tier(run_id: str, *, final_promotion: Optional[Mapping[str, Any]] = None) -> str:
    root = loop_root(str(run_id))
    promotion = final_promotion or load_json(root / "final_promotion.json", {})
    if isinstance(promotion, Mapping) and bool(promotion.get("promoted")):
        return "keep_promoted"
    if not (root / "manifest.json").exists() or not (root / "checkpoint.json").exists():
        return "review_incomplete_manifest"
    final_status = load_json(root / "final_blind_status.json", {})
    if isinstance(final_status, Mapping) and final_status:
        selected = final_status.get("selected") if isinstance(final_status.get("selected"), Mapping) else {}
        if selected and selected.get("promotion_eligible"):
            return "keep_blind_passed_not_promoted"
        return "keep_audit"
    leaderboard = load_json(leaderboard_path(str(run_id)), {})
    rows = list(leaderboard.get("rows") or []) if isinstance(leaderboard, Mapping) else []
    if rows:
        return "review_unpromoted"
    return "delete_candidate"


def write_strategy_loop_registry_entry(
    config: StrategyLoopConfig,
    state: StrategyLoopState,
    *,
    final_promotion: Optional[Mapping[str, Any]] = None,
) -> Path:
    path = strategy_loop_registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    root = loop_root(config.run_id)
    final_status_path = root / "final_blind_status.json"
    doctor_path = root / "doctor_latest.json"
    promotion = dict(final_promotion or state.final_promotion or {})
    entry = {
        "version": "factor-strategy-loop-run-registry-v1",
        "ts": time.time(),
        "run_id": config.run_id,
        "tag": config.tag,
        "protocol": config.validation_protocol,
        "status": state.status,
        "best_score": state.best_score,
        "best_iteration": (state.best_candidate or {}).get("iteration") if isinstance(state.best_candidate, Mapping) else None,
        "promoted": bool(promotion.get("promoted")),
        "promotion": promotion,
        "verification_summary": {
            "verify_policy": config.verify_policy,
            "promote_policy": config.promote_policy,
            "score_mode": config.score_mode,
            "eval_mode": config.eval_mode,
            "lean_gate_mode": config.lean_gate_mode,
        },
        "artifacts": {
            "run_dir": _as_repo_meta(root),
            "manifest": _as_repo_meta(root / "manifest.json"),
            "checkpoint": _as_repo_meta(checkpoint_path(config.run_id)),
            "leaderboard": _as_repo_meta(leaderboard_path(config.run_id)),
            "pareto_pool": _as_repo_meta(root / "pareto_pool.json"),
            "final_blind_status": _as_repo_meta(final_status_path) if final_status_path.exists() else "",
            "doctor_latest": _as_repo_meta(doctor_path) if doctor_path.exists() else "",
        },
        "retention_tier": strategy_loop_retention_tier(config.run_id, final_promotion=promotion),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
    return path
