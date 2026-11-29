"""doctor_strategy_loop_run and the diagnostic helpers it uses.

Split out of the former strategy_loop.py; the strategy_loop package re-exports every name here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from agent_market import paths as repo_paths
from .config import (
    DEFAULT_BLIND_TIMERANGE, DEFAULT_SEARCH_TIMERANGE, DEFAULT_VALIDATION_TIMERANGE, LEAN_GATE_OFF,
    PARETO_AXES, PROMOTE_FINAL, StrategyLoopConfig, VALIDATION_TRIPLE_HOLDOUT,
    VALIDATION_WALKFORWARD, VERIFICATION_INCONCLUSIVE, VERIFICATION_PASSED, VERIFICATION_PENDING,
    VERIFY_NONE, VERIFY_PARETO, _as_repo_meta, load_json, loop_root, normalize_rank_profile,
    parse_timerange, strategy_loop_registry_path, validation_protocol_summary, write_json,
)
from .artifacts import (
    _BEST_LOCAL_ARTIFACT_REF_KEYS, _add_lean_project_artifact_refs, _add_lean_result_artifact_refs,
    _artifact_ref, _data_files_for_pairs, _git_provenance, _load_optimized_baseline,
    _pair_universe_from_config, _rank_audit_expected_artifact_refs, _sha256_file,
    strategy_loop_retention_tier,
)
from .scoring import (
    _axis_value, _compact_leaderboard_row, _leaderboard_row_from_evaluation, _lean_gate_status,
)


def _doctor_finding(severity: str, message: str, *, path: str = "", detail: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    item: dict[str, Any] = {"severity": severity, "message": message}
    if path:
        item["path"] = path
    if detail:
        item["detail"] = dict(detail)
    return item


def _is_strict_formal_config(config: StrategyLoopConfig) -> bool:
    return (
        str(config.validation_protocol).strip().lower() == VALIDATION_TRIPLE_HOLDOUT
        and str(config.verify_policy).strip().lower() == VERIFY_PARETO
        and str(config.promote_policy).strip().lower() == PROMOTE_FINAL
    )


def _stale_run_manifest_git_detail(run_id: str) -> dict[str, Any]:
    manifest = load_json(loop_root(str(run_id)) / "manifest.json", {})
    manifest_git = manifest.get("git") if isinstance(manifest, Mapping) and isinstance(manifest.get("git"), Mapping) else {}
    manifest_commit = str(manifest_git.get("commit") or "").strip()
    current_git = _git_provenance()
    current_commit = str(current_git.get("commit") or "").strip()
    if not manifest_commit or not current_commit or manifest_commit == current_commit:
        return {}
    return {
        "run_manifest_commit": manifest_commit,
        "current_commit": current_commit,
        "current_dirty_files": current_git.get("dirty_files") or [],
    }


_LOW_IMPACT_UNTRACKED_PREFIXES = (
    "docs/",
)
_RUNTIME_UNTRACKED_PREFIXES = (
    "configs/",
    "scripts/",
    "server/",
    "src/",
    "tests/",
    "user_data/strategies/",
)
_RUNTIME_UNTRACKED_SUFFIXES = (
    ".json",
    ".py",
    ".sh",
    ".toml",
    ".yaml",
    ".yml",
)


def _impactful_git_dirty_files(lines: Sequence[Any]) -> list[str]:
    """Return dirty status lines that can affect formal controller behavior."""
    impactful: list[str] = []
    for raw in lines:
        line = str(raw or "").strip()
        if not line:
            continue
        status = line[:2]
        path = line[3:].strip() if len(line) > 3 else ""
        if status == "!!":
            continue
        if status == "??":
            if path.startswith(_LOW_IMPACT_UNTRACKED_PREFIXES):
                continue
            if path.startswith(_RUNTIME_UNTRACKED_PREFIXES) or path.endswith(_RUNTIME_UNTRACKED_SUFFIXES):
                impactful.append(line)
            continue
        impactful.append(line)
    return impactful


def _doctor_config_from_payloads(root: Path) -> dict[str, Any]:
    checkpoint = load_json(root / "checkpoint.json", {})
    if isinstance(checkpoint, Mapping) and isinstance(checkpoint.get("config"), Mapping):
        return dict(checkpoint["config"])
    manifest = load_json(root / "manifest.json", {})
    if isinstance(manifest, Mapping) and isinstance(manifest.get("cli_args"), Mapping):
        return dict(manifest["cli_args"])
    return {}


def _doctor_window_order(config_payload: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    detail: dict[str, Any] = {}
    try:
        search_start, search_end = parse_timerange(str(config_payload.get("search_timerange") or DEFAULT_SEARCH_TIMERANGE))
        validation_start, validation_end = parse_timerange(str(config_payload.get("validation_timerange") or DEFAULT_VALIDATION_TIMERANGE))
        blind_start, blind_end = parse_timerange(str(config_payload.get("blind_timerange") or DEFAULT_BLIND_TIMERANGE))
        detail = {
            "search": {"start": search_start, "end": search_end},
            "validation": {"start": validation_start, "end": validation_end},
            "blind": {"start": blind_start, "end": blind_end},
        }
        ok = search_start < search_end <= validation_start < validation_end <= blind_start < blind_end
        return ok, detail
    except Exception as exc:
        return False, {"error": str(exc)}


def _doctor_artifact_refs_hash_status(refs: Any) -> dict[str, int]:
    files = 0
    hashed = 0
    missing_hash = 0
    checked = 0
    missing_file = 0
    bytes_mismatch = 0
    hash_mismatch = 0
    errors = 0
    if not isinstance(refs, Mapping):
        return {
            "files": files,
            "hashed": hashed,
            "missing_hash": missing_hash,
            "checked": checked,
            "missing_file": missing_file,
            "bytes_mismatch": bytes_mismatch,
            "hash_mismatch": hash_mismatch,
            "errors": errors,
        }
    for ref in refs.values():
        if not isinstance(ref, Mapping):
            continue
        if ref.get("kind") == "directory":
            continue
        if ref.get("missing"):
            continue
        files += 1
        expected_hash = str(ref.get("sha256") or "").strip()
        if expected_hash:
            hashed += 1
        else:
            missing_hash += 1
        raw_path = str(ref.get("path") or "").strip()
        if not raw_path:
            missing_file += 1
            continue
        path = repo_paths.resolve_repo_path(raw_path)
        if not path.is_file():
            missing_file += 1
            continue
        expected_bytes = ref.get("bytes")
        try:
            actual_bytes = int(path.stat().st_size)
            if expected_bytes is not None and int(expected_bytes) != actual_bytes:
                bytes_mismatch += 1
            if expected_hash:
                checked += 1
                if _sha256_file(path) != expected_hash:
                    hash_mismatch += 1
        except Exception:
            errors += 1
    return {
        "files": files,
        "hashed": hashed,
        "missing_hash": missing_hash,
        "checked": checked,
        "missing_file": missing_file,
        "bytes_mismatch": bytes_mismatch,
        "hash_mismatch": hash_mismatch,
        "errors": errors,
    }


def _doctor_run_manifest_artifact_refs(manifest: Mapping[str, Any]) -> dict[str, Any]:
    refs: dict[str, Any] = {}
    for key in ("config_path", "strategy_path"):
        value = manifest.get(key)
        if isinstance(value, Mapping):
            refs[key] = value
    data_files = manifest.get("data_files")
    if isinstance(data_files, list):
        for idx, ref in enumerate(data_files):
            if isinstance(ref, Mapping):
                refs[f"data_files[{idx}]"] = ref
    baseline = manifest.get("baseline_profile") if isinstance(manifest.get("baseline_profile"), Mapping) else {}
    if baseline:
        baseline_ref = baseline.get("artifact_ref") if isinstance(baseline.get("artifact_ref"), Mapping) else {}
        if baseline_ref:
            refs["baseline_profile"] = baseline_ref
        elif baseline.get("available") and baseline.get("path"):
            refs["baseline_profile"] = {"path": baseline.get("path")}
    return refs


def _doctor_manifest_hash_status(manifest: Mapping[str, Any]) -> dict[str, int]:
    return _doctor_artifact_refs_hash_status(manifest.get("artifact_refs"))


def _lean_audit_expected_artifact_refs(lean_gate_payload: Mapping[str, Any]) -> dict[str, Any]:
    artifacts = (
        lean_gate_payload.get("artifacts")
        if isinstance(lean_gate_payload.get("artifacts"), Mapping)
        else {}
    )
    refs: dict[str, Any] = {}
    raw_project = artifacts.get("lean_project")
    if raw_project:
        project = repo_paths.resolve_repo_path(str(raw_project))
        refs["lean_lean_project"] = {"path": _as_repo_meta(project), "kind": "directory"}
        _add_lean_project_artifact_refs(refs, raw_project)
    raw_result = artifacts.get("lean_result")
    if raw_result:
        result = repo_paths.resolve_repo_path(str(raw_result))
        refs["lean_lean_result"] = _artifact_ref(result)
        _add_lean_result_artifact_refs(refs, raw_result)
    return refs


def doctor_strategy_loop_run(run_id: str, *, strict_formal: bool = True, write: bool = True) -> dict[str, Any]:
    """Audit a factor strategy-loop run and optionally persist doctor_latest.json."""
    root = loop_root(str(run_id))
    findings: list[dict[str, Any]] = []
    if not root.exists():
        return {
            "version": "factor-strategy-loop-doctor-v1",
            "run_id": str(run_id),
            "run_dir": str(root),
            "ok": False,
            "findings": [_doctor_finding("BLOCKER", "run directory does not exist", path=_as_repo_meta(root))],
            "summary": {},
        }

    config_payload = _doctor_config_from_payloads(root)
    protocol = str(config_payload.get("validation_protocol") or "").strip().lower()
    verify_policy = str(config_payload.get("verify_policy") or "").strip().lower()
    promote_policy = str(config_payload.get("promote_policy") or "").strip().lower()
    lean_gate_mode = str(config_payload.get("lean_gate_mode") or LEAN_GATE_OFF).strip().lower()
    if strict_formal:
        if protocol != VALIDATION_TRIPLE_HOLDOUT:
            findings.append(_doctor_finding("BLOCKER", "formal run must use validation_protocol=triple_holdout"))
        if verify_policy != VERIFY_PARETO:
            findings.append(_doctor_finding("BLOCKER", "formal run must use verify_policy=pareto"))
        if promote_policy != PROMOTE_FINAL:
            findings.append(_doctor_finding("BLOCKER", "formal run must use promote_policy=final"))
        if lean_gate_mode == LEAN_GATE_OFF:
            findings.append(_doctor_finding("BLOCKER", "formal run must enable lean_gate_mode"))

    windows_ok, windows_detail = _doctor_window_order(config_payload)
    if protocol in {VALIDATION_TRIPLE_HOLDOUT, VALIDATION_WALKFORWARD} and not windows_ok:
        findings.append(_doctor_finding("BLOCKER", "search/validation/blind windows are missing, invalid, or overlapping", detail=windows_detail))

    run_manifest = load_json(root / "manifest.json", {})
    manifest_git = run_manifest.get("git") if isinstance(run_manifest, Mapping) and isinstance(run_manifest.get("git"), Mapping) else {}
    manifest_commit = str(manifest_git.get("commit") or "").strip()
    manifest_dirty_files = list(manifest_git.get("dirty_files") or []) if isinstance(manifest_git.get("dirty_files"), list) else []
    manifest_impactful_dirty_files = _impactful_git_dirty_files(manifest_dirty_files)
    current_commit = str(_git_provenance().get("commit") or "").strip()
    root_manifest_artifact_ref_status = _doctor_artifact_refs_hash_status(
        _doctor_run_manifest_artifact_refs(run_manifest) if isinstance(run_manifest, Mapping) else {}
    )
    stale_git_detail = _stale_run_manifest_git_detail(str(run_id))
    if strict_formal and stale_git_detail:
        findings.append(
            _doctor_finding(
                "HIGH",
                "run manifest git commit differs from current controller code; start a fresh formal run before promotion",
                detail=stale_git_detail,
            )
        )
    if strict_formal and manifest_impactful_dirty_files:
        findings.append(
            _doctor_finding(
                "BLOCKER",
                "run manifest captured impactful dirty worktree files",
                detail={
                    "dirty_files": manifest_impactful_dirty_files,
                    "all_manifest_dirty_files": manifest_dirty_files,
                },
            )
        )

    required_root_files = ("manifest.json", "checkpoint.json", "leaderboard.json")
    if protocol == VALIDATION_TRIPLE_HOLDOUT or strict_formal:
        required_root_files = (*required_root_files, "pareto_pool.json", "final_blind_status.json", "final_promotion.json")
    root_artifacts = {}
    for name in required_root_files:
        path = root / name
        root_artifacts[name] = _as_repo_meta(path)
        if not path.exists():
            findings.append(_doctor_finding("BLOCKER", f"missing root artifact: {name}", path=_as_repo_meta(path)))

    if protocol == VALIDATION_TRIPLE_HOLDOUT or strict_formal:
        for key in ("config_path", "strategy_path"):
            ref = run_manifest.get(key) if isinstance(run_manifest, Mapping) else {}
            if not isinstance(ref, Mapping) or not str(ref.get("path") or "").strip():
                findings.append(_doctor_finding("BLOCKER", f"run manifest missing artifact ref: {key}"))
            elif ref.get("missing"):
                findings.append(_doctor_finding("BLOCKER", f"run manifest artifact is marked missing: {key}", path=str(ref.get("path") or "")))
        if root_manifest_artifact_ref_status["files"] <= 0:
            findings.append(_doctor_finding("BLOCKER", "run manifest has no file artifact refs"))
        elif root_manifest_artifact_ref_status["missing_hash"] > 0:
            findings.append(
                _doctor_finding(
                    "BLOCKER",
                    "run manifest artifact refs have entries without sha256 hashes",
                    detail={"missing_hash": root_manifest_artifact_ref_status["missing_hash"]},
                )
            )
        root_manifest_integrity_failures = {
            "missing_file": root_manifest_artifact_ref_status.get("missing_file", 0),
            "bytes_mismatch": root_manifest_artifact_ref_status.get("bytes_mismatch", 0),
            "hash_mismatch": root_manifest_artifact_ref_status.get("hash_mismatch", 0),
            "errors": root_manifest_artifact_ref_status.get("errors", 0),
        }
        if any(root_manifest_integrity_failures.values()):
            findings.append(_doctor_finding("BLOCKER", "run manifest artifact refs failed integrity check", detail=root_manifest_integrity_failures))

    iteration_manifests = sorted(root.glob("iter_*/manifest.json"))
    blind_manifests = sorted(root.glob("blind_*/manifest.json"))
    best_manifests = [root / "best" / "manifest.json"] if (root / "best" / "manifest.json").exists() else []
    manifest_hashes = [_doctor_manifest_hash_status(load_json(path, {})) for path in [*iteration_manifests, *blind_manifests, *best_manifests]]
    missing_hash_total = sum(item.get("missing_hash", 0) for item in manifest_hashes)
    hashed_total = sum(item.get("hashed", 0) for item in manifest_hashes)
    checked_total = sum(item.get("checked", 0) for item in manifest_hashes)
    missing_file_total = sum(item.get("missing_file", 0) for item in manifest_hashes)
    bytes_mismatch_total = sum(item.get("bytes_mismatch", 0) for item in manifest_hashes)
    hash_mismatch_total = sum(item.get("hash_mismatch", 0) for item in manifest_hashes)
    artifact_ref_errors_total = sum(item.get("errors", 0) for item in manifest_hashes)
    best_manifest_local_ref_bindings_checked = 0
    best_manifest_local_ref_binding_mismatches = 0
    candidate_input_ref_bindings_checked = 0
    candidate_input_ref_binding_mismatches = 0
    rank_audit_ref_bindings_checked = 0
    rank_audit_ref_binding_mismatches = 0
    lean_audit_ref_bindings_checked = 0
    lean_audit_ref_binding_mismatches = 0
    best_dir = root / "best"
    best_dir_resolved = best_dir.resolve()
    all_iteration_like_manifests = [*iteration_manifests, *blind_manifests, *best_manifests]
    for manifest_path in best_manifests:
        manifest_payload = load_json(manifest_path, {})
        refs = manifest_payload.get("artifact_refs") if isinstance(manifest_payload, Mapping) and isinstance(manifest_payload.get("artifact_refs"), Mapping) else {}
        for key, ref in refs.items():
            if not (
                key in _BEST_LOCAL_ARTIFACT_REF_KEYS
                or str(key).startswith("lean_")
                or str(key).startswith("verification_")
            ):
                continue
            if not isinstance(ref, Mapping):
                continue
            raw_path = str(ref.get("path") or "").strip()
            if not raw_path:
                continue
            best_manifest_local_ref_bindings_checked += 1
            try:
                repo_paths.resolve_repo_path(raw_path).resolve().relative_to(best_dir_resolved)
            except Exception:
                best_manifest_local_ref_binding_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "best manifest artifact refs point outside best snapshot",
                        path=raw_path,
                        detail={"key": key, "best_dir": _as_repo_meta(best_dir)},
                    )
                )
    for manifest_path in all_iteration_like_manifests:
        manifest_payload = load_json(manifest_path, {})
        refs = manifest_payload.get("artifact_refs") if isinstance(manifest_payload, Mapping) and isinstance(manifest_payload.get("artifact_refs"), Mapping) else {}
        expected_rank_refs = _rank_audit_expected_artifact_refs(manifest_path.parent)
        for ref_key, expected_ref in expected_rank_refs.items():
            if not isinstance(expected_ref, Mapping):
                continue
            expected_raw = str(expected_ref.get("path") or "").strip()
            if not expected_raw:
                continue
            rank_audit_ref_bindings_checked += 1
            expected_path = repo_paths.resolve_repo_path(expected_raw)
            expected_exists = expected_path.is_dir() if expected_ref.get("kind") == "directory" else expected_path.is_file()
            ref = refs.get(ref_key) if isinstance(refs.get(ref_key), Mapping) else {}
            ref_raw = str(ref.get("path") or "").strip() if isinstance(ref, Mapping) else ""
            detail = {
                "manifest": _as_repo_meta(manifest_path),
                "ref_key": ref_key,
                "expected_path": _as_repo_meta(expected_path),
                "ref_path": ref_raw,
            }
            if not expected_exists:
                rank_audit_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "rank audit artifact path does not exist", path=expected_raw, detail=detail))
                continue
            if not ref_raw:
                rank_audit_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "rank audit artifact ref missing from manifest", path=_as_repo_meta(manifest_path), detail=detail))
                continue
            if _as_repo_meta(repo_paths.resolve_repo_path(ref_raw)) != _as_repo_meta(expected_path):
                rank_audit_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "rank audit artifact ref path differs from backtest artifact", path=ref_raw, detail=detail))
        lean_gate_payload = load_json(manifest_path.parent / "lean_gate.json", {})
        expected_lean_refs = _lean_audit_expected_artifact_refs(lean_gate_payload) if isinstance(lean_gate_payload, Mapping) else {}
        for ref_key, expected_ref in expected_lean_refs.items():
            if not isinstance(expected_ref, Mapping):
                continue
            expected_raw = str(expected_ref.get("path") or "").strip()
            if not expected_raw:
                continue
            lean_audit_ref_bindings_checked += 1
            expected_path = repo_paths.resolve_repo_path(expected_raw)
            expected_exists = expected_path.is_dir() if expected_ref.get("kind") == "directory" else expected_path.is_file()
            ref = refs.get(ref_key) if isinstance(refs.get(ref_key), Mapping) else {}
            ref_raw = str(ref.get("path") or "").strip() if isinstance(ref, Mapping) else ""
            detail = {
                "manifest": _as_repo_meta(manifest_path),
                "ref_key": ref_key,
                "expected_path": _as_repo_meta(expected_path),
                "ref_path": ref_raw,
            }
            if not expected_exists:
                lean_audit_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "LEAN audit artifact path does not exist", path=expected_raw, detail=detail))
                continue
            if not ref_raw:
                lean_audit_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "LEAN audit artifact ref missing from manifest", path=_as_repo_meta(manifest_path), detail=detail))
                continue
            if _as_repo_meta(repo_paths.resolve_repo_path(ref_raw)) != _as_repo_meta(expected_path):
                lean_audit_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "LEAN audit artifact ref path differs from lean_gate artifact", path=ref_raw, detail=detail))
        candidate_ref = refs.get("candidate.json") if isinstance(refs.get("candidate.json"), Mapping) else {}
        candidate_ref_raw = str(candidate_ref.get("path") or "").strip() if isinstance(candidate_ref, Mapping) else ""
        if not candidate_ref_raw:
            continue
        candidate_path = repo_paths.resolve_repo_path(candidate_ref_raw)
        candidate_payload = load_json(candidate_path, {})
        if not isinstance(candidate_payload, Mapping):
            continue
        rank_profile = candidate_payload.get("rank_profile") if isinstance(candidate_payload.get("rank_profile"), Mapping) else {}
        input_specs: list[tuple[str, Any, str]] = []
        if rank_profile and str(rank_profile.get("candidate_state") or "").strip():
            input_specs.append(("rank_profile_candidate_state", rank_profile.get("candidate_state"), "rank_profile.candidate_state"))
        metadata = candidate_payload.get("metadata") if isinstance(candidate_payload.get("metadata"), Mapping) else {}
        if metadata and str(metadata.get("baseline_profile") or "").strip():
            input_specs.append(("metadata_baseline_profile", metadata.get("baseline_profile"), "metadata.baseline_profile"))
        for ref_key, raw_input, label in input_specs:
            candidate_input_ref_bindings_checked += 1
            expected_path = repo_paths.resolve_repo_path(str(raw_input or ""))
            ref = refs.get(ref_key) if isinstance(refs.get(ref_key), Mapping) else {}
            ref_raw = str(ref.get("path") or "").strip() if isinstance(ref, Mapping) else ""
            mismatch_detail = {
                "manifest": _as_repo_meta(manifest_path),
                "field": label,
                "expected_path": _as_repo_meta(expected_path),
                "ref_key": ref_key,
                "ref_path": ref_raw,
            }
            if not expected_path.is_file():
                candidate_input_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "candidate input artifact path does not exist", path=str(raw_input or ""), detail=mismatch_detail))
                continue
            if not ref_raw:
                candidate_input_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "candidate input artifact ref missing from manifest", path=_as_repo_meta(candidate_path), detail=mismatch_detail))
                continue
            if _as_repo_meta(repo_paths.resolve_repo_path(ref_raw)) != _as_repo_meta(expected_path):
                candidate_input_ref_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "candidate input artifact ref differs from candidate payload", path=ref_raw, detail=mismatch_detail))
    if iteration_manifests and missing_hash_total:
        findings.append(_doctor_finding("MEDIUM", "some manifest artifact refs are missing sha256 hashes", detail={"missing_hash": missing_hash_total}))
    manifest_integrity_failures = {
        "missing_file": missing_file_total,
        "bytes_mismatch": bytes_mismatch_total,
        "hash_mismatch": hash_mismatch_total,
        "errors": artifact_ref_errors_total,
    }
    if any(manifest_integrity_failures.values()):
        findings.append(_doctor_finding("BLOCKER", "manifest artifact refs failed integrity check", detail=manifest_integrity_failures))

    leaderboard = load_json(root / "leaderboard.json", {})
    rows = list(leaderboard.get("rows") or []) if isinstance(leaderboard, Mapping) else []
    checkpoint = load_json(root / "checkpoint.json", {})
    checkpoint_state = checkpoint.get("state") if isinstance(checkpoint, Mapping) and isinstance(checkpoint.get("state"), Mapping) else {}
    non_blind_eligible = [
        row for row in rows
        if isinstance(row, Mapping) and row.get("promotion_eligible") is True and not bool(row.get("blind_final"))
    ]
    if protocol == VALIDATION_TRIPLE_HOLDOUT and non_blind_eligible:
        findings.append(_doctor_finding("BLOCKER", "leaderboard has promotion_eligible=true before blind finalization", detail={"count": len(non_blind_eligible)}))

    final_status = load_json(root / "final_blind_status.json", {})
    selected = final_status.get("selected") if isinstance(final_status, Mapping) and isinstance(final_status.get("selected"), Mapping) else {}
    final_blind_finalists = final_status.get("finalists") if isinstance(final_status, Mapping) and isinstance(final_status.get("finalists"), list) else []
    pareto_pool = load_json(root / "pareto_pool.json", {})
    pareto_finalists = pareto_pool.get("finalists") if isinstance(pareto_pool, Mapping) and isinstance(pareto_pool.get("finalists"), list) else []
    promotion = final_status.get("promotion") if isinstance(final_status, Mapping) and isinstance(final_status.get("promotion"), Mapping) else {}
    root_promotion = load_json(root / "final_promotion.json", {})
    root_promotion = root_promotion if isinstance(root_promotion, Mapping) else {}
    source_ref_hash_statuses: list[dict[str, Any]] = []
    promoted_artifact_ref_status = _doctor_artifact_refs_hash_status({})
    promoted_artifact_files = 0
    selected_eval_bindings_checked = 0
    selected_eval_binding_mismatches = 0
    selected_candidate_path_missing = 0
    selected_candidate_payload_bindings_checked = 0
    selected_candidate_payload_binding_mismatches = 0
    selected_finalist_bindings_checked = 0
    selected_finalist_binding_mismatches = 0
    selected_finalist_best_rank_mismatches = 0
    selected_verification_payload_bindings_checked = 0
    selected_verification_payload_binding_mismatches = 0
    selected_lean_gate_payload_bindings_checked = 0
    selected_lean_gate_payload_binding_mismatches = 0
    leaderboard_evaluation_bindings_checked = 0
    leaderboard_evaluation_binding_mismatches = 0
    leaderboard_candidate_payload_bindings_checked = 0
    leaderboard_candidate_payload_binding_mismatches = 0
    run_manifest_structure_bindings_checked = 0
    run_manifest_structure_binding_mismatches = 0
    checkpoint_identity_bindings_checked = 0
    checkpoint_identity_binding_mismatches = 0
    checkpoint_score_history_bindings_checked = 0
    checkpoint_score_history_binding_mismatches = 0
    checkpoint_best_candidate_bindings_checked = 0
    checkpoint_best_candidate_binding_mismatches = 0
    checkpoint_candidate_path_bindings_checked = 0
    checkpoint_candidate_path_binding_mismatches = 0
    checkpoint_pareto_pool_bindings_checked = 0
    checkpoint_pareto_pool_binding_mismatches = 0
    checkpoint_final_status_bindings_checked = 0
    checkpoint_final_status_binding_mismatches = 0
    checkpoint_final_promotion_bindings_checked = 0
    checkpoint_final_promotion_binding_mismatches = 0
    run_registry_bindings_checked = 0
    run_registry_binding_mismatches = 0
    pareto_axis_leaderboard_bindings_checked = 0
    pareto_axis_leaderboard_binding_mismatches = 0
    pareto_finalist_leaderboard_bindings_checked = 0
    pareto_finalist_leaderboard_binding_mismatches = 0
    pareto_finalist_axis_bindings_checked = 0
    pareto_finalist_axis_binding_mismatches = 0
    final_blind_pareto_bindings_checked = 0
    final_blind_pareto_binding_mismatches = 0
    final_blind_evaluation_bindings_checked = 0
    final_blind_evaluation_binding_mismatches = 0
    optimized_profile_eval_bindings_checked = 0
    optimized_profile_eval_binding_mismatches = 0
    deepresearch_context_final_bindings_checked = 0
    deepresearch_context_final_binding_mismatches = 0
    default_n = int(config_payload.get("n") or 50)

    def candidate_binding_payload(payload: Any) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            return {}
        data = {
            key: value
            for key, value in dict(payload).items()
            if key not in {"path", "workspace", "strategy_validation"}
        }
        if data.get("description") == "":
            data.pop("description", None)
        if data.get("metadata") == {}:
            data.pop("metadata", None)
        if data.get("strategy_path") in {"", None}:
            data.pop("strategy_path", None)
        profile = data.get("rank_profile")
        if isinstance(profile, Mapping):
            try:
                data["rank_profile"] = normalize_rank_profile(profile, default_n=default_n)
            except Exception:
                data["rank_profile"] = dict(profile)
        return data

    def float_or_none(value: Any) -> Optional[float]:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def payload_identity(payload: Mapping[str, Any]) -> str:
        try:
            return json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), default=str)
        except Exception:
            return repr(dict(payload))

    def count_identities(items: Sequence[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in items:
            counts[item] = counts.get(item, 0) + 1
        return counts

    def pareto_identity(payload: Mapping[str, Any]) -> str:
        return str(payload.get("parameter_signature") or payload.get("candidate_path") or payload.get("iteration") or "").strip()

    def record_source_ref_status(label: str, refs: Any) -> None:
        status = _doctor_artifact_refs_hash_status(refs)
        source_ref_hash_statuses.append({"label": label, **status})
        if status["files"] <= 0:
            findings.append(_doctor_finding("BLOCKER", f"{label} is missing source artifact refs"))
        elif status["missing_hash"] > 0:
            findings.append(
                _doctor_finding(
                    "BLOCKER",
                    f"{label} has source artifact refs without sha256 hashes",
                    detail={"missing_hash": status["missing_hash"]},
                )
            )
        integrity_failures = {
            "missing_file": status.get("missing_file", 0),
            "bytes_mismatch": status.get("bytes_mismatch", 0),
            "hash_mismatch": status.get("hash_mismatch", 0),
            "errors": status.get("errors", 0),
        }
        if any(integrity_failures.values()):
            findings.append(_doctor_finding("BLOCKER", f"{label} source artifact refs failed integrity check", detail=integrity_failures))

    def record_promoted_artifacts(promotion_payload: Mapping[str, Any]) -> None:
        nonlocal promoted_artifact_files, promoted_artifact_ref_status
        nonlocal optimized_profile_eval_bindings_checked, optimized_profile_eval_binding_mismatches
        artifacts = promotion_payload.get("artifacts") if isinstance(promotion_payload.get("artifacts"), Mapping) else {}
        if not artifacts:
            findings.append(_doctor_finding("BLOCKER", "promotion artifact says promoted without artifacts"))
            return
        artifact_refs = promotion_payload.get("artifact_refs") if isinstance(promotion_payload.get("artifact_refs"), Mapping) else {}
        promoted_artifact_ref_status = _doctor_artifact_refs_hash_status(artifact_refs)
        if not isinstance(promotion_payload.get("artifact_refs"), Mapping):
            findings.append(_doctor_finding("BLOCKER", "promotion artifact_refs missing"))
        elif promoted_artifact_ref_status["files"] <= 0:
            findings.append(_doctor_finding("BLOCKER", "promotion artifact_refs do not include files"))
        elif promoted_artifact_ref_status["missing_hash"] > 0:
            findings.append(
                _doctor_finding(
                    "BLOCKER",
                    "promotion artifact_refs have entries without sha256 hashes",
                    detail={"missing_hash": promoted_artifact_ref_status["missing_hash"]},
                )
            )
        promoted_integrity_failures = {
            "missing_file": promoted_artifact_ref_status.get("missing_file", 0),
            "bytes_mismatch": promoted_artifact_ref_status.get("bytes_mismatch", 0),
            "hash_mismatch": promoted_artifact_ref_status.get("hash_mismatch", 0),
            "errors": promoted_artifact_ref_status.get("errors", 0),
        }
        if any(promoted_integrity_failures.values()):
            findings.append(_doctor_finding("BLOCKER", "promotion artifact refs failed integrity check", detail=promoted_integrity_failures))
        for key, raw in artifacts.items():
            artifact_path = repo_paths.resolve_repo_path(str(raw or ""))
            if not artifact_path.exists():
                findings.append(_doctor_finding("BLOCKER", f"promoted artifact path does not exist: {key}", path=str(raw or "")))
                continue
            ref = artifact_refs.get(key) if isinstance(artifact_refs.get(key), Mapping) else {}
            ref_raw = str(ref.get("path") or "").strip() if isinstance(ref, Mapping) else ""
            if not ref_raw:
                findings.append(_doctor_finding("BLOCKER", f"promoted artifact ref missing: {key}", path=str(raw or "")))
            elif _as_repo_meta(repo_paths.resolve_repo_path(ref_raw)) != _as_repo_meta(artifact_path):
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        f"promoted artifact ref path differs from artifact path: {key}",
                        path=ref_raw,
                        detail={"artifact_path": _as_repo_meta(artifact_path)},
                    )
                )
            promoted_artifact_files += 1
            if key == "optimized_profile":
                payload = load_json(artifact_path, {})
                if not isinstance(payload, Mapping):
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile promotion artifact is not JSON object", path=str(raw or "")))
                    continue
                if payload.get("run_id") != str(run_id):
                    findings.append(
                        _doctor_finding(
                            "BLOCKER",
                            "optimized_profile promotion artifact run_id does not match run",
                            path=str(raw or ""),
                            detail={"artifact_run_id": payload.get("run_id"), "run_id": str(run_id)},
                        )
                    )
                if payload.get("final_promotion") is not True:
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile promotion artifact is not marked final_promotion", path=str(raw or "")))
                if not isinstance(payload.get("rank_profile"), Mapping) or not payload.get("rank_profile"):
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile promotion artifact is missing rank_profile", path=str(raw or "")))
                artifact_eval = payload.get("evaluation") if isinstance(payload.get("evaluation"), Mapping) else {}
                artifact_candidate = payload.get("candidate") if isinstance(payload.get("candidate"), Mapping) else {}
                selected_candidate = selected.get("candidate") if isinstance(selected.get("candidate"), Mapping) else {}
                selected_profile = selected_candidate.get("rank_profile") if isinstance(selected_candidate.get("rank_profile"), Mapping) else {}
                artifact_profile = payload.get("rank_profile") if isinstance(payload.get("rank_profile"), Mapping) else {}
                if selected and artifact_eval:
                    optimized_profile_eval_bindings_checked += 1
                    if dict(artifact_eval) != dict(selected):
                        optimized_profile_eval_binding_mismatches += 1
                        findings.append(_doctor_finding("BLOCKER", "optimized_profile evaluation differs from selected blind finalist", path=str(raw or "")))
                if selected_profile and artifact_profile != selected_profile:
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile rank_profile differs from selected candidate", path=str(raw or "")))
                if selected.get("parameter_signature") and artifact_eval.get("parameter_signature") != selected.get("parameter_signature"):
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile evaluation signature differs from selected candidate", path=str(raw or "")))
                if selected.get("candidate_path") and artifact_eval.get("candidate_path") != selected.get("candidate_path"):
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile evaluation candidate_path differs from selected candidate", path=str(raw or "")))
                if artifact_eval.get("blind_final") is not True:
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile evaluation is not marked blind_final", path=str(raw or "")))
                if artifact_eval.get("promotion_eligible") is not True:
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile evaluation is not promotion_eligible", path=str(raw or "")))
                if str(artifact_eval.get("verification_status") or "").lower() != VERIFICATION_PASSED:
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile evaluation did not pass verification", path=str(raw or "")))
                if lean_gate_mode != LEAN_GATE_OFF and _lean_gate_status(artifact_eval) != VERIFICATION_PASSED:
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile evaluation did not pass LEAN gate", path=str(raw or "")))
                if selected_candidate and artifact_candidate and dict(artifact_candidate) != dict(selected_candidate):
                    findings.append(_doctor_finding("BLOCKER", "optimized_profile candidate differs from selected candidate", path=str(raw or "")))

    def record_selected_evaluation_binding(selected_payload: Mapping[str, Any]) -> None:
        nonlocal selected_eval_bindings_checked, selected_eval_binding_mismatches, selected_candidate_path_missing
        nonlocal selected_candidate_payload_bindings_checked, selected_candidate_payload_binding_mismatches
        nonlocal selected_verification_payload_bindings_checked, selected_verification_payload_binding_mismatches
        nonlocal selected_lean_gate_payload_bindings_checked, selected_lean_gate_payload_binding_mismatches
        raw_candidate = str(selected_payload.get("candidate_path") or "").strip()
        if not raw_candidate:
            selected_candidate_path_missing += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist is missing candidate_path"))
            return
        candidate_path = repo_paths.resolve_repo_path(raw_candidate)
        if not candidate_path.exists():
            selected_eval_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist candidate_path does not exist", path=raw_candidate))
            return
        try:
            candidate_path.resolve().relative_to(root.resolve())
        except Exception:
            selected_eval_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist candidate_path is outside run artifacts", path=raw_candidate))
            return
        if not candidate_path.parent.name.startswith("blind_"):
            selected_eval_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist candidate_path is not under a blind_* directory", path=raw_candidate))
            return
        refs = selected_payload.get("artifact_refs") if isinstance(selected_payload.get("artifact_refs"), Mapping) else {}
        candidate_ref = refs.get("candidate.json") if isinstance(refs.get("candidate.json"), Mapping) else {}
        candidate_ref_raw = str(candidate_ref.get("path") or "").strip() if isinstance(candidate_ref, Mapping) else ""
        if candidate_ref_raw and _as_repo_meta(repo_paths.resolve_repo_path(candidate_ref_raw)) != _as_repo_meta(candidate_path):
            selected_eval_binding_mismatches += 1
            findings.append(
                _doctor_finding(
                    "BLOCKER",
                    "selected blind finalist candidate_path differs from candidate artifact ref",
                    path=raw_candidate,
                    detail={"candidate_ref": candidate_ref_raw},
                )
            )
            return
        selected_candidate = selected_payload.get("candidate") if isinstance(selected_payload.get("candidate"), Mapping) else {}
        candidate_payload = load_json(candidate_path, {})
        selected_candidate_payload_bindings_checked += 1
        if (
            not isinstance(candidate_payload, Mapping)
            or not selected_candidate
            or candidate_binding_payload(candidate_payload) != candidate_binding_payload(selected_candidate)
        ):
            selected_candidate_payload_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist candidate differs from candidate artifact", path=raw_candidate))
        verification_payload = selected_payload.get("verification") if isinstance(selected_payload.get("verification"), Mapping) else {}
        if verification_payload:
            verification_path = candidate_path.parent / "verification.json"
            if not verification_path.exists():
                selected_verification_payload_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "selected blind finalist verification artifact does not exist", path=_as_repo_meta(verification_path)))
            else:
                selected_verification_payload_bindings_checked += 1
                verification_artifact = load_json(verification_path, {})
                if not isinstance(verification_artifact, Mapping) or dict(verification_artifact) != dict(verification_payload):
                    selected_verification_payload_binding_mismatches += 1
                    findings.append(_doctor_finding("BLOCKER", "selected blind finalist verification differs from verification artifact", path=_as_repo_meta(verification_path)))
        elif promotion.get("promoted") and verify_policy != VERIFY_NONE:
            selected_verification_payload_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist is missing embedded verification payload", path=raw_candidate))
        lean_gate_payload = selected_payload.get("lean_gate") if isinstance(selected_payload.get("lean_gate"), Mapping) else {}
        if lean_gate_mode != LEAN_GATE_OFF:
            if lean_gate_payload:
                lean_gate_path = candidate_path.parent / "lean_gate.json"
                if not lean_gate_path.exists():
                    selected_lean_gate_payload_binding_mismatches += 1
                    findings.append(_doctor_finding("BLOCKER", "selected blind finalist LEAN gate artifact does not exist", path=_as_repo_meta(lean_gate_path)))
                else:
                    selected_lean_gate_payload_bindings_checked += 1
                    lean_gate_artifact = load_json(lean_gate_path, {})
                    if not isinstance(lean_gate_artifact, Mapping) or dict(lean_gate_artifact) != dict(lean_gate_payload):
                        selected_lean_gate_payload_binding_mismatches += 1
                        findings.append(_doctor_finding("BLOCKER", "selected blind finalist LEAN gate differs from LEAN gate artifact", path=_as_repo_meta(lean_gate_path)))
            elif promotion.get("promoted"):
                selected_lean_gate_payload_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "selected blind finalist is missing embedded LEAN gate payload", path=raw_candidate))
        evaluation_path = candidate_path.parent / "evaluation.json"
        if not evaluation_path.exists():
            selected_eval_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist evaluation artifact does not exist", path=_as_repo_meta(evaluation_path)))
            return
        selected_eval_bindings_checked += 1
        evaluation_payload = load_json(evaluation_path, {})
        if not isinstance(evaluation_payload, Mapping) or dict(evaluation_payload) != dict(selected_payload):
            selected_eval_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist differs from blind evaluation artifact", path=_as_repo_meta(evaluation_path)))

    def record_selected_finalist_binding(selected_payload: Mapping[str, Any]) -> None:
        nonlocal selected_finalist_bindings_checked, selected_finalist_binding_mismatches, selected_finalist_best_rank_mismatches
        selected_finalist_bindings_checked += 1
        if not final_blind_finalists:
            selected_finalist_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist is not represented in final_blind_status finalists"))
            return
        matched = False
        eligible_scores: list[float] = []
        for row in final_blind_finalists:
            if not isinstance(row, Mapping):
                continue
            evaluation = row.get("evaluation") if isinstance(row.get("evaluation"), Mapping) else {}
            if evaluation and dict(evaluation) == dict(selected_payload):
                matched = True
            row_eligible = bool(row.get("promotion_eligible")) or bool(evaluation.get("promotion_eligible") if isinstance(evaluation, Mapping) else False)
            if row_eligible:
                row_score = float_or_none(row.get("score"))
                if row_score is None and isinstance(evaluation, Mapping):
                    row_score = float_or_none(evaluation.get("score"))
                if row_score is not None:
                    eligible_scores.append(row_score)
        if not matched:
            selected_finalist_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "selected blind finalist is not represented in final_blind_status finalists"))
        selected_score = float_or_none(selected_payload.get("score"))
        if bool(selected_payload.get("promotion_eligible")) and selected_score is not None and eligible_scores:
            best_score = max(eligible_scores)
            if best_score > selected_score:
                selected_finalist_best_rank_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "selected blind finalist is not highest-scoring promotion eligible finalist",
                        detail={"selected_score": selected_score, "best_score": best_score},
                    )
                )

    def record_leaderboard_iteration_bindings() -> None:
        nonlocal leaderboard_evaluation_bindings_checked, leaderboard_evaluation_binding_mismatches
        nonlocal leaderboard_candidate_payload_bindings_checked, leaderboard_candidate_payload_binding_mismatches
        row_keys = set(_leaderboard_row_from_evaluation({}, str(run_id)).keys())
        row_keys.add("pareto_axes")
        for idx, row in enumerate(rows, start=1):
            if not isinstance(row, Mapping):
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "leaderboard row is not an object", detail={"index": idx}))
                continue
            raw_candidate = str(row.get("candidate_path") or "").strip()
            if not raw_candidate:
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "leaderboard row is missing candidate_path", detail={"index": idx}))
                continue
            candidate_path = repo_paths.resolve_repo_path(raw_candidate)
            if not candidate_path.exists():
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "leaderboard candidate_path does not exist", path=raw_candidate, detail={"index": idx}))
                continue
            try:
                candidate_path.resolve().relative_to(root.resolve())
            except Exception:
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "leaderboard candidate_path is outside run artifacts", path=raw_candidate, detail={"index": idx}))
                continue
            if not candidate_path.parent.name.startswith("iter_"):
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "leaderboard candidate_path is not under an iter_* directory", path=raw_candidate, detail={"index": idx}))
                continue
            refs = row.get("artifact_refs") if isinstance(row.get("artifact_refs"), Mapping) else {}
            candidate_ref = refs.get("candidate.json") if isinstance(refs.get("candidate.json"), Mapping) else {}
            candidate_ref_raw = str(candidate_ref.get("path") or "").strip() if isinstance(candidate_ref, Mapping) else ""
            if candidate_ref_raw and _as_repo_meta(repo_paths.resolve_repo_path(candidate_ref_raw)) != _as_repo_meta(candidate_path):
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "leaderboard candidate_path differs from candidate artifact ref",
                        path=raw_candidate,
                        detail={"index": idx, "candidate_ref": candidate_ref_raw},
                    )
                )
            row_candidate = row.get("candidate") if isinstance(row.get("candidate"), Mapping) else {}
            candidate_payload = load_json(candidate_path, {})
            leaderboard_candidate_payload_bindings_checked += 1
            if (
                not isinstance(candidate_payload, Mapping)
                or not row_candidate
                or candidate_binding_payload(candidate_payload) != candidate_binding_payload(row_candidate)
            ):
                leaderboard_candidate_payload_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "leaderboard candidate differs from candidate artifact", path=raw_candidate, detail={"index": idx}))
            evaluation_path = candidate_path.parent / "evaluation.json"
            if not evaluation_path.exists():
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "leaderboard evaluation artifact does not exist", path=_as_repo_meta(evaluation_path), detail={"index": idx}))
                continue
            evaluation_payload = load_json(evaluation_path, {})
            if not isinstance(evaluation_payload, Mapping):
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "leaderboard evaluation artifact is not a JSON object", path=_as_repo_meta(evaluation_path), detail={"index": idx}))
                continue
            leaderboard_evaluation_bindings_checked += 1
            expected = _leaderboard_row_from_evaluation(evaluation_payload, str(run_id), iteration=row.get("iteration"))
            actual = {key: row.get(key) for key in expected}
            if actual != expected:
                leaderboard_evaluation_binding_mismatches += 1
                diff_keys = sorted(key for key in expected if actual.get(key) != expected.get(key))
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "leaderboard row differs from iteration evaluation artifact",
                        path=_as_repo_meta(evaluation_path),
                        detail={"index": idx, "diff_keys": diff_keys[:20]},
                    )
                )
            extra_keys = sorted(key for key in row.keys() if key not in row_keys)
            if extra_keys:
                leaderboard_evaluation_binding_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "leaderboard row contains fields outside canonical projection",
                        detail={"index": idx, "extra_keys": extra_keys},
                    )
                )

    def state_row_payload(payload: Any) -> Any:
        if not isinstance(payload, Mapping):
            return payload
        data = dict(payload)
        data.pop("final_promotion", None)
        return data

    def record_run_manifest_structure_bindings() -> None:
        nonlocal run_manifest_structure_bindings_checked, run_manifest_structure_binding_mismatches
        if not isinstance(run_manifest, Mapping) or not run_manifest:
            return
        run_manifest_structure_bindings_checked += 1
        manifest_config = run_manifest.get("cli_args") if isinstance(run_manifest.get("cli_args"), Mapping) else {}
        checkpoint_config = checkpoint.get("config") if isinstance(checkpoint, Mapping) and isinstance(checkpoint.get("config"), Mapping) else {}
        expected_config = dict(checkpoint_config or config_payload)
        expected_loop_config = StrategyLoopConfig.from_dict(expected_config) if expected_config else None
        mismatches: list[dict[str, Any]] = []

        def add_mismatch(field: str, actual: Any, expected: Any) -> None:
            mismatches.append({"field": field, "actual": actual, "expected": expected})

        if run_manifest.get("version") != "factor-strategy-loop-run-manifest-v1":
            add_mismatch("version", run_manifest.get("version"), "factor-strategy-loop-run-manifest-v1")
        if str(run_manifest.get("run_id") or "") != str(run_id):
            add_mismatch("run_id", run_manifest.get("run_id"), str(run_id))
        if not manifest_config:
            add_mismatch("cli_args", manifest_config, expected_config)
        elif expected_config and dict(manifest_config) != expected_config:
            diff_keys = sorted(set(manifest_config.keys()) | set(expected_config.keys()))
            add_mismatch(
                "cli_args",
                {key: manifest_config.get(key) for key in diff_keys if manifest_config.get(key) != expected_config.get(key)},
                {key: expected_config.get(key) for key in diff_keys if manifest_config.get(key) != expected_config.get(key)},
            )

        if expected_loop_config is not None:
            expected_validation = validation_protocol_summary(expected_loop_config)
            manifest_validation = run_manifest.get("validation_protocol") if isinstance(run_manifest.get("validation_protocol"), Mapping) else {}
            if dict(manifest_validation) != dict(expected_validation):
                add_mismatch("validation_protocol", manifest_validation, expected_validation)
            expected_lean = {
                "mode": expected_loop_config.lean_gate_mode,
                "lean_bin": expected_loop_config.lean_bin,
                "lean_timeout": expected_loop_config.lean_timeout,
                "required_status": expected_loop_config.lean_required_status,
                "data_root": expected_loop_config.lean_data_root,
            }
            manifest_lean = run_manifest.get("lean_gate") if isinstance(run_manifest.get("lean_gate"), Mapping) else {}
            if dict(manifest_lean) != expected_lean:
                add_mismatch("lean_gate", manifest_lean, expected_lean)
            manifest_baseline = run_manifest.get("baseline_profile") if isinstance(run_manifest.get("baseline_profile"), Mapping) else {}
            expected_baseline = _load_optimized_baseline(expected_loop_config)
            for key in ("available", "path", "rank_profile"):
                if manifest_baseline.get(key) != expected_baseline.get(key):
                    add_mismatch(f"baseline_profile.{key}", manifest_baseline.get(key), expected_baseline.get(key))

            config_ref = run_manifest.get("config_path") if isinstance(run_manifest.get("config_path"), Mapping) else {}
            config_path_raw = str(config_ref.get("path") or "").strip() if isinstance(config_ref, Mapping) else ""
            if config_path_raw:
                config_path = repo_paths.resolve_repo_path(config_path_raw)
                expected_pairs = _pair_universe_from_config(config_path) if config_path.exists() else []
                manifest_pairs = list(run_manifest.get("pair_universe") or []) if isinstance(run_manifest.get("pair_universe"), list) else []
                if sorted(str(item) for item in manifest_pairs) != expected_pairs:
                    add_mismatch("pair_universe", manifest_pairs, expected_pairs)
                expected_data_paths = [
                    _as_repo_meta(path)
                    for path in _data_files_for_pairs(expected_pairs, timeframe=expected_loop_config.timeframe, venue=expected_loop_config.venue)
                ]
                manifest_data = run_manifest.get("data_files") if isinstance(run_manifest.get("data_files"), list) else []
                manifest_data_paths = [
                    str(ref.get("path"))
                    for ref in manifest_data
                    if isinstance(ref, Mapping) and str(ref.get("path") or "").strip()
                ]
                if manifest_data_paths != expected_data_paths:
                    add_mismatch(
                        "data_files",
                        {"count": len(manifest_data_paths), "paths": manifest_data_paths[:20]},
                        {"count": len(expected_data_paths), "paths": expected_data_paths[:20]},
                    )

        if mismatches:
            run_manifest_structure_binding_mismatches += len(mismatches)
            findings.append(
                _doctor_finding(
                    "BLOCKER",
                    "run manifest structure differs from checkpoint/config",
                    path=_as_repo_meta(root / "manifest.json"),
                    detail={"fields": mismatches[:20]},
                )
            )

    def record_checkpoint_state_bindings() -> None:
        nonlocal checkpoint_identity_bindings_checked, checkpoint_identity_binding_mismatches
        nonlocal checkpoint_score_history_bindings_checked, checkpoint_score_history_binding_mismatches
        nonlocal checkpoint_best_candidate_bindings_checked, checkpoint_best_candidate_binding_mismatches
        nonlocal checkpoint_candidate_path_bindings_checked, checkpoint_candidate_path_binding_mismatches
        nonlocal checkpoint_pareto_pool_bindings_checked, checkpoint_pareto_pool_binding_mismatches
        nonlocal checkpoint_final_status_bindings_checked, checkpoint_final_status_binding_mismatches
        nonlocal checkpoint_final_promotion_bindings_checked, checkpoint_final_promotion_binding_mismatches
        if not isinstance(checkpoint, Mapping) or not checkpoint:
            return
        checkpoint_identity_bindings_checked += 1
        if str(checkpoint.get("run_id") or "") != str(run_id):
            checkpoint_identity_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "checkpoint run_id differs from run", detail={"checkpoint_run_id": checkpoint.get("run_id"), "run_id": str(run_id)}))
        if str(checkpoint_state.get("run_id") or "") != str(run_id):
            checkpoint_identity_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "checkpoint state run_id differs from run", detail={"checkpoint_state_run_id": checkpoint_state.get("run_id"), "run_id": str(run_id)}))

        state_history = checkpoint_state.get("score_history") if isinstance(checkpoint_state.get("score_history"), list) else []
        if rows or state_history:
            checkpoint_score_history_bindings_checked += 1
            if [state_row_payload(item) for item in state_history] != [dict(row) for row in rows if isinstance(row, Mapping)]:
                checkpoint_score_history_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "checkpoint score_history differs from leaderboard rows"))

        scored_rows: list[tuple[float, Mapping[str, Any]]] = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            score = float_or_none(row.get("score"))
            if score is not None and math.isfinite(score):
                scored_rows.append((score, row))
        state_best = checkpoint_state.get("best_candidate") if isinstance(checkpoint_state.get("best_candidate"), Mapping) else {}
        if scored_rows or state_best:
            checkpoint_best_candidate_bindings_checked += 1
            expected_best = max(scored_rows, key=lambda item: item[0])[1] if scored_rows else {}
            if not state_best or not expected_best or state_row_payload(state_best) != dict(expected_best):
                checkpoint_best_candidate_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "checkpoint best_candidate differs from highest-scoring leaderboard row"))
            state_best_score = float_or_none(checkpoint_state.get("best_score"))
            expected_score = float_or_none(expected_best.get("score")) if isinstance(expected_best, Mapping) else None
            if state_best_score is None or expected_score is None or not math.isclose(state_best_score, expected_score, rel_tol=1e-12, abs_tol=1e-12):
                checkpoint_best_candidate_binding_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "checkpoint best_score differs from highest-scoring leaderboard row",
                        detail={"checkpoint_best_score": checkpoint_state.get("best_score"), "expected_best_score": expected_score},
                    )
                )

        expected_candidate_paths = [
            str(row.get("candidate_path"))
            for row in rows
            if isinstance(row, Mapping) and str(row.get("candidate_path") or "").strip()
        ]
        expected_candidate_paths = list(dict.fromkeys(expected_candidate_paths))
        raw_candidate_paths = checkpoint_state.get("candidate_paths")
        state_candidate_paths = [str(item) for item in raw_candidate_paths] if isinstance(raw_candidate_paths, list) else []
        if expected_candidate_paths or state_candidate_paths:
            checkpoint_candidate_path_bindings_checked += 1
            if state_candidate_paths != expected_candidate_paths:
                checkpoint_candidate_path_binding_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "checkpoint candidate_paths differ from leaderboard candidate paths",
                        detail={"actual": state_candidate_paths, "expected": expected_candidate_paths},
                    )
                )

        state_pareto = checkpoint_state.get("pareto_pool") if isinstance(checkpoint_state.get("pareto_pool"), Mapping) else {}
        top_pareto = checkpoint.get("pareto_pool") if isinstance(checkpoint.get("pareto_pool"), Mapping) else {}
        if pareto_pool or state_pareto or top_pareto:
            checkpoint_pareto_pool_bindings_checked += 1
            if dict(state_pareto) != dict(pareto_pool):
                checkpoint_pareto_pool_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "checkpoint state pareto_pool differs from pareto_pool.json"))
            if dict(top_pareto) != dict(pareto_pool):
                checkpoint_pareto_pool_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "checkpoint top-level pareto_pool differs from pareto_pool.json"))

        state_final_status = checkpoint_state.get("final_blind_status") if isinstance(checkpoint_state.get("final_blind_status"), Mapping) else {}
        top_final_status = checkpoint.get("final_blind_status") if isinstance(checkpoint.get("final_blind_status"), Mapping) else {}
        if final_status or state_final_status or top_final_status:
            checkpoint_final_status_bindings_checked += 1
            if dict(state_final_status) != dict(final_status):
                checkpoint_final_status_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "checkpoint state final_blind_status differs from final_blind_status.json"))
            if dict(top_final_status) != dict(final_status):
                checkpoint_final_status_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "checkpoint top-level final_blind_status differs from final_blind_status.json"))

        state_final_promotion = checkpoint_state.get("final_promotion") if isinstance(checkpoint_state.get("final_promotion"), Mapping) else {}
        if root_promotion or state_final_promotion:
            checkpoint_final_promotion_bindings_checked += 1
            if dict(state_final_promotion) != dict(root_promotion):
                checkpoint_final_promotion_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "checkpoint state final_promotion differs from final_promotion.json"))

    def record_run_registry_binding() -> None:
        nonlocal run_registry_bindings_checked, run_registry_binding_mismatches
        registry_path = strategy_loop_registry_path()
        if not registry_path.exists():
            run_registry_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "run registry is missing", path=_as_repo_meta(registry_path)))
            return
        entries: list[Mapping[str, Any]] = []
        invalid_lines: list[int] = []
        with registry_path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    invalid_lines.append(line_no)
                    continue
                if isinstance(item, Mapping) and str(item.get("run_id") or "") == str(run_id):
                    entries.append(item)
        if invalid_lines:
            run_registry_binding_mismatches += len(invalid_lines)
            findings.append(
                _doctor_finding(
                    "BLOCKER",
                    "run registry contains invalid JSON lines",
                    path=_as_repo_meta(registry_path),
                    detail={"lines": invalid_lines[:20]},
                )
            )
        if not entries:
            run_registry_binding_mismatches += 1
            findings.append(_doctor_finding("BLOCKER", "run registry entry missing for run", path=_as_repo_meta(registry_path)))
            return

        run_registry_bindings_checked += 1
        entry = entries[-1]
        entry_artifacts = entry.get("artifacts") if isinstance(entry.get("artifacts"), Mapping) else {}
        entry_summary = entry.get("verification_summary") if isinstance(entry.get("verification_summary"), Mapping) else {}
        state_best = checkpoint_state.get("best_candidate") if isinstance(checkpoint_state.get("best_candidate"), Mapping) else {}
        expected_best_score = float_or_none(checkpoint_state.get("best_score"))
        expected_best_iteration = state_best.get("iteration") if state_best else None
        expected_retention = strategy_loop_retention_tier(str(run_id), final_promotion=root_promotion)
        expected_artifacts = {
            "run_dir": _as_repo_meta(root),
            "manifest": _as_repo_meta(root / "manifest.json"),
            "checkpoint": _as_repo_meta(root / "checkpoint.json"),
            "leaderboard": _as_repo_meta(root / "leaderboard.json"),
            "pareto_pool": _as_repo_meta(root / "pareto_pool.json"),
            "final_blind_status": _as_repo_meta(root / "final_blind_status.json"),
        }
        mismatches: list[dict[str, Any]] = []

        def add_mismatch(field: str, actual: Any, expected: Any) -> None:
            mismatches.append({"field": field, "actual": actual, "expected": expected})

        expected_fields = {
            "version": "factor-strategy-loop-run-registry-v1",
            "run_id": str(run_id),
            "tag": config_payload.get("tag"),
            "protocol": protocol,
            "status": checkpoint_state.get("status"),
            "best_iteration": expected_best_iteration,
            "promoted": bool(root_promotion.get("promoted")),
            "retention_tier": expected_retention,
        }
        for field, expected in expected_fields.items():
            if entry.get(field) != expected:
                add_mismatch(field, entry.get(field), expected)
        actual_best_score = float_or_none(entry.get("best_score"))
        if expected_best_score is not None and (
            actual_best_score is None or not math.isclose(actual_best_score, expected_best_score, rel_tol=1e-12, abs_tol=1e-12)
        ):
            add_mismatch("best_score", entry.get("best_score"), expected_best_score)
        if dict(entry.get("promotion") if isinstance(entry.get("promotion"), Mapping) else {}) != dict(root_promotion):
            add_mismatch("promotion", entry.get("promotion"), root_promotion)
        expected_summary = {
            "verify_policy": verify_policy,
            "promote_policy": promote_policy,
            "score_mode": config_payload.get("score_mode"),
            "eval_mode": config_payload.get("eval_mode"),
            "lean_gate_mode": lean_gate_mode,
        }
        if dict(entry_summary) != expected_summary:
            add_mismatch("verification_summary", dict(entry_summary), expected_summary)
        for key, expected in expected_artifacts.items():
            if entry_artifacts.get(key) != expected:
                add_mismatch(f"artifacts.{key}", entry_artifacts.get(key), expected)
        doctor_latest = str(entry_artifacts.get("doctor_latest") or "")
        expected_doctor_latest = _as_repo_meta(root / "doctor_latest.json")
        if doctor_latest and doctor_latest != expected_doctor_latest:
            add_mismatch("artifacts.doctor_latest", doctor_latest, expected_doctor_latest)
        if mismatches:
            run_registry_binding_mismatches += len(mismatches)
            findings.append(
                _doctor_finding(
                    "BLOCKER",
                    "run registry entry differs from run artifacts",
                    path=_as_repo_meta(registry_path),
                    detail={"run_id": str(run_id), "fields": mismatches[:20]},
                )
            )

    def record_pareto_pool_bindings() -> None:
        nonlocal pareto_axis_leaderboard_bindings_checked, pareto_axis_leaderboard_binding_mismatches
        nonlocal pareto_finalist_leaderboard_bindings_checked, pareto_finalist_leaderboard_binding_mismatches
        nonlocal pareto_finalist_axis_bindings_checked, pareto_finalist_axis_binding_mismatches
        leaderboard_rows_by_identity: dict[str, list[Mapping[str, Any]]] = {}
        leaderboard_compacts_by_identity: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            compact = _compact_leaderboard_row(row)
            ident = pareto_identity(compact)
            if not ident:
                continue
            leaderboard_rows_by_identity.setdefault(ident, []).append(row)
            leaderboard_compacts_by_identity.setdefault(ident, []).append(compact)

        axis_membership: dict[str, list[str]] = {}
        axis_values: dict[tuple[str, str], Any] = {}
        axes = pareto_pool.get("axes") if isinstance(pareto_pool, Mapping) and isinstance(pareto_pool.get("axes"), Mapping) else {}
        for axis, axis_rows in axes.items():
            axis_name = str(axis)
            if axis_name not in PARETO_AXES:
                pareto_axis_leaderboard_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "pareto_pool contains unknown axis", detail={"axis": axis_name}))
            if not isinstance(axis_rows, list):
                pareto_axis_leaderboard_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "pareto_pool axis rows are not a list", detail={"axis": axis_name}))
                continue
            for idx, axis_row in enumerate(axis_rows, start=1):
                if not isinstance(axis_row, Mapping):
                    pareto_axis_leaderboard_binding_mismatches += 1
                    findings.append(_doctor_finding("BLOCKER", "pareto_pool axis row is not an object", detail={"axis": axis_name, "index": idx}))
                    continue
                ident = pareto_identity(axis_row)
                if ident:
                    if axis_name not in axis_membership.get(ident, []):
                        axis_membership.setdefault(ident, []).append(axis_name)
                    axis_values[(ident, axis_name)] = axis_row.get("axis_value")
                pareto_axis_leaderboard_bindings_checked += 1
                candidate_rows = leaderboard_rows_by_identity.get(ident or "", [])
                candidate_compacts = leaderboard_compacts_by_identity.get(ident or "", [])
                if not candidate_rows or not candidate_compacts:
                    pareto_axis_leaderboard_binding_mismatches += 1
                    findings.append(_doctor_finding("BLOCKER", "pareto_pool axis row is missing from leaderboard", detail={"axis": axis_name, "index": idx}))
                    continue
                matched = False
                axis_value_valid = False
                for leaderboard_row, compact in zip(candidate_rows, candidate_compacts):
                    expected_value = _axis_value(axis_name, leaderboard_row)
                    if expected_value is None or not math.isfinite(float(expected_value)):
                        continue
                    expected = dict(compact)
                    expected["axis_value"] = float(expected_value)
                    actual = dict(axis_row)
                    axis_value_valid = True
                    actual_value = float_or_none(actual.get("axis_value"))
                    if actual_value is not None and math.isclose(actual_value, float(expected_value), rel_tol=1e-12, abs_tol=1e-12):
                        actual["axis_value"] = float(expected_value)
                    if actual == expected:
                        matched = True
                        break
                if not matched:
                    pareto_axis_leaderboard_binding_mismatches += 1
                    message = "pareto_pool axis row has invalid axis_value" if not axis_value_valid else "pareto_pool axis row differs from leaderboard compact row"
                    findings.append(_doctor_finding("BLOCKER", message, detail={"axis": axis_name, "index": idx}))

        for idx, finalist in enumerate(pareto_finalists, start=1):
            if not isinstance(finalist, Mapping):
                pareto_finalist_leaderboard_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "pareto_pool finalist row is not an object", detail={"index": idx}))
                continue
            ident = pareto_identity(finalist)
            pareto_finalist_leaderboard_bindings_checked += 1
            candidate_compacts = leaderboard_compacts_by_identity.get(ident or "", [])
            expected_axes = axis_membership.get(ident or "", [])
            if not candidate_compacts:
                pareto_finalist_leaderboard_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "pareto_pool finalist is missing from leaderboard", detail={"index": idx}))
            else:
                actual = dict(finalist)
                actual_axis_value = actual.pop("axis_value", None)
                if not any(actual == dict(compact) for compact in candidate_compacts):
                    pareto_finalist_leaderboard_binding_mismatches += 1
                    findings.append(_doctor_finding("BLOCKER", "pareto_pool finalist differs from leaderboard compact row", detail={"index": idx}))
                finalist_axes = list(finalist.get("pareto_axes") or [])
                axis_for_value = expected_axes[0] if expected_axes else (str(finalist_axes[0]) if finalist_axes else "")
                if axis_for_value:
                    first_axis_value = axis_values.get((ident, axis_for_value))
                    actual_value = float_or_none(actual_axis_value)
                    expected_value = float_or_none(first_axis_value)
                    if actual_value is None or expected_value is None or not math.isclose(actual_value, expected_value, rel_tol=1e-12, abs_tol=1e-12):
                        pareto_finalist_leaderboard_binding_mismatches += 1
                        findings.append(
                            _doctor_finding(
                                "BLOCKER",
                                "pareto_pool finalist axis_value differs from first Pareto axis row",
                                detail={"index": idx, "axis": axis_for_value},
                            )
                        )
            pareto_finalist_axis_bindings_checked += 1
            actual_axes = list(finalist.get("pareto_axes") or [])
            if actual_axes != expected_axes:
                pareto_finalist_axis_binding_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "pareto_pool finalist axes differ from axis membership",
                        detail={"index": idx, "actual": actual_axes, "expected": expected_axes},
                    )
                )

    def record_final_blind_finalist_bindings() -> None:
        nonlocal final_blind_pareto_bindings_checked, final_blind_pareto_binding_mismatches
        nonlocal final_blind_evaluation_bindings_checked, final_blind_evaluation_binding_mismatches
        pareto_keys = [
            payload_identity(item)
            for item in pareto_finalists
            if isinstance(item, Mapping)
        ]
        pareto_counts = count_identities(pareto_keys)
        final_keys: list[str] = []
        for idx, row in enumerate(final_blind_finalists, start=1):
            if not isinstance(row, Mapping):
                final_blind_pareto_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "final_blind_status finalist row is not an object", detail={"index": idx}))
                continue
            finalist = row.get("finalist") if isinstance(row.get("finalist"), Mapping) else {}
            if not finalist:
                final_blind_pareto_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "final_blind_status finalist row is missing Pareto finalist payload", detail={"index": idx}))
            else:
                final_blind_pareto_bindings_checked += 1
                key = payload_identity(finalist)
                final_keys.append(key)
                if key not in pareto_counts:
                    final_blind_pareto_binding_mismatches += 1
                    findings.append(_doctor_finding("BLOCKER", "final blind finalist is not present in pareto_pool finalists", detail={"index": idx}))
            evaluation = row.get("evaluation") if isinstance(row.get("evaluation"), Mapping) else {}
            if not evaluation:
                final_blind_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "final blind finalist row is missing evaluation payload", detail={"index": idx}))
                continue
            raw_blind_dir = str(row.get("blind_dir") or "").strip()
            if not raw_blind_dir:
                final_blind_evaluation_binding_mismatches += 1
                findings.append(_doctor_finding("BLOCKER", "final blind finalist row is missing blind_dir", detail={"index": idx}))
            else:
                blind_dir = repo_paths.resolve_repo_path(raw_blind_dir)
                try:
                    blind_dir.resolve().relative_to(root.resolve())
                except Exception:
                    final_blind_evaluation_binding_mismatches += 1
                    findings.append(_doctor_finding("BLOCKER", "final blind finalist blind_dir is outside run artifacts", path=raw_blind_dir, detail={"index": idx}))
                else:
                    if not blind_dir.name.startswith("blind_"):
                        final_blind_evaluation_binding_mismatches += 1
                        findings.append(_doctor_finding("BLOCKER", "final blind finalist blind_dir is not a blind_* directory", path=raw_blind_dir, detail={"index": idx}))
                    evaluation_path = blind_dir / "evaluation.json"
                    if not evaluation_path.exists():
                        final_blind_evaluation_binding_mismatches += 1
                        findings.append(_doctor_finding("BLOCKER", "final blind finalist evaluation artifact does not exist", path=_as_repo_meta(evaluation_path), detail={"index": idx}))
                    else:
                        final_blind_evaluation_bindings_checked += 1
                        evaluation_artifact = load_json(evaluation_path, {})
                        if not isinstance(evaluation_artifact, Mapping) or dict(evaluation_artifact) != dict(evaluation):
                            final_blind_evaluation_binding_mismatches += 1
                            findings.append(_doctor_finding("BLOCKER", "final blind finalist evaluation differs from blind artifact", path=_as_repo_meta(evaluation_path), detail={"index": idx}))
            summary_expected = {
                "score": evaluation.get("score"),
                "constraints_ok": evaluation.get("constraints_ok"),
                "verification_status": evaluation.get("verification_status"),
                "promotion_eligible": evaluation.get("promotion_eligible"),
                "blind_final": evaluation.get("blind_final"),
            }
            summary_actual = {key: row.get(key) for key in summary_expected}
            if summary_actual != summary_expected:
                final_blind_evaluation_binding_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "final blind finalist summary fields differ from evaluation",
                        detail={"index": idx, "actual": summary_actual, "expected": summary_expected},
                    )
                )
            if lean_gate_mode != LEAN_GATE_OFF:
                lean_expected = {
                    "lean_gate_status": _lean_gate_status(evaluation) or None,
                    "lean_comparison_status": (evaluation.get("lean_gate") or {}).get("comparison_status") if isinstance(evaluation.get("lean_gate"), Mapping) else None,
                }
                lean_actual = {key: row.get(key) for key in lean_expected}
                if lean_actual != lean_expected:
                    final_blind_evaluation_binding_mismatches += 1
                    findings.append(
                        _doctor_finding(
                            "BLOCKER",
                            "final blind finalist LEAN summary differs from evaluation",
                            detail={"index": idx, "actual": lean_actual, "expected": lean_expected},
                        )
                    )
            finalist_candidate = str(finalist.get("candidate_path") or "").strip() if finalist else ""
            source_candidate = str(evaluation.get("source_candidate_path") or "").strip()
            if finalist_candidate and source_candidate != finalist_candidate:
                final_blind_evaluation_binding_mismatches += 1
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        "final blind finalist source_candidate_path differs from Pareto finalist",
                        detail={"index": idx, "source_candidate_path": source_candidate, "pareto_candidate_path": finalist_candidate},
                    )
                )
        final_counts = count_identities(final_keys)
        missing_pareto = sum(max(0, count - final_counts.get(key, 0)) for key, count in pareto_counts.items())
        if missing_pareto:
            final_blind_pareto_binding_mismatches += missing_pareto
            findings.append(_doctor_finding("BLOCKER", "pareto_pool finalists are missing from final_blind_status finalists", detail={"missing_count": missing_pareto}))

    if protocol == VALIDATION_TRIPLE_HOLDOUT or strict_formal:
        record_leaderboard_iteration_bindings()
        record_run_manifest_structure_bindings()
        record_checkpoint_state_bindings()
        record_run_registry_binding()
        record_pareto_pool_bindings()
        if not final_status:
            findings.append(_doctor_finding("BLOCKER", "final_blind_status.json is missing or invalid"))
        elif not selected:
            findings.append(_doctor_finding("HIGH", "no selected blind finalist"))
        else:
            record_source_ref_status("selected blind finalist", selected.get("artifact_refs"))
            if promotion.get("promoted") or selected.get("candidate_path"):
                record_selected_evaluation_binding(selected)
            record_selected_finalist_binding(selected)
            if not bool(selected.get("blind_final")):
                findings.append(_doctor_finding("BLOCKER", "selected candidate is not marked blind_final"))
            if selected.get("promotion_eligible") and str(selected.get("verification_status") or "").lower() != VERIFICATION_PASSED:
                findings.append(_doctor_finding("BLOCKER", "promotion_eligible selected candidate did not pass verification"))
            if selected.get("promotion_eligible") and lean_gate_mode != LEAN_GATE_OFF and _lean_gate_status(selected) != VERIFICATION_PASSED:
                findings.append(_doctor_finding("BLOCKER", "promotion_eligible selected candidate did not pass LEAN gate"))
            if selected.get("promotion_eligible") or promotion.get("promoted"):
                benchmark = selected.get("benchmark") if isinstance(selected.get("benchmark"), Mapping) else {}
                candidate_path = str(selected.get("candidate_path") or "")
                benchmark_path = repo_paths.resolve_repo_path(candidate_path).parent / "benchmark_verdict.json"
                if benchmark.get("passed") is not True or load_json(benchmark_path, {}) != dict(benchmark):
                    findings.append(_doctor_finding("BLOCKER", "selected candidate lacks matching passed frozen benchmark evidence"))
        if final_status:
            record_final_blind_finalist_bindings()
        if final_status and dict(root_promotion) != dict(promotion):
            findings.append(_doctor_finding("BLOCKER", "final_promotion.json differs from final_blind_status promotion"))
        if final_status and bool(final_status.get("promoted")) != bool(promotion.get("promoted")):
            findings.append(_doctor_finding("BLOCKER", "final_blind_status promoted flag differs from nested promotion"))
        if promotion.get("promoted") and not selected.get("promotion_eligible"):
            findings.append(_doctor_finding("BLOCKER", "promotion artifact says promoted but selected candidate is not promotion_eligible"))
        if promotion.get("promoted") and lean_gate_mode != LEAN_GATE_OFF and _lean_gate_status(selected) != VERIFICATION_PASSED:
            findings.append(_doctor_finding("BLOCKER", "promotion artifact says promoted without a passed LEAN gate"))
        if promotion.get("promoted"):
            record_promoted_artifacts(promotion)

    for idx, item in enumerate(final_blind_finalists, start=1):
        if not isinstance(item, Mapping):
            continue
        finalist = item.get("finalist") if isinstance(item.get("finalist"), Mapping) else {}
        if finalist:
            record_source_ref_status(f"Pareto finalist {idx}", finalist.get("artifact_refs"))
    source_missing_hash_total = sum(item.get("missing_hash", 0) for item in source_ref_hash_statuses)
    source_hashed_total = sum(item.get("hashed", 0) for item in source_ref_hash_statuses)
    source_checked_total = sum(item.get("checked", 0) for item in source_ref_hash_statuses)
    source_missing_file_total = sum(item.get("missing_file", 0) for item in source_ref_hash_statuses)
    source_bytes_mismatch_total = sum(item.get("bytes_mismatch", 0) for item in source_ref_hash_statuses)
    source_hash_mismatch_total = sum(item.get("hash_mismatch", 0) for item in source_ref_hash_statuses)
    source_ref_errors_total = sum(item.get("errors", 0) for item in source_ref_hash_statuses)

    verification_files = sorted([*root.glob("iter_*/verification.json"), *root.glob("blind_*/verification.json")])
    verification_counts: dict[str, int] = {}
    for path in verification_files:
        payload = load_json(path, {})
        status = str(payload.get("status") or VERIFICATION_PENDING).lower() if isinstance(payload, Mapping) else VERIFICATION_INCONCLUSIVE
        verification_counts[status] = verification_counts.get(status, 0) + 1
    needs_final_verification = bool(selected) or bool(final_blind_finalists) or bool(blind_manifests)
    if verify_policy != VERIFY_NONE and needs_final_verification and not verification_files and (protocol == VALIDATION_TRIPLE_HOLDOUT or strict_formal):
        findings.append(_doctor_finding("BLOCKER", "verify_policy requires lookahead/recursive artifacts but no verification.json files were found"))

    lean_gate_files = sorted([*root.glob("iter_*/lean_gate.json"), *root.glob("blind_*/lean_gate.json"), *root.glob("best/lean_gate.json")])
    lean_gate_counts: dict[str, int] = {}
    for path in lean_gate_files:
        payload = load_json(path, {})
        status = str(payload.get("status") or VERIFICATION_PENDING).lower() if isinstance(payload, Mapping) else VERIFICATION_INCONCLUSIVE
        lean_gate_counts[status] = lean_gate_counts.get(status, 0) + 1
    if lean_gate_mode != LEAN_GATE_OFF and not lean_gate_files and (protocol == VALIDATION_TRIPLE_HOLDOUT or strict_formal):
        findings.append(_doctor_finding("BLOCKER", "lean_gate_mode requires LEAN gate artifacts but no lean_gate.json files were found"))

    deepresearch = final_status.get("deepresearch") if isinstance(final_status, Mapping) and isinstance(final_status.get("deepresearch"), Mapping) else {}
    deep_artifacts = deepresearch.get("artifacts") if isinstance(deepresearch.get("artifacts"), Mapping) else {}
    deep_ref_status = _doctor_artifact_refs_hash_status(deepresearch.get("artifact_refs") if isinstance(deepresearch, Mapping) else None)
    if (protocol == VALIDATION_TRIPLE_HOLDOUT or strict_formal) and (bool(selected) or bool(final_blind_finalists)):
        expected_context_final_status = dict(final_status)
        for key in ("deepresearch", "promotion", "promoted"):
            expected_context_final_status.pop(key, None)
        if str(deepresearch.get("status") or "").lower() != VERIFICATION_PASSED:
            findings.append(_doctor_finding("BLOCKER", "deepresearch status is not passed"))
        expected_deep_dir = (repo_paths.artifacts_root() / "strategy_deepresearch" / str(run_id)).resolve()
        deep_paths: dict[str, Path] = {}
        deep_refs = deepresearch.get("artifact_refs") if isinstance(deepresearch.get("artifact_refs"), Mapping) else {}
        if not isinstance(deepresearch.get("artifact_refs"), Mapping):
            findings.append(_doctor_finding("BLOCKER", "deepresearch artifact_refs missing"))
        elif deep_ref_status["files"] <= 0:
            findings.append(_doctor_finding("BLOCKER", "deepresearch artifact_refs do not include files"))
        elif deep_ref_status["missing_hash"] > 0:
            findings.append(
                _doctor_finding(
                    "BLOCKER",
                    "deepresearch artifact_refs have entries without sha256 hashes",
                    detail={"missing_hash": deep_ref_status["missing_hash"]},
                )
            )
        deep_integrity_failures = {
            "missing_file": deep_ref_status.get("missing_file", 0),
            "bytes_mismatch": deep_ref_status.get("bytes_mismatch", 0),
            "hash_mismatch": deep_ref_status.get("hash_mismatch", 0),
            "errors": deep_ref_status.get("errors", 0),
        }
        if any(deep_integrity_failures.values()):
            findings.append(_doctor_finding("BLOCKER", "deepresearch artifact refs failed integrity check", detail=deep_integrity_failures))
        for key in ("context", "sources", "review", "protocol"):
            raw = str(deep_artifacts.get(key) or "").strip()
            if not raw:
                findings.append(_doctor_finding("HIGH", f"deepresearch artifact missing: {key}"))
                continue
            path = repo_paths.resolve_repo_path(raw)
            if not path.exists():
                findings.append(_doctor_finding("HIGH", f"deepresearch artifact path does not exist: {key}", path=raw))
                continue
            deep_paths[key] = path
            try:
                path.resolve().relative_to(expected_deep_dir)
            except Exception:
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        f"deepresearch artifact path is outside run artifacts: {key}",
                        path=raw,
                        detail={"expected_dir": _as_repo_meta(expected_deep_dir)},
                    )
                )
            ref = deep_refs.get(key) if isinstance(deep_refs.get(key), Mapping) else {}
            ref_raw = str(ref.get("path") or "").strip() if isinstance(ref, Mapping) else ""
            if not ref_raw:
                findings.append(_doctor_finding("BLOCKER", f"deepresearch artifact ref missing: {key}"))
            elif _as_repo_meta(repo_paths.resolve_repo_path(ref_raw)) != _as_repo_meta(path):
                findings.append(
                    _doctor_finding(
                        "BLOCKER",
                        f"deepresearch artifact ref path differs from artifact path: {key}",
                        path=ref_raw,
                        detail={"artifact_path": _as_repo_meta(path)},
                    )
                )
        context_path = deep_paths.get("context")
        if context_path is not None and context_path.exists():
            context = load_json(context_path, {})
            if not isinstance(context, Mapping):
                findings.append(_doctor_finding("BLOCKER", "deepresearch context is not a JSON object", path=_as_repo_meta(context_path)))
            else:
                if context.get("run_id") != str(run_id):
                    findings.append(
                        _doctor_finding(
                            "BLOCKER",
                            "deepresearch context run_id does not match run",
                            path=_as_repo_meta(context_path),
                            detail={"context_run_id": context.get("run_id"), "run_id": str(run_id)},
                        )
                    )
                if str(context.get("status") or "").lower() != str(deepresearch.get("status") or "").lower():
                    findings.append(_doctor_finding("BLOCKER", "deepresearch context status differs from final_blind_status", path=_as_repo_meta(context_path)))
                if list(context.get("findings") or []) != list(deepresearch.get("findings") or []):
                    findings.append(_doctor_finding("BLOCKER", "deepresearch context findings differ from final_blind_status", path=_as_repo_meta(context_path)))
                context_final = context.get("final_status") if isinstance(context.get("final_status"), Mapping) else {}
                if not context_final:
                    findings.append(_doctor_finding("BLOCKER", "deepresearch context is missing final_status", path=_as_repo_meta(context_path)))
                else:
                    deepresearch_context_final_bindings_checked += 1
                    audited_inputs = {key: value for key, value in context_final.items() if key not in {"promotion", "promoted"}}
                    if audited_inputs != expected_context_final_status:
                        deepresearch_context_final_binding_mismatches += 1
                        findings.append(_doctor_finding("BLOCKER", "deepresearch context final_status differs from final_blind_status", path=_as_repo_meta(context_path)))

                    def selected_binding(payload: Any) -> dict[str, Any]:
                        item = payload if isinstance(payload, Mapping) else {}
                        lean_gate = item.get("lean_gate") if isinstance(item.get("lean_gate"), Mapping) else {}
                        return {
                            "candidate_path": item.get("candidate_path"),
                            "parameter_signature": item.get("parameter_signature"),
                            "blind_final": bool(item.get("blind_final")),
                            "promotion_eligible": bool(item.get("promotion_eligible")),
                            "verification_status": str(item.get("verification_status") or "").lower(),
                            "lean_gate_status": str(lean_gate.get("status") or "").lower(),
                            "lean_comparison_status": str(lean_gate.get("comparison_status") or "").lower(),
                        }

                    if selected_binding(context_final.get("selected")) != selected_binding(selected):
                        findings.append(_doctor_finding("BLOCKER", "deepresearch context selected finalist differs from final_blind_status", path=_as_repo_meta(context_path)))

    severity_rank = {"BLOCKER": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
    worst = max((severity_rank.get(str(item.get("severity")), 0) for item in findings), default=0)
    doctor_path = root / "doctor_latest.json"
    result = {
        "version": "factor-strategy-loop-doctor-v1",
        "run_id": str(run_id),
        "run_dir": _as_repo_meta(root),
        "ok": worst < severity_rank["HIGH"],
        "strict_formal": bool(strict_formal),
        "policy": {
            "validation_protocol": protocol,
            "verify_policy": verify_policy,
            "promote_policy": promote_policy,
            "lean_gate_mode": lean_gate_mode,
        },
        "windows": windows_detail,
        "artifacts": {**root_artifacts, "doctor_latest.json": _as_repo_meta(doctor_path)},
        "summary": {
            "leaderboard_rows": len(rows),
            "iteration_manifests": len(iteration_manifests),
            "blind_manifests": len(blind_manifests),
            "best_manifests": len(best_manifests),
            "run_manifest_artifact_refs_hashed": root_manifest_artifact_ref_status.get("hashed", 0),
            "run_manifest_artifact_refs_missing_hash": root_manifest_artifact_ref_status.get("missing_hash", 0),
            "run_manifest_artifact_refs_checked": root_manifest_artifact_ref_status.get("checked", 0),
            "run_manifest_artifact_refs_missing_file": root_manifest_artifact_ref_status.get("missing_file", 0),
            "run_manifest_artifact_refs_bytes_mismatch": root_manifest_artifact_ref_status.get("bytes_mismatch", 0),
            "run_manifest_artifact_refs_hash_mismatch": root_manifest_artifact_ref_status.get("hash_mismatch", 0),
            "run_manifest_artifact_refs_errors": root_manifest_artifact_ref_status.get("errors", 0),
            "artifact_refs_hashed": hashed_total,
            "artifact_refs_missing_hash": missing_hash_total,
            "artifact_refs_checked": checked_total,
            "artifact_refs_missing_file": missing_file_total,
            "artifact_refs_bytes_mismatch": bytes_mismatch_total,
            "artifact_refs_hash_mismatch": hash_mismatch_total,
            "artifact_refs_errors": artifact_ref_errors_total,
            "source_artifact_refs_hashed": source_hashed_total,
            "source_artifact_refs_missing_hash": source_missing_hash_total,
            "source_artifact_refs_checked": source_checked_total,
            "source_artifact_refs_missing_file": source_missing_file_total,
            "source_artifact_refs_bytes_mismatch": source_bytes_mismatch_total,
            "source_artifact_refs_hash_mismatch": source_hash_mismatch_total,
            "source_artifact_refs_errors": source_ref_errors_total,
            "deepresearch_artifact_refs_hashed": deep_ref_status.get("hashed", 0),
            "deepresearch_artifact_refs_missing_hash": deep_ref_status.get("missing_hash", 0),
            "deepresearch_artifact_refs_checked": deep_ref_status.get("checked", 0),
            "deepresearch_artifact_refs_missing_file": deep_ref_status.get("missing_file", 0),
            "deepresearch_artifact_refs_bytes_mismatch": deep_ref_status.get("bytes_mismatch", 0),
            "deepresearch_artifact_refs_hash_mismatch": deep_ref_status.get("hash_mismatch", 0),
            "deepresearch_artifact_refs_errors": deep_ref_status.get("errors", 0),
            "promoted_artifact_refs_hashed": promoted_artifact_ref_status.get("hashed", 0),
            "promoted_artifact_refs_missing_hash": promoted_artifact_ref_status.get("missing_hash", 0),
            "promoted_artifact_refs_checked": promoted_artifact_ref_status.get("checked", 0),
            "promoted_artifact_refs_missing_file": promoted_artifact_ref_status.get("missing_file", 0),
            "promoted_artifact_refs_bytes_mismatch": promoted_artifact_ref_status.get("bytes_mismatch", 0),
            "promoted_artifact_refs_hash_mismatch": promoted_artifact_ref_status.get("hash_mismatch", 0),
            "promoted_artifact_refs_errors": promoted_artifact_ref_status.get("errors", 0),
            "selected_evaluation_bindings_checked": selected_eval_bindings_checked,
            "selected_evaluation_binding_mismatches": selected_eval_binding_mismatches,
            "selected_candidate_path_missing": selected_candidate_path_missing,
            "selected_candidate_payload_bindings_checked": selected_candidate_payload_bindings_checked,
            "selected_candidate_payload_binding_mismatches": selected_candidate_payload_binding_mismatches,
            "selected_finalist_bindings_checked": selected_finalist_bindings_checked,
            "selected_finalist_binding_mismatches": selected_finalist_binding_mismatches,
            "selected_finalist_best_rank_mismatches": selected_finalist_best_rank_mismatches,
            "selected_verification_payload_bindings_checked": selected_verification_payload_bindings_checked,
            "selected_verification_payload_binding_mismatches": selected_verification_payload_binding_mismatches,
            "selected_lean_gate_payload_bindings_checked": selected_lean_gate_payload_bindings_checked,
            "selected_lean_gate_payload_binding_mismatches": selected_lean_gate_payload_binding_mismatches,
            "leaderboard_evaluation_bindings_checked": leaderboard_evaluation_bindings_checked,
            "leaderboard_evaluation_binding_mismatches": leaderboard_evaluation_binding_mismatches,
            "leaderboard_candidate_payload_bindings_checked": leaderboard_candidate_payload_bindings_checked,
            "leaderboard_candidate_payload_binding_mismatches": leaderboard_candidate_payload_binding_mismatches,
            "best_manifest_local_ref_bindings_checked": best_manifest_local_ref_bindings_checked,
            "best_manifest_local_ref_binding_mismatches": best_manifest_local_ref_binding_mismatches,
            "candidate_input_ref_bindings_checked": candidate_input_ref_bindings_checked,
            "candidate_input_ref_binding_mismatches": candidate_input_ref_binding_mismatches,
            "rank_audit_ref_bindings_checked": rank_audit_ref_bindings_checked,
            "rank_audit_ref_binding_mismatches": rank_audit_ref_binding_mismatches,
            "lean_audit_ref_bindings_checked": lean_audit_ref_bindings_checked,
            "lean_audit_ref_binding_mismatches": lean_audit_ref_binding_mismatches,
            "run_manifest_structure_bindings_checked": run_manifest_structure_bindings_checked,
            "run_manifest_structure_binding_mismatches": run_manifest_structure_binding_mismatches,
            "checkpoint_identity_bindings_checked": checkpoint_identity_bindings_checked,
            "checkpoint_identity_binding_mismatches": checkpoint_identity_binding_mismatches,
            "checkpoint_score_history_bindings_checked": checkpoint_score_history_bindings_checked,
            "checkpoint_score_history_binding_mismatches": checkpoint_score_history_binding_mismatches,
            "checkpoint_best_candidate_bindings_checked": checkpoint_best_candidate_bindings_checked,
            "checkpoint_best_candidate_binding_mismatches": checkpoint_best_candidate_binding_mismatches,
            "checkpoint_candidate_path_bindings_checked": checkpoint_candidate_path_bindings_checked,
            "checkpoint_candidate_path_binding_mismatches": checkpoint_candidate_path_binding_mismatches,
            "checkpoint_pareto_pool_bindings_checked": checkpoint_pareto_pool_bindings_checked,
            "checkpoint_pareto_pool_binding_mismatches": checkpoint_pareto_pool_binding_mismatches,
            "checkpoint_final_status_bindings_checked": checkpoint_final_status_bindings_checked,
            "checkpoint_final_status_binding_mismatches": checkpoint_final_status_binding_mismatches,
            "checkpoint_final_promotion_bindings_checked": checkpoint_final_promotion_bindings_checked,
            "checkpoint_final_promotion_binding_mismatches": checkpoint_final_promotion_binding_mismatches,
            "run_registry_bindings_checked": run_registry_bindings_checked,
            "run_registry_binding_mismatches": run_registry_binding_mismatches,
            "pareto_axis_leaderboard_bindings_checked": pareto_axis_leaderboard_bindings_checked,
            "pareto_axis_leaderboard_binding_mismatches": pareto_axis_leaderboard_binding_mismatches,
            "pareto_finalist_leaderboard_bindings_checked": pareto_finalist_leaderboard_bindings_checked,
            "pareto_finalist_leaderboard_binding_mismatches": pareto_finalist_leaderboard_binding_mismatches,
            "pareto_finalist_axis_bindings_checked": pareto_finalist_axis_bindings_checked,
            "pareto_finalist_axis_binding_mismatches": pareto_finalist_axis_binding_mismatches,
            "final_blind_pareto_bindings_checked": final_blind_pareto_bindings_checked,
            "final_blind_pareto_binding_mismatches": final_blind_pareto_binding_mismatches,
            "final_blind_evaluation_bindings_checked": final_blind_evaluation_bindings_checked,
            "final_blind_evaluation_binding_mismatches": final_blind_evaluation_binding_mismatches,
            "optimized_profile_eval_bindings_checked": optimized_profile_eval_bindings_checked,
            "optimized_profile_eval_binding_mismatches": optimized_profile_eval_binding_mismatches,
            "deepresearch_context_final_bindings_checked": deepresearch_context_final_bindings_checked,
            "deepresearch_context_final_binding_mismatches": deepresearch_context_final_binding_mismatches,
            "promoted_artifact_files": promoted_artifact_files,
            "verification_files": len(verification_files),
            "verification_counts": verification_counts,
            "lean_gate_files": len(lean_gate_files),
            "lean_gate_counts": lean_gate_counts,
            "final_promoted": bool(promotion.get("promoted")) if promotion else False,
            "run_manifest_commit": manifest_commit,
            "current_commit": current_commit,
            "run_manifest_dirty_files": len(manifest_dirty_files),
            "run_manifest_impactful_dirty_files": len(manifest_impactful_dirty_files),
        },
        "findings": findings,
    }
    if write:
        write_json(doctor_path, result)
    return result
