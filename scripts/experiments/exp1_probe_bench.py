"""Experiment 1: one-shot batch probe vs a resident Unix-socket probe daemon (prototype lives only here).

Runs on the fresh real pre-holdout panel (``preholdout_panel.py``: rows <= 2026-06-12 20:00 UTC, scored on the
TRAIN3-only search view like the agent's probe) with 100 tensor variants (10 functions x 10 windows) and writes raw
numbers to artifacts/tensor_proto/exp1_probe_bench.json.

    PYTHONPATH=src python scripts/experiments/preholdout_panel.py   # once
    PYTHONPATH=src python scripts/experiments/exp1_probe_bench.py [--runs 5]

(a) one-shot: ``python -m agent_market.factor_lab.agent_probe --context ... --tensor-file ...`` per batch
    (process start + panel load + cached kernel load + gates + scoring).
(b) daemon:   one process keeps panel, Prober and kernel in memory and serves batches over a Unix socket;
    each request is handled in the daemon's main thread, so the SIGALRM wall-clock limit still applies.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import preholdout_panel

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "artifacts/tensor_proto"
EXP_DIR = preholdout_panel.RUN / "iterations" / "loop_0001"  # the probe CLI serves only a run's own loop dirs

# 10 functions x 10 windows; every column has >= 0.9 coverage on the saved panel, so all variants reach the kernel.
TEMPLATES = [
    ("oi_rank", 'ops.xs_rank(ops.ts_z(raw["cg_oi_chg_4"], w))'),
    ("oi_div", 'ops.xs_zscore(ops.roll_mean(raw["cg_price_oi_div_4"], w))'),
    ("funding_z", '-ops.ts_z(raw["funding_rate"], w)'),
    ("liq_imb", 'ops.decay_linear(raw["cg_liq_imbalance"], w)'),
    ("low_vol", 'ops.xs_rank(-ops.roll_std(ops.pct_change(raw["close"], 1), w))'),
    ("cmf_robust", 'ops.robust_z(raw["cmf_20"], w)'),
    ("btc_lead", 'ops.btc_lead_resid(ops.pct_change(raw["close"], 1), raw["btc_idx"], w)'),
    ("vol_event", 'ops.event_ewm(np.where(np.abs(ops.ts_z(raw["volume"], w)) > 2.0, np.sign(raw["ret_1"]), 0.0), 6)'),
    ("fund_ewm", 'ops.xs_demean(ops.ewm(raw["cg_funding_z_24"], w))'),
    ("oi_flip", 'np.sign(ops.diff(raw["cg_oi_z_24"], w))'),
]
WINDOWS = [6, 12, 18, 24, 36, 48, 60, 72, 96, 120]
FAILURES = {
    "raises": 'raw["close"] / ops.shift(raw["close"], -1)',  # shift with n < 0 raises ValueError
    "infinite_loop": "spin()",
    "huge_alloc": "np.full((10 ** 7, 10 ** 6), 1.0)",  # 80 TB: numpy refuses it with MemoryError
}


def candidates_source(bodies: dict[str, str], windows: list[int] | None) -> str:
    lines = ['"""exp1 candidates"""']
    for name, body in bodies.items():
        if body == "spin()":
            lines.append(f"def {name}(raw, ops, w):\n    while True:\n        pass\n    return raw['close']\n")
        else:
            lines.append(f"def {name}(raw, ops, w):\n    return {body}\n")
    grid = [{"w": w} for w in (windows or [1])]
    entries = ",\n".join(
        f'    {{"fn": {n}, "name": "{n}", "family": "x", "hypothesis": "h", "orthogonality_claim": "o", '
        f'"params": {json.dumps(grid)}}}' for n in bodies)
    return "\n".join(lines) + f"\nCANDIDATES = [\n{entries},\n]\n"


def write_inputs(cold_cache: bool) -> tuple[Path, Path, Path]:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    _, saved = preholdout_panel.load()
    cache = EXP_DIR / "kernel_cache"
    if cold_cache and cache.exists():
        for f in cache.iterdir():
            f.unlink()
    ctx = {k: saved[k] for k in ("panel_path", "panel_max_date", "allowed_columns", "feature_stats")}
    ctx.update(pool=[], kernel_cache_dir=str(cache))
    ctx_path = EXP_DIR / "context" / "prepare.json"
    ctx_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_path.write_text(json.dumps(ctx, default=str), encoding="utf-8")
    batch = EXP_DIR / "candidates.py"
    batch.write_text(candidates_source(dict(TEMPLATES), WINDOWS), encoding="utf-8")
    bad = EXP_DIR / "failures.py"
    bad.write_text(candidates_source(FAILURES, None), encoding="utf-8")
    return ctx_path, batch, bad


def _env() -> dict:
    return {**os.environ, "PYTHONPATH": str(REPO / "src")}


def one_shot(ctx_path: Path, cand: Path) -> tuple[float, dict]:
    tic = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "agent_market.factor_lab.agent_probe", "--context", str(ctx_path),
                           "--tensor-file", str(cand)], capture_output=True, text=True, env=_env(), cwd=EXP_DIR)
    wall = time.perf_counter() - tic
    payload = json.loads(proc.stdout) if proc.stdout.strip() else {"returncode": proc.returncode, "stderr": proc.stderr[-400:]}
    return wall, payload


# ---------------------------------------------------------------- daemon prototype

def serve(ctx_path: str, sock_path: str) -> None:
    from agent_market.factor_lab import tensor_factor
    from agent_market.factor_lab.agent_probe import TENSOR_TABLE_KEYS, Prober

    from agent_market.factor_lab.agent_probe import config_from_dict, search_view

    panel, saved = preholdout_panel.load()
    panel, cfg = search_view(panel, config_from_dict(saved["config"]))  # what the CLI scores on
    prober = Prober(json.loads(Path(ctx_path).read_text(encoding="utf-8")), panel=panel, cfg=cfg)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(1)
    print("ready", flush=True)
    while True:
        conn, _ = srv.accept()
        with conn:
            request = json.loads(conn.makefile("r").readline())
            if request.get("op") == "stop":
                conn.sendall(b'{"stopped": true}\n')
                return
            try:
                results = prober.probe_tensor(tensor_factor.load_candidates(request["tensor_file"]))
                reply = {"results": [{k: r[k] for k in TENSOR_TABLE_KEYS if k in r} for r in results]}
            except Exception as exc:  # noqa: BLE001 - a bad file must not take the daemon down
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            conn.sendall((json.dumps(reply, default=float) + "\n").encode())


def ask(sock_path: str, request: dict, timeout: float = 600.0) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(sock_path)
        s.sendall((json.dumps(request) + "\n").encode())
        return json.loads(s.makefile("r").readline())


def start_daemon(ctx_path: Path, sock_path: str) -> tuple[subprocess.Popen, float]:
    tic = time.perf_counter()
    proc = subprocess.Popen([sys.executable, __file__, "--serve", str(ctx_path), sock_path],
                            stdout=subprocess.PIPE, text=True, env=_env())
    assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
    return proc, time.perf_counter() - tic


def summarise(rows: list[dict]) -> dict:
    reasons: dict[str, int] = {}
    for r in rows:
        for reason in r.get("rejection_reasons") or []:
            reasons[reason] = reasons.get(reason, 0) + 1
    return {"variants": len(rows), "passes": sum(bool(r.get("passes")) for r in rows), "rejections": reasons}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--serve", nargs=2, metavar=("CONTEXT", "SOCKET"))
    args = ap.parse_args()
    if args.serve:
        serve(*args.serve)
        return 0

    ctx_path, batch, bad = write_inputs(cold_cache=True)
    out: dict = {"panel": str(preholdout_panel.PANEL), "variants": 100, "runs": args.runs}

    # (a) one-shot: first run builds and saves the kernel cache (cold), the rest load it (warm).
    cold_wall, cold_payload = one_shot(ctx_path, batch)
    warm = [one_shot(ctx_path, batch)[0] for _ in range(args.runs)]
    out["one_shot"] = {"cold_total_s": cold_wall, "warm_total_s": warm, "warm_median_s": statistics.median(warm),
                       "summary": summarise(cold_payload.get("results", []))}

    # (b) daemon: start (panel + Prober), first batch (kernel from the same disk cache), then warm batches.
    sock_dir = tempfile.mkdtemp(prefix="exp1_")
    sock_path = os.path.join(sock_dir, "probe.sock")
    proc, start_s = start_daemon(ctx_path, sock_path)
    try:
        tic = time.perf_counter()
        first = ask(sock_path, {"tensor_file": str(batch)})
        first_s = time.perf_counter() - tic
        lat = []
        for _ in range(args.runs):
            tic = time.perf_counter()
            reply = ask(sock_path, {"tensor_file": str(batch)})
            lat.append(time.perf_counter() - tic)
        same = [r["val_ic"] for r in reply["results"] if "val_ic" in r] == \
            [r["val_ic"] for r in cold_payload.get("results", []) if "val_ic" in r]
        out["daemon"] = {"start_s": start_s, "first_batch_s": first_s, "cold_total_s": start_s + first_s,
                         "warm_latency_s": lat, "warm_median_s": statistics.median(lat),
                         "results_equal_one_shot": same, "summary": summarise(first.get("results", []))}

        # Failure behaviour: a raising, a looping and an over-allocating candidate in one batch.
        tic = time.perf_counter()
        bad_one_shot = one_shot(ctx_path, bad)[1]
        out["failures_one_shot"] = {"wall_s": time.perf_counter() - tic, "rows": bad_one_shot.get("results")}
        tic = time.perf_counter()
        bad_daemon = ask(sock_path, {"tensor_file": str(bad)})
        out["failures_daemon"] = {"wall_s": time.perf_counter() - tic, "rows": bad_daemon.get("results"),
                                  "alive_after": proc.poll() is None}
        tic = time.perf_counter()
        ask(sock_path, {"tensor_file": str(batch)})
        out["failures_daemon"]["next_batch_s"] = time.perf_counter() - tic
        ask(sock_path, {"op": "stop"})
    finally:
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "exp1_probe_bench.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("rows",)} if isinstance(v, dict) else v
                      for k, v in out.items()}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
