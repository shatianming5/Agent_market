from __future__ import annotations

import pytest


def test_mine_cli_passes_explicit_split_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import factor_lab

    captured: dict[str, object] = {}

    def fake_mine(cfg, *, tag: str, resume: bool):
        captured["cfg"] = cfg
        captured["tag"] = tag
        captured["resume"] = resume
        return []

    monkeypatch.setattr(factor_lab.mining, "mine", fake_mine)

    parser = factor_lab.build_parser()
    args = parser.parse_args([
        "mine",
        "--tag",
        "unit_clean_split",
        "--rounds",
        "1",
        "--llm-per-loop",
        "0",
        "--train3",
        "2023-05-15:2025-09-01",
        "--val3",
        "2025-09-01:2025-12-01",
        "--real-test3",
        "2025-12-01:2026-04-01",
        "--val-windows",
        "2025-09-01:2025-10-15;2025-10-15:2025-12-01",
        "--no-resume",
    ])
    args.func(args)

    cfg = captured["cfg"]
    assert captured["tag"] == "unit_clean_split"
    assert captured["resume"] is False
    assert cfg.eval_mode == "composite"
    assert cfg.train3 == ("2023-05-15", "2025-09-01")
    assert cfg.val3 == ("2025-09-01", "2025-12-01")
    assert cfg.real_test3 == ("2025-12-01", "2026-04-01")
    assert cfg.val_windows == (
        ("2025-09-01", "2025-10-15"),
        ("2025-10-15", "2025-12-01"),
    )


def test_mine_cli_defaults_val_windows_to_custom_val3(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import factor_lab

    captured: dict[str, object] = {}

    def fake_mine(cfg, *, tag: str, resume: bool):
        captured["cfg"] = cfg
        return []

    monkeypatch.setattr(factor_lab.mining, "mine", fake_mine)

    parser = factor_lab.build_parser()
    args = parser.parse_args([
        "mine",
        "--rounds",
        "1",
        "--llm-per-loop",
        "0",
        "--val3",
        "2025-09-01:2025-12-01",
    ])
    args.func(args)

    cfg = captured["cfg"]
    assert cfg.val3 == ("2025-09-01", "2025-12-01")
    assert cfg.val_windows == (("2025-09-01", "2025-12-01"),)


def test_mine_cli_rejects_reversed_split_window() -> None:
    from scripts import factor_lab

    parser = factor_lab.build_parser()
    args = parser.parse_args(["mine", "--train3", "2025-12-01:2025-10-01"])
    with pytest.raises(SystemExit, match="--train3 start must be before end"):
        args.func(args)


def test_mine_cli_defaults_and_phase3_purify_holdout_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import factor_lab

    captured: list = []
    monkeypatch.setattr(factor_lab.mining, "mine", lambda cfg, *, tag, resume: captured.append(cfg) or [])
    parser = factor_lab.build_parser()

    args_default = parser.parse_args(["mine", "--rounds", "1"])
    args_default.func(args_default)
    assert captured[-1].purify_basis == "lean_k2"
    assert captured[-1].stop_before_holdout is True

    args_custom = parser.parse_args(["mine", "--purify-basis", "lean_k3", "--run-holdout", "--real-test3", "2026-01-01:2026-02-01"])
    args_custom.func(args_custom)
    assert captured[-1].purify_basis == "lean_k3"
    assert captured[-1].stop_before_holdout is False
    assert captured[-1].real_test3 == ("2026-01-01", "2026-02-01")

    args_missing_rt3 = parser.parse_args(["mine", "--run-holdout"])
    with pytest.raises(SystemExit, match="--run-holdout requires explicit --real-test3"):
        args_missing_rt3.func(args_missing_rt3)

    args_stop = parser.parse_args(["mine", "--stop-before-holdout"])
    args_stop.func(args_stop)
    assert captured[-1].stop_before_holdout is True

    # --llm-per-loop remains supported while dead 0-consumer flags were removed
    args_lpl = parser.parse_args(["mine", "--llm-per-loop", "2"])
    args_lpl.func(args_lpl)
    assert captured[-1].llm_per_loop == 2
    for dead_flag in (
        ["--llm"],
        ["--llm-required"],
        ["--py-per-loop", "0"],
        ["--seed-file", "x.json"],
        ["--checkpoint-every", "1"],
        ["--lgb-rerank-every", "1"],
        ["--prompt-profile", "residual_alpha_v2"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(["mine", *dead_flag])


def test_mine_cli_refuses_the_removed_agent_channels_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import factor_lab

    captured: list = []
    monkeypatch.setattr(factor_lab.mining, "mine", lambda cfg, *, tag, resume: captured.append(cfg) or [])
    parser = factor_lab.build_parser()
    for argv in (["--agent", "opencode"], ["--agent", "hermes"], ["--allow-unsandboxed-agent"],
                 ["--opencode-mode", "cli"], ["--hermes-provider", "x"], ["--hermes-reasoning-effort", "x"],
                 ["--hermes-toolsets", "terminal"], ["--hermes-yolo"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["mine", *argv])
    for agent in ("auto", "claude", "openai"):
        args = parser.parse_args(["mine", "--agent", agent])
        args.func(args)

    assert [cfg.agent for cfg in captured] == ["auto", "claude", "openai"]


def test_mine_cli_rejects_removed_subcommands_and_legacy_switch() -> None:
    from scripts import factor_lab

    parser = factor_lab.build_parser()
    for subcmd in (
        "backtest", "rl", "combo", "strategy-loop",
        "mine-export", "factor-report", "exposure-report", "memory-audit", "features-restore", "cache",
    ):
        with pytest.raises(SystemExit):
            parser.parse_args([subcmd])
    for legacy_argv in (
        ["mine", "--legacy-loop"],
        ["mine", "--train", "2025-01-01:2025-06-01"],
        ["mine", "--oos", "2025-06-01:2025-09-01"],
        ["mine", "--eval-mode", "legacy"],
        ["mine", "--purify-exposures", "market"],
        ["mine", "--purify-basis", "n8"],
        ["mine", "--purify-basis", "k0"],
        ["factor-pnl", "--start", "2025-01-01", "--end", "2025-02-01", "--basis", "n8"],
        ["factor-pnl", "--start", "2025-01-01", "--end", "2025-02-01", "--basis", "k0"],
        ["shadow-step", "--basis", "n8"],
        ["shadow-step", "--basis", "k0"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(legacy_argv)


def test_mine_cli_takes_the_portfolio_gate_options_and_rejects_their_old_names(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    from dataclasses import fields

    from scripts import factor_lab

    captured: list = []
    monkeypatch.setattr(factor_lab.mining, "mine", lambda cfg, *, tag, resume: captured.append(cfg) or [])
    parser = factor_lab.build_parser()
    args = parser.parse_args(["mine", "--portfolio-gate-venue", "binance", "--portfolio-gate-min-trades", "7"])
    args.func(args)
    cfg = captured[0]
    assert (cfg.portfolio_gate_venue, cfg.portfolio_gate_min_trades) == ("binance", 7)

    suffixes = [f.name[len("portfolio_gate_"):].replace("_", "-") for f in fields(cfg) if f.name.startswith("portfolio_gate_")]
    with pytest.raises(SystemExit):
        parser.parse_args(["mine", "--help"])
    help_text = capsys.readouterr().out
    assert len(suffixes) == 10 and all(f"--portfolio-gate-{s}" in help_text.split() for s in suffixes)
    assert "lean-gate" not in help_text and "LEAN_GATE" not in help_text
    # The old spellings are no aliases and prefix-match nothing: argument parsing fails on each.
    for s in suffixes:
        with pytest.raises(SystemExit):
            parser.parse_args(["mine", f"--lean-gate-{s}", "1"])
        assert f"unrecognized arguments: --lean-gate-{s} 1" in capsys.readouterr().err
    # The --portfolio-gate option removed earlier stays an error under allow_abbrev=False.
    with pytest.raises(SystemExit):
        parser.parse_args(["mine", "--portfolio-gate", "rank"])
    assert "unrecognized arguments: --portfolio-gate rank" in capsys.readouterr().err
