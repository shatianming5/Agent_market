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
        "--py-per-loop",
        "0",
        "--llm-per-loop",
        "0",
        "--train",
        "2023-05-15:2025-10-01",
        "--oos",
        "2025-10-01:2025-12-01",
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
    assert cfg.train == ("2023-05-15", "2025-10-01")
    assert cfg.oos == ("2025-10-01", "2025-12-01")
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
        "--py-per-loop",
        "0",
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
    args = parser.parse_args(["mine", "--train", "2025-12-01:2025-10-01"])
    with pytest.raises(SystemExit, match="--train start must be before end"):
        args.func(args)


def test_llm_required_stops_when_no_usable_llm_candidate(tmp_path, monkeypatch) -> None:
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from agent_market.factor_lab import mining

    monkeypatch.setattr(mining, "LAB_STATE", tmp_path / "factor_lab")
    feat_file = tmp_path / "freqai_features_real.json"
    feat_file.write_text(json.dumps({"features": []}), encoding="utf-8")
    monkeypatch.setattr(mining, "FEATURE_FILE", feat_file)
    monkeypatch.setattr(mining, "_open_hub_client", lambda tag: None)
    dates = pd.date_range("2025-01-01", periods=400, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {
            "date": dates,
            "__pair__": ["BTC/USDT"] * len(dates),
            "__fwd_ret__": np.linspace(-0.01, 0.01, len(dates)),
            "close": np.linspace(100.0, 120.0, len(dates)),
        }
    )
    monkeypatch.setattr(mining, "build_big", lambda **kwargs: (frame, ["close"]))
    monkeypatch.setattr(mining, "load_seeds", lambda: ["close"])
    monkeypatch.setattr(
        mining,
        "eval_ic",
        lambda *args, **kwargs: {
            "status": "ok",
            "passes": True,
            "train_ic": 0.05,
            "oos_ic": 0.05,
            "sign_agree": 1,
            "combined": 0.05,
            "fitness": 0.05,
        },
    )
    monkeypatch.setattr(mining, "_llm_generate", lambda *args, **kwargs: [])

    cfg = mining.MiningConfig(
        rounds=1,
        top_k=1,
        use_llm=True,
        llm_required=True,
        py_per_loop=0,
        ic_gate=0.0,
        sign_gate=0,
        novelty_gate=1.0,
        hard_corr_gate=1.0,
        no_cache=True,
    )

    with pytest.raises(RuntimeError, match="LLM required"):
        mining.mine(cfg, tag="unit_llm_required", resume=False)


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


def test_legacy_llm_generate_ignores_the_provider_named_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import dataclass

    from agent_market.factor_lab import mining
    from agent_market.freqai import llm

    @dataclass
    class EnvConfig(llm.LLMConfig):  # the default that LLM_PROVIDER=opencode leaves: an agent in the repository
        provider: str = "opencode"

    seen: list = []
    monkeypatch.setattr(llm, "LLMConfig", EnvConfig)
    monkeypatch.setattr(llm, "request_completion",
                        lambda prompt, config, **_: seen.append(config.provider) or ('{"factors": []}', None))

    assert mining._llm_generate(mining.MiningConfig(), [], "close", 1) == []  # noqa: SLF001
    assert seen == ["openai_compatible"]


def test_mine_cli_takes_the_portfolio_gate_options_and_rejects_their_old_names(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    from dataclasses import fields

    from scripts import factor_lab

    captured: list = []
    monkeypatch.setattr(factor_lab.mining, "mine", lambda cfg, *, tag, resume: captured.append(cfg) or [])
    parser = factor_lab.build_parser()
    args = parser.parse_args(["mine", "--portfolio-gate-venue", "binance", "--portfolio-gate-min-trades", "7",
                              "--portfolio-gate-stop-mode", "none"])
    args.func(args)
    cfg = captured[0]
    assert (cfg.portfolio_gate_venue, cfg.portfolio_gate_min_trades, cfg.portfolio_gate_stop_mode) == ("binance", 7, "none")

    suffixes = [f.name[len("portfolio_gate_"):].replace("_", "-") for f in fields(cfg) if f.name.startswith("portfolio_gate_")]
    with pytest.raises(SystemExit):
        parser.parse_args(["mine", "--help"])
    help_text = capsys.readouterr().out
    assert len(suffixes) == 17 and all(f"--portfolio-gate-{s}" in help_text.split() for s in suffixes)
    assert "lean-gate" not in help_text and "LEAN_GATE" not in help_text
    # The old spellings are no aliases and prefix-match nothing: argument parsing fails on each.
    for s in suffixes:
        with pytest.raises(SystemExit):
            parser.parse_args(["mine", f"--lean-gate-{s}", "1"])
        assert f"unrecognized arguments: --lean-gate-{s} 1" in capsys.readouterr().err
    # The --portfolio-gate option removed earlier stays an error: it is a prefix of all 17, so it matches none.
    with pytest.raises(SystemExit):
        parser.parse_args(["mine", "--portfolio-gate", "rank"])
    assert "ambiguous option: --portfolio-gate could match" in capsys.readouterr().err
