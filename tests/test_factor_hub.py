"""Offline tests for agent_market.factor_hub (SQLite registry) and factor_lab.deploy."""
from __future__ import annotations

import json

import pytest

from agent_market.factor_hub import Client
from agent_market.factor_hub import db as hub_db


@pytest.fixture()
def client(tmp_path):
    c = Client(db_path=tmp_path / "registry.db")
    c.init_db()
    return c


def test_init_db_creates_schema(client):
    with client.connect() as conn:
        tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"factors", "evaluations", "deployments", "events", "lineage"} <= tables
    assert client.path.exists()


def test_propose_dedups_by_expression_and_upgrades_status(client):
    fid = client.propose("z(rsi_14) - z(mfi_28)", name="mr", category="mean_reversion",
                         origin="unit")
    f = client.get(fid)
    assert f.name == "mr" and f.status == "candidate"
    assert f.features_used == ["mfi_28", "rsi_14"]
    assert client.lineage(fid) == ["mfi_28", "rsi_14"]

    # Same expression (modulo whitespace) -> same id; higher-ranked status wins.
    assert client.propose("  z(rsi_14) - z(mfi_28) ", name="other", status="active") == fid
    assert client.get(fid).status == "active"
    # Lower-ranked status never downgrades an existing factor.
    assert client.propose("z(rsi_14) - z(mfi_28)", status="candidate") == fid
    assert client.get("mr").status == "active"

    # Name collision on a different expression gets an autonumber suffix.
    fid2 = client.propose("ema_spread", name="mr")
    assert fid2 != fid and client.get(fid2).name == "mr-1"


def test_evaluations_and_metric_filter(client):
    strong = client.propose("z(ema_spread)", name="strong", status="active")
    weak = client.propose("z(vol_ratio)", name="weak", status="active")
    client.add_evaluation(strong, "ic", "oos_ic", -0.08, n_samples=500)
    client.add_evaluation(weak, "ic", "oos_ic", 0.01)

    evals = client.evaluations(strong)
    assert len(evals) == 1 and evals[0].metric_value == pytest.approx(-0.08)
    assert evals[0].n_samples == 500
    assert client.latest_metric(strong, "oos_ic") == pytest.approx(-0.08)
    assert client.latest_metric(strong, "sharpe") is None

    # ic_gt filters on |latest metric|.
    assert [f["name"] for f in client.query(ic_gt=0.05)] == ["strong"]
    assert {f["name"] for f in client.query(ic_lt=0.05)} == {"weak"}


def test_status_transitions_filter_queries_and_log_events(client):
    a = client.propose("z(a1)", name="a", status="active", origin="miner_x")
    client.propose("z(b1)", name="b", status="active", origin="human")
    client.update_status(a, "deprecated", reason="decayed")

    assert [f["name"] for f in client.query(status="active")] == ["b"]
    assert [f["name"] for f in client.query(status="deprecated")] == ["a"]
    assert {f["name"] for f in client.query(status=None)} == {"a", "b"}
    assert [f["name"] for f in client.query(status=None, origin="miner")] == ["a"]

    changes = client.events(event_type="factor.status_changed")
    assert [e.payload for e in changes] == [{"old": "active", "new": "deprecated", "reason": "decayed"}]
    assert client.stats()["factors"]["total"] == 2


def test_deployments_keep_one_active_per_name(client):
    f1 = client.propose("z(x1)", name="x1")
    f2 = client.propose("z(x2)", name="x2")
    d1 = client.deploy("production", [f1], activate=True)
    d2 = client.deploy("production", [f1, f2], activate=True)

    active = client.active_deployment("production")
    assert active.id == d2 and active.factor_ids == [f1, f2]
    assert sum(d.is_active for d in client.deployments()) == 1

    client.activate(d1)
    assert client.active_deployment("production").id == d1
    with pytest.raises(ValueError):
        client.activate(9999)


def test_migrate_json_imports_metrics_once(client, tmp_path):
    lib = tmp_path / "lib.json"
    lib.write_text(json.dumps({"expressions": [
        {"name": "m1", "expression": "z(ret_1)", "oos_ic": 0.06, "category": "momentum"},
        {"name": "m2", "expression": "z(ret_5)"},
        {"name": "empty", "expression": "  "},
    ]}), encoding="utf-8")

    first = client.migrate_json(lib, lib_name="g")
    assert (first["inserted"], first["dedup"], first["skipped"]) == (2, 0, 1)
    m1 = client.get("m1")
    assert m1.source_lib == "g" and m1.category == "momentum" and m1.origin == "json:g"
    assert client.latest_metric(m1.id, "oos_ic") == pytest.approx(0.06)

    again = client.migrate_json(lib, lib_name="g")
    assert (again["inserted"], again["dedup"]) == (0, 2)
    assert len(client.evaluations(m1.id)) == 1


def test_factor_lab_switch_to_copies_library_and_syncs_hub(tmp_path, monkeypatch):
    from agent_market.factor_lab import deploy
    from agent_market.factor_lab import paths as fl_paths

    user_data = tmp_path / "user_data"
    user_data.mkdir()
    current = user_data / "freqai_expressions.json"
    monkeypatch.setattr(deploy, "USER_DATA", user_data)
    monkeypatch.setattr(deploy, "EXPRESSIONS_FILE", current)
    monkeypatch.setattr(fl_paths, "EXPRESSIONS_FILE", current)  # sync_to_hub re-imports it
    monkeypatch.setattr(hub_db, "DEFAULT_DB_PATH", tmp_path / "hub" / "registry.db")

    current.write_text(json.dumps({"version": "old", "expressions": [{"expression": "z(a)"}]}))
    (user_data / "freqai_expressions_v2.json").write_text(json.dumps({"version": "v2", "expressions": [
        {"name": "v2_a", "expression": "z(a)"},
        {"name": "v2_b", "expression": "z(b)", "oos_ic": 0.07},
    ]}))

    res = deploy.switch_to("v2")
    assert "hub_sync_error" not in res
    assert res["n_factors"] == 2 and res["hub_new_factors"] == 2
    assert json.loads(current.read_text())["version"] == "v2"
    assert json.loads((user_data / "freqai_expressions.json.prev.bak").read_text())["version"] == "old"
    assert deploy.current_deployment()["version"] == "v2"

    hub = Client()
    active = hub.active_deployment("production")
    assert active.id == res["hub_deployment_id"] and len(active.factor_ids) == 2
    assert hub.latest_metric(hub.get("v2_b").id, "oos_ic") == pytest.approx(0.07)

    # Re-syncing the same library reuses the registered factors.
    again = deploy.sync_to_hub()
    assert (again["new_factors"], again["existing_factors"]) == (0, 2)
    assert hub.active_deployment("production").id == again["deployment_id"]
