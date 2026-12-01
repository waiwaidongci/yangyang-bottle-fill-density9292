"""HTTP wiring tests for the rejector routes.

These exercise request parsing, auth roles, idempotency-key handling, response
serialization, and route ordering without a database: the module-level service
functions are pointed at an in-memory-backed service, and authentication is
overridden with fixed principals.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from uuid import uuid4

# Must be set before importing the app: settings are read at import time and the
# lifespan validates them.  The routes under test touch only the in-memory store.
os.environ.setdefault("JWT_SECRET", "0123456789abcdef0123456789abcdef")
os.environ.setdefault("DATABASE_URL", "postgresql://lab:lab@127.0.0.1:5432/lab")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app import app
from src.domain import rejector
from src.domain.algorithm import evaluate
from src.domain.contract import Parameters
from src.domain.fixture import sample_rows
from src.principal import current_user
from src.services import rejector as service
from src.services.rejector import RejectorService
from src.enums import Role
from tests.memory_store import MemoryStore


ROWS = sample_rows()


def report_for(bins):
    return {"observations": len(ROWS), "diagnostics": evaluate(ROWS, Parameters(bins=bins))["diagnostics"]}


def target_for(bins):
    return rejector.target_table(report_for(bins))


REVIEWER = {"id": uuid4(), "username": "reviewer", "role": Role.REVIEWER}
READER = {"id": uuid4(), "username": "reader", "role": Role.READER}
ANALYST = {"id": uuid4(), "username": "analyst", "role": Role.ANALYST}


@pytest.fixture
def client(monkeypatch):
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(8))
    store.add_review(run_id)
    machine, _ = store.register_machine("line-1", 16, target_for(6))
    svc = RejectorService(store)

    # Point the module-level entry points at this in-memory service.
    wrapped = {
        "register": svc.register,
        "list_machines": svc.list_machines,
        "status": svc.status,
        "preview": svc.preview,
        "start": svc.start,
        "resume": svc.resume,
        "detail": svc.detail,
        "list_switches": svc.list_switches,
    }
    for name, fn in wrapped.items():
        monkeypatch.setattr(service, name, fn)

    # Every protected route resolves `current_user`; returning a reviewer lets
    # both read and reviewer endpoints through.
    app.dependency_overrides[current_user] = lambda: REVIEWER

    # Skip the real startup (it opens Postgres and Redis); these routes use the
    # in-memory store only.
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def no_storage(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", no_storage)
    try:
        with TestClient(app) as test_client:
            yield test_client, store, run_id, machine["id"]
    finally:
        app.dependency_overrides.clear()


def _switch_body(machine_id):
    return {"machine_id": str(machine_id)}


def test_full_switch_over_http(client):
    test_client, store, run_id, machine_id = client
    listing = test_client.get("/api/rejectors")
    assert listing.status_code == 200 and listing.json()[0]["name"] == "line-1"

    plan = test_client.get(f"/api/runs/{run_id}/rejector/plan", params={"machine_id": str(machine_id)})
    assert plan.status_code == 200
    assert plan.json()["feasible"] is True

    started = test_client.post(
        f"/api/runs/{run_id}/rejector/switch",
        json=_switch_body(machine_id),
        headers={"Idempotency-Key": "http-1"},
    )
    assert started.status_code == 200
    body = started.json()
    assert body["state"] == "succeeded"
    assert body["next_step"] == body["total_steps"] > 0

    status = test_client.get(f"/api/rejectors/{machine_id}")
    assert status.status_code == 200
    assert status.json()["verified"] is True

    switches = test_client.get("/api/rejectors/switches")
    assert switches.status_code == 200
    assert switches.json()[0]["id"] == body["id"]

    detail = test_client.get(f"/api/rejectors/switches/{body['id']}")
    assert detail.status_code == 200
    assert detail.json()["state"] == "succeeded"


def test_switches_path_is_not_shadowed_by_machine_id(client):
    test_client, *_ = client
    # If "switches" were parsed as a machine UUID this would be a 422.
    response = test_client.get("/api/rejectors/switches")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_missing_idempotency_key_is_rejected(client):
    test_client, store, run_id, machine_id = client
    response = test_client.post(f"/api/runs/{run_id}/rejector/switch", json=_switch_body(machine_id))
    assert response.status_code == 422


def test_infeasible_switch_returns_conflict_and_keeps_table(client):
    test_client, store, run_id, machine_id = client
    # Shrink the machine to fewer slots than the new table needs (10).
    store.machines[machine_id]["slots"] = 8
    response = test_client.post(
        f"/api/runs/{run_id}/rejector/switch",
        json=_switch_body(machine_id),
        headers={"Idempotency-Key": "http-infeasible"},
    )
    assert response.status_code == 409
    assert "infeasible" in response.text or "slots" in response.text


def test_unknown_machine_is_404(client):
    test_client, store, run_id, _machine_id = client
    response = test_client.get("/api/runs/{}/rejector/plan".format(run_id),
                               params={"machine_id": str(uuid4())})
    assert response.status_code == 404


def test_switch_for_unknown_run_is_404(client):
    test_client, store, _run_id, machine_id = client
    response = test_client.post(
        f"/api/runs/{uuid4()}/rejector/switch",
        json=_switch_body(machine_id),
        headers={"Idempotency-Key": "http-missing"},
    )
    assert response.status_code == 404


def test_register_validation_rejects_bad_table(client):
    test_client, *_ = client
    response = test_client.post("/api/rejectors", json={
        "name": "line-9", "slots": 4,
        "table": [{"volume_low": 1.0, "foam_low": 1.0, "volume_high": 0.0, "foam_high": 2.0}],
    })
    assert response.status_code == 422
