"""Plan, execute, and resume rejector table switches.

The service is written against a small ``Store`` protocol so the same logic
runs against PostgreSQL in production and an in-memory store in acceptance
tests.  The machine link is also a protocol (``RejectorLink``); see
``src.domain.machine`` for the simulated rejector.

Safety model
------------
* A switch starts only when a complete add/remove sequence from the machine's
  *actual* table to the new table fits the slot limit and keeps the blocked area
  inside the old/new envelope at every step.  Otherwise nothing is sent and the
  old table stays.
* Every step carries an operation key.  The machine's receipt journal is
  unique by key, so a retried or resumed step is a no-op rather than a second
  add/remove.
* After a link interruption the machine's table is persisted from its readback
  and the switch stays resumable.  Resuming rebuilds the link from the journal
  and continues from what the machine actually blocks.
* On completion the machine is read back and must block exactly the new table.
"""
from __future__ import annotations

from typing import Protocol

from src.database import pool
from src.domain import rejector
from src.domain.machine import MachineCore, MachineOp, RejectorLink
from src.domain.rejector import Rect
from src.domain.switch import SwitchOutcome, run_switch
from src.enums import RunState, SwitchState, Verdict
from src.errors import Problem
from src.models import audit, rejector as models


FIELDS = ("volume_low", "foam_low", "volume_high", "foam_high")


class Store(Protocol):
    """The persistence the switch service needs.  Rows are plain dicts."""

    def machine_by_name(self, name): ...
    def register_machine(self, name, slots, rectangles): ...          # -> (row, created)
    def machine(self, machine_id, lock=False): ...
    def set_machine_table(self, machine_id, rectangles): ...
    def seed_receipts(self, machine_id, rectangles): ...
    def receipts_for_machine(self, machine_id): ...                   # -> rows(op_key, action, rectangle)
    def switch_receipt_count(self, switch_id): ...                    # -> int
    def record_receipt(self, machine_id, switch_id, op_key, action, rect): ...  # -> bool
    def machines_recent(self, limit, offset): ...
    def switch_by_key(self, actor_id, key): ...
    def active_switch(self, run_id, lock=False): ...
    def create_switch(self, run_id, machine_id, actor_id, key, baseline, target, steps): ...  # -> (row, created)
    def switch(self, switch_id, lock=False): ...
    def update_switch(self, switch_id, state, failure=None, next_step=None): ...
    def switches_recent(self, limit, offset): ...
    def run(self, run_id): ...
    def review(self, run_id): ...
    def audit(self, actor_id, action, resource, details): ...


class DatabaseRejector(RejectorLink):
    """A rejector whose blocked table and receipt journal live in the store."""

    def __init__(self, store: Store, machine_id, switch_id=None):
        self.store = store
        self.machine_id = machine_id
        self.switch_id = switch_id
        record = store.machine(machine_id, lock=True)
        if record is None:
            raise Problem(404, "rejector_missing", "Rejector machine was not found.")
        self.slots = record["slots"]
        self._table = rejector.table(record["table"])
        journal = self._journal()
        if not journal:
            # A machine with no receipts yet: seed from its stored table so the
            # journal becomes the single source of the machine's state.
            store.seed_receipts(machine_id, self._table)
            journal = self._journal()
        self._core = MachineCore(record["slots"], journal)
        # The receipt journal is the machine's own memory of what it accepted, so
        # it is the authoritative readback.  The stored table is a cache written
        # in the same transaction as each receipt; if they disagree (for example
        # after an out-of-band change), trust the journal and repair the cache.
        if not rejector.compare_region(self._core.table(), self._table):
            store.set_machine_table(machine_id, self._core.table())
            self._table = self._core.table()

    def _journal(self):
        return [MachineOp(row["op_key"], row["action"], tuple(row["rectangle"]))
                for row in self.store.receipts_for_machine(self.machine_id)]

    def read(self) -> tuple[Rect, ...]:
        return self._core.table()

    def apply(self, key: str, action: str, rect: Rect) -> tuple[tuple[Rect, ...], bool]:
        observed, already = self._core.apply(key, action, rect)
        if already:
            return observed, True
        if not self.store.record_receipt(self.machine_id, self.switch_id, key, action, rect):
            # Another writer recorded this key first; adopt the journal's state.
            self._core = MachineCore(self.slots, self._journal())
            self._table = self._core.table()
            return self._table, True
        self.store.set_machine_table(self.machine_id, observed)
        self._table = observed
        return observed, False


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class RejectorService:
    def __init__(self, store: Store, link_factory=None):
        self.store = store
        # Tests inject a wrapper that can drop a step or its acknowledgement.
        factory = link_factory

        def build(machine_id, switch_id):
            if factory is not None:
                return factory(machine_id, switch_id)
            return DatabaseRejector(store, machine_id, switch_id)
        self._build_link = build

    # -- machines ----------------------------------------------------------

    def register(self, data):
        record, created = self.store.register_machine(
            data.name, data.slots, [rect.as_tuple() for rect in data.table],
        )
        if not created:
            same = (record["slots"] == data.slots
                    and rejector.table(record["table"])
                    == rejector.table(rect.as_tuple() for rect in data.table))
            if not same:
                raise Problem(409, "machine_name_conflict",
                              "That name already identifies a different machine.")
        return {"id": record["id"], "name": record["name"], "slots": record["slots"],
                "table": _rect_json(rejector.table(record["table"])),
                "revision": record["revision"], "updated_at": record["updated_at"]}

    def list_machines(self, limit, offset):
        return [{"id": row["id"], "name": row["name"], "slots": row["slots"],
                 "table": _rect_json(rejector.table(row["table"])),
                 "revision": row["revision"], "updated_at": row["updated_at"]}
                for row in self.store.machines_recent(limit, offset)]

    def status(self, machine_id):
        record = self.store.machine(machine_id)
        if record is None:
            raise Problem(404, "rejector_missing", "Rejector machine was not found.")
        link = self._build_link(machine_id, None)
        return {"id": record["id"], "name": record["name"], "slots": record["slots"],
                "table": _rect_json(rejector.table(record["table"])),
                "revision": record["revision"],
                "verified": rejector.compare_region(link.read(), record["table"])}

    # -- planning and switching -------------------------------------------

    def preview(self, run_id, machine_id):
        machine = self.store.machine(machine_id)
        if machine is None:
            raise Problem(404, "rejector_missing", "Rejector machine was not found.")
        run, target = self._approved_target(run_id)
        baseline = rejector.table(machine["table"])
        plan = rejector.plan_switch(baseline, target, machine["slots"])
        return {"run_id": run_id, "machine_id": machine_id, "slots": machine["slots"],
                "baseline": _rect_json(baseline), "target": _rect_json(target),
                "feasible": plan is not None,
                "plan": None if plan is None else _steps_json(plan.steps),
                "rare_cells": len(rejector.rare_cells(run["report"]))}

    def start(self, run_id, machine_id, actor_id, key):
        if not key:
            raise Problem(422, "request_key_required", "Rejector switches require an Idempotency-Key.")
        existing = self.store.switch_by_key(actor_id, key)
        if existing is not None:
            if existing["run_id"] != run_id or existing["machine_id"] != machine_id:
                raise Problem(409, "request_key_conflict", "Use a different idempotency key for this switch.")
            return self._resume(existing, actor_id)

        machine = self.store.machine(machine_id, lock=True)
        if machine is None:
            raise Problem(404, "rejector_missing", "Rejector machine was not found.")
        _run, target = self._approved_target(run_id)
        if self.store.active_switch(run_id, lock=True) is not None:
            raise Problem(409, "switch_in_progress", "This run already has an unfinished rejector switch.")
        baseline = rejector.table(machine["table"])
        plan = rejector.plan_switch(baseline, target, machine["slots"])
        if plan is None:
            self.store.audit(actor_id, "rejector.switch_refused", run_id,
                             {"machine_id": str(machine_id), "reason": "no safe sequence"})
            raise Problem(409, "switch_infeasible",
                          "No complete switch fits the machine's slots while keeping agreed bottles blocked.")
        record, created = self.store.create_switch(
            run_id, machine_id, actor_id, key, plan.baseline, plan.target, plan.steps,
        )
        if created:
            self.store.audit(actor_id, "rejector.switch_planned", record["id"],
                             {"run_id": str(run_id), "steps": len(plan.steps)})
        elif record["run_id"] != run_id or record["machine_id"] != machine_id:
            raise Problem(409, "request_key_conflict", "Use a different idempotency key for this switch.")
        return self._resume(record, actor_id)

    def resume(self, switch_id, actor_id):
        record = self.store.switch(switch_id, lock=True)
        if record is None:
            raise Problem(404, "switch_missing", "Rejector switch was not found.")
        return self._resume(record, actor_id)

    def _resume(self, record, actor_id):
        if record["state"] in (SwitchState.SUCCEEDED, SwitchState.FAILED):
            return self._view(record)
        if record["state"] == SwitchState.PLANNED:
            record = self.store.update_switch(record["id"], SwitchState.RUNNING)

        link = self._build_link(record["machine_id"], record["id"])
        outcome = run_switch(
            link, rejector.table(record["baseline"]), rejector.table(record["target"]),
            switch_id=str(record["id"]),
        )
        return self._settle(record, outcome, actor_id)

    def _settle(self, record, outcome: SwitchOutcome, actor_id):
        switch_id = record["id"]
        if outcome.state == "succeeded":
            self.store.update_switch(switch_id, SwitchState.SUCCEEDED)
            self.store.audit(actor_id, "rejector.switch_succeeded", switch_id,
                             {"machine_id": str(record["machine_id"]), "applied": len(outcome.applied)})
            if not self._verified(switch_id):
                self.store.update_switch(switch_id, SwitchState.FAILED,
                                         "Final readback did not match the new version.")
                self.store.audit(actor_id, "rejector.switch_failed", switch_id,
                                 {"failure": "final readback mismatch"})
            return self._view(self.store.switch(switch_id))
        if outcome.state == "interrupted":
            saved = self.store.update_switch(switch_id, SwitchState.RUNNING, outcome.failure)
            self.store.audit(actor_id, "rejector.switch_interrupted", switch_id,
                             {"failure": outcome.failure, "applied": len(outcome.applied)})
            return self._view(saved)
        saved = self.store.update_switch(switch_id, SwitchState.FAILED, outcome.failure)
        self.store.audit(actor_id, "rejector.switch_failed", switch_id, {"failure": outcome.failure})
        return self._view(saved)

    def _verified(self, switch_id):
        record = self.store.switch(switch_id)
        machine = self.store.machine(record["machine_id"])
        if machine is None:
            return False
        target = rejector.table(record["target"])
        # Two independent reads: the machine's journal replay and its stored table.
        readback = DatabaseRejector(self.store, record["machine_id"]).read()
        return rejector.compare_region(readback, target) and rejector.compare_region(machine["table"], target)

    # -- reads -------------------------------------------------------------

    def detail(self, switch_id):
        record = self.store.switch(switch_id)
        if record is None:
            raise Problem(404, "switch_missing", "Rejector switch was not found.")
        return self._view(record)

    def list_switches(self, limit, offset):
        return [self._view(record) for record in self.store.switches_recent(limit, offset)]

    def _approved_target(self, run_id):
        run = self.store.run(run_id)
        if run is None:
            raise Problem(404, "run_missing", "Run was not found.")
        if run["state"] != RunState.SUCCEEDED or not run["report"]:
            raise Problem(409, "run_not_complete", "Rejector tables require a successful run.")
        review = self.store.review(run_id)
        if review is None or review["verdict"] != Verdict.APPROVE:
            raise Problem(409, "release_not_approved", "Rejector tables require reviewer approval.")
        try:
            return run, rejector.target_table(run["report"])
        except rejector.RejectorError as error:
            raise Problem(422, "invalid_rejected_density", str(error)) from None

    def _view(self, record):
        machine = self.store.machine(record["machine_id"])
        table = rejector.table(machine["table"]) if machine else ()
        steps = record["steps"] or []
        try:
            acknowledged = self.store.switch_receipt_count(record["id"])
        except Exception:
            acknowledged = record["next_step"]
        return {
            "id": record["id"], "run_id": record["run_id"], "machine_id": record["machine_id"],
            "state": record["state"], "baseline": _rect_json(rejector.table(record["baseline"])),
            "target": _rect_json(rejector.table(record["target"])), "table": _rect_json(table),
            "next_step": min(acknowledged, len(steps)), "total_steps": len(steps),
            "steps": _steps_json([(step["action"], tuple(step["rectangle"])) for step in steps]),
            "failure": record["failure"], "created_at": record["created_at"],
            "updated_at": record["updated_at"], "finished_at": record["finished_at"],
        }


# ---------------------------------------------------------------------------
# PostgreSQL-backed store and request-scoped entry points
# ---------------------------------------------------------------------------

class PostgresStore:
    """Adapts the single-connection model functions to the Store protocol."""

    def __init__(self, conn):
        self.conn = conn

    def machine_by_name(self, name):
        return models.machine_by_name(self.conn, name)

    def register_machine(self, name, slots, rectangles):
        return models.register_machine(self.conn, name, slots, rectangles)

    def machine(self, machine_id, lock=False):
        return models.machine(self.conn, machine_id, lock=lock)

    def set_machine_table(self, machine_id, rectangles):
        return models.set_machine_table(self.conn, machine_id, rectangles)

    def seed_receipts(self, machine_id, rectangles):
        return models.seed_receipts(self.conn, machine_id, rectangles)

    def receipts_for_machine(self, machine_id):
        return models.receipts_for_machine(self.conn, machine_id)

    def switch_receipt_count(self, switch_id):
        return models.receipts_count_for_switch(self.conn, switch_id)

    def record_receipt(self, machine_id, switch_id, op_key, action, rect):
        return models.record_receipt(self.conn, machine_id, switch_id, op_key, action, rect)

    def machines_recent(self, limit, offset):
        return models.machines_recent(self.conn, limit, offset)

    def switch_by_key(self, actor_id, key):
        return models.switch_by_key(self.conn, actor_id, key)

    def active_switch(self, run_id, lock=False):
        return models.active_switch(self.conn, run_id, lock=lock)

    def create_switch(self, run_id, machine_id, actor_id, key, baseline, target, steps):
        return models.create_switch(self.conn, run_id, machine_id, actor_id, key, baseline, target, steps)

    def switch(self, switch_id, lock=False):
        return models.switch(self.conn, switch_id, lock=lock)

    def update_switch(self, switch_id, state, failure=None, next_step=None):
        return models.update_switch(self.conn, switch_id, state, failure, next_step)

    def switches_recent(self, limit, offset):
        return models.switches_recent(self.conn, limit, offset)

    def run(self, run_id):
        from src.models import runs
        return runs.retrieve(self.conn, run_id)

    def review(self, run_id):
        from src.models import reviews
        return reviews.retrieve(self.conn, run_id)

    def audit(self, actor_id, action, resource, details):
        return audit.record(self.conn, actor_id, action, resource, details)


def _service():
    return pool.connection()


def register(data):
    with pool.connection() as conn:
        return RejectorService(PostgresStore(conn)).register(data)


def list_machines(limit, offset):
    with pool.connection() as conn:
        return RejectorService(PostgresStore(conn)).list_machines(limit, offset)


def status(machine_id):
    with pool.connection() as conn:
        return RejectorService(PostgresStore(conn)).status(machine_id)


def preview(run_id, machine_id):
    with pool.connection() as conn:
        return RejectorService(PostgresStore(conn)).preview(run_id, machine_id)


def start(run_id, machine_id, actor_id, key):
    with pool.connection() as conn:
        return RejectorService(PostgresStore(conn)).start(run_id, machine_id, actor_id, key)


def resume(switch_id, actor_id):
    with pool.connection() as conn:
        return RejectorService(PostgresStore(conn)).resume(switch_id, actor_id)


def detail(switch_id):
    with pool.connection() as conn:
        return RejectorService(PostgresStore(conn)).detail(switch_id)


def list_switches(limit, offset):
    with pool.connection() as conn:
        return RejectorService(PostgresStore(conn)).list_switches(limit, offset)


def _rect_json(rectangles):
    return [dict(zip(FIELDS, rect)) for rect in rectangles]


def _steps_json(steps):
    return [{"index": index, "action": action, "rectangle": dict(zip(FIELDS, rect))}
            for index, (action, rect) in enumerate(steps, 1)]
