"""In-memory implementation of the rejector Store protocol for acceptance tests.

Mirrors the PostgreSQL semantics that matter for the switch: unique switch
request keys, one active switch per run, receipts unique per machine and
operation key, and switch row locking as a no-op (tests are single-threaded).
"""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from src.domain.rejector import table as normalize_table


def _now():
    return datetime.now(timezone.utc)


class MemoryStore:
    def __init__(self):
        self.machines: dict = {}
        self.switches: dict = {}
        self.receipts: list[dict] = []
        self.runs: dict = {}
        self.reviews: dict = {}
        self.audit_log: list[dict] = []

    # -- machines ----------------------------------------------------------
    def machine_by_name(self, name):
        return next((m for m in self.machines.values() if m["name"] == name), None)

    def register_machine(self, name, slots, rectangles):
        existing = self.machine_by_name(name)
        if existing is not None:
            return existing, False
        machine_id = uuid4()
        row = {"id": machine_id, "name": name, "slots": slots,
               "table": [list(rect) for rect in normalize_table(rectangles)],
               "revision": 0, "updated_at": _now()}
        self.machines[machine_id] = row
        self.seed_receipts(machine_id, row["table"])
        return row, True

    def machine(self, machine_id, lock=False):
        return self.machines.get(machine_id)

    def set_machine_table(self, machine_id, rectangles):
        row = self.machines[machine_id]
        row["table"] = [list(rect) for rect in normalize_table(rectangles)]
        row["revision"] += 1
        row["updated_at"] = _now()
        return row

    def seed_receipts(self, machine_id, rectangles):
        for rect in normalize_table(rectangles):
            key = f"install:{':'.join(repr(value) for value in rect)}"
            if not any(r["machine_id"] == machine_id and r["op_key"] == key for r in self.receipts):
                self.receipts.append({"machine_id": machine_id, "switch_id": None,
                                      "op_key": key, "action": "add", "rectangle": list(rect)})

    def machines_recent(self, limit, offset):
        return sorted(self.machines.values(), key=lambda m: m["name"])[offset:offset + limit]

    # -- receipts ----------------------------------------------------------
    def receipts_for_machine(self, machine_id):
        return [r for r in self.receipts if r["machine_id"] == machine_id]

    def switch_receipt_count(self, switch_id):
        return len([r for r in self.receipts if r["switch_id"] == switch_id])

    def record_receipt(self, machine_id, switch_id, op_key, action, rect):
        if any(r["machine_id"] == machine_id and r["op_key"] == op_key for r in self.receipts):
            return False
        self.receipts.append({"machine_id": machine_id, "switch_id": switch_id,
                              "op_key": op_key, "action": action, "rectangle": list(rect)})
        return True

    # -- switches ----------------------------------------------------------
    def switch_by_key(self, actor_id, key):
        return next((s for s in self.switches.values()
                     if s["created_by"] == actor_id and s["request_key"] == key), None)

    def active_switch(self, run_id, lock=False):
        return next((s for s in self.switches.values()
                     if s["run_id"] == run_id and s["state"] in ("planned", "running")), None)

    def create_switch(self, run_id, machine_id, actor_id, key, baseline, target, steps):
        if self.switch_by_key(actor_id, key) is not None:
            return self.switch_by_key(actor_id, key), False
        switch_id = uuid4()
        now = _now()
        row = {"id": switch_id, "run_id": run_id, "machine_id": machine_id,
               "created_by": actor_id, "request_key": key,
               "state": "planned", "baseline": [list(r) for r in normalize_table(baseline)],
               "target": [list(r) for r in normalize_table(target)],
               "steps": [{"action": a, "rectangle": list(r)} for a, r in steps],
               "next_step": 0, "failure": None, "created_at": now, "updated_at": now,
               "finished_at": None}
        self.switches[switch_id] = row
        return row, True

    def switch(self, switch_id, lock=False):
        return self.switches.get(switch_id)

    def update_switch(self, switch_id, state, failure=None, next_step=None):
        row = self.switches[switch_id]
        row["state"] = state
        row["failure"] = failure
        if next_step is not None:
            row["next_step"] = next_step
        row["updated_at"] = _now()
        row["finished_at"] = _now() if state in ("succeeded", "failed") else None
        return row

    def switches_recent(self, limit, offset):
        return sorted(self.switches.values(), key=lambda s: s["created_at"], reverse=True)[offset:offset + limit]

    # -- lineage -----------------------------------------------------------
    def add_run(self, run_id, report, state="succeeded"):
        self.runs[run_id] = {"id": run_id, "state": state, "report": report}

    def add_review(self, run_id, verdict="approve"):
        self.reviews[run_id] = {"run_id": run_id, "verdict": verdict}

    def run(self, run_id):
        return self.runs.get(run_id)

    def review(self, run_id):
        return self.reviews.get(run_id)

    def audit(self, actor_id, action, resource, details):
        self.audit_log.append({"actor_id": actor_id, "action": action,
                               "resource": str(resource), "details": details})
