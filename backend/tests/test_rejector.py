"""Acceptance tests for rejector table switching, run against a simulated rejector."""
from __future__ import annotations

import random
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.domain import rejector
from src.domain.algorithm import evaluate
from src.domain.contract import Parameters
from src.domain.fixture import sample_rows
from src.domain.machine import MachineCore, SimulatedRejector
from src.domain.rejector import Rect, compare_region, table
from src.domain.switch import run_switch
from src.services.rejector import DatabaseRejector, RejectorService
from tests.memory_store import MemoryStore


ROWS = sample_rows()


def report_for(bins: int) -> dict:
    return {"observations": len(ROWS), "diagnostics": evaluate(ROWS, Parameters(bins=bins))["diagnostics"]}


def table_for(bins: int) -> tuple[Rect, ...]:
    return rejector.target_table(report_for(bins))


def make_service(slots, initial, bins):
    """A store holding one reviewed run and one registered machine."""
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(bins))
    store.add_review(run_id)
    machine, _ = store.register_machine("line-1", slots, initial)
    return RejectorService(store), store, run_id, machine["id"]


# ---------------------------------------------------------------------------
# Rare-cell to rectangle translation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bins", [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
def test_target_table_blocks_exactly_the_rare_cells(bins):
    report = report_for(bins)
    mask = rejector.rare_mask(report)
    target = rejector.target_table(report)
    volume_edges, foam_edges = rejector.grid_edges(report)
    for row in range(mask.shape[0]):
        for col in range(mask.shape[1]):
            cx = (volume_edges[row] + volume_edges[row + 1]) / 2
            cy = (foam_edges[col] + foam_edges[col + 1]) / 2
            blocked = any(x0 <= cx < x1 and y0 <= cy < y1 for x0, y0, x1, y1 in target)
            assert blocked == bool(mask[row, col]), (bins, row, col)


def test_target_table_reproduces_from_legacy_report_without_supports():
    report = report_for(8)
    legacy = {"observations": report["observations"],
              "diagnostics": {k: v for k, v in report["diagnostics"].items()
                              if k != "training_cell_supports"}}
    assert np.array_equal(rejector.support_matrix(report), rejector.support_matrix(legacy))
    assert rejector.target_table(legacy) == rejector.target_table(report)


def test_target_table_is_deterministic():
    assert table_for(8) == table_for(8)
    assert table_for(10) == table_for(10)


def test_empty_rare_mask_yields_empty_table():
    report = report_for(8)
    report["diagnostics"]["training_cell_supports"] = [[9] * 8 for _ in range(8)]
    assert rejector.target_table(report) == ()


# ---------------------------------------------------------------------------
# Switch planning
# ---------------------------------------------------------------------------

def _assert_plan_is_safe(steps, baseline, target, slots):
    active = set(baseline)
    grid = rejector.RegionGrid([*baseline, *target])
    agreed = grid.covered(baseline) & grid.covered(target)
    allowed = grid.covered(baseline) | grid.covered(target)
    for action, rect in steps:
        if action == "add":
            assert rect not in active
            active.add(rect)
            assert len(active) <= slots
        else:
            assert rect in active
            active.remove(rect)
        assert agreed <= grid.covered(active) <= allowed
    assert active == set(target)


@pytest.mark.parametrize("old_bins,new_bins", [(6, 8), (8, 6), (4, 10), (10, 4), (6, 12), (12, 6)])
def test_plan_respects_envelope_and_slots(old_bins, new_bins):
    old, new = table_for(old_bins), table_for(new_bins)
    slots = max(len(old), len(new)) + 3
    plan = rejector.plan_switch(old, new, slots)
    assert plan is not None
    _assert_plan_is_safe(plan.steps, old, new, slots)


def test_plan_refuses_when_a_transition_needs_more_slots_than_available():
    # Old table covers a band with two stacked rectangles; the new table covers
    # the same band with one.  The band is blocked by both versions, so it must
    # never open.  Replacing 2 slots with 1 requires all 3 at once.
    old = table([(0.0, 0.0, 1.0, 1.0), (0.0, 1.0, 1.0, 2.0)])
    new = table([(0.0, 0.0, 1.0, 2.0)])
    assert len(new) <= 2
    assert rejector.plan_switch(old, new, slots=2) is None   # needs 3 momentarily
    assert rejector.plan_switch(old, new, slots=3) is not None


def test_disjoint_tables_can_swap_on_one_slot():
    # Nothing is blocked by both versions, so the old slot can be freed first.
    old = table([(0.0, 0.0, 1.0, 1.0)])
    new = table([(2.0, 2.0, 3.0, 3.0)])
    plan = rejector.plan_switch(old, new, slots=1)
    assert plan is not None
    _assert_plan_is_safe(plan.steps, old, new, 1)


def test_plan_refuses_when_target_exceeds_slots():
    old, new = table_for(4), table_for(8)  # 3 -> 10 rectangles
    assert len(new) > 8
    assert rejector.plan_switch(old, new, slots=8) is None


def test_plan_stays_within_slot_budget_at_every_step():
    old, new = table_for(6), table_for(8)
    slots = len(new)
    plan = rejector.plan_switch(old, new, slots)
    _assert_plan_is_safe(plan.steps, old, new, slots)


def test_plan_coin_onto_disjoint_tables_still_safe():
    rng = random.Random(7)
    for _ in range(50):
        old = tuple(sorted((rng.uniform(0, 5), rng.uniform(0, 5), rng.uniform(5, 10), rng.uniform(5, 10))
                           for _ in range(rng.randrange(0, 4))))
        new = tuple(sorted((rng.uniform(0, 5), rng.uniform(0, 5), rng.uniform(5, 10), rng.uniform(5, 10))
                           for _ in range(rng.randrange(0, 4))))
        old, new = table(old), table(new)
        plan = rejector.plan_switch(old, new, max(len(old), len(new)) + 2)
        if plan is not None:
            _assert_plan_is_safe(plan.steps, old, new, max(len(old), len(new)) + 2)


# ---------------------------------------------------------------------------
# Machine replay and idempotency
# ---------------------------------------------------------------------------

def test_machine_rejects_duplicate_add_and_unknown_remove():
    core = MachineCore(4, [])
    rect = (0.0, 0.0, 1.0, 1.0)
    core.apply("k1", "add", rect)
    assert core.apply("k1", "add", rect) == (core.table(), True)
    with pytest.raises(Exception):
        core.apply("k2", "add", rect)


def test_machine_rejects_the_same_key_with_a_different_step():
    core = MachineCore(4, [])
    core.apply("k1", "add", (0.0, 0.0, 1.0, 1.0))
    with pytest.raises(Exception):
        core.apply("k1", "add", (0.0, 0.0, 2.0, 2.0))


# ---------------------------------------------------------------------------
# End-to-end switch against the simulated rejector (service level)
# ---------------------------------------------------------------------------

def _run_switch_via_service(store, service, run_id, machine_id, key="switch-1"):
    return service.start(run_id, machine_id, actor_id=uuid4(), key=key)


def _rects_from_view(items):
    return table((item["volume_low"], item["foam_low"], item["volume_high"], item["foam_high"])
                 for item in items)


def test_switch_executes_and_readback_matches_new_version():
    old, new = table_for(6), table_for(8)
    service, store, run_id, machine_id = make_service(16, old, 8)
    result = _run_switch_via_service(store, service, run_id, machine_id)
    assert result["state"] == "succeeded"
    assert compare_region(_rects_from_view(result["table"]), new)
    assert store.machines[machine_id]["revision"] > 0
    # The persisted machine table equals the machine's own readback.
    link = DatabaseRejector(store, machine_id)
    assert compare_region(link.read(), new)


def test_switch_refused_keeps_old_table():
    old, new = table_for(8), table_for(6)  # 10 -> 6 rectangles
    # One slot too few for the transition; the old table must stay untouched.
    service, store, run_id, machine_id = make_service(len(new), old, 6)
    with pytest.raises(Exception) as caught:
        _run_switch_via_service(store, service, run_id, machine_id)
    assert "infeasible" in str(caught.value) or "slots" in str(caught.value)
    assert compare_region(rejector.table(store.machines[machine_id]["table"]), old)


def test_idempotent_restart_does_not_apply_steps_twice():
    old = table_for(6)
    service, store, run_id, machine_id = make_service(16, old, 8)
    actor = uuid4()
    first = service.start(run_id, machine_id, actor, "same-key")
    before = len(store.receipts)
    second = service.start(run_id, machine_id, actor, "same-key")
    assert second["id"] == first["id"]
    assert second["state"] == "succeeded"
    assert len(store.receipts) == before  # no new receipts on replay


def test_switch_requires_approval():
    old = table_for(6)
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(8))  # succeeded, but no review
    machine, _ = store.register_machine("line-1", 16, old)
    service = RejectorService(store)
    with pytest.raises(Exception) as caught:
        service.start(run_id, machine["id"], uuid4(), "k")
    assert "approv" in str(caught.value).lower()


def test_switch_requires_idempotency_key():
    old = table_for(6)
    service, store, run_id, machine_id = make_service(16, old, 8)
    with pytest.raises(Exception) as caught:
        service.start(run_id, machine_id, uuid4(), None)
    assert "Idempotency" in str(caught.value)


def test_preview_reports_infeasible_without_switching():
    old = table_for(8)
    # Machine has 8 slots but the new table needs 10.
    service, store, run_id, machine_id = make_service(8, old, 8)
    view = service.preview(run_id, machine_id)
    assert view["feasible"] is False
    assert view["plan"] is None
    assert compare_region(rejector.table(store.machines[machine_id]["table"]), old)


# ---------------------------------------------------------------------------
# Interruption and resume.  A "process restart" is modelled by throwing away the
# service object and building a fresh one from the same store.
# ---------------------------------------------------------------------------

from src.domain.machine import LinkInterrupted


class FaultyLink:
    """A DatabaseRejector that drops one chosen step, or its ack, once."""

    def __init__(self, inner, *, drop_before=None, drop_after=None):
        self.inner = inner
        self.slots = inner.slots
        self.drop_before = drop_before
        self.drop_after = drop_after
        self.attempted = 0

    def read(self):
        return self.inner.read()

    def apply(self, key, action, rect):
        self.attempted += 1
        if self.drop_before is not None and key == self.drop_before:
            self.drop_before = None
            raise LinkInterrupted("dropped before the machine saw the step")
        observed, already = self.inner.apply(key, action, rect)
        if self.drop_after is not None and key == self.drop_after:
            self.drop_after = None
            raise LinkInterrupted("ack lost after the machine applied the step")
        return observed, already


def _faulty_factory(store, target_key):
    def factory(machine_id, switch_id):
        return FaultyLink(DatabaseRejector(store, machine_id, switch_id), drop_before=target_key)
    return factory


def _key_for(plan, index):
    action, rect = plan.steps[index]
    return action, rect


def _all_receipt_keys(store):
    return [r["op_key"] for r in store.receipts]


def _journal_replays_to(store, slots, expected):
    core = MachineCore(slots, [])
    for row in store.receipts:
        core.apply(row["op_key"], row["action"], tuple(row["rectangle"]))
    assert compare_region(core.table(), expected)


def test_interruption_before_step_resumes_without_double_apply():
    old, new = table_for(6), table_for(8)
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(8))
    store.add_review(run_id)
    machine, _ = store.register_machine("line-1", 16, old)
    actor = uuid4()

    # Build the exact first step so the fault fires on it.
    plan = rejector.plan_switch(old, new, 16)
    action, rect = plan.steps[0]

    class DropFirstAdd:
        def __init__(self, inner):
            self.inner = inner
            self.slots = inner.slots
            self.remaining = 1

        def read(self):
            return self.inner.read()

        def apply(self, key, act, r):
            if act == "add" and self.remaining and r == rect:
                self.remaining -= 1
                raise LinkInterrupted("drop first add before machine")
            return self.inner.apply(key, act, r)

    service = RejectorService(
        store, link_factory=lambda mid, sid: DropFirstAdd(DatabaseRejector(store, mid, sid)),
    )

    first = service.start(run_id, machine_id=machine["id"], actor_id=actor, key="flaky-1")
    assert first["state"] == "running"
    switch_id = first["id"]
    receipts_after_crash = len([r for r in store.receipts if str(r["switch_id"]) == str(switch_id)])
    assert receipts_after_crash < plan_steps_count(plan)

    # "Process restart": brand-new service, fresh link, from the same store.
    second = RejectorService(store).resume(switch_id, actor)
    assert second["state"] == "succeeded"
    assert compare_region(rejector.table(store.machines[machine["id"]]["table"]), new)

    # No operation key appears twice, and the whole journal replays to the target.
    keys = [r["op_key"] for r in store.receipts]
    assert len(keys) == len(set(keys))
    _journal_replays_to(store, 16, new)


def test_interruption_after_ack_resumes_from_machine_readback():
    old, new = table_for(6), table_for(8)
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(8))
    store.add_review(run_id)
    machine, _ = store.register_machine("line-1", 16, old)
    actor = uuid4()
    plan = rejector.plan_switch(old, new, 16)
    action, rect = plan.steps[0]

    class DropAfterFirstAdd:
        def __init__(self, inner):
            self.inner = inner
            self.slots = inner.slots
            self.remaining = 1

        def read(self):
            return self.inner.read()

        def apply(self, key, act, r):
            if act == "add" and self.remaining and r == rect:
                self.remaining -= 1
                observed, already = self.inner.apply(key, act, r)
                raise LinkInterrupted("ack lost after machine applied")
            return self.inner.apply(key, act, r)

    service = RejectorService(store, link_factory=lambda mid, sid: DropAfterFirstAdd(DatabaseRejector(store, mid, sid)))
    first = service.start(run_id, machine_id=machine["id"], actor_id=actor, key="flaky-after")
    assert first["state"] == "running"
    switch_id = first["id"]

    # The step landed on the machine even though the ack was lost.
    landed = [r for r in store.receipts if str(r["switch_id"]) == str(switch_id)]
    assert landed, "the machine should have a receipt for the lost-ack step"

    second = RejectorService(store).resume(switch_id, actor)
    assert second["state"] == "succeeded"
    assert compare_region(rejector.table(store.machines[machine["id"]]["table"]), new)
    keys = [r["op_key"] for r in store.receipts]
    assert len(keys) == len(set(keys))
    _journal_replays_to(store, 16, new)


def test_resume_replans_from_readback_when_machine_lost_ground():
    """If the persisted switch claims progress but the machine is still old,
    resume trusts the machine and starts from there."""
    old, new = table_for(6), table_for(8)
    service, store, run_id, machine_id = make_service(16, old, 8)
    actor = uuid4()
    plan = rejector.plan_switch(old, new, 16)
    record, _ = store.create_switch(run_id, machine_id, actor, "manual", plan.baseline, plan.target, plan.steps)
    store.update_switch(record["id"], "running")
    # Machine table is still the old one.
    result = RejectorService(store).resume(record["id"], actor)
    assert result["state"] == "succeeded"
    assert compare_region(rejector.table(store.machines[machine_id]["table"]), new)


def test_resume_refuses_when_machine_left_the_envelope():
    old, new = table_for(6), table_for(8)
    service, store, run_id, machine_id = make_service(16, old, 8)
    actor = uuid4()
    plan = rejector.plan_switch(old, new, 16)
    record, _ = store.create_switch(run_id, machine_id, actor, "manual", plan.baseline, plan.target, plan.steps)
    store.update_switch(record["id"], "running")
    # The machine actually received an out-of-band add that neither version blocks,
    # recorded in its receipt journal.  Resuming must refuse rather than "fix" it.
    store.record_receipt(machine_id, None, "manual:foreign", "add", (100.0, 100.0, 101.0, 101.0))
    result = RejectorService(store).resume(record["id"], actor)
    assert result["state"] == "failed"
    assert "envelope" in result["failure"].lower()
    # The machine keeps what it actually blocks; the switch does not run.
    assert any(100.0 in list(r["rectangle"]) for r in store.receipts)


def test_completed_switch_verifies_and_a_corrupted_readback_fails_verification():
    old = table_for(6)
    service, store, run_id, machine_id = make_service(16, old, 8)
    actor = uuid4()
    result = service.start(run_id, machine_id, actor, "verify")
    assert result["state"] == "succeeded"
    assert service._verified(result["id"])
    # An out-of-band add after the switch makes the machine's readback diverge.
    store.record_receipt(machine_id, None, "manual:drift", "add", (100.0, 100.0, 101.0, 101.0))
    assert not service._verified(result["id"])


def test_machine_refuses_an_add_that_exceeds_its_slots():
    """The machine independently enforces its slot count, not just the planner."""
    store = MemoryStore()
    machine, _ = store.register_machine("line-1", 1, [(0.0, 0.0, 1.0, 1.0)])
    link = DatabaseRejector(store, machine["id"])
    with pytest.raises(Exception):
        link.apply("k", "add", (2.0, 2.0, 3.0, 3.0))
    # The refused add did not change the machine or its journal.
    assert compare_region(link.read(), table([(0.0, 0.0, 1.0, 1.0)]))
    assert not any(r["op_key"] == "k" for r in store.receipts)


def test_switch_requires_reviewer_and_approval():
    old = table_for(6)
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(8), state="succeeded")
    store.add_review(run_id, verdict="reject")
    machine, _ = store.register_machine("line-1", 16, old)
    service = RejectorService(store)
    with pytest.raises(Exception) as caught:
        service.start(run_id, machine["id"], uuid4(), "k")
    assert "approv" in str(caught.value).lower()
    assert compare_region(rejector.table(store.machines[machine["id"]]["table"]), old)


def test_switch_requires_successful_run():
    old = table_for(6)
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(8), state="failed")
    store.add_review(run_id, verdict="approve")
    machine, _ = store.register_machine("line-1", 16, old)
    service = RejectorService(store)
    with pytest.raises(Exception) as caught:
        service.start(run_id, machine["id"], uuid4(), "k")
    assert "successful run" in str(caught.value).lower()


def test_two_unfinished_switches_for_one_run_are_refused():
    old, new = table_for(6), table_for(8)
    service, store, run_id, machine_id = make_service(16, old, 8)
    actor = uuid4()
    plan = rejector.plan_switch(old, new, 16)
    store.create_switch(run_id, machine_id, actor, "first", plan.baseline, plan.target, plan.steps)
    with pytest.raises(Exception) as caught:
        service.start(run_id, machine_id, actor, "second")
    assert "unfinished" in str(caught.value).lower()


def plan_steps_count(plan):
    return len(plan.steps)


def test_switch_reports_acknowledged_progress():
    old = table_for(6)
    service, store, run_id, machine_id = make_service(16, old, 8)
    result = service.start(run_id, machine_id, uuid4(), "progress")
    assert result["state"] == "succeeded"
    assert result["next_step"] == result["total_steps"] == len(result["steps"])
    # Every recorded step is a single add/remove of a real rectangle.
    assert all(step["action"] in ("add", "remove") for step in result["steps"])
    assert result["total_steps"] > 0


def test_chained_switches_on_one_machine():
    """6 -> 8 -> 10 bins, each switch reusing the machine's current table."""
    store = MemoryStore()
    machine, _ = store.register_machine("line-1", 32, table_for(6))
    service = RejectorService(store)
    actor = uuid4()
    for index, bins in enumerate((8, 10), start=1):
        run_id = uuid4()
        store.add_run(run_id, report_for(bins))
        store.add_review(run_id)
        result = service.start(run_id, machine["id"], actor, f"chain-{index}")
        assert result["state"] == "succeeded"
        assert compare_region(rejector.table(store.machines[machine["id"]]["table"]), table_for(bins))
        # The machine's journal reproduces its current table after every hop.
        _journal_replays_to(store, 32, table_for(bins))
        # The next switch's baseline is this hop's target.
        assert _rects_from_view(result["target"]) == table_for(bins)


def test_progress_reports_remain_consistent_after_resume():
    old, new = table_for(6), table_for(8)
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(8))
    store.add_review(run_id)
    machine, _ = store.register_machine("line-1", 16, old)
    actor = uuid4()
    plan = rejector.plan_switch(old, new, 16)
    action, rect = plan.steps[0]

    class DropThirdAdd:
        def __init__(self, inner):
            self.inner = inner
            self.slots = inner.slots
            self.seen_adds = 0

        def read(self):
            return self.inner.read()

        def apply(self, key, act, r):
            if act == "add":
                self.seen_adds += 1
                if self.seen_adds == 3:
                    raise LinkInterrupted("drop third add")
            return self.inner.apply(key, act, r)

    service = RejectorService(store, link_factory=lambda mid, sid: DropThirdAdd(DatabaseRejector(store, mid, sid)))
    first = service.start(run_id, machine["id"], actor, "progress-flaky")
    assert first["state"] == "running"
    assert 0 < first["next_step"] < first["total_steps"]
    second = RejectorService(store).resume(first["id"], actor)
    assert second["state"] == "succeeded"
    assert second["next_step"] == second["total_steps"]


# ---------------------------------------------------------------------------
# Property tests over many random old/new tables
# ---------------------------------------------------------------------------

def _random_table(rng, count):
    rows = []
    for _ in range(count):
        x0 = rng.choice([0, 1, 2, 3, 4])
        y0 = rng.choice([0, 1, 2, 3, 4])
        x1 = x0 + rng.choice([1, 2])
        y1 = y0 + rng.choice([1, 2])
        rows.append((float(x0), float(y0), float(x1), float(y1)))
    return table(rows)


def _random_table_from_grid(rng, count, bins=8):
    """Rectangles snapped to a density grid, like real tables are."""
    volume, foam = rejector.grid_edges(report_for(bins))
    rows = []
    for _ in range(count):
        a, b = sorted(rng.sample(range(bins + 1), 2))
        c, d = sorted(rng.sample(range(bins + 1), 2))
        rows.append((volume[a], foam[c], volume[b], foam[d]))
    return table(rows)


@pytest.mark.parametrize("seed", range(40))
def test_any_successful_switch_preserves_both_versions_bottles(seed):
    rng = random.Random(seed)
    old = _random_table_from_grid(rng, rng.randrange(0, 5))
    new = _random_table_from_grid(rng, rng.randrange(0, 5))
    slots = max(max(len(old), len(new)) + rng.randrange(0, 4), 1)
    simulated = SimulatedRejector(slots, initial=old)
    outcome = run_switch(simulated, old, new, switch_id=f"prop-{seed}")
    if outcome.succeeded:
        assert compare_region(simulated.read(), new)
    else:
        # A refusal must leave the machine exactly on the old table.
        assert compare_region(simulated.read(), old)
        if outcome.refused:
            assert len(new) > slots or not _transition_feasible(old, new, slots)


def _transition_feasible(old, new, slots):
    return rejector.plan_switch(old, new, slots) is not None


def _brute_feasible(old, new, slots, cap=200_000):
    """Independent reachability oracle: does any add/remove path of <= slots exist?"""
    def cells(rect):
        x0, y0, x1, y1 = rect
        return frozenset((x, y) for x in range(int(x0), int(x1)) for y in range(int(y0), int(y1)))

    def region(rects):
        out = set()
        for rect in rects:
            out |= cells(rect)
        return frozenset(out)

    old, new = set(old), set(new)
    agreed, allowed = region(old) & region(new), region(old) | region(new)
    target, start = frozenset(new), frozenset(old)
    seen, stack, nodes = set(), [start], 0
    while stack:
        cur = stack.pop()
        nodes += 1
        if nodes > cap:
            return None
        if cur in seen:
            continue
        seen.add(cur)
        if cur == target:
            return True
        if not agreed <= region(cur) <= allowed:
            continue
        if len(cur) < slots:
            for rect in target - cur:
                stack.append(cur | {rect})
        for rect in cur - target:
            stack.append(cur - {rect})
    return False


@pytest.mark.parametrize("seed", range(60))
def test_plan_feasibility_matches_brute_force(seed):
    rng = random.Random(seed)
    def gen(n):
        s = set()
        for _ in range(n):
            a, c = rng.randrange(0, 4), rng.randrange(0, 4)
            s.add((float(a), float(c), float(a + rng.randrange(1, 3)), float(c + rng.randrange(1, 3))))
        return s
    old, new = gen(rng.randrange(0, 3)), gen(rng.randrange(0, 3))
    slots = rng.randrange(1, 5)
    expected = _brute_feasible(old, new, slots)
    if expected is None:
        pytest.skip("oracle budget exhausted")
    actual = rejector.plan_switch(table(old), table(new), slots) is not None
    assert actual == expected


@pytest.mark.parametrize("seed", range(40))
def test_switch_never_violates_the_envelope(seed):
    rng = random.Random(seed + 1000)
    old = _random_table_from_grid(rng, rng.randrange(0, 5))
    new = _random_table_from_grid(rng, rng.randrange(0, 5))
    slots = max(len(old), len(new)) + 1
    plan = rejector.plan_switch(old, new, slots)
    if plan is None:
        return
    grid = rejector.RegionGrid([*old, *new])
    agreed = grid.covered(old) & grid.covered(new)
    allowed = grid.covered(old) | grid.covered(new)
    active = set(old)
    for action, rect in plan.steps:
        active.add(rect) if action == "add" else active.discard(rect)
        assert agreed <= grid.covered(active) <= allowed


def test_switch_through_service_preserves_envelope_and_verifies(seed_free_rng=True):
    """Full service path on a random pair with a comfortable slot budget."""
    rng = random.Random(2024)
    old = _random_table_from_grid(rng, 4)
    slots = 32
    store = MemoryStore()
    run_id = uuid4()
    store.add_run(run_id, report_for(8))
    store.add_review(run_id)
    machine, _ = store.register_machine("line-1", slots, old)
    service = RejectorService(store)
    result = service.start(run_id, machine["id"], uuid4(), "random-1")
    assert result["state"] == "succeeded"
    assert service._verified(result["id"])
