"""Drive a rejector table switch: add/remove one rectangle at a time, safely.

The driver is independent of storage.  It talks to a ``RejectorLink`` and only
needs the original (old) table, the new table, and the link's slot count.

Rules enforced here:

* A switch starts only if a complete sequence from the machine's *actual*
  current table to the target exists within the slot limit; otherwise nothing
  is sent and the old table stays.
* Every intermediate blocked region lies inside the old/new envelope, so bottles
  blocked by both versions stay blocked and bottles blocked by neither stay out.
* Steps are addressed by a key derived from the switch, action, and rectangle.
  The machine dedupes keys, so retrying or resuming never applies a step twice.
* An interrupted link leaves the switch resumable: the caller re-reads the
  machine and continues from what it actually blocks.
* When finished, the machine is read back and must block exactly the new
  version's region.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.domain import rejector
from src.domain.machine import (
    LinkInterrupted, MachineError, RejectorLink, switch_key,
)
from src.domain.rejector import Rect


@dataclass
class Applied:
    index: int
    action: str
    rectangle: Rect
    already_received: bool


@dataclass
class SwitchOutcome:
    state: str
    table: tuple[Rect, ...]
    applied: list[Applied] = field(default_factory=list)
    failure: str | None = None
    refused: bool = False

    @property
    def succeeded(self) -> bool:
        return self.state == "succeeded"

    @property
    def resumable(self) -> bool:
        return self.state == "interrupted"


def _envelope_holds(baseline, target, table) -> bool:
    grid = rejector.RegionGrid([*baseline, *target, *table])
    agreed = grid.covered(baseline) & grid.covered(target)
    allowed = grid.covered(baseline) | grid.covered(target)
    return rejector.within_envelope(grid, agreed, allowed, table)


def run_switch(
    link: RejectorLink,
    baseline,
    target,
    *,
    switch_id: str,
    state_limit: int = rejector.PLAN_STATE_LIMIT,
) -> SwitchOutcome:
    """Execute or resume one switch.  Never raises for link or machine refusals."""
    baseline = rejector.table(baseline)
    target = rejector.table(target)
    slots = link.slots
    applied: list[Applied] = []

    try:
        current = rejector.table(link.read())
    except MachineError as error:
        return SwitchOutcome("failed", (), applied, f"Rejector readback failed: {error}")
    except rejector.RejectorError as error:
        return SwitchOutcome("failed", (), applied, f"Rejector readback was malformed: {error}")

    if not _envelope_holds(baseline, target, current):
        return SwitchOutcome(
            "failed", current, applied,
            "The machine's table is outside the old/new envelope; the switch cannot resume safely.",
        )

    def already_at_target():
        return rejector.compare_region(current, target)

    if already_at_target():
        if len(target) > slots:
            return SwitchOutcome("failed", current, applied, "The new table needs more slots than the machine has.")
        return SwitchOutcome("succeeded", current, applied)

    plan = rejector.plan_switch(current, target, slots, baseline=baseline, state_limit=state_limit)
    if plan is None:
        # At the very start this means "keep the old table"; mid-switch it means
        # the machine's actual state no longer has a safe completion.
        refused = rejector.compare_region(current, baseline)
        return SwitchOutcome(
            "failed", current, applied,
            "No complete switch fits the slots and keeps both versions' bottles in place."
            if refused else
            "The machine's current table has no complete remaining switch.",
            refused=refused,
        )

    for index, (action, rect) in enumerate(plan.steps, 1):
        key = switch_key(switch_id, action, rect)
        try:
            observed_raw, already_received = link.apply(key, action, rect)
            observed = rejector.table(observed_raw)
        except LinkInterrupted as error:
            return SwitchOutcome("interrupted", current, applied,
                                 f"Link interrupted at step {index}: {error}")
        except MachineError as error:
            return SwitchOutcome("failed", current, applied, f"Rejector refused step {index}: {error}")
        except rejector.RejectorError as error:
            return SwitchOutcome("failed", current, applied,
                                 f"Rejector readback after step {index} was malformed: {error}")
        if not _envelope_holds(baseline, target, observed):
            return SwitchOutcome(
                "failed", observed, applied,
                f"Readback after step {index} left the old/new envelope.",
            )
        current = observed
        applied.append(Applied(index, action, rect, already_received))

    try:
        final = rejector.table(link.read())
    except MachineError as error:
        return SwitchOutcome("failed", current, applied, f"Rejector readback failed: {error}")
    if not rejector.compare_region(final, target):
        return SwitchOutcome("failed", final, applied,
                             "The rejector readback does not match the new version.")
    return SwitchOutcome("succeeded", final, applied)
