"""Rejector machine state and a simulated machine for acceptance.

A rejector exposes two things over its link: the table it is currently
blocking (readback) and an ``apply`` operation that adds or removes exactly one
rectangle.  ``apply`` is idempotent by an operation key: replaying a key the
machine already recorded is a no-op.  That is what lets a retried or resumed
switch continue without adding or removing anything twice.

``MachineCore`` is the pure state machine behind that contract.
``SimulatedRejector`` implements the same contract in memory and can inject the
two interruptions a link can produce: a step lost before the machine records
it, and a step recorded after which the acknowledgement is lost.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

from src.domain.rejector import Rect, rectangle, table


class MachineError(RuntimeError):
    """Base class for rejector machine failures."""


class MachineRejected(MachineError):
    """The machine refused an operation, for example because all slots are used."""


class MachineDesync(MachineError):
    """The receipt journal or readback is internally inconsistent."""


class LinkInterrupted(ConnectionError):
    """The link dropped; the step's outcome is unknown until readback."""


class RejectorLink(Protocol):
    """What the switch driver needs from any rejector, real or simulated."""

    slots: int

    def read(self) -> tuple[Rect, ...]:
        """The table the machine reports blocking right now."""

    def apply(self, key: str, action: str, rect: Rect) -> tuple[tuple[Rect, ...], bool]:
        """Apply one step.  Returns ``(table, already_recorded)``."""


@dataclass(frozen=True)
class MachineOp:
    key: str
    action: str
    rectangle: Rect


class MachineCore:
    """Pure replay of a receipt journal against a fixed number of slots."""

    def __init__(self, slots: int, received: Iterable[MachineOp] = ()):
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            raise MachineRejected("The rejector must expose at least one slot.")
        self.slots = slots
        self._ops: list[MachineOp] = []
        self._keys: dict[str, MachineOp] = {}
        self._rectangles: list[Rect] = []
        for op in received:
            self._replay(op)

    def _replay(self, op: MachineOp) -> None:
        rectangle(op.rectangle)
        existing = self._keys.get(op.key)
        if existing is not None:
            if existing != op:
                raise MachineDesync("The receipt journal reuses an operation key for a different step.")
            return
        if op.action == "add":
            if op.rectangle in self._rectangles:
                raise MachineDesync("The receipt journal adds a rectangle that is already blocked.")
            self._rectangles.append(op.rectangle)
        elif op.action == "remove":
            if op.rectangle not in self._rectangles:
                raise MachineDesync("The receipt journal removes a rectangle that is not blocked.")
            self._rectangles.remove(op.rectangle)
        else:
            raise MachineDesync("The receipt journal contains an unknown action.")
        self._keys[op.key] = op
        self._ops.append(op)

    def install(self, rectangles: Sequence[Rect]) -> None:
        """Set a pre-existing table that has no journal entry (legacy configuration)."""
        installed = table(rectangles)
        if len(installed) > self.slots:
            raise MachineRejected("slot_limit")
        self._rectangles = list(installed)

    def table(self) -> tuple[Rect, ...]:
        return tuple(sorted(self._rectangles))

    def received(self, key: str) -> MachineOp | None:
        return self._keys.get(key)

    def journal(self) -> tuple[MachineOp, ...]:
        return tuple(self._ops)

    def validate(self, action: str, rect: Rect) -> None:
        if action == "add":
            if rect in self._rectangles:
                raise MachineRejected("already_blocked")
            if len(self._rectangles) >= self.slots:
                raise MachineRejected("slot_limit")
        elif action == "remove":
            if rect not in self._rectangles:
                raise MachineRejected("not_blocked")
        else:
            raise MachineRejected("unknown_action")

    def apply(self, key: str, action: str, rect: Rect) -> tuple[tuple[Rect, ...], bool]:
        rect = rectangle(rect)
        existing = self._keys.get(key)
        if existing is not None:
            if existing.action != action or existing.rectangle != rect:
                raise MachineRejected("operation_key_conflict")
            return self.table(), True
        self.validate(action, rect)
        op = MachineOp(key=key, action=action, rectangle=rect)
        self._keys[key] = op
        self._ops.append(op)
        if action == "add":
            self._rectangles.append(rect)
        else:
            self._rectangles.remove(rect)
        return self.table(), False


class SimulatedRejector:
    """In-memory rejector with injectable link faults, for acceptance tests."""

    def __init__(self, slots: int, initial: Sequence[Rect] = (), machine_id: str = "line-1"):
        self.machine_id = machine_id
        self._core = MachineCore(slots)
        self._core.install(initial)
        self.fail_before: set[str] = set()
        self.fail_after: set[str] = set()
        self.calls: list[tuple[str, str, Rect]] = []

    @property
    def slots(self) -> int:
        return self._core.slots

    def read(self) -> tuple[Rect, ...]:
        return self._core.table()

    def apply(self, key: str, action: str, rect: Rect) -> tuple[tuple[Rect, ...], bool]:
        self.calls.append((key, action, rect))
        if key in self.fail_before:
            self.fail_before.discard(key)
            raise LinkInterrupted("Simulated link failure before the machine received the step.")
        observed, already = self._core.apply(key, action, rect)
        if key in self.fail_after:
            self.fail_after.discard(key)
            raise LinkInterrupted("Simulated link failure after the machine received the step.")
        return observed, already

    def journal(self) -> tuple[MachineOp, ...]:
        return self._core.journal()


def switch_key(switch_id: str, action: str, rect: Rect) -> str:
    """Deterministic operation key for one rectangle within one switch.

    A switch adds each target rectangle at most once and removes each non-target
    baseline rectangle at most once, so ``(switch, action, rectangle)`` is unique
    for the lifetime of the switch.  Reusing the key after an interruption is
    therefore exactly the idempotent replay the machine expects.
    """
    from src.domain.rejector import rectangle_key

    return f"{switch_id}:{action}:{rectangle_key(rect)}"
