"""Translate rare density cells into a rejector rectangle table and switch it safely.

The rejector (剔瓶机) blocks bottles whose sampled condition falls inside any of
its rectangles.  Rectangles are axis-aligned bounds in physical condition space
``(volume_low, foam_low, volume_high, foam_high)``; the machine owns a fixed
number of slots and can only add or remove one rectangle per step.

A table switch keeps bottles flowing.  Every intermediate table must therefore
stay inside the envelope of the two versions:

    blocked(old) ∩ blocked(new)  ⊆  blocked(intermediate)  ⊆  blocked(old) ∪ blocked(new)

In words: a cell blocked by both versions is never let through during the
switch, and a cell blocked by neither version is never blocked.  A switch only
starts when a complete add/remove sequence exists that also respects the slot
limit; otherwise the caller keeps the old table.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from src.domain.algorithm import PSEUDOCOUNT


Rect = tuple[float, float, float, float]
Step = tuple[str, "Rect"]

# Search budget for the switch-plan depth-first search.  Reaching it makes the
# switch look infeasible; refusing a switch is safe, an unsafe switch is not.
PLAN_STATE_LIMIT = 100_000
TILE_TIME_LIMIT = 15.0


class RejectorError(ValueError):
    """The requested table or switch cannot be expressed for the machine."""


def rectangle(values: Sequence[float]) -> Rect:
    try:
        bounds = [float(value) for value in values]
    except (TypeError, ValueError):
        raise RejectorError("Rectangle bounds must be numeric.") from None
    if len(bounds) != 4 or not all(math.isfinite(value) for value in bounds):
        raise RejectorError("A rectangle requires four finite bounds.")
    volume_low, foam_low, volume_high, foam_high = bounds
    if not (volume_low < volume_high and foam_low < foam_high):
        raise RejectorError("Rectangle bounds must increase on both axes.")
    return (volume_low, foam_low, volume_high, foam_high)


def table(values: Iterable[Sequence[float]]) -> tuple[Rect, ...]:
    rectangles = tuple(sorted(rectangle(value) for value in values))
    if len(set(rectangles)) != len(rectangles):
        raise RejectorError("The rejector table lists a rectangle twice.")
    return rectangles


def rectangle_key(rect: Rect) -> str:
    """Stable identity for a rectangle, independent of JSON number formatting."""
    return ":".join(repr(value) for value in rect)


# ---------------------------------------------------------------------------
# Rare cells of an approved density grid
# ---------------------------------------------------------------------------

def support_matrix(report: dict) -> np.ndarray:
    """Return the training-cell support counts behind an approved run.

    New runs publish ``training_cell_supports`` directly.  Older reports only
    carry the regularised density matrix, so the counts are recovered by
    inverting ``(count + PSEUDOCOUNT) / regularised_total / cell_area``.
    """
    diagnostics = report.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise RejectorError("The run has no density diagnostics.")
    published = diagnostics.get("training_cell_supports")
    if isinstance(published, list) and published:
        try:
            counts = np.asarray(published, dtype=float)
        except (TypeError, ValueError):
            raise RejectorError("The run's published cell supports are malformed.") from None
        if counts.ndim != 2 or not np.all(np.isfinite(counts)):
            raise RejectorError("The run's published cell supports are malformed.")
        if np.any(counts < 0) or np.any(counts != np.rint(counts)):
            raise RejectorError("The run's published cell supports are malformed.")
        return counts.astype(int)
    return _reconstruct_supports(report, diagnostics)


def _reconstruct_supports(report: dict, diagnostics: dict) -> np.ndarray:
    edges_volume = diagnostics.get("volume_edges_ml")
    edges_foam = diagnostics.get("clearance_edges_s")
    density = diagnostics.get("grid_density_matrix")
    if not (isinstance(edges_volume, list) and isinstance(edges_foam, list) and isinstance(density, list)):
        raise RejectorError("The run's density grid is incomplete.")
    if len(edges_volume) < 2 or len(edges_foam) < 2:
        raise RejectorError("The run's density grid has no cells.")
    volume_bins = len(edges_volume) - 1
    foam_bins = len(edges_foam) - 1
    if len(density) != volume_bins or any(not isinstance(row, list) or len(row) != foam_bins for row in density):
        raise RejectorError("The density matrix does not match its grid edges.")
    observations = report.get("observations")
    if not isinstance(observations, int) or isinstance(observations, bool) or observations <= 0:
        raise RejectorError("The run does not report its observation count.")
    # The model holds out every fifth row, so at most this many rows were trained on.
    trained = observations - (observations + 4) // 5
    try:
        volume_edges = np.asarray(edges_volume, dtype=float)
        foam_edges = np.asarray(edges_foam, dtype=float)
        values = np.asarray(density, dtype=float)
    except (TypeError, ValueError):
        raise RejectorError("The density grid contains non-numeric values.") from None
    if not (np.all(np.diff(volume_edges) > 0) and np.all(np.diff(foam_edges) > 0)):
        raise RejectorError("The density grid edges must increase.")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise RejectorError("The density grid contains invalid values.")
    cells = volume_bins * foam_bins
    areas = np.diff(volume_edges)[:, None] * np.diff(foam_edges)[None, :]
    # Densities are rounded to six decimals, which scales into counts by total * area.
    tolerance = 1e-6 * (trained + PSEUDOCOUNT * cells + 1) * float(areas.max()) + 1e-6

    matches: list[np.ndarray] = []
    for support_sum in range(0, trained + 1):
        total = support_sum + PSEUDOCOUNT * cells
        raw = values * total * areas - PSEUDOCOUNT
        rounded = np.rint(raw)
        if rounded.min() < 0 or int(rounded.sum()) != support_sum:
            continue
        if float(np.max(np.abs(raw - rounded))) <= tolerance:
            matches.append(rounded.astype(int))
            if len(matches) > 1:
                break
    if not matches:
        raise RejectorError("The density grid does not correspond to whole support counts.")
    if len(matches) > 1:
        raise RejectorError("The density grid is ambiguous about its support counts.")
    return matches[0]


def rare_mask(report: dict) -> np.ndarray:
    """Cells whose historical support does not exceed the approved cutoff.

    Empty cells (support 0) are rarer than any occupied cell and are included;
    this mirrors the per-record ``review`` flag produced by the density model.
    """
    counts = support_matrix(report)
    cutoff = (report.get("diagnostics") or {}).get("rare_cell_support_cutoff")
    if not isinstance(cutoff, int) or isinstance(cutoff, bool) or cutoff < 1:
        raise RejectorError("The run does not report a rare-cell support cutoff.")
    return counts <= cutoff


def grid_edges(report: dict) -> tuple[list[float], list[float]]:
    diagnostics = report.get("diagnostics") or {}
    try:
        volume = [float(value) for value in diagnostics["volume_edges_ml"]]
        foam = [float(value) for value in diagnostics["clearance_edges_s"]]
    except (KeyError, TypeError, ValueError):
        raise RejectorError("The run's density grid edges are missing.") from None
    if len(volume) < 2 or len(foam) < 2:
        raise RejectorError("The run's density grid has no cells.")
    return volume, foam


def _candidate_rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    volume_bins, foam_bins = mask.shape
    prefix = np.zeros((volume_bins + 1, foam_bins + 1), dtype=int)
    prefix[1:, 1:] = np.cumsum(np.cumsum(mask, axis=0), axis=1)
    candidates = []
    for volume_low in range(volume_bins):
        for volume_high in range(volume_low, volume_bins):
            for foam_low in range(foam_bins):
                for foam_high in range(foam_low, foam_bins):
                    area = (volume_high - volume_low + 1) * (foam_high - foam_low + 1)
                    covered = (
                        prefix[volume_high + 1, foam_high + 1]
                        - prefix[volume_low, foam_high + 1]
                        - prefix[volume_high + 1, foam_low]
                        + prefix[volume_low, foam_low]
                    )
                    if covered == area:
                        candidates.append((volume_low, foam_low, volume_high, foam_high))
    candidates.sort()
    return candidates


def cover_mask(mask: np.ndarray, time_limit: float = TILE_TIME_LIMIT) -> list[tuple[int, int, int, int]]:
    """Cover the rare cells with the fewest axis-aligned rectangles.

    Slots may overlap: the machine blocks the union, so two crossing rectangles
    can replace three tiles while still blocking exactly the rare cells.  No
    slot may reach a non-rare cell.  Ties are broken by rectangle order so
    repeats yield the same table.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise RejectorError("The rare-cell mask must be two-dimensional.")
    cells = [(row, col) for row in range(mask.shape[0]) for col in range(mask.shape[1]) if mask[row, col]]
    if not cells:
        return []
    candidates = _candidate_rectangles(mask)
    if not candidates:
        raise RejectorError("The rare cells cannot be covered by rectangles.")

    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    cell_index = {cell: index for index, cell in enumerate(cells)}
    matrix = lil_matrix((len(cells), len(candidates)), dtype=float)
    for column, (volume_low, foam_low, volume_high, foam_high) in enumerate(candidates):
        for volume in range(volume_low, volume_high + 1):
            for foam in range(foam_low, foam_high + 1):
                matrix[cell_index[(volume, foam)], column] = 1.0
    coverage = matrix.tocsr()
    cover = LinearConstraint(coverage, np.ones(len(cells)), np.full(len(cells), np.inf))
    integrality = np.ones(len(candidates))
    bounds = Bounds(0, 1)

    # Phase one: minimise the number of occupied slots.
    fewest = milp(
        c=np.ones(len(candidates)), constraints=[cover], integrality=integrality,
        bounds=bounds, options={"time_limit": time_limit},
    )
    if fewest.status != 0 or fewest.x is None:
        raise RejectorError("The rare cells cannot be covered within the time limit.")
    slots_used = int(round(fewest.fun))

    # Phase two: of the smallest covers, take the canonically first one.
    ranked = milp(
        c=np.arange(len(candidates), dtype=float),
        constraints=[cover, LinearConstraint(np.ones((1, len(candidates))), -np.inf, slots_used)],
        integrality=integrality, bounds=bounds, options={"time_limit": time_limit},
    )
    solution = ranked if ranked.status == 0 and ranked.x is not None else fewest
    chosen = [candidates[index] for index, value in enumerate(solution.x) if value > 0.5]
    chosen.sort()

    union = np.zeros_like(mask)
    for volume_low, foam_low, volume_high, foam_high in chosen:
        union[volume_low:volume_high + 1, foam_low:foam_high + 1] = True
    if not np.array_equal(union, mask):
        raise RejectorError("The rectangle cover does not match the rare cells.")
    return chosen


def rare_cells(report: dict) -> list[tuple[int, int]]:
    """One-based ``(volume_bin, foam_bin)`` coordinates, matching run records."""
    mask = rare_mask(report)
    return [(volume + 1, foam + 1)
            for volume in range(mask.shape[0])
            for foam in range(mask.shape[1])
            if mask[volume, foam]]


def target_table(report: dict) -> tuple[Rect, ...]:
    """Build the machine table that blocks exactly the approved rare cells."""
    mask = rare_mask(report)
    tiles = cover_mask(mask)
    volume_edges, foam_edges = grid_edges(report)
    if len(volume_edges) - 1 != mask.shape[0] or len(foam_edges) - 1 != mask.shape[1]:
        raise RejectorError("The density grid edges do not match the support matrix.")
    rectangles = [
        (volume_edges[volume_low], foam_edges[foam_low],
         volume_edges[volume_high + 1], foam_edges[foam_high + 1])
        for volume_low, foam_low, volume_high, foam_high in tiles
    ]
    return table(rectangles)


# ---------------------------------------------------------------------------
# Blocked-region geometry
# ---------------------------------------------------------------------------

class RegionGrid:
    """Coordinate-compressed cells for comparing arbitrary rectangle tables."""

    def __init__(self, rectangles: Iterable[Rect]):
        rectangles = list(rectangles)
        self.xs = sorted({value for rect in rectangles for value in (rect[0], rect[2])})
        self.ys = sorted({value for rect in rectangles for value in (rect[1], rect[3])})
        self.width = max(0, len(self.xs) - 1)
        self.height = max(0, len(self.ys) - 1)
        self._cache: dict[Rect, frozenset[int]] = {}

    def cells(self, rect: Rect) -> frozenset[int]:
        cached = self._cache.get(rect)
        if cached is not None:
            return cached
        column_low = bisect_left(self.xs, rect[0])
        column_high = bisect_left(self.xs, rect[2]) - 1
        row_low = bisect_left(self.ys, rect[1])
        row_high = bisect_left(self.ys, rect[3]) - 1
        if column_low > column_high or row_low > row_high:
            raise RejectorError("A rectangle has no measurable area on the combined grid.")
        result = frozenset(
            column * self.height + row
            for column in range(column_low, column_high + 1)
            for row in range(row_low, row_high + 1)
        )
        self._cache[rect] = result
        return result

    def covered(self, rectangles: Iterable[Rect]) -> frozenset[int]:
        result: set[int] = set()
        for rect in rectangles:
            result |= self.cells(rect)
        return frozenset(result)


def compare_region(left: Sequence[Rect], right: Sequence[Rect]) -> bool:
    """True when two tables block exactly the same area."""
    left = table(left)
    right = table(right)
    if not left and not right:
        return True
    grid = RegionGrid([*left, *right])
    return grid.covered(left) == grid.covered(right)


def within_envelope(grid: RegionGrid, agreed: frozenset[int], allowed: frozenset[int],
                    active: Iterable[Rect]) -> bool:
    blocked = grid.covered(active)
    return agreed <= blocked <= allowed


# ---------------------------------------------------------------------------
# Switch planning
# ---------------------------------------------------------------------------

class _Budget(Exception):
    pass


@dataclass(frozen=True)
class SwitchPlan:
    steps: tuple[Step, ...]
    baseline: tuple[Rect, ...]
    target: tuple[Rect, ...]


def plan_switch(
    current: Sequence[Rect],
    target: Sequence[Rect],
    slots: int,
    *,
    baseline: Sequence[Rect] | None = None,
    state_limit: int = PLAN_STATE_LIMIT,
) -> SwitchPlan | None:
    """Find a complete add/remove sequence, or ``None`` when none is known to exist.

    ``baseline`` is the table from which the switch started.  On a resumed
    switch ``current`` is the machine's actual readback, while the envelope
    still refers to the original old and new versions.  Each step touches one
    rectangle and the slot limit is enforced at every intermediate table.
    """
    if slots < 1:
        raise RejectorError("The rejector must expose at least one slot.")
    current_table = table(current)
    target_table_set = table(target)
    baseline_table = table(baseline) if baseline is not None else current_table
    if len(target_table_set) > slots:
        return None
    grid = RegionGrid([*baseline_table, *target_table_set, *current_table])
    agreed = grid.covered(baseline_table) & grid.covered(target_table_set)
    allowed = grid.covered(baseline_table) | grid.covered(target_table_set)
    if not within_envelope(grid, agreed, allowed, current_table):
        raise RejectorError("The machine's current table lies outside the switch envelope.")

    target_frozen = frozenset(target_table_set)
    removables = frozenset(current_table) - target_frozen
    blocked = {rect: grid.cells(rect) for rect in set(current_table) | target_frozen}

    def coverage(rectangles: Iterable[Rect]) -> frozenset[int]:
        result: set[int] = set()
        for rect in rectangles:
            result |= blocked[rect]
        return frozenset(result)

    def closure(active: frozenset[Rect]) -> tuple[frozenset[Rect], tuple[Rect, ...]]:
        active_set = set(active)
        removed: list[Rect] = []
        changed = True
        while changed:
            changed = False
            for rect in sorted(active_set & removables):
                if agreed <= coverage(active_set - {rect}):
                    active_set.discard(rect)
                    removed.append(rect)
                    changed = True
                    break
        return frozenset(active_set), tuple(removed)

    memo: dict[frozenset[Rect], tuple[Step, ...] | None] = {}
    explored = 0

    def solve(active: frozenset[Rect]) -> tuple[Step, ...] | None:
        nonlocal explored
        closed, removed = closure(active)
        prefix: tuple[Step, ...] = tuple(("remove", rect) for rect in removed)
        if closed in memo:
            suffix = memo[closed]
            return None if suffix is None else prefix + suffix
        if closed == target_frozen:
            memo[closed] = ()
            return prefix
        if len(closed) >= slots:
            memo[closed] = None
            return None
        explored += 1
        if explored > state_limit:
            raise _Budget
        ranked = []
        for candidate in sorted(target_frozen - closed):
            after, unblocked = closure(closed | {candidate})
            ranked.append((-len(unblocked), candidate))
        ranked.sort()
        for _gain, candidate in ranked:
            # Recurse on the raw state so the removals that this add unlocks are
            # recorded as steps by ``solve`` rather than silently applied.
            suffix = solve(closed | {candidate})
            if suffix is not None:
                memo[closed] = (("add", candidate),) + suffix
                return prefix + memo[closed]
        memo[closed] = None
        return None

    try:
        steps = solve(frozenset(current_table))
    except _Budget:
        return None
    if steps is None:
        return None
    return SwitchPlan(steps=steps, baseline=baseline_table, target=target_table_set)
