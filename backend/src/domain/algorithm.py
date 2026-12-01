"""Calibrate a holdout-tested histogram density in physical filling units."""
import numpy as np

from src.domain.numeric import matrix, number


CHANNELS = ("volume_delta_ml", "foam_clearance_s")
PSEUDOCOUNT = 0.5


def reference_grid(history, width):
    limits = np.quantile(history, [0.01, 0.99], axis=0).T
    if np.any(np.ptp(limits, axis=1) < 1e-8):
        raise ValueError("Reference volume and clearance time must both have measurable variation.")
    counts, volume, foam = np.histogram2d(history[:, 0], history[:, 1], bins=width, range=limits.tolist())
    areas = np.diff(volume)[:, None] * np.diff(foam)[None, :]
    regularized = counts + PSEUDOCOUNT
    densities = regularized / (regularized.sum() * areas)
    return counts.astype(int), densities, (volume, foam)


def evaluate(rows, params):
    readings = matrix(rows, CHANNELS)
    holdout = np.arange(len(rows)) % 5 == 0
    counts, density, edges = reference_grid(readings[~holdout], params.bins)
    challenge = readings[holdout]
    lower = np.array([axis[0] for axis in edges])
    upper = np.array([axis[-1] for axis in edges])
    inside = ((challenge >= lower) & (challenge <= upper)).all(axis=1)
    indices = np.column_stack([
        np.clip(np.searchsorted(axis, challenge[:, col], side="right") - 1, 0, len(axis) - 2)
        for col, axis in enumerate(edges)
    ])
    occupied = counts[counts > 0]
    rare_count_cutoff = int(max(1, np.quantile(occupied, 0.2)))
    records = []
    for row_index, (volume, foam), in_range in zip(np.flatnonzero(holdout), indices, inside):
        cell_support = int(counts[volume, foam]) if in_range else 0
        records.append({
            "id": rows[row_index]["id"],
            "filling_log_density": number(np.log(density[volume, foam])) if in_range else None,
            "volume_bin": int(volume + 1) if in_range else None,
            "foam_bin": int(foam + 1) if in_range else None,
            "historical_cell_support": cell_support,
            "review": bool(not in_range or cell_support <= rare_count_cutoff),
        })

    return {
        "metrics": {
            "holdout_inside_grid": number(inside.mean()),
            "holdout_review_fraction": number(np.mean([row["review"] for row in records])),
            "occupied_cells": int(np.count_nonzero(counts)),
        },
        "diagnostics": {
            "volume_edges_ml": list(map(number, edges[0])),
            "clearance_edges_s": list(map(number, edges[1])),
            "grid_density_matrix": [[number(value) for value in volume_band] for volume_band in density],
            "training_cell_supports": [[int(value) for value in volume_band] for volume_band in counts],
            "density_unit": "inverse milliliters times inverse seconds",
            "pseudocount": PSEUDOCOUNT,
            "rare_cell_support_cutoff": rare_count_cutoff,
        },
        "records": records,
    }
