"""Deterministic simulated observations for the documented workflow."""
import numpy as np


def observation(i, rng):
    common_head = i % 3 != 1
    if common_head:
        volume = rng.normal(-0.7, 3.0)
        foam = rng.normal(11.1, 2.2)
    else:
        volume = rng.normal(4.5, 2.2)
        foam = rng.normal(18.1, 3.1)
    if i in (10, 30, 85, 145):
        volume += 9.3
        foam += 8.3
    return {"volume_delta_ml": volume, "foam_clearance_s": foam}


def sample_rows():
    rng = np.random.default_rng(568)
    rows = []
    for i in range(180):
        observation_data = observation(i, rng)
        values = {key: value.item() if isinstance(value, np.generic) else value
                  for key, value in observation_data.items()}
        rows.append({"id": f"bottle-fil-{i + 1:03d}", **values})
    return rows
