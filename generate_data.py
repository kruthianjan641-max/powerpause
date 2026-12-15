"""Generate realistic power-use data and simulated audit outcomes."""

from pathlib import Path
import numpy as np
import pandas as pd

from schema import ID, TARGET, FEATURES

rng = np.random.default_rng(42)

devices = 30
nights = 180
n = devices * nights

equipment = np.resize(
    ["Lighting", "AC", "Projector", "Exhaust"],
    devices
)

kind = np.tile(equipment, nights)

rated = pd.Series(kind).map({
    "Lighting": 260,
    "AC": 1600,
    "Projector": 320,
    "Exhaust": 580,
}).to_numpy()

approved = rng.random(n) < .15
running = rng.random(n) < np.where(approved, .8, .24)

watts = np.where(
    running,
    rated * rng.uniform(.4, 1.25, n),
    rng.uniform(0, 65, n)
)

minutes = np.where(
    running,
    rng.integers(25, 61, n),
    rng.integers(0, 41, n)
)

f = pd.DataFrame({
    "date": np.repeat(
        pd.date_range("2025-01-01", periods=nights),
        devices
    ),
    ID: np.tile(
        [f"EQ-{i:02d}" for i in range(1, devices + 1)],
        nights
    ),
    "power_w": watts.round(1),
    "active_minutes": minutes,
    "minutes_since_close": rng.integers(20, 121, n),
    "equipment": kind,
    "approved_use": np.where(approved, "Yes", "No"),
})

# Simulate a noisy human audit with information beyond the recorded snapshot.