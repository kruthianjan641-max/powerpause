"""Shared inputs for one device at the nightly inspection cutoff."""
ID = "device_id"
TARGET = "unnecessary_run"
NUMERIC = {
    "power_w": ("Average watts in the last 15 minutes", 0, 3000, 450),
    "active_minutes": ("Active minutes in the last hour", 0, 60, 55),
    "minutes_since_close": ("Minutes since scheduled closing", 0, 180, 60),
}
CATEGORY = {
    "equipment": ["Lighting", "AC", "Projector", "Exhaust"],
    "approved_use": ["No", "Yes"],
}
FEATURES = [*NUMERIC, *CATEGORY]