"""Validate the same input contract for form and CSV submissions."""

import pandas as pd

from schema import CATEGORY, FEATURES, ID, NUMERIC


def validate(frame):
    required = [ID, *FEATURES]

    missing = [
        column for column in required
        if column not in frame
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    if not 1 <= len(frame) <= 5000:
        raise ValueError("Provide between 1 and 5,000 rows.")

    clean = frame[required].copy()

    ids = clean[ID].astype("string").str.strip()

    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{ID} must be present and unique.")

    clean[ID] = ids

    for column, (_, lower, upper, _) in NUMERIC.items():
        values = pd.to_numeric(clean[column], errors="coerce")

        if not values.between(lower, upper).all():
            raise ValueError(
                f"{column} must be between {lower} and {upper}."
            )

        if column != "power_w" and not values.mod(1).eq(0).all():
            raise ValueError(
                f"{column} must contain whole numbers."
            )

        clean[column] = values

    for column, choices in CATEGORY.items():
        if not clean[column].isin(choices).all():
            raise ValueError(
                f"Use these values for {column}: {', '.join(choices)}."
            )

    return clean


def score(frame, model):
    clean = validate(frame)

    return clean.assign(
        risk=model.predict_proba(clean[FEATURES])[:, 1]
    )