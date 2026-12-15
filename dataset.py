import pandas as pd

from schema import ID, TARGET


def partitions():
    frame = pd.read_csv(
        "data/history.csv",
        parse_dates=["date"]
    )

    if frame.duplicated(["date", ID]).any() or frame[TARGET].isna().any():
        raise ValueError(
            "Resolve duplicate/date ID pairs or missing labels."
        )

    frame = frame.sort_values(["date", ID])

    dates = frame["date"].drop_duplicates().to_numpy()

    cut_train = dates[int(.60 * len(dates))]
    cut_valid = dates[int(.80 * len(dates))]

    return (
        frame[frame.date < cut_train],
        frame[(frame.date >= cut_train) & (frame.date < cut_valid)],
        frame[frame.date >= cut_valid],
    )