from pathlib import Path
import matplotlib.pyplot as plt

from dataset import partitions
from schema import FEATURES, TARGET


train, valid, test = partitions()

print("Rows:", [len(part) for part in (train, valid, test)])
print(train[[*FEATURES, TARGET]].isna().sum())

print("Training positive share:", round(train[TARGET].mean(), 3))

print(
    train.groupby(["equipment", "approved_use"])[TARGET]
    .agg(["size", "mean"])
)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

train.boxplot(
    column="power_w",
    by=TARGET,
    ax=axes[0],
    grid=False
)

train.groupby("equipment")[TARGET].mean().plot.bar(
    ax=axes[1]
)

axes[1].set_ylabel("Share of confirmed unnecessary runs")

fig.suptitle("PowerPause | Training period")
fig.tight_layout()

Path("reports").mkdir(exist_ok=True)

fig.savefig("reports/exploration.png", dpi=140)