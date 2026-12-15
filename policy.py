"""Apply a review budget to one inspection night."""
import pandas as pd
from schema import ID, TARGET
LIMIT = 5
def rank(batch, cutoff):
 flagged = batch.loc[batch["risk"] >= cutoff]
 return flagged.sort_values(["risk", ID], ascending=[False, True]).head(LIMIT)
def report(frame, cutoff):
 parts = [rank(night, cutoff) for _, night in frame.groupby("date")]
 queue = pd.concat(parts)
 hits = int(queue[TARGET].sum())
 total = int(frame[TARGET].sum())
 false_alerts = len(queue) - hits
 missed = total - hits
 return {
 "reviews": len(queue), "confirmed": hits, "missed": missed,
 "false_alerts": false_alerts,
 "precision": hits / len(queue) if len(queue) else 0.0,
 "recall": hits / total if total else 0.0,
 "cost": 4 * missed + false_alerts,
 "max_reviews_per_night": int(queue.groupby("date").size().max())
 if len(queue) else 0,
 }
