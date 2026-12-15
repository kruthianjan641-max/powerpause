import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset import partitions
from policy import report
from schema import CATEGORY, FEATURES, NUMERIC, TARGET


def pipeline(estimator):
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), list(NUMERIC)),
        (
            "category",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            list(CATEGORY)
        ),
    ])

    return make_pipeline(encoder, estimator)


def with_scores(frame, model):
    return frame.assign(
        risk=model.predict_proba(frame[FEATURES])[:, 1]
    )
def main():
    train, valid, test = partitions()

    candidates = {
        "Prior baseline": DummyClassifier(strategy="prior"),

        "Logistic regression": LogisticRegression(max_iter=1000),

        "Random forest": RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=12,
            random_state=42
        ),

        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=120,
            min_samples_leaf=20,
            random_state=42
        ),
    }

    models, comparison = {}, {}

    for name, estimator in candidates.items():
        model = pipeline(estimator).fit(
            train[FEATURES],
            train[TARGET]
        )

        scores = with_scores(valid, model)["risk"]

        comparison[name] = float(
            average_precision_score(valid[TARGET], scores)
        )

        models[name] = model

    winner = max(comparison, key=comparison.get)

    model = models[winner]
   

    # Select cutoff using the validation period and the actual night cap.
    validation = with_scores(valid, model)

    policies = [
        {"cutoff": float(t), **report(validation, t)}
        for t in np.linspace(0, 1, 21)
    ]

    chosen = min(
        policies,
        key=lambda row: (row["cost"], row["reviews"])
    )

    cutoff = chosen["cutoff"]

    holdout = with_scores(test, model)

    metrics = {
        "model": winner,
        "cutoff": cutoff,
        "validation_ap": comparison,
        "test_ap": float(
            average_precision_score(test[TARGET], holdout.risk)
        ),
        "test_roc_auc": float(
            roc_auc_score(test[TARGET], holdout.risk)
        ),
        "test_positive_share": float(test[TARGET].mean()),
        "test_nights": int(test.date.nunique()),
        "selected_policy": report(holdout, cutoff),
        "fixed_0_50_policy": report(holdout, .50),
    }

    Path("artifacts").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    joblib.dump(model, "artifacts/model.joblib")

    Path("artifacts/metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    pd.DataFrame(policies).to_csv(
        "reports/validation_cutoffs.csv",
        index=False
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()