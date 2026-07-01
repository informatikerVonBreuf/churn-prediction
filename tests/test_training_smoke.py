from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn_model.training import train_from_dataframe  # noqa: E402


def make_synthetic_churn_data(rows: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    age = rng.integers(20, 75, rows)
    products = rng.choice([1, 2, 3, 4], rows, p=[0.45, 0.35, 0.15, 0.05])
    active = rng.binomial(1, 0.55, rows)
    geography = rng.choice(["France", "Germany", "Spain"], rows)
    balance = rng.normal(65000, 30000, rows).clip(min=0)

    churn_signal = (
        -2.4
        + 0.035 * (age - 40)
        + 0.8 * (products == 1)
        + 0.7 * (active == 0)
        + 0.45 * (geography == "Germany")
        + 0.000004 * balance
    )
    churn_probability = 1 / (1 + np.exp(-churn_signal))
    exited = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "RowNumber": np.arange(rows),
            "CustomerId": 10_000_000 + np.arange(rows),
            "Surname": [f"Client{i}" for i in range(rows)],
            "CreditScore": rng.integers(350, 850, rows),
            "Geography": geography,
            "Gender": rng.choice(["Female", "Male"], rows),
            "Age": age,
            "Tenure": rng.integers(0, 11, rows),
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": rng.binomial(1, 0.7, rows),
            "IsActiveMember": active,
            "EstimatedSalary": rng.normal(100000, 45000, rows).clip(min=0),
            "Exited": exited,
        }
    )


def test_training_pipeline_smoke() -> None:
    data = make_synthetic_churn_data()
    artifact, metrics = train_from_dataframe(
        data,
        include_xgboost=False,
        include_slow=False,
        quick=True,
        cv_splits=3,
        n_jobs=1,
    )

    assert artifact["model_name"]
    assert 0 <= artifact["threshold"] <= 1
    assert metrics["holdout_threshold"]["pr_auc"] >= 0
    assert set(artifact["feature_columns"]) == {
        "CreditScore",
        "Geography",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    }

