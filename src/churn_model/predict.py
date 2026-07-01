from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .config import DEFAULT_ARTIFACT_PATH, ID_COLUMNS, TARGET_COLUMN


def load_artifact(path: str | Path = DEFAULT_ARTIFACT_PATH) -> dict[str, Any]:
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artefact modele introuvable: {artifact_path}")
    return joblib.load(artifact_path)


def align_features(df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    working = df.copy()

    drop_cols = [col for col in [TARGET_COLUMN, *ID_COLUMNS] if col in working.columns]
    if drop_cols:
        working = working.drop(columns=drop_cols)

    missing = [col for col in feature_columns if col not in working.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes pour la prediction: {missing}")

    return working[feature_columns]


def retention_priority(probability: float, threshold: float) -> str:
    if probability >= max(threshold, 0.70):
        return "haute"
    if probability >= threshold:
        return "moyenne"
    if probability >= 0.35:
        return "surveillance"
    return "faible"


def predict_dataframe(df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    pipeline = artifact["pipeline"]
    threshold = float(artifact.get("threshold", 0.5))
    X = align_features(df, artifact)
    probabilities = pipeline.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    result = df.copy()
    result["churn_probability"] = probabilities
    result["churn_prediction"] = predictions
    result["retention_priority"] = [
        retention_priority(float(probability), threshold)
        for probability in probabilities
    ]
    return result.sort_values("churn_probability", ascending=False)

