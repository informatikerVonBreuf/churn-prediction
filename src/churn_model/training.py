from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    make_scorer,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .config import (
    DEFAULT_CV_SPLITS,
    DEFAULT_TARGET_PRECISION,
    DEFAULT_TEST_SIZE,
    ID_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
)

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None


SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": make_scorer(f1_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "bal_acc": make_scorer(balanced_accuracy_score),
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"CSV introuvable: {data_path}")
    return pd.read_csv(data_path)


def split_features_target(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    if target not in df.columns:
        raise ValueError(f"Colonne cible manquante: {target}")

    data = df.copy()
    y = data[target].astype(int)
    unexpected_target_values = set(y.dropna().unique()) - {0, 1}
    if unexpected_target_values:
        raise ValueError(
            f"La cible {target} doit contenir uniquement 0/1, valeurs trouvees: "
            f"{sorted(unexpected_target_values)}"
        )

    drop_cols = [col for col in ID_COLUMNS if col in data.columns]
    X = data.drop(columns=[target] + drop_cols)

    if X.empty:
        raise ValueError("Aucune colonne explicative disponible apres nettoyage.")

    cat_cols = [
        col
        for col in X.columns
        if pd.api.types.is_object_dtype(X[col])
        or pd.api.types.is_string_dtype(X[col])
        or isinstance(X[col].dtype, pd.CategoricalDtype)
    ]
    num_cols = [col for col in X.columns if col not in cat_cols]
    return X, y, cat_cols, num_cols


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(("cat", make_one_hot_encoder(), cat_cols))
    if not transformers:
        raise ValueError("Impossible de construire un preprocessor sans colonnes.")

    return ColumnTransformer(transformers=transformers, sparse_threshold=0.0)


def compute_scale_pos_weight(y: pd.Series) -> float:
    counts = y.value_counts()
    neg = int(counts.get(0, 0))
    pos = int(counts.get(1, 0))
    if pos == 0:
        raise ValueError("La classe positive churn est absente du train.")
    return neg / pos


def build_models(
    preprocess: ColumnTransformer,
    y_train: pd.Series,
    *,
    include_xgboost: bool = True,
    include_slow: bool = False,
    quick: bool = False,
    n_jobs: int = -1,
) -> dict[str, Pipeline]:
    scale_pos_weight = compute_scale_pos_weight(y_train)
    tree_estimators = 120 if quick else 600
    extra_estimators = 160 if quick else 800
    xgb_estimators = 250 if quick else 1200

    models: dict[str, Pipeline] = {
        "LogReg_balanced": Pipeline(
            [
                ("prep", preprocess),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "RandomForest_bal_sub": Pipeline(
            [
                ("prep", preprocess),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=tree_estimators,
                        class_weight="balanced_subsample",
                        min_samples_leaf=10,
                        random_state=RANDOM_STATE,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        ),
        "ExtraTrees_bal": Pipeline(
            [
                ("prep", preprocess),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=extra_estimators,
                        class_weight="balanced",
                        min_samples_leaf=10,
                        random_state=RANDOM_STATE,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        ),
        "GradBoost": Pipeline(
            [
                ("prep", preprocess),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]
        ),
    }

    if include_slow:
        models["SVC_RBF_balanced"] = Pipeline(
            [
                ("prep", preprocess),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        models["KNN"] = Pipeline(
            [
                ("prep", preprocess),
                ("clf", KNeighborsClassifier(n_neighbors=25)),
            ]
        )

    if include_xgboost and XGBClassifier is not None:
        models["XGBoost_weighted"] = Pipeline(
            [
                ("prep", preprocess),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=xgb_estimators,
                        learning_rate=0.03,
                        max_depth=4,
                        min_child_weight=5,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=1.0,
                        reg_alpha=0.0,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="aucpr",
                        random_state=RANDOM_STATE,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )

    return models


def make_cv(y: pd.Series, requested_splits: int = DEFAULT_CV_SPLITS) -> StratifiedKFold:
    min_class_count = int(y.value_counts().min())
    if min_class_count < 2:
        raise ValueError(
            "Chaque classe doit contenir au moins 2 exemples pour la validation croisee."
        )
    n_splits = min(requested_splits, min_class_count)
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def evaluate_cv(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    *,
    n_jobs: int = -1,
) -> pd.DataFrame:
    rows = []

    dummy = Pipeline(
        [
            ("prep", models[next(iter(models))].named_steps["prep"]),
            ("clf", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
        ]
    )
    all_models = {"Dummy_most_frequent": dummy, **models}

    for name, model in all_models.items():
        result = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=n_jobs,
            error_score="raise",
        )
        row: dict[str, Any] = {"model": name}
        for metric in SCORING:
            scores = result[f"test_{metric}"]
            row[metric] = float(np.mean(scores))
            row[f"{metric}_std"] = float(np.std(scores))
        rows.append(row)

    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)


def choose_threshold(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    *,
    target_precision: float = DEFAULT_TARGET_PRECISION,
    n_jobs: int = -1,
) -> dict[str, float]:
    proba_oof = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_train, proba_oof)
    candidate_idx = np.where(precision[:-1] >= target_precision)[0]

    if len(candidate_idx) == 0:
        return {
            "threshold": 0.5,
            "oof_precision": float(precision[:-1].max()),
            "oof_recall": float(recall[:-1][np.argmax(precision[:-1])]),
            "target_precision": float(target_precision),
            "target_reached": 0.0,
        }

    chosen_idx = int(candidate_idx[np.argmax(recall[candidate_idx])])
    return {
        "threshold": float(thresholds[chosen_idx]),
        "oof_precision": float(precision[chosen_idx]),
        "oof_recall": float(recall[chosen_idx]),
        "target_precision": float(target_precision),
        "target_reached": 1.0,
    }


def evaluate_holdout(
    y_true: pd.Series,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0,
        ),
    }


def compute_permutation_importance(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    n_jobs: int = -1,
) -> list[dict[str, float | str]]:
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )
    importance = (
        pd.Series(result.importances_mean, index=X_test.columns)
        .sort_values(ascending=False)
        .head(15)
    )
    return [
        {"feature": str(feature), "importance": float(value)}
        for feature, value in importance.items()
    ]


def train_from_dataframe(
    df: pd.DataFrame,
    *,
    target_precision: float = DEFAULT_TARGET_PRECISION,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_splits: int = DEFAULT_CV_SPLITS,
    include_xgboost: bool = True,
    include_slow: bool = False,
    quick: bool = False,
    compute_importance: bool = False,
    n_jobs: int = -1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    X, y, cat_cols, num_cols = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    cv = make_cv(y_train, cv_splits)
    preprocess = build_preprocessor(num_cols, cat_cols)
    models = build_models(
        preprocess,
        y_train,
        include_xgboost=include_xgboost,
        include_slow=include_slow,
        quick=quick,
        n_jobs=n_jobs,
    )

    cv_results = evaluate_cv(models, X_train, y_train, cv, n_jobs=n_jobs)
    best_name = str(cv_results.iloc[0]["model"])
    if best_name == "Dummy_most_frequent":
        best_name = str(cv_results.iloc[1]["model"])
    best_model = models[best_name]
    best_model.fit(X_train, y_train)

    threshold_info = choose_threshold(
        best_model,
        X_train,
        y_train,
        cv,
        target_precision=target_precision,
        n_jobs=n_jobs,
    )
    threshold = float(threshold_info["threshold"])

    y_proba_05 = best_model.predict_proba(X_test)[:, 1]
    holdout_threshold = evaluate_holdout(y_test, y_proba_05, threshold)
    holdout_default = evaluate_holdout(y_test, y_proba_05, 0.5)

    metrics: dict[str, Any] = {
        "model_name": best_name,
        "rows": int(len(df)),
        "features": X.columns.tolist(),
        "categorical_features": cat_cols,
        "numeric_features": num_cols,
        "class_balance": {str(k): int(v) for k, v in y.value_counts().items()},
        "cv_results": cv_results.to_dict(orient="records"),
        "threshold": threshold_info,
        "holdout_threshold": holdout_threshold,
        "holdout_default_0_5": holdout_default,
    }

    if compute_importance:
        metrics["permutation_importance_top15"] = compute_permutation_importance(
            best_model,
            X_test,
            y_test,
            n_jobs=n_jobs,
        )

    artifact = {
        "model_name": best_name,
        "pipeline": best_model,
        "threshold": threshold,
        "target_precision": float(target_precision),
        "feature_columns": X.columns.tolist(),
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "target": TARGET_COLUMN,
        "random_state": RANDOM_STATE,
    }
    return artifact, metrics


def train_from_csv(
    data_path: str | Path,
    *,
    artifact_path: str | Path,
    metrics_path: str | Path,
    target_precision: float = DEFAULT_TARGET_PRECISION,
    include_xgboost: bool = True,
    include_slow: bool = False,
    quick: bool = False,
    compute_importance: bool = False,
    n_jobs: int = -1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    df = load_dataset(data_path)
    artifact, metrics = train_from_dataframe(
        df,
        target_precision=target_precision,
        include_xgboost=include_xgboost,
        include_slow=include_slow,
        quick=quick,
        compute_importance=compute_importance,
        n_jobs=n_jobs,
    )

    artifact_path = Path(artifact_path)
    metrics_path = Path(metrics_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifact, artifact_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return artifact, metrics
