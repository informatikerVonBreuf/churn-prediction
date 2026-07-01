from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG_DIR = ROOT / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores.*",
    category=UserWarning,
)

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    make_scorer,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None

sys.path.insert(0, str(ROOT / "src"))

from churn_model.config import ID_COLUMNS, RANDOM_STATE, TARGET_COLUMN  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse statistique et challenge ML du churn Caixa Banco."
    )
    parser.add_argument("--data", default="data/Caixa Banco.csv", help="CSV source.")
    parser.add_argument("--reports-dir", default="reports", help="Dossier rapports.")
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Dossier artefacts modeles.",
    )
    parser.add_argument("--cv", type=int, default=5, help="Nombre de folds CV.")
    parser.add_argument(
        "--target-precision",
        type=float,
        default=0.75,
        help="Precision cible pour choisir un seuil actionnable.",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Desactiver le tuning rapide du Gradient Boosting.",
    )
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallellisme sklearn.")
    return parser.parse_args()


def benjamini_hochberg(pvalues: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvalues, errors="coerce")
    result = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna().sort_values()
    m = len(valid)
    if m == 0:
        return result

    ranks = np.arange(1, m + 1)
    adjusted = valid.to_numpy() * m / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    result.loc[valid.index] = adjusted
    return result


def significance_label(pvalue: float | None) -> str:
    if pvalue is None or pd.isna(pvalue):
        return "NA"
    if pvalue < 0.001:
        return "***"
    if pvalue < 0.01:
        return "**"
    if pvalue < 0.05:
        return "*"
    return "ns"


def cohen_d(group1: pd.Series, group0: pd.Series) -> float:
    a = pd.to_numeric(group1, errors="coerce").dropna().to_numpy()
    b = pd.to_numeric(group0, errors="coerce").dropna().to_numpy()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled = ((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2)
    if pooled <= 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / math.sqrt(pooled))


def cramers_v(table: pd.DataFrame) -> float:
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    phi2 = chi2 / n
    r, k = table.shape
    correction = min(k - 1, r - 1)
    if correction <= 0:
        return np.nan
    return float(math.sqrt(phi2 / correction))


def safe_shapiro(values: pd.Series) -> float:
    cleaned = pd.to_numeric(values, errors="coerce").dropna()
    if len(cleaned) < 3:
        return np.nan
    sample = cleaned.sample(min(len(cleaned), 5000), random_state=RANDOM_STATE)
    return float(stats.shapiro(sample).pvalue)


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    drop_cols = [col for col in ID_COLUMNS if col in df.columns]
    X = df.drop(columns=[TARGET_COLUMN] + drop_cols)
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def infer_columns(X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    low_cardinality = [
        col
        for col in numeric
        if X[col].nunique(dropna=True) <= 12 and col not in categorical
    ]
    categorical_like = sorted(set(categorical + low_cardinality))
    return numeric, categorical, categorical_like


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("num", StandardScaler(), numeric))
    if categorical:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            )
        )
    return ColumnTransformer(transformers, sparse_threshold=0.0)


def describe_dataset(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_distribution": {
            str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().items()
        },
        "target_rate": float(df[TARGET_COLUMN].mean()),
        "columns_list": df.columns.tolist(),
    }


def numeric_tests(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        group0 = X.loc[y == 0, col]
        group1 = X.loc[y == 1, col]

        try:
            ttest = stats.ttest_ind(group1, group0, equal_var=False, nan_policy="omit")
            t_stat, t_p = float(ttest.statistic), float(ttest.pvalue)
        except Exception:
            t_stat, t_p = np.nan, np.nan

        try:
            utest = stats.mannwhitneyu(
                group1.dropna(),
                group0.dropna(),
                alternative="two-sided",
            )
            u_stat, u_p = float(utest.statistic), float(utest.pvalue)
            rank_biserial = 2 * u_stat / (len(group1.dropna()) * len(group0.dropna())) - 1
        except Exception:
            u_stat, u_p, rank_biserial = np.nan, np.nan, np.nan

        try:
            ks = stats.ks_2samp(group1.dropna(), group0.dropna())
            ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        except Exception:
            ks_stat, ks_p = np.nan, np.nan

        try:
            levene = stats.levene(group1.dropna(), group0.dropna(), center="median")
            levene_p = float(levene.pvalue)
        except Exception:
            levene_p = np.nan

        try:
            point_biserial = stats.pointbiserialr(y, X[col])
            pb_corr, pb_p = float(point_biserial.statistic), float(point_biserial.pvalue)
        except Exception:
            pb_corr, pb_p = np.nan, np.nan

        try:
            spearman = stats.spearmanr(X[col], y)
            sp_corr, sp_p = float(spearman.statistic), float(spearman.pvalue)
        except Exception:
            sp_corr, sp_p = np.nan, np.nan

        rows.append(
            {
                "feature": col,
                "n_non_churn": int(group0.notna().sum()),
                "n_churn": int(group1.notna().sum()),
                "mean_non_churn": float(group0.mean()),
                "mean_churn": float(group1.mean()),
                "median_non_churn": float(group0.median()),
                "median_churn": float(group1.median()),
                "std_non_churn": float(group0.std()),
                "std_churn": float(group1.std()),
                "mean_diff_churn_minus_non": float(group1.mean() - group0.mean()),
                "cohen_d": cohen_d(group1, group0),
                "welch_t_stat": t_stat,
                "welch_p": t_p,
                "mannwhitney_u": u_stat,
                "mannwhitney_p": u_p,
                "rank_biserial_churn_vs_non": float(rank_biserial),
                "ks_stat": ks_stat,
                "ks_p": ks_p,
                "levene_p": levene_p,
                "point_biserial_corr": pb_corr,
                "point_biserial_p": pb_p,
                "spearman_corr": sp_corr,
                "spearman_p": sp_p,
                "shapiro_p_non_churn_sample": safe_shapiro(group0),
                "shapiro_p_churn_sample": safe_shapiro(group1),
            }
        )

    result = pd.DataFrame(rows)
    result["q_mannwhitney"] = benjamini_hochberg(result["mannwhitney_p"])
    result["q_welch"] = benjamini_hochberg(result["welch_p"])
    result["significance"] = result["q_mannwhitney"].map(significance_label)
    return result.sort_values(
        ["q_mannwhitney", "cohen_d"],
        ascending=[True, False],
    )


def categorical_tests(
    X: pd.DataFrame,
    y: pd.Series,
    categorical_like: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_rate = float(y.mean())
    summary_rows: list[dict[str, Any]] = []
    level_rows: list[dict[str, Any]] = []

    for col in categorical_like:
        table = pd.crosstab(X[col].astype(str), y)
        for klass in [0, 1]:
            if klass not in table.columns:
                table[klass] = 0
        table = table[[0, 1]]

        chi2, chi2_p, dof, _ = stats.chi2_contingency(table, correction=False)
        fisher_p = np.nan
        fisher_odds = np.nan
        if table.shape == (2, 2):
            try:
                fisher_odds, fisher_p = stats.fisher_exact(table)
            except Exception:
                pass

        summary_rows.append(
            {
                "feature": col,
                "levels": int(table.shape[0]),
                "chi2": float(chi2),
                "chi2_p": float(chi2_p),
                "dof": int(dof),
                "cramers_v": cramers_v(table),
                "fisher_exact_p_if_2x2": float(fisher_p)
                if not pd.isna(fisher_p)
                else np.nan,
                "fisher_odds_if_2x2": float(fisher_odds)
                if not pd.isna(fisher_odds)
                else np.nan,
            }
        )

        for level in table.index:
            churn_count = int(table.loc[level, 1])
            non_count = int(table.loc[level, 0])
            n_level = churn_count + non_count
            rate = churn_count / n_level if n_level else np.nan

            rest_churn = int(y.sum()) - churn_count
            rest_non = int((1 - y).sum()) - non_count
            odds_ratio_vs_rest = ((churn_count + 0.5) / (non_count + 0.5)) / (
                (rest_churn + 0.5) / (rest_non + 0.5)
            )

            level_rows.append(
                {
                    "feature": col,
                    "level": str(level),
                    "n": int(n_level),
                    "churn_count": churn_count,
                    "non_churn_count": non_count,
                    "churn_rate": float(rate),
                    "lift_vs_dataset": float(rate / overall_rate) if overall_rate else np.nan,
                    "risk_diff_vs_dataset": float(rate - overall_rate),
                    "odds_ratio_vs_rest_haldane": float(odds_ratio_vs_rest),
                }
            )

    summary = pd.DataFrame(summary_rows)
    summary["q_chi2"] = benjamini_hochberg(summary["chi2_p"])
    summary["significance"] = summary["q_chi2"].map(significance_label)
    summary = summary.sort_values(["q_chi2", "cramers_v"], ascending=[True, False])

    levels = pd.DataFrame(level_rows).sort_values(
        ["risk_diff_vs_dataset", "n"],
        ascending=[False, False],
    )
    return summary, levels


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    numeric = X.select_dtypes(include=[np.number]).copy()
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    numeric = numeric.fillna(numeric.median(numeric_only=True))
    rows = []
    for col in numeric.columns:
        others = [c for c in numeric.columns if c != col]
        if not others:
            continue
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("reg", LinearRegression()),
            ]
        )
        model.fit(numeric[others], numeric[col])
        r2 = float(model.score(numeric[others], numeric[col]))
        vif = np.inf if r2 >= 0.999999 else 1 / (1 - r2)
        rows.append({"feature": col, "r2_with_other_numeric": r2, "vif": float(vif)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False)


def mutual_information_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("num", "passthrough", numeric))
    if categorical:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            )
        )
    preprocess = ColumnTransformer(transformers, sparse_threshold=0.0)
    Xt = preprocess.fit_transform(X)
    names = preprocess.get_feature_names_out()
    discrete = np.array([name.startswith("cat__") for name in names])
    mi = mutual_info_classif(
        Xt,
        y,
        discrete_features=discrete,
        random_state=RANDOM_STATE,
    )
    return (
        pd.DataFrame({"feature": names, "mutual_information": mi})
        .sort_values("mutual_information", ascending=False)
        .reset_index(drop=True)
    )


def logistic_coefficients(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    preprocess = make_preprocessor(X)
    model = Pipeline(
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
    )
    model.fit(X, y)
    names = model.named_steps["prep"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    result = pd.DataFrame(
        {
            "feature": names,
            "coefficient": coef,
            "odds_ratio_exp_coef": np.exp(coef),
            "abs_coefficient": np.abs(coef),
        }
    )
    return result.sort_values("abs_coefficient", ascending=False)


def model_candidates(X_reference: pd.DataFrame, y_reference: pd.Series) -> dict[str, Pipeline]:
    def pipe(estimator: Any) -> Pipeline:
        return Pipeline([("prep", make_preprocessor(X_reference)), ("clf", estimator)])

    models = {
        "Dummy_most_frequent": pipe(
            DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
        ),
        "LogReg_balanced": pipe(
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
        "RandomForest_balanced": pipe(
            RandomForestClassifier(
                n_estimators=350,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "ExtraTrees_balanced": pipe(
            ExtraTreesClassifier(
                n_estimators=450,
                min_samples_leaf=8,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "GradientBoosting": pipe(
            GradientBoostingClassifier(random_state=RANDOM_STATE)
        ),
        "HistGradientBoosting_balanced": pipe(
            HistGradientBoostingClassifier(
                learning_rate=0.06,
                max_iter=300,
                l2_regularization=0.05,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
    }

    if XGBClassifier is not None:
        neg = int((y_reference == 0).sum())
        pos = int((y_reference == 1).sum())
        scale_pos_weight = neg / pos if pos else 1.0
        models["XGBoost_weighted"] = pipe(
            XGBClassifier(
                n_estimators=700,
                learning_rate=0.035,
                max_depth=3,
                min_child_weight=5,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                reg_alpha=0.0,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        )

    return models

def scoring_dict() -> dict[str, Any]:
    return {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
    }


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def benchmark_models(
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: int,
    target_precision: float,
    skip_tuning: bool,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    models = model_candidates(X_train, y_train)

    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring_dict(),
            n_jobs=n_jobs,
            error_score="raise",
        )
        row = {"model": name}
        for metric in scoring_dict():
            row[f"cv_{metric}_mean"] = float(np.mean(scores[f"test_{metric}"]))
            row[f"cv_{metric}_std"] = float(np.std(scores[f"test_{metric}"]))
        rows.append(row)

    cv_results = pd.DataFrame(rows).sort_values("cv_pr_auc_mean", ascending=False)

    tuned_row = None
    tuned_model = None
    if not skip_tuning:
        tuned_pipeline = Pipeline(
            [
                ("prep", make_preprocessor(X_train)),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]
        )
        param_dist = {
            "clf__n_estimators": [120, 180, 240, 320, 420],
            "clf__learning_rate": [0.025, 0.04, 0.06, 0.08, 0.1],
            "clf__max_depth": [2, 3, 4],
            "clf__min_samples_leaf": [2, 5, 10, 20],
            "clf__subsample": [0.75, 0.85, 0.95, 1.0],
        }
        search = RandomizedSearchCV(
            tuned_pipeline,
            param_distributions=param_dist,
            n_iter=20,
            cv=3,
            scoring="average_precision",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        tuned_model = search.best_estimator_
        tuned_scores = cross_validate(
            tuned_model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring_dict(),
            n_jobs=n_jobs,
            error_score="raise",
        )
        tuned_row = {"model": "GradientBoosting_tuned"}
        for metric in scoring_dict():
            tuned_row[f"cv_{metric}_mean"] = float(np.mean(tuned_scores[f"test_{metric}"]))
            tuned_row[f"cv_{metric}_std"] = float(np.std(tuned_scores[f"test_{metric}"]))
        tuned_row["best_params"] = json.dumps(search.best_params_, sort_keys=True)
        cv_results = (
            pd.concat([cv_results, pd.DataFrame([tuned_row])], ignore_index=True)
            .sort_values("cv_pr_auc_mean", ascending=False)
            .reset_index(drop=True)
        )

    best_name = str(cv_results.iloc[0]["model"])
    if best_name == "GradientBoosting_tuned" and tuned_model is not None:
        best_model = tuned_model
    else:
        best_model = models[best_name]
        best_model.fit(X_train, y_train)

    if best_name != "GradientBoosting_tuned":
        best_model.fit(X_train, y_train)

    holdout_rows = []
    for name, model in models.items():
        fitted = model.fit(X_train, y_train)
        proba = fitted.predict_proba(X_test)[:, 1]
        row = {"model": name, **evaluate_predictions(y_test, proba, 0.5)}
        holdout_rows.append(row)
    if tuned_model is not None:
        proba = tuned_model.predict_proba(X_test)[:, 1]
        holdout_rows.append(
            {"model": "GradientBoosting_tuned", **evaluate_predictions(y_test, proba, 0.5)}
        )
    holdout_results = pd.DataFrame(holdout_rows).sort_values("pr_auc", ascending=False)

    oof_proba = cross_val_predict(
        best_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]
    test_proba = best_model.predict_proba(X_test)[:, 1]
    thresholds = optimize_thresholds(
        y_train,
        oof_proba,
        y_test,
        test_proba,
        target_precision=target_precision,
    )
    deciles = decile_lift_table(y_test, test_proba)

    artifact = {
        "model_name": best_name,
        "pipeline": best_model,
        "threshold": float(
            thresholds.loc[thresholds["strategy"] == "target_precision", "threshold"].iloc[0]
        ),
        "target_precision": target_precision,
        "feature_columns": X.columns.tolist(),
    }
    return cv_results, holdout_results, thresholds, deciles, artifact


def optimize_thresholds(
    y_train: pd.Series,
    oof_proba: np.ndarray,
    y_test: pd.Series,
    test_proba: np.ndarray,
    target_precision: float,
) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    candidates = pd.DataFrame(
        {
            "threshold": thresholds,
            "oof_precision": precision[:-1],
            "oof_recall": recall[:-1],
        }
    )
    candidates["oof_f1"] = (
        2
        * candidates["oof_precision"]
        * candidates["oof_recall"]
        / (candidates["oof_precision"] + candidates["oof_recall"]).replace(0, np.nan)
    )
    candidates["oof_f2"] = (
        5
        * candidates["oof_precision"]
        * candidates["oof_recall"]
        / (4 * candidates["oof_precision"] + candidates["oof_recall"]).replace(0, np.nan)
    )

    strategies: list[tuple[str, float]] = []
    for label, column in [("max_f1", "oof_f1"), ("max_f2", "oof_f2")]:
        idx = candidates[column].fillna(-1).idxmax()
        strategies.append((label, float(candidates.loc[idx, "threshold"])))

    target_candidates = candidates[candidates["oof_precision"] >= target_precision]
    if len(target_candidates):
        idx = target_candidates["oof_recall"].idxmax()
        target_threshold = float(target_candidates.loc[idx, "threshold"])
    else:
        target_threshold = 0.5
    strategies.append(("target_precision", target_threshold))

    for target in [0.65, 0.70, 0.75, 0.80]:
        subset = candidates[candidates["oof_precision"] >= target]
        if len(subset):
            idx = subset["oof_recall"].idxmax()
            strategies.append((f"precision_at_least_{target:.2f}", float(subset.loc[idx, "threshold"])))

    strategies.append(("default_0_5", 0.5))

    rows = []
    seen = set()
    for strategy, threshold in strategies:
        key = (strategy, round(threshold, 8))
        if key in seen:
            continue
        seen.add(key)
        train_pred = (oof_proba >= threshold).astype(int)
        test_metrics = evaluate_predictions(y_test, test_proba, threshold)
        rows.append(
            {
                "strategy": strategy,
                "threshold": threshold,
                "oof_precision": float(
                    precision_score(y_train, train_pred, zero_division=0)
                ),
                "oof_recall": float(recall_score(y_train, train_pred, zero_division=0)),
                "oof_f1": float(f1_score(y_train, train_pred, zero_division=0)),
                "oof_f2": float(fbeta_score(y_train, train_pred, beta=2, zero_division=0)),
                **{f"holdout_{k}": v for k, v in test_metrics.items()},
            }
        )
    return pd.DataFrame(rows).sort_values("holdout_f2", ascending=False)


def decile_lift_table(y_true: pd.Series, proba: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"y": np.asarray(y_true), "proba": proba})
    frame = frame.sort_values("proba", ascending=False).reset_index(drop=True)
    frame["decile"] = pd.qcut(frame.index + 1, 10, labels=False) + 1
    overall_rate = frame["y"].mean()
    rows = []
    cumulative_churn = 0
    total_churn = int(frame["y"].sum())
    for decile, part in frame.groupby("decile"):
        churn_count = int(part["y"].sum())
        cumulative_churn += churn_count
        rows.append(
            {
                "decile": int(decile),
                "n": int(len(part)),
                "avg_probability": float(part["proba"].mean()),
                "churn_count": churn_count,
                "churn_rate": float(part["y"].mean()),
                "lift": float(part["y"].mean() / overall_rate) if overall_rate else np.nan,
                "cumulative_churn_capture": float(cumulative_churn / total_churn)
                if total_churn
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def save_plots(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    numeric: pd.DataFrame,
    categorical_levels: pd.DataFrame,
    cv_results: pd.DataFrame,
    thresholds: pd.DataFrame,
    deciles: pd.DataFrame,
    artifact: dict[str, Any],
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    counts = y.value_counts().sort_index()
    plt.bar(["Non-churn", "Churn"], counts.values, color=["#2563EB", "#DC2626"])
    plt.title("Distribution de la cible Exited")
    plt.ylabel("Nombre de clients")
    for i, value in enumerate(counts.values):
        plt.text(i, value + 80, f"{value} ({value / len(y):.1%})", ha="center")
    plt.tight_layout()
    plt.savefig(figures_dir / "target_distribution.png", dpi=160)
    plt.close()

    top_num = numeric.assign(abs_d=numeric["cohen_d"].abs()).head(10)
    top_num = top_num.sort_values("abs_d")
    plt.figure(figsize=(8, 5))
    plt.barh(top_num["feature"], top_num["cohen_d"], color="#0F766E")
    plt.axvline(0, color="#111827", linewidth=0.8)
    plt.title("Effets numeriques: Cohen d (churn - non churn)")
    plt.xlabel("Cohen d")
    plt.tight_layout()
    plt.savefig(figures_dir / "numeric_effect_sizes.png", dpi=160)
    plt.close()

    top_levels = categorical_levels[categorical_levels["n"] >= 100].head(12)
    top_levels = top_levels.sort_values("risk_diff_vs_dataset")
    labels = top_levels["feature"] + "=" + top_levels["level"]
    plt.figure(figsize=(9, 5))
    plt.barh(labels, top_levels["risk_diff_vs_dataset"], color="#B45309")
    plt.axvline(0, color="#111827", linewidth=0.8)
    plt.title("Segments avec sur-risque de churn")
    plt.xlabel("Ecart au taux moyen")
    plt.tight_layout()
    plt.savefig(figures_dir / "categorical_risk_segments.png", dpi=160)
    plt.close()

    model_plot = cv_results.sort_values("cv_pr_auc_mean")
    plt.figure(figsize=(8, 5))
    plt.barh(model_plot["model"], model_plot["cv_pr_auc_mean"], color="#4F46E5")
    plt.xlabel("PR-AUC moyenne CV")
    plt.title("Comparaison des modeles")
    plt.tight_layout()
    plt.savefig(figures_dir / "model_comparison_pr_auc.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(thresholds["threshold"], thresholds["holdout_precision"], label="Precision")
    plt.scatter(thresholds["threshold"], thresholds["holdout_recall"], label="Recall")
    for _, row in thresholds.iterrows():
        plt.annotate(row["strategy"], (row["threshold"], row["holdout_recall"]), fontsize=8)
    plt.xlabel("Seuil")
    plt.ylabel("Score holdout")
    plt.title("Impact du seuil de decision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "threshold_optimization.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(deciles["decile"], deciles["churn_rate"], marker="o", label="Taux churn")
    plt.plot(deciles["decile"], deciles["avg_probability"], marker="s", label="Proba moyenne")
    plt.gca().invert_xaxis()
    plt.xlabel("Decile de risque (1 = plus risque)")
    plt.ylabel("Taux")
    plt.title("Lift par decile de risque")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "decile_lift.png", dpi=160)
    plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    model = artifact["pipeline"]
    proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    precision, recall, _ = precision_recall_curve(y_test, proba)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], "--", color="#6B7280")
    plt.title(f"ROC - {artifact['model_name']}")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision)
    plt.title(f"Precision-Recall - {artifact['model_name']}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_pr_best_model.png", dpi=160)
    plt.close()

    prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
    plt.figure(figsize=(5, 5))
    plt.plot(prob_pred, prob_true, marker="o")
    plt.plot([0, 1], [0, 1], "--", color="#6B7280")
    plt.title("Calibration du meilleur modele")
    plt.xlabel("Probabilite predite")
    plt.ylabel("Frequence observee")
    plt.tight_layout()
    plt.savefig(figures_dir / "calibration_best_model.png", dpi=160)
    plt.close()


def permutation_importance_table(
    artifact: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    n_jobs: int,
) -> pd.DataFrame:
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    model = artifact["pipeline"]
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
        scoring="average_precision",
    )
    return (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean_pr_auc": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean_pr_auc", ascending=False)
        .reset_index(drop=True)
    )


def write_markdown_report(
    output_path: Path,
    dataset: dict[str, Any],
    numeric: pd.DataFrame,
    categorical: pd.DataFrame,
    levels: pd.DataFrame,
    mi: pd.DataFrame,
    logistic: pd.DataFrame,
    cv_results: pd.DataFrame,
    holdout: pd.DataFrame,
    thresholds: pd.DataFrame,
    deciles: pd.DataFrame,
    importance: pd.DataFrame,
    artifact: dict[str, Any],
) -> None:
    def md_table(frame: pd.DataFrame, digits: int = 4) -> str:
        if frame.empty:
            return "_Aucune ligne._"
        display_frame = frame.copy()
        for col in display_frame.columns:
            if pd.api.types.is_float_dtype(display_frame[col]):
                display_frame[col] = display_frame[col].map(
                    lambda value: "" if pd.isna(value) else f"{value:.{digits}g}"
                )
            else:
                display_frame[col] = display_frame[col].map(
                    lambda value: "" if pd.isna(value) else str(value)
                )
        headers = [str(col) for col in display_frame.columns]
        rows = display_frame.astype(str).values.tolist()
        widths = [
            max(len(headers[i]), *(len(row[i]) for row in rows))
            for i in range(len(headers))
        ]
        header = "| " + " | ".join(
            headers[i].ljust(widths[i]) for i in range(len(headers))
        ) + " |"
        sep = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
        body = [
            "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
            for row in rows
        ]
        return "\n".join([header, sep, *body])

    best_threshold = thresholds[thresholds["strategy"] == "target_precision"].iloc[0]
    best_holdout = holdout.iloc[0]
    top_numeric = numeric.head(6)
    top_cat = categorical.head(6)
    top_levels = levels[levels["n"] >= 100].head(8)
    top_decile = deciles.iloc[0]

    lines = [
        "# Rapport statistique - Prediction du churn Caixa Banco",
        "",
        "## 1. Synthese executive",
        "",
        f"- Dataset: {dataset['rows']:,} lignes, {dataset['columns']} colonnes.",
        f"- Taux de churn: {dataset['target_rate']:.2%}. Une accuracy brute peut donc etre trompeuse: une baseline majoritaire atteint deja {(1 - dataset['target_rate']):.2%}.",
        f"- Meilleur modele CV selon PR-AUC: `{artifact['model_name']}`.",
        f"- Meilleure PR-AUC holdout observee a seuil 0.5: `{best_holdout['model']}` avec PR-AUC={best_holdout['pr_auc']:.3f} et ROC-AUC={best_holdout['roc_auc']:.3f}.",
        f"- Seuil actionnable precision cible: {best_threshold['threshold']:.3f}; holdout precision={best_threshold['holdout_precision']:.3f}, recall={best_threshold['holdout_recall']:.3f}, F2={best_threshold['holdout_f2']:.3f}.",
        f"- Le premier decile de risque contient un taux de churn de {top_decile['churn_rate']:.2%}, soit un lift de {top_decile['lift']:.2f}x vs population.",
        "",
        "## 2. Qualite des donnees",
        "",
        f"- Valeurs manquantes totales: {dataset['missing_values_total']}.",
        f"- Doublons complets: {dataset['duplicate_rows']}.",
        f"- Distribution cible: {dataset['target_distribution']}.",
        "",
        "## 3. Tests statistiques numeriques",
        "",
        "Tests utilises: Welch t-test, Mann-Whitney U, Kolmogorov-Smirnov, Levene, correlation point-biseriale, Spearman, taille d'effet Cohen d et correction Benjamini-Hochberg.",
        "",
        top_numeric[
            [
                "feature",
                "mean_non_churn",
                "mean_churn",
                "cohen_d",
                "mannwhitney_p",
                "q_mannwhitney",
                "point_biserial_corr",
            ]
        ].pipe(md_table),
        "",
        "Lecture: le signe de Cohen d correspond a `moyenne churn - moyenne non-churn`. Les p-values indiquent l'association statistique, pas une causalite.",
        "",
        "## 4. Tests categoriels et segments",
        "",
        "Tests utilises: chi-square d'independance, Fisher exact quand applicable, Cramer's V, odds ratio par niveau avec correction de Haldane.",
        "",
        top_cat[["feature", "levels", "chi2_p", "q_chi2", "cramers_v"]].pipe(
            md_table
        ),
        "",
        "Segments les plus a risque, avec au moins 100 clients:",
        "",
        top_levels[
            [
                "feature",
                "level",
                "n",
                "churn_rate",
                "lift_vs_dataset",
                "risk_diff_vs_dataset",
            ]
        ].pipe(md_table),
        "",
        "## 5. Importance statistique et interpretation",
        "",
        "Top mutual information:",
        "",
        mi.head(10).pipe(md_table),
        "",
        "Top coefficients de la regression logistique equilibree:",
        "",
        logistic.head(10).pipe(md_table),
        "",
        "Top permutation importance du meilleur modele:",
        "",
        importance.head(10).pipe(md_table),
        "",
        "## 6. Challenge des modeles",
        "",
        "Comparaison en validation croisee stratifiee, metrique principale PR-AUC:",
        "",
        cv_results[
            [
                "model",
                "cv_pr_auc_mean",
                "cv_pr_auc_std",
                "cv_roc_auc_mean",
                "cv_f1_mean",
                "cv_recall_mean",
                "cv_precision_mean",
            ]
        ].pipe(md_table),
        "",
        "Evaluation holdout au seuil 0.5:",
        "",
        holdout[
            ["model", "pr_auc", "roc_auc", "precision", "recall", "f1", "f2", "brier"]
        ].pipe(md_table),
        "",
        "## 7. Optimisation du seuil",
        "",
        thresholds[
            [
                "strategy",
                "threshold",
                "oof_precision",
                "oof_recall",
                "holdout_precision",
                "holdout_recall",
                "holdout_f1",
                "holdout_f2",
                "holdout_tp",
                "holdout_fp",
                "holdout_fn",
                "holdout_tn",
            ]
        ].pipe(md_table),
        "",
        "## 8. Conclusion metier",
        "",
        "- Le projet doit optimiser PR-AUC et recall sous contrainte de precision, pas l'accuracy.",
        "- Les variables les plus utiles statistiquement et predictivement doivent etre utilisees pour prioriser les campagnes, pas pour prendre une decision automatique.",
        "- Le seuil doit etre choisi avec le metier: plus il est bas, plus on capture de churners, mais plus on contacte de clients qui ne seraient pas partis.",
        "- Une campagne pragmatique peut commencer par les 10% ou 20% clients les plus risques, puis mesurer le taux de churn observe et le ROI.",
        "",
        "## 9. Fichiers generes",
        "",
        "- `reports/numeric_tests.csv`",
        "- `reports/categorical_tests.csv`",
        "- `reports/categorical_level_effects.csv`",
        "- `reports/mutual_information.csv`",
        "- `reports/logistic_coefficients.csv`",
        "- `reports/model_comparison.csv`",
        "- `reports/holdout_model_comparison.csv`",
        "- `reports/threshold_optimization.csv`",
        "- `reports/decile_lift.csv`",
        "- `reports/permutation_importance.csv`",
        "- `reports/figures/`",
        "- `artifacts/statistical_best_model.joblib`",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_path = ROOT / args.data
    reports_dir = ROOT / args.reports_dir
    figures_dir = reports_dir / "figures"
    artifacts_dir = ROOT / args.artifacts_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X, y = prepare_features(df)
    numeric_cols, categorical_cols, categorical_like = infer_columns(X)

    dataset_summary = describe_dataset(df)
    numeric = numeric_tests(df, X, y)
    categorical, levels = categorical_tests(X, y, categorical_like)
    vif = vif_table(X)
    mi = mutual_information_table(X, y)
    logistic = logistic_coefficients(X, y)
    cv_results, holdout, thresholds, deciles, artifact = benchmark_models(
        X,
        y,
        cv_splits=args.cv,
        target_precision=args.target_precision,
        skip_tuning=args.skip_tuning,
        n_jobs=args.n_jobs,
    )
    importance = permutation_importance_table(artifact, X, y, n_jobs=args.n_jobs)

    (reports_dir / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, indent=2), encoding="utf-8"
    )
    numeric.to_csv(reports_dir / "numeric_tests.csv", index=False)
    categorical.to_csv(reports_dir / "categorical_tests.csv", index=False)
    levels.to_csv(reports_dir / "categorical_level_effects.csv", index=False)
    vif.to_csv(reports_dir / "vif_numeric.csv", index=False)
    mi.to_csv(reports_dir / "mutual_information.csv", index=False)
    logistic.to_csv(reports_dir / "logistic_coefficients.csv", index=False)
    cv_results.to_csv(reports_dir / "model_comparison.csv", index=False)
    holdout.to_csv(reports_dir / "holdout_model_comparison.csv", index=False)
    thresholds.to_csv(reports_dir / "threshold_optimization.csv", index=False)
    deciles.to_csv(reports_dir / "decile_lift.csv", index=False)
    importance.to_csv(reports_dir / "permutation_importance.csv", index=False)

    joblib.dump(artifact, artifacts_dir / "statistical_best_model.joblib")

    save_plots(
        df,
        X,
        y,
        numeric,
        levels,
        cv_results,
        thresholds,
        deciles,
        artifact,
        figures_dir,
    )
    write_markdown_report(
        reports_dir / "churn_statistical_report.md",
        dataset_summary,
        numeric,
        categorical,
        levels,
        mi,
        logistic,
        cv_results,
        holdout,
        thresholds,
        deciles,
        importance,
        artifact,
    )

    summary = {
        "dataset": dataset_summary,
        "best_model": artifact["model_name"],
        "target_precision_threshold": float(artifact["threshold"]),
        "best_holdout_model": str(holdout.iloc[0]["model"]),
        "best_holdout_pr_auc": float(holdout.iloc[0]["pr_auc"]),
        "top_numeric_features": numeric["feature"].head(5).tolist(),
        "top_categorical_features": categorical["feature"].head(5).tolist(),
        "reports_dir": str(reports_dir),
    }
    (reports_dir / "statistical_analysis_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
