from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn_model.config import (  # noqa: E402
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_TARGET_PRECISION,
)
from churn_model.training import train_from_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrainer le modele de prediction du churn Caixa Banco.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Chemin vers le CSV source, par exemple data/Caixa Banco.csv.",
    )
    parser.add_argument(
        "--artifact",
        default=str(DEFAULT_ARTIFACT_PATH),
        help="Chemin de sortie du fichier joblib.",
    )
    parser.add_argument(
        "--metrics",
        default=str(DEFAULT_METRICS_PATH),
        help="Chemin de sortie du rapport JSON.",
    )
    parser.add_argument(
        "--target-precision",
        type=float,
        default=DEFAULT_TARGET_PRECISION,
        help="Precision minimale visee pour choisir le seuil de decision.",
    )
    parser.add_argument(
        "--no-xgboost",
        action="store_true",
        help="Desactiver XGBoost si l'installation locale pose probleme.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Reduire la taille des modeles pour un test rapide.",
    )
    parser.add_argument(
        "--with-slow-models",
        action="store_true",
        help="Inclure SVC et KNN dans la comparaison de modeles.",
    )
    parser.add_argument(
        "--with-importance",
        action="store_true",
        help="Calculer les importances par permutation sur le holdout.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Nombre de coeurs utilises par scikit-learn.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact, metrics = train_from_csv(
        args.data,
        artifact_path=args.artifact,
        metrics_path=args.metrics,
        target_precision=args.target_precision,
        include_xgboost=not args.no_xgboost,
        include_slow=args.with_slow_models,
        quick=args.fast,
        compute_importance=args.with_importance,
        n_jobs=args.n_jobs,
    )

    threshold = artifact["threshold"]
    holdout = metrics["holdout_threshold"]
    print(f"Modele retenu: {artifact['model_name']}")
    print(f"Artefact sauvegarde: {args.artifact}")
    print(f"Rapport sauvegarde: {args.metrics}")
    print(f"Seuil retenu: {threshold:.4f}")
    print(f"Holdout PR-AUC: {holdout['pr_auc']:.4f}")
    print(f"Holdout ROC-AUC: {holdout['roc_auc']:.4f}")
    print(f"Precision: {holdout['precision']:.4f}")
    print(f"Recall: {holdout['recall']:.4f}")


if __name__ == "__main__":
    main()
