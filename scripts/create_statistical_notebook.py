from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOK_DIR / "statistical_churn_analysis.ipynb"


def main() -> None:
    try:
        import nbformat as nbf
    except ImportError as exc:
        raise SystemExit(
            "nbformat est requis pour creer le notebook. "
            "Utilise le Python systeme actuel ou installe nbformat."
        ) from exc

    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }

    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Analyse statistique du churn client - Caixa Banco\n\n"
            "Notebook complementaire au notebook initial `BEST_MODEL.ipynb`. "
            "Il reprend la meme problematique, mais ajoute une couche statistique "
            "plus complete: tests univaries, tailles d'effet, correction des p-values, "
            "segments a risque, comparaison de modeles, calibration et optimisation de seuil."
        ),
        nbf.v4.new_markdown_cell(
            "## 1. Setup\n\n"
            "Le notebook est concu pour etre lance depuis la racine du projet ou depuis le dossier `notebooks`."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "DATA_PATH = PROJECT_ROOT / 'data' / 'Caixa Banco.csv'\n"
            "REPORTS = PROJECT_ROOT / 'reports'\n"
            "FIGURES = REPORTS / 'figures'\n"
            "DATA_PATH"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Chargement et controle qualite\n\n"
            "On verifie la structure, la cible, les valeurs manquantes et les doublons."
        ),
        nbf.v4.new_code_cell(
            "df = pd.read_csv(DATA_PATH)\n"
            "display(df.head())\n"
            "print('Shape:', df.shape)\n"
            "display(df.dtypes.to_frame('dtype'))\n"
            "display(df.isna().sum().to_frame('missing'))\n"
            "print('Doublons complets:', df.duplicated().sum())\n"
            "display(df['Exited'].value_counts(normalize=False).to_frame('count'))\n"
            "display(df['Exited'].value_counts(normalize=True).to_frame('rate'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Lancer l'analyse complete\n\n"
            "Cette cellule regenere tous les CSV, graphiques, rapports et artefacts."
        ),
        nbf.v4.new_code_cell(
            "import subprocess, sys\n\n"
            "cmd = [sys.executable, str(PROJECT_ROOT / 'scripts' / 'churn_statistical_analysis.py'), '--data', str(DATA_PATH.relative_to(PROJECT_ROOT))]\n"
            "print(' '.join(cmd))\n"
            "subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)"
        ),
        nbf.v4.new_markdown_cell("## 4. Resultats statistiques numeriques"),
        nbf.v4.new_code_cell(
            "numeric = pd.read_csv(REPORTS / 'numeric_tests.csv')\n"
            "display(numeric.head(15))"
        ),
        nbf.v4.new_markdown_cell("## 5. Resultats statistiques categoriels"),
        nbf.v4.new_code_cell(
            "categorical = pd.read_csv(REPORTS / 'categorical_tests.csv')\n"
            "levels = pd.read_csv(REPORTS / 'categorical_level_effects.csv')\n"
            "display(categorical.head(15))\n"
            "display(levels[levels['n'] >= 100].head(20))"
        ),
        nbf.v4.new_markdown_cell("## 6. Associations, multicolinearite et interpretation"),
        nbf.v4.new_code_cell(
            "display(pd.read_csv(REPORTS / 'mutual_information.csv').head(20))\n"
            "display(pd.read_csv(REPORTS / 'logistic_coefficients.csv').head(20))\n"
            "display(pd.read_csv(REPORTS / 'vif_numeric.csv'))"
        ),
        nbf.v4.new_markdown_cell("## 7. Challenge des modeles"),
        nbf.v4.new_code_cell(
            "display(pd.read_csv(REPORTS / 'model_comparison.csv'))\n"
            "display(pd.read_csv(REPORTS / 'holdout_model_comparison.csv'))"
        ),
        nbf.v4.new_markdown_cell("## 8. Optimisation du seuil et lift"),
        nbf.v4.new_code_cell(
            "display(pd.read_csv(REPORTS / 'threshold_optimization.csv'))\n"
            "display(pd.read_csv(REPORTS / 'decile_lift.csv'))"
        ),
        nbf.v4.new_markdown_cell("## 9. Graphiques clefs"),
        nbf.v4.new_code_cell(
            "from IPython.display import Image, display\n\n"
            "for name in [\n"
            "    'target_distribution.png',\n"
            "    'numeric_effect_sizes.png',\n"
            "    'categorical_risk_segments.png',\n"
            "    'model_comparison_pr_auc.png',\n"
            "    'threshold_optimization.png',\n"
            "    'decile_lift.png',\n"
            "    'roc_pr_best_model.png',\n"
            "    'calibration_best_model.png',\n"
            "]:\n"
            "    path = FIGURES / name\n"
            "    if path.exists():\n"
            "        print(name)\n"
            "        display(Image(filename=str(path)))"
        ),
        nbf.v4.new_markdown_cell("## 10. Rapport final"),
        nbf.v4.new_code_cell(
            "report_path = REPORTS / 'churn_statistical_report.md'\n"
            "print(report_path)\n"
            "print(report_path.read_text(encoding='utf-8')[:4000])"
        ),
    ]

    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
