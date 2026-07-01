from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG_DIR = ROOT / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns


REPORTS = ROOT / "reports"
FIGURES = REPORTS / "linkedin_figures"
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOK_DIR / "churn_global_linkedin.ipynb"

PALETTE = {
    "blue": "#2563EB",
    "teal": "#0F766E",
    "orange": "#B45309",
    "red": "#DC2626",
    "ink": "#111827",
    "muted": "#6B7280",
    "line": "#E5E7EB",
    "bg": "#F9FAFB",
}


def load_inputs() -> dict[str, Any]:
    return {
        "dataset": json.loads((REPORTS / "dataset_summary.json").read_text(encoding="utf-8")),
        "summary": json.loads(
            (REPORTS / "statistical_analysis_summary.json").read_text(encoding="utf-8")
        ),
        "numeric": pd.read_csv(REPORTS / "numeric_tests.csv"),
        "categorical": pd.read_csv(REPORTS / "categorical_tests.csv"),
        "levels": pd.read_csv(REPORTS / "categorical_level_effects.csv"),
        "mi": pd.read_csv(REPORTS / "mutual_information.csv"),
        "logistic": pd.read_csv(REPORTS / "logistic_coefficients.csv"),
        "cv": pd.read_csv(REPORTS / "model_comparison.csv"),
        "holdout": pd.read_csv(REPORTS / "holdout_model_comparison.csv"),
        "thresholds": pd.read_csv(REPORTS / "threshold_optimization.csv"),
        "deciles": pd.read_csv(REPORTS / "decile_lift.csv"),
        "importance": pd.read_csv(REPORTS / "permutation_importance.csv"),
    }


def pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}%}"


def num(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def table_md(
    frame: pd.DataFrame,
    columns: list[str],
    rename: dict[str, str] | None = None,
    formats: dict[str, Any] | None = None,
    max_rows: int | None = None,
) -> str:
    rename = rename or {}
    formats = formats or {}
    view = frame.loc[:, columns].copy()
    if max_rows is not None:
        view = view.head(max_rows)

    for col in columns:
        formatter = formats.get(col)
        if formatter is not None:
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else formatter(value))
        elif pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{value:.4g}")
        else:
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else str(value))

    view = view.rename(columns=rename)
    headers = [str(col) for col in view.columns]
    rows = view.astype(str).values.tolist()
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    header = "| " + " | ".join(
        headers[index].ljust(widths[index]) for index in range(len(headers))
    ) + " |"
    sep = "| " + " | ".join("-" * widths[index] for index in range(len(headers))) + " |"
    body = [
        "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header, sep, *body])


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["line"])
    ax.spines["bottom"].set_color(PALETTE["line"])
    ax.tick_params(colors=PALETTE["muted"])
    ax.title.set_color(PALETTE["ink"])
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])


def save_summary_figure(data: dict[str, Any]) -> Path:
    dataset = data["dataset"]
    holdout = data["holdout"]
    thresholds = data["thresholds"]
    deciles = data["deciles"]
    best_holdout = holdout.iloc[0]
    threshold = thresholds.loc[thresholds["strategy"] == "target_precision"].iloc[0]
    first_decile = deciles.iloc[0]

    path = FIGURES / "01_executive_summary.png"
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    ax.text(
        0.02,
        0.94,
        "Prediction du churn client bancaire",
        fontsize=24,
        fontweight="bold",
        color=PALETTE["ink"],
        transform=ax.transAxes,
    )
    ax.text(
        0.02,
        0.875,
        "Une analyse statistique + machine learning pour prioriser les actions de retention",
        fontsize=13,
        color=PALETTE["muted"],
        transform=ax.transAxes,
    )

    cards = [
        ("Clients analyses", f"{dataset['rows']:,}".replace(",", " "), "dataset complet, sans valeur manquante"),
        ("Taux de churn", pct(dataset["target_rate"]), "classe minoritaire: PR-AUC > accuracy"),
        ("Meilleure PR-AUC holdout", num(best_holdout["pr_auc"]), str(best_holdout["model"])),
        ("Seuil precision cible", num(threshold["threshold"]), f"precision {pct(threshold['holdout_precision'])}"),
        ("Recall au seuil cible", pct(threshold["holdout_recall"]), "churners detectes sous contrainte precision"),
        ("Top decile de risque", pct(first_decile["churn_rate"]), f"lift {first_decile['lift']:.2f}x vs population"),
    ]
    x_positions = [0.02, 0.35, 0.68, 0.02, 0.35, 0.68]
    y_positions = [0.57, 0.57, 0.57, 0.23, 0.23, 0.23]
    colors = [PALETTE["blue"], PALETTE["red"], PALETTE["teal"], PALETTE["orange"], PALETTE["blue"], PALETTE["teal"]]

    for index, (title, value, subtitle) in enumerate(cards):
        x = x_positions[index]
        y = y_positions[index]
        ax.add_patch(
            plt.Rectangle(
                (x, y),
                0.28,
                0.22,
                linewidth=1,
                edgecolor=PALETTE["line"],
                facecolor=PALETTE["bg"],
                transform=ax.transAxes,
            )
        )
        ax.text(x + 0.025, y + 0.155, title, fontsize=11, color=PALETTE["muted"], transform=ax.transAxes)
        ax.text(
            x + 0.025,
            y + 0.085,
            value,
            fontsize=24,
            fontweight="bold",
            color=colors[index],
            transform=ax.transAxes,
        )
        ax.text(x + 0.025, y + 0.035, subtitle, fontsize=9.5, color=PALETTE["muted"], transform=ax.transAxes)

    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_target_problem_figure(data: dict[str, Any]) -> Path:
    dataset = data["dataset"]
    churn_rate = dataset["target_rate"]
    non_churn_rate = 1 - churn_rate
    counts = dataset["target_distribution"]
    path = FIGURES / "00_churn_problem.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.patch.set_facecolor("white")

    labels = ["Non-churn", "Churn"]
    values = [non_churn_rate, churn_rate]
    colors = [PALETTE["blue"], PALETTE["red"]]

    wedges, _ = axes[0].pie(
        values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.34, "edgecolor": "white", "linewidth": 3},
    )
    axes[0].text(
        0,
        0.08,
        f"{pct(churn_rate)}",
        ha="center",
        va="center",
        fontsize=30,
        fontweight="bold",
        color=PALETTE["red"],
    )
    axes[0].text(
        0,
        -0.12,
        "clients churn",
        ha="center",
        va="center",
        fontsize=12,
        color=PALETTE["muted"],
    )
    axes[0].set_title("Le probleme initial: une classe churn minoritaire", fontsize=15, fontweight="bold")

    bars = axes[1].bar(labels, values, color=colors, width=0.55)
    axes[1].set_ylim(0, 1)
    axes[1].yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    axes[1].set_ylabel("Part des clients")
    axes[1].set_title("Distribution de la cible Exited", fontsize=15, fontweight="bold")
    style_axes(axes[1])
    for bar, value, count in zip(bars, values, [counts["0"], counts["1"]]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03,
            f"{value:.1%}\n{int(count):,} clients".replace(",", " "),
            ha="center",
            va="bottom",
            fontsize=11,
            color=PALETTE["ink"],
            fontweight="bold",
        )

    fig.suptitle(
        "Pourquoi l'accuracy seule peut tromper",
        fontsize=22,
        fontweight="bold",
        color=PALETTE["ink"],
        y=1.02,
    )
    fig.text(
        0.5,
        0.02,
        f"Si un modele predit toujours non-churn, il atteint deja {pct(non_churn_rate)} d'accuracy. "
        "D'ou l'interet de la PR-AUC, du recall et du seuil metier.",
        ha="center",
        fontsize=12,
        color=PALETTE["muted"],
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_driver_figure(data: dict[str, Any]) -> Path:
    importance = data["importance"].head(8).sort_values("importance_mean_pr_auc")
    path = FIGURES / "02_predictive_drivers.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette([PALETTE["teal"], PALETTE["blue"], PALETTE["orange"]], n_colors=len(importance))
    ax.barh(importance["feature"], importance["importance_mean_pr_auc"], color=colors)
    ax.set_title("Variables qui changent le plus la PR-AUC du modele", fontsize=16, fontweight="bold")
    ax.set_xlabel("Baisse moyenne de PR-AUC quand la variable est permutee")
    style_axes(ax)
    for value, label in zip(importance["importance_mean_pr_auc"], importance["feature"]):
        ax.text(value + 0.003, label, f"{value:.3f}", va="center", color=PALETTE["ink"], fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_segments_figure(data: dict[str, Any]) -> Path:
    levels = data["levels"]
    dataset_rate = data["dataset"]["target_rate"]
    selected = levels[levels["n"] >= 100].head(8).copy()
    selected["segment"] = selected["feature"] + " = " + selected["level"].astype(str)
    selected = selected.sort_values("churn_rate")
    path = FIGURES / "03_risky_segments.png"
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(selected["segment"], selected["churn_rate"], color=PALETTE["orange"])
    ax.axvline(dataset_rate, color=PALETTE["blue"], linestyle="--", linewidth=2, label="Taux moyen")
    ax.set_title("Segments ou le churn est nettement surexpose", fontsize=16, fontweight="bold")
    ax.set_xlabel("Taux de churn observe")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    style_axes(ax)
    ax.legend(frameon=False)
    for value, label in zip(selected["churn_rate"], selected["segment"]):
        ax.text(value + 0.012, label, f"{value:.1%}", va="center", color=PALETTE["ink"], fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_model_figure(data: dict[str, Any]) -> Path:
    cv = data["cv"].head(6)
    holdout = data["holdout"].head(6)
    order = cv["model"].tolist()
    holdout_plot = holdout.set_index("model").reindex(order).reset_index()
    path = FIGURES / "04_model_challenge.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    axes[0].barh(cv["model"], cv["cv_pr_auc_mean"], color=PALETTE["blue"])
    axes[0].set_title("Validation croisee: PR-AUC", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("PR-AUC moyenne CV")
    axes[0].invert_yaxis()
    style_axes(axes[0])

    axes[1].barh(holdout_plot["model"], holdout_plot["pr_auc"], color=PALETTE["teal"])
    axes[1].set_title("Holdout final: PR-AUC", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("PR-AUC holdout")
    style_axes(axes[1])

    for ax in axes:
        ax.set_xlim(0.18, 0.75)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=9, padding=3, color=PALETTE["ink"])

    fig.suptitle("Le meilleur modele depend du critere de selection", fontsize=18, fontweight="bold", color=PALETTE["ink"])
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_threshold_figure(data: dict[str, Any]) -> Path:
    thresholds = data["thresholds"].sort_values("threshold")
    path = FIGURES / "05_threshold_tradeoff.png"
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(thresholds["threshold"], thresholds["holdout_precision"], marker="o", color=PALETTE["blue"], label="Precision")
    ax.plot(thresholds["threshold"], thresholds["holdout_recall"], marker="o", color=PALETTE["red"], label="Recall")
    ax.plot(thresholds["threshold"], thresholds["holdout_f2"], marker="o", color=PALETTE["teal"], label="F2")
    target = thresholds[thresholds["strategy"] == "target_precision"].iloc[0]
    ax.axvline(target["threshold"], color=PALETTE["orange"], linestyle="--", linewidth=2)
    ax.annotate(
        "seuil precision cible",
        xy=(target["threshold"], target["holdout_precision"]),
        xytext=(target["threshold"] - 0.24, target["holdout_precision"] + 0.07),
        arrowprops={"arrowstyle": "->", "color": PALETTE["orange"]},
        color=PALETTE["orange"],
        fontsize=10,
    )
    ax.set_title("Le seuil traduit un arbitrage metier", fontsize=16, fontweight="bold")
    ax.set_xlabel("Seuil de decision")
    ax.set_ylabel("Score holdout")
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.legend(frameon=False, loc="lower left")
    style_axes(ax)
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_decile_figure(data: dict[str, Any]) -> Path:
    deciles = data["deciles"]
    path = FIGURES / "06_decile_lift.png"
    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax2 = ax1.twinx()
    ax1.bar(deciles["decile"], deciles["churn_rate"], color=PALETTE["blue"], alpha=0.82, label="Taux churn")
    ax2.plot(deciles["decile"], deciles["cumulative_churn_capture"], color=PALETTE["orange"], marker="o", linewidth=2.5, label="Capture cumulative")
    ax1.invert_xaxis()
    ax1.set_title("La priorisation concentre fortement les churners", fontsize=16, fontweight="bold")
    ax1.set_xlabel("Decile de risque (1 = clients les plus risques)")
    ax1.set_ylabel("Taux de churn par decile")
    ax2.set_ylabel("Churners captures cumulativement")
    ax1.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax2.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    style_axes(ax1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(PALETTE["line"])
    ax2.tick_params(colors=PALETTE["muted"])
    ax2.yaxis.label.set_color(PALETTE["muted"])
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, frameon=False, loc="upper right")
    plt.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def build_figures(data: dict[str, Any]) -> dict[str, Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    return {
        "target": save_target_problem_figure(data),
        "summary": save_summary_figure(data),
        "drivers": save_driver_figure(data),
        "segments": save_segments_figure(data),
        "models": save_model_figure(data),
        "thresholds": save_threshold_figure(data),
        "deciles": save_decile_figure(data),
    }


def image_cell(title: str, image_path: Path, caption: str) -> nbf.NotebookNode:
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    filename = image_path.name
    cell = nbf.v4.new_markdown_cell(
        f"## {title}\n\n![{title}](attachment:{filename})\n\n{caption}"
    )
    cell["attachments"] = {filename: {"image/png": data}}
    return cell


def markdown_cell(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code_cell(code: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(code.strip())


def build_notebook(data: dict[str, Any], figures: dict[str, Path]) -> nbf.NotebookNode:
    dataset = data["dataset"]
    numeric = data["numeric"]
    categorical = data["categorical"]
    levels = data["levels"]
    mi = data["mi"]
    logistic = data["logistic"]
    cv = data["cv"]
    holdout = data["holdout"]
    thresholds = data["thresholds"]
    deciles = data["deciles"]
    importance = data["importance"]

    best_cv = cv.iloc[0]
    best_holdout = holdout.iloc[0]
    target_threshold = thresholds.loc[thresholds["strategy"] == "target_precision"].iloc[0]
    max_f2 = thresholds.loc[thresholds["strategy"] == "max_f2"].iloc[0]
    max_f1 = thresholds.loc[thresholds["strategy"] == "max_f1"].iloc[0]
    first_decile = deciles.iloc[0]
    churn_rate = dataset["target_rate"]

    tests_table = pd.DataFrame(
        [
            ["Welch t-test", "Numerique", "Comparer les moyennes churn vs non-churn sans supposer des variances egales"],
            ["Mann-Whitney U", "Numerique", "Tester les differences de distribution sans hypothese normale forte"],
            ["Kolmogorov-Smirnov", "Numerique", "Comparer la forme globale des distributions"],
            ["Levene", "Numerique", "Verifier si les variances different entre classes"],
            ["Point-biserial / Spearman", "Numerique", "Mesurer l'association avec la cible binaire"],
            ["Chi-square", "Categoriel", "Tester l'independance entre segment et churn"],
            ["Fisher exact", "Categoriel 2x2", "Alternative robuste pour petits tableaux 2x2"],
            ["Cramer's V", "Categoriel", "Mesurer la taille d'effet d'une association categorielle"],
            ["Benjamini-Hochberg", "Multiple testing", "Controler les faux positifs quand on multiplie les tests"],
        ],
        columns=["Test", "Type", "Role dans le projet"],
    )

    cells = [
        markdown_cell(
            f"""
# Prediction du churn client bancaire

## Analyse statistique, machine learning et priorisation metier

Ce notebook global regroupe l'ensemble du projet: exploration du dataset, tests statistiques, challenge des modeles, optimisation du seuil et lecture business.

**Problematique.** Identifier les clients bancaires les plus susceptibles de quitter la banque afin de prioriser les actions de retention, sans se laisser pieger par une simple accuracy elevee.

**Message cle.** Le churn est minoritaire ({pct(churn_rate)}), donc la bonne question n'est pas seulement _combien de clients le modele classe correctement_, mais _combien de churners il permet de detecter avec une precision acceptable_.
"""
        ),
        image_cell(
            "Probleme initial: churn vs non-churn",
            figures["target"],
            "Cette figure pose le cadre des le depart: le churn est minoritaire. Une simple accuracy peut donc donner une fausse impression de performance.",
        ),
        image_cell(
            "Synthese executive",
            figures["summary"],
            "Les chiffres ci-dessus donnent la lecture rapide du projet: donnees propres, churn minoritaire, performance discriminante forte et priorisation exploitable.",
        ),
        markdown_cell(
            f"""
## Ce qu'il faut retenir en 30 secondes

- Le dataset contient **{dataset['rows']:,} clients** et **{dataset['columns']} colonnes**.
- Le taux de churn est de **{pct(churn_rate)}**; une baseline qui predit toujours _non-churn_ atteint donc deja **{pct(1 - churn_rate)}** d'accuracy.
- Le meilleur modele selon la **PR-AUC en validation croisee** est **{best_cv['model']}** avec PR-AUC CV **{best_cv['cv_pr_auc_mean']:.3f}**.
- Le meilleur modele sur le **holdout final** est **{best_holdout['model']}** avec PR-AUC **{best_holdout['pr_auc']:.3f}** et ROC-AUC **{best_holdout['roc_auc']:.3f}**.
- Le seuil de precision cible donne une precision holdout de **{pct(target_threshold['holdout_precision'])}** et un recall de **{pct(target_threshold['holdout_recall'])}**.
- Les 10% de clients les plus risques concentrent un taux de churn de **{pct(first_decile['churn_rate'])}**, soit un lift de **{first_decile['lift']:.2f}x**.
"""
        ),
        markdown_cell(
            f"""
## 1. Qualite et structure des donnees

Avant la modelisation, le dataset est controle sur les points essentiels: schema, valeurs manquantes, doublons et desequilibre de la cible.

| Controle | Resultat |
| --- | ---: |
| Lignes | {dataset['rows']:,} |
| Colonnes | {dataset['columns']} |
| Valeurs manquantes | {dataset['missing_values_total']} |
| Doublons complets | {dataset['duplicate_rows']} |
| Non-churn | {dataset['target_distribution']['0']:,} |
| Churn | {dataset['target_distribution']['1']:,} |
| Taux de churn | {pct(churn_rate)} |

Les identifiants (`RowNumber`, `CustomerId`, `Surname`) sont exclus de la modelisation pour eviter d'apprendre des informations non generalisables.
"""
        ),
        markdown_cell(
            f"""
## 2. Batterie de tests statistiques

Le projet ne se contente pas de comparer des algorithmes. Chaque variable est aussi challengee statistiquement pour comprendre son lien avec le churn.

{table_md(tests_table, ["Test", "Type", "Role dans le projet"])}

La correction **Benjamini-Hochberg** est appliquee sur les p-values pour reduire le risque de faux positifs lie aux tests multiples.
"""
        ),
        markdown_cell(
            f"""
## 3. Resultats numeriques

Les variables numeriques sont testees avec plusieurs angles: difference de moyenne, difference de distribution, correlation avec la cible et taille d'effet.

{table_md(
    numeric,
    [
        "feature",
        "mean_non_churn",
        "mean_churn",
        "cohen_d",
        "mannwhitney_p",
        "q_mannwhitney",
        "point_biserial_corr",
    ],
    rename={
        "feature": "Variable",
        "mean_non_churn": "Moy. non-churn",
        "mean_churn": "Moy. churn",
        "cohen_d": "Cohen d",
        "mannwhitney_p": "p Mann-Whitney",
        "q_mannwhitney": "q corrigee",
        "point_biserial_corr": "Corr. cible",
    },
    max_rows=8,
)}

**Lecture.**

- `Age` est le signal numerique le plus robuste: les churners sont en moyenne plus ages.
- `IsActiveMember` est protecteur: les clients actifs churnent moins.
- `Balance` est associe positivement au churn, mais son effet predictif reste inferieur a `Age` et `NumOfProducts`.
- `EstimatedSalary`, `Tenure` et `HasCrCard` apportent peu d'information utile dans ce dataset.
"""
        ),
        image_cell(
            "Variables predictives dominantes",
            figures["drivers"],
            "La permutation importance confirme la lecture statistique: age, nombre de produits, activite client, solde et geographie portent l'essentiel du signal predictif.",
        ),
        markdown_cell(
            f"""
## 4. Resultats categoriels et segments a risque

Les variables discretes ou categorielles sont evaluees avec le chi-square, Cramer's V et une lecture par segment.

{table_md(
    categorical,
    ["feature", "levels", "chi2_p", "q_chi2", "cramers_v"],
    rename={
        "feature": "Variable",
        "levels": "Modalites",
        "chi2_p": "p chi-square",
        "q_chi2": "q corrigee",
        "cramers_v": "Cramer's V",
    },
)}

Segments les plus surexposes, avec au moins 100 clients:

{table_md(
    levels[levels["n"] >= 100],
    ["feature", "level", "n", "churn_rate", "lift_vs_dataset", "risk_diff_vs_dataset"],
    rename={
        "feature": "Variable",
        "level": "Segment",
        "n": "Clients",
        "churn_rate": "Taux churn",
        "lift_vs_dataset": "Lift",
        "risk_diff_vs_dataset": "Ecart au taux moyen",
    },
    formats={
        "churn_rate": lambda x: pct(x),
        "lift_vs_dataset": lambda x: f"{x:.2f}x",
        "risk_diff_vs_dataset": lambda x: f"{x:+.1%}",
    },
    max_rows=10,
)}

**Lecture.** Le segment `NumOfProducts = 3` est tres atypique: le taux de churn y depasse 80%. La geographie allemande, l'inactivite et certains profils produit concentrent aussi un risque superieur a la moyenne.
"""
        ),
        image_cell(
            "Segments clients les plus exposes",
            figures["segments"],
            "Ces segments donnent une lecture directement actionnable pour les equipes retention: ils aident a comprendre ou le risque se concentre.",
        ),
        markdown_cell(
            f"""
## 5. Importance, interpretabilite et coherence des signaux

Trois lectures complementaires sont utilisees:

- **Mutual information**: dependances non lineaires entre variables et cible.
- **Regression logistique equilibree**: sens et force des associations sous forme de coefficients standardises.
- **Permutation importance**: impact reel d'une variable sur la performance du meilleur pipeline.

Top mutual information:

{table_md(
    mi,
    ["feature", "mutual_information"],
    rename={"feature": "Variable transformee", "mutual_information": "Mutual information"},
    max_rows=10,
)}

Top coefficients logistiques:

{table_md(
    logistic,
    ["feature", "coefficient", "odds_ratio_exp_coef"],
    rename={"feature": "Variable transformee", "coefficient": "Coefficient", "odds_ratio_exp_coef": "Odds ratio exp(coef)"},
    max_rows=10,
)}

Top permutation importance:

{table_md(
    importance,
    ["feature", "importance_mean_pr_auc", "importance_std"],
    rename={"feature": "Variable", "importance_mean_pr_auc": "Importance PR-AUC", "importance_std": "Ecart-type"},
    max_rows=10,
)}
"""
        ),
        markdown_cell(
            f"""
## 6. Challenge des modeles

La metrique principale est la **PR-AUC**, plus informative que l'accuracy quand la classe positive est minoritaire.

Comparaison en validation croisee:

{table_md(
    cv,
    ["model", "cv_pr_auc_mean", "cv_roc_auc_mean", "cv_f1_mean", "cv_recall_mean", "cv_precision_mean"],
    rename={
        "model": "Modele",
        "cv_pr_auc_mean": "PR-AUC CV",
        "cv_roc_auc_mean": "ROC-AUC CV",
        "cv_f1_mean": "F1 CV",
        "cv_recall_mean": "Recall CV",
        "cv_precision_mean": "Precision CV",
    },
)}

Evaluation holdout au seuil 0.5:

{table_md(
    holdout,
    ["model", "pr_auc", "roc_auc", "precision", "recall", "f1", "f2", "brier"],
    rename={
        "model": "Modele",
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "f2": "F2",
        "brier": "Brier",
    },
)}

**Decision analytique.** `XGBoost_weighted` gagne tres legerement en PR-AUC CV, tandis que `GradientBoosting_tuned` obtient la meilleure PR-AUC holdout. Pour un rendu academique, il faut expliciter la regle de selection: selection stricte par CV = XGBoost; selection conservatrice par holdout = Gradient Boosting tuned.
"""
        ),
        image_cell(
            "Benchmark modele: CV vs holdout",
            figures["models"],
            "Le modele gagnant n'est pas une verite absolue: il depend du protocole de selection. C'est un bon point a discuter dans le projet.",
        ),
        markdown_cell(
            f"""
## 7. Optimisation du seuil

Le seuil transforme une probabilite en action metier. Un seuil bas capture plus de churners, mais augmente les faux positifs. Un seuil haut preserve la precision, mais manque davantage de churners.

{table_md(
    thresholds,
    [
        "strategy",
        "threshold",
        "holdout_precision",
        "holdout_recall",
        "holdout_f1",
        "holdout_f2",
        "holdout_tp",
        "holdout_fp",
        "holdout_fn",
        "holdout_tn",
    ],
    rename={
        "strategy": "Strategie",
        "threshold": "Seuil",
        "holdout_precision": "Precision",
        "holdout_recall": "Recall",
        "holdout_f1": "F1",
        "holdout_f2": "F2",
        "holdout_tp": "TP",
        "holdout_fp": "FP",
        "holdout_fn": "FN",
        "holdout_tn": "TN",
    },
    formats={
        "holdout_precision": lambda x: pct(x),
        "holdout_recall": lambda x: pct(x),
        "holdout_f1": lambda x: pct(x),
        "holdout_f2": lambda x: pct(x),
    },
)}

**Trois choix possibles.**

- Maximiser F2: seuil **{max_f2['threshold']:.3f}**, recall **{pct(max_f2['holdout_recall'])}**, utile si rater un churner coute tres cher.
- Maximiser F1: seuil **{max_f1['threshold']:.3f}**, compromis global.
- Precision cible 75%: seuil **{target_threshold['threshold']:.3f}**, precision **{pct(target_threshold['holdout_precision'])}**, bon choix si les equipes ne veulent pas contacter trop de faux positifs.
"""
        ),
        image_cell(
            "Arbitrage seuil: precision, recall et F2",
            figures["thresholds"],
            "Le seuil final doit etre relie a un cout metier: cout d'un appel inutile, valeur d'un client sauve, capacite de l'equipe retention.",
        ),
        markdown_cell(
            f"""
## 8. Priorisation par decile de risque

Le scoring n'est pas seulement une prediction individuelle. Il permet surtout de trier les clients pour concentrer l'action.

{table_md(
    deciles,
    ["decile", "n", "churn_rate", "lift", "cumulative_churn_capture"],
    rename={
        "decile": "Decile risque",
        "n": "Clients",
        "churn_rate": "Taux churn",
        "lift": "Lift",
        "cumulative_churn_capture": "Capture cumulative",
    },
    formats={
        "churn_rate": lambda x: pct(x),
        "lift": lambda x: f"{x:.2f}x",
        "cumulative_churn_capture": lambda x: pct(x),
    },
)}

Le premier decile contient **{pct(first_decile['churn_rate'])}** de churn, contre **{pct(churn_rate)}** dans la population. En ciblant seulement les clients les plus risques, la campagne devient beaucoup plus efficace.
"""
        ),
        image_cell(
            "Lift par decile de risque",
            figures["deciles"],
            "Le modele est utile parce qu'il ordonne les clients: le top decile concentre une part disproportionnee des churners.",
        ),
        markdown_cell(
            """
## 9. Recommandations metier

1. Utiliser la **PR-AUC** et le **recall sous contrainte de precision** comme metriques principales.
2. Definir le seuil avec le metier: une campagne large peut utiliser F2, une campagne limitee peut utiliser la precision cible.
3. Commencer par le **top 10% ou top 20%** de clients a risque pour mesurer le ROI.
4. Suivre les resultats par segment: age, nombre de produits, activite client, geographie.
5. Reentrainer et recalibrer le modele si la population client ou les offres changent.

Le score doit aider a prioriser une action humaine; il ne doit pas devenir une decision automatique contre un client.
"""
        ),
        markdown_cell(
            """
## 10. Reproductibilite

Environnement cible du projet:

```powershell
conda activate predict_churn
```

Regenerer toute l'analyse:

```powershell
python scripts\\churn_statistical_analysis.py --data "data\\Caixa Banco.csv"
python scripts\\create_global_linkedin_notebook.py
```

Lancer l'application:

```powershell
streamlit run app.py
```
"""
        ),
        code_cell(
            """
# Cellule de controle rapide si tu veux verifier le notebook localement.
from pathlib import Path
import json
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
summary = json.loads((ROOT / "reports" / "statistical_analysis_summary.json").read_text(encoding="utf-8"))
summary
"""
        ),
    ]

    nb = nbf.v4.new_notebook(cells=cells)
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python (predict_churn)",
            "language": "python",
            "name": "predict_churn",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
        "title": "Prediction du churn client bancaire - analyse globale",
    }
    return nb


def main() -> None:
    data = load_inputs()
    figures = build_figures(data)
    notebook = build_notebook(data, figures)
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, NOTEBOOK_PATH)
    print(NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
