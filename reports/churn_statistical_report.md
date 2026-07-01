# Rapport statistique - Prediction du churn Caixa Banco

## 1. Synthese executive

- Dataset: 10,000 lignes, 14 colonnes.
- Taux de churn: 20.37%. Une accuracy brute peut donc etre trompeuse: une baseline majoritaire atteint deja 79.63%.
- Meilleur modele CV selon PR-AUC: `XGBoost_weighted`.
- Meilleure PR-AUC holdout observee a seuil 0.5: `GradientBoosting_tuned` avec PR-AUC=0.720 et ROC-AUC=0.870.
- Seuil actionnable precision cible: 0.770; holdout precision=0.767, recall=0.501, F2=0.539.
- Le premier decile de risque contient un taux de churn de 84.50%, soit un lift de 4.15x vs population.

## 2. Qualite des donnees

- Valeurs manquantes totales: 0.
- Doublons complets: 0.
- Distribution cible: {'0': 7963, '1': 2037}.

## 3. Tests statistiques numeriques

Tests utilises: Welch t-test, Mann-Whitney U, Kolmogorov-Smirnov, Levene, correlation point-biseriale, Spearman, taille d'effet Cohen d et correction Benjamini-Hochberg.

| feature        | mean_non_churn | mean_churn | cohen_d  | mannwhitney_p | q_mannwhitney | point_biserial_corr |
| -------------- | -------------- | ---------- | -------- | ------------- | ------------- | ------------------- |
| Age            | 37.41          | 44.84      | 0.7391   | 3.21e-230     | 2.568e-229    | 0.2853              |
| IsActiveMember | 0.5546         | 0.3608     | -0.3924  | 6.028e-55     | 2.411e-54     | -0.1561             |
| NumOfProducts  | 1.544          | 1.475      | -0.1189  | 5.275e-36     | 1.407e-35     | -0.04782            |
| Balance        | 7.275e+04      | 9.111e+04  | 0.2964   | 1.116e-28     | 2.232e-28     | 0.1185              |
| CreditScore    | 651.9          | 645.4      | -0.06729 | 0.01987       | 0.03179       | -0.02709            |
| Tenure         | 5.033          | 4.933      | -0.03476 | 0.1622        | 0.2163        | -0.014              |

Lecture: le signe de Cohen d correspond a `moyenne churn - moyenne non-churn`. Les p-values indiquent l'association statistique, pas une causalite.

## 4. Tests categoriels et segments

Tests utilises: chi-square d'independance, Fisher exact quand applicable, Cramer's V, odds ratio par niveau avec correction de Haldane.

| feature        | levels | chi2_p    | q_chi2    | cramers_v |
| -------------- | ------ | --------- | --------- | --------- |
| NumOfProducts  | 4      | 0         | 0         | 0.3878    |
| Geography      | 3      | 3.83e-66  | 1.149e-65 | 0.1736    |
| IsActiveMember | 2      | 5.954e-55 | 1.191e-54 | 0.1561    |
| Gender         | 2      | 1.72e-26  | 2.581e-26 | 0.1065    |
| Tenure         | 11     | 0.1776    | 0.2131    | 0.03728   |
| HasCrCard      | 2      | 0.4754    | 0.4754    | 0.007138  |

Segments les plus a risque, avec au moins 100 clients:

| feature        | level   | n    | churn_rate | lift_vs_dataset | risk_diff_vs_dataset |
| -------------- | ------- | ---- | ---------- | --------------- | -------------------- |
| NumOfProducts  | 3       | 266  | 0.8271     | 4.06            | 0.6234               |
| Geography      | Germany | 2509 | 0.3244     | 1.593           | 0.1207               |
| NumOfProducts  | 1       | 5084 | 0.2771     | 1.361           | 0.07344              |
| IsActiveMember | 0       | 4849 | 0.2685     | 1.318           | 0.06481              |
| Gender         | Female  | 4543 | 0.2507     | 1.231           | 0.04702              |
| Tenure         | 0       | 413  | 0.23       | 1.129           | 0.02632              |
| Tenure         | 1       | 1035 | 0.2242     | 1.1             | 0.02045              |
| Tenure         | 9       | 984  | 0.2165     | 1.063           | 0.01276              |

## 5. Importance statistique et interpretation

Top mutual information:

| feature                | mutual_information |
| ---------------------- | ------------------ |
| num__Age               | 0.07452            |
| num__NumOfProducts     | 0.07001            |
| num__IsActiveMember    | 0.0166             |
| cat__Geography_Germany | 0.014              |
| num__Tenure            | 0.01147            |
| num__Balance           | 0.009441           |
| cat__Gender_Female     | 0.005652           |
| cat__Gender_Male       | 0.005652           |
| num__HasCrCard         | 0.005634           |
| cat__Geography_France  | 0.005539           |

Top coefficients de la regression logistique equilibree:

| feature                | coefficient | odds_ratio_exp_coef | abs_coefficient |
| ---------------------- | ----------- | ------------------- | --------------- |
| num__Age               | 0.8235      | 2.278               | 0.8235          |
| num__IsActiveMember    | -0.4634     | 0.6291              | 0.4634          |
| cat__Geography_Germany | 0.4611      | 1.586               | 0.4611          |
| cat__Gender_Male       | -0.3314     | 0.7179              | 0.3314          |
| cat__Geography_France  | -0.3092     | 0.734               | 0.3092          |
| cat__Geography_Spain   | -0.2617     | 0.7697              | 0.2617          |
| cat__Gender_Female     | 0.2216      | 1.248               | 0.2216          |
| num__Balance           | 0.1798      | 1.197               | 0.1798          |
| num__CreditScore       | -0.06801    | 0.9342              | 0.06801         |
| num__NumOfProducts     | -0.0474     | 0.9537              | 0.0474          |

Top permutation importance du meilleur modele:

| feature         | importance_mean_pr_auc | importance_std |
| --------------- | ---------------------- | -------------- |
| Age             | 0.2576                 | 0.01024        |
| NumOfProducts   | 0.2531                 | 0.009817       |
| IsActiveMember  | 0.09324                | 0.00941        |
| Balance         | 0.06307                | 0.007385       |
| Geography       | 0.04772                | 0.005109       |
| Gender          | 0.0115                 | 0.002079       |
| CreditScore     | 0.001614               | 0.003785       |
| Tenure          | 0.001178               | 0.002381       |
| HasCrCard       | 0.0003062              | 0.0003698      |
| EstimatedSalary | -0.000964              | 0.00375        |

## 6. Challenge des modeles

Comparaison en validation croisee stratifiee, metrique principale PR-AUC:

| model                         | cv_pr_auc_mean | cv_pr_auc_std | cv_roc_auc_mean | cv_f1_mean | cv_recall_mean | cv_precision_mean |
| ----------------------------- | -------------- | ------------- | --------------- | ---------- | -------------- | ----------------- |
| XGBoost_weighted              | 0.6987         | 0.02259       | 0.8639          | 0.6097     | 0.7387         | 0.5197            |
| GradientBoosting_tuned        | 0.6986         | 0.01921       | 0.8653          | 0.5884     | 0.4773         | 0.7676            |
| GradientBoosting              | 0.6984         | 0.02062       | 0.864           | 0.58       | 0.4644         | 0.7726            |
| HistGradientBoosting_balanced | 0.6789         | 0.03216       | 0.8504          | 0.6014     | 0.6485         | 0.5612            |
| RandomForest_balanced         | 0.665          | 0.02205       | 0.8572          | 0.6159     | 0.6693         | 0.5712            |
| ExtraTrees_balanced           | 0.6298         | 0.02515       | 0.8428          | 0.5814     | 0.7374         | 0.4803            |
| LogReg_balanced               | 0.4569         | 0.02851       | 0.7662          | 0.4887     | 0.6859         | 0.3798            |
| Dummy_most_frequent           | 0.2037         | 2.776e-17     | 0.5             | 0          | 0              | 0                 |

Evaluation holdout au seuil 0.5:

| model                         | pr_auc | roc_auc | precision | recall | f1     | f2     | brier   |
| ----------------------------- | ------ | ------- | --------- | ------ | ------ | ------ | ------- |
| GradientBoosting_tuned        | 0.7201 | 0.8705  | 0.788     | 0.484  | 0.5997 | 0.5245 | 0.09886 |
| GradientBoosting              | 0.7186 | 0.8702  | 0.7821    | 0.4939 | 0.6054 | 0.5332 | 0.09931 |
| XGBoost_weighted              | 0.7122 | 0.8653  | 0.5091    | 0.7568 | 0.6087 | 0.6897 | 0.1376  |
| HistGradientBoosting_balanced | 0.6858 | 0.8543  | 0.5544    | 0.6757 | 0.6091 | 0.6474 | 0.1251  |
| RandomForest_balanced         | 0.6834 | 0.8611  | 0.5732    | 0.683  | 0.6233 | 0.6578 | 0.1272  |
| ExtraTrees_balanced           | 0.6542 | 0.8437  | 0.4656    | 0.715  | 0.564  | 0.6458 | 0.1619  |
| LogReg_balanced               | 0.4679 | 0.7772  | 0.3872    | 0.7002 | 0.4987 | 0.6028 | 0.1942  |
| Dummy_most_frequent           | 0.2035 | 0.5     | 0         | 0      | 0      | 0      | 0.2035  |

## 7. Optimisation du seuil

| strategy                | threshold | oof_precision | oof_recall | holdout_precision | holdout_recall | holdout_f1 | holdout_f2 | holdout_tp | holdout_fp | holdout_fn | holdout_tn |
| ----------------------- | --------- | ------------- | ---------- | ----------------- | -------------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| max_f2                  | 0.3981    | 0.4464        | 0.8123     | 0.4334            | 0.8231         | 0.5678     | 0.6976     | 335        | 438        | 72         | 1155       |
| default_0_5             | 0.5       | 0.5196        | 0.7387     | 0.5091            | 0.7568         | 0.6087     | 0.6897     | 308        | 297        | 99         | 1296       |
| max_f1                  | 0.5958    | 0.5989        | 0.6632     | 0.5841            | 0.6658         | 0.6223     | 0.6477     | 271        | 193        | 136        | 1400       |
| precision_at_least_0.65 | 0.6656    | 0.6501        | 0.5951     | 0.6576            | 0.5946         | 0.6245     | 0.6062     | 242        | 126        | 165        | 1467       |
| precision_at_least_0.70 | 0.7224    | 0.7002        | 0.5429     | 0.7197            | 0.5553         | 0.6269     | 0.5819     | 226        | 88         | 181        | 1505       |
| target_precision        | 0.7703    | 0.75          | 0.4896     | 0.7669            | 0.5012         | 0.6062     | 0.5385     | 204        | 62         | 203        | 1531       |
| precision_at_least_0.75 | 0.7703    | 0.75          | 0.4896     | 0.7669            | 0.5012         | 0.6062     | 0.5385     | 204        | 62         | 203        | 1531       |
| precision_at_least_0.80 | 0.8216    | 0.8005        | 0.4258     | 0.8341            | 0.4324         | 0.5696     | 0.4785     | 176        | 35         | 231        | 1558       |

## 8. Conclusion metier

- Le projet doit optimiser PR-AUC et recall sous contrainte de precision, pas l'accuracy.
- Les variables les plus utiles statistiquement et predictivement doivent etre utilisees pour prioriser les campagnes, pas pour prendre une decision automatique.
- Le seuil doit etre choisi avec le metier: plus il est bas, plus on capture de churners, mais plus on contacte de clients qui ne seraient pas partis.
- Une campagne pragmatique peut commencer par les 10% ou 20% clients les plus risques, puis mesurer le taux de churn observe et le ROI.

## 9. Fichiers generes

- `reports/numeric_tests.csv`
- `reports/categorical_tests.csv`
- `reports/categorical_level_effects.csv`
- `reports/mutual_information.csv`
- `reports/logistic_coefficients.csv`
- `reports/model_comparison.csv`
- `reports/holdout_model_comparison.csv`
- `reports/threshold_optimization.csv`
- `reports/decile_lift.csv`
- `reports/permutation_importance.csv`
- `reports/figures/`
- `artifacts/statistical_best_model.joblib`