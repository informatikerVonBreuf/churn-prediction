# Prediction du churn client - Caixa Banco

Projet de data mining / machine learning pour predire le risque de churn des
clients bancaires et aider les equipes metier a prioriser les actions de
retention.

## Problematique

Caixa Banco souhaite identifier les clients qui risquent de quitter la banque.
L'objectif n'est pas seulement de classer les clients, mais de produire une
probabilite de churn exploitable par les equipes marketing ou relation client.

Le projet repond donc a trois questions:

1. Quels clients ont le risque de churn le plus eleve ?
2. Quel seuil de decision permet de cibler les clients avec une precision
   acceptable ?
3. Quels facteurs expliquent le plus le risque de churn ?

## Etat du projet

Le notebook `BEST_MODEL.ipynb` contient l'exploration initiale et une demarche
ML solide: split train/test stratifie, validation croisee, baseline,
comparaison de modeles, prise en compte du desequilibre de classes et choix de
seuil.

Ce depot ajoute maintenant une version projet complete et reproductible:

- script d'entrainement local;
- pipeline de preprocessing integre au modele;
- sauvegarde d'un artefact `joblib` avec modele + seuil;
- app Streamlit pour prediction individuelle et scoring CSV;
- documentation de la donnee et de la methode;
- tests smoke pour verifier que le pipeline s'entraine.

## Structure

```text
.
|-- BEST_MODEL.ipynb              # notebook d'exploration initial
|-- app.py                        # interface Streamlit de prediction
|-- data/
|   `-- README.md                 # schema attendu pour le CSV
|-- docs/
|   |-- audit_projet.md           # diagnostic de completude
|   `-- model_card.md             # fiche modele et limites
|-- scripts/
|   `-- train_model.py            # entrainement depuis un CSV
|-- src/
|   `-- churn_model/
|       |-- config.py
|       |-- predict.py
|       `-- training.py
|-- tests/
|   `-- test_training_smoke.py
|-- requirements.txt
`-- .gitignore
```

## Donnees

Le fichier de donnees n'est pas versionne dans ce depot. Place le CSV ici:

```powershell
data\Caixa Banco.csv
```

Le schema attendu est decrit dans `data/README.md`. La cible doit etre la
colonne `Exited`, codee en `0` pour non-churn et `1` pour churn.

## Installation

Version Python conseillee: 3.10 a 3.12.

Avec Conda:

```powershell
conda env create -f environment.yml
conda activate churn-caixa
```

Dans ce depot, un environnement local peut aussi etre active avec:

```powershell
conda activate ".\env"
```

Si Conda bloque sur un certificat SSL, utiliser temporairement l'environnement
local deja cree par clonage offline, puis relancer l'installation complete plus
tard.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Entrainer le modele

```powershell
python scripts\train_model.py --data "data\Caixa Banco.csv"
```

Sorties creees:

- `artifacts/caixa_churn_artifact.joblib`: pipeline complet + seuil;
- `reports/metrics.json`: scores CV, scores holdout et seuil retenu.

Options utiles:

```powershell
python scripts\train_model.py --data "data\Caixa Banco.csv" --target-precision 0.75
python scripts\train_model.py --data "data\Caixa Banco.csv" --no-xgboost
python scripts\train_model.py --data "data\Caixa Banco.csv" --with-slow-models
python scripts\train_model.py --data "data\Caixa Banco.csv" --with-importance
```

## Analyse statistique complete

```powershell
.\env\python.exe scripts\churn_statistical_analysis.py --data "data\Caixa Banco.csv"
python scripts\create_statistical_notebook.py
```

Sorties principales:

- `reports/churn_statistical_report.md`;
- `reports/numeric_tests.csv`;
- `reports/categorical_tests.csv`;
- `reports/model_comparison.csv`;
- `reports/threshold_optimization.csv`;
- `notebooks/statistical_churn_analysis.ipynb`.

## Lancer l'application

Apres entrainement:

```powershell
streamlit run app.py
```

L'app permet:

- une prediction client par client;
- le scoring d'un fichier CSV;
- l'export des clients tries par probabilite de churn.

## Methodologie ML

- Cible: `Exited`.
- Colonnes d'identification retirees: `RowNumber`, `CustomerId`, `Surname`.
- Preprocessing:
  - standardisation des variables numeriques;
  - one-hot encoding des variables categorielles;
  - preprocessing inclus dans le pipeline pour eviter la fuite de donnees.
- Evaluation:
  - test holdout stratifie de 20%;
  - validation croisee stratifiee sur le train;
  - baseline `DummyClassifier`;
  - metrique principale: PR-AUC, adaptee au desequilibre de classes;
  - metriques secondaires: ROC-AUC, F1, precision, recall, balanced accuracy.
- Decision:
  - seuil par defaut optimise pour atteindre une precision cible de 0.75;
  - seuil calcule sur des probabilites out-of-fold du train.

## Lecture metier

Le modele sert a construire une liste priorisee de clients a contacter. Un
score eleve ne signifie pas qu'un client va forcement partir; il indique que le
client ressemble fortement aux profils de churn observes dans l'historique.

Les leviers metier les plus attendus sur ce type de donnees sont:

- age et cycle de vie client;
- nombre de produits detenus;
- activite recente du client;
- solde et salaire estime;
- zone geographique.

## Limites

- Le CSV reel n'est pas inclus dans le depot, donc l'entrainement final doit
  etre relance localement avec `data/Caixa Banco.csv`.
- Le seuil optimal depend du cout d'une campagne de retention et du cout d'un
  faux positif.
- Le modele doit etre revalide si la population client ou l'offre bancaire
  change.
- Les scores ne doivent pas etre utilises comme decision automatique sans
  controle humain.

## Verification

```powershell
python -m py_compile app.py scripts\train_model.py src\churn_model\*.py
pytest
```
