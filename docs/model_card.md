# Fiche modele - Churn Caixa Banco

## Objectif

Predire la probabilite qu'un client quitte la banque afin de prioriser les
actions de retention.

## Usage prevu

- Construire une liste de clients a contacter.
- Comparer les niveaux de risque entre clients.
- Aider les equipes metier a arbitrer les campagnes de retention.

## Usage non prevu

- Prendre une decision automatique sans validation humaine.
- Refuser un service ou penaliser un client.
- Utiliser le score sans recalibration sur des donnees recentes.

## Donnees

Le modele utilise les variables client classiques du jeu Caixa Banco:

- score credit;
- pays;
- genre;
- age;
- anciennete;
- solde;
- nombre de produits;
- possession d'une carte;
- activite client;
- salaire estime.

Les identifiants directs (`RowNumber`, `CustomerId`, `Surname`) sont exclus.

## Modele

Le script compare plusieurs modeles supervises et selectionne le meilleur selon
la PR-AUC en validation croisee. La PR-AUC est privilegiee car la classe churn
est minoritaire.

Le pipeline sauvegarde:

- le preprocessing;
- le classifieur;
- les colonnes utilisees;
- le seuil de decision.

## Seuil de decision

Le seuil par defaut cherche a maximiser le recall sous contrainte de precision.
La precision cible par defaut est `0.75`, ajustable avec:

```powershell
python scripts\train_model.py --data "data\Caixa Banco.csv" --target-precision 0.75
```

## Limites et risques

- Les performances dependent de la fraicheur des donnees.
- Les clients recents ou atypiques peuvent etre moins bien scores.
- Un bon ROC-AUC ne suffit pas: il faut verifier precision, recall et PR-AUC.
- Le seuil doit etre relie au cout metier d'un contact inutile et au cout d'un
  churn non detecte.

## Suivi recommande

- Reentrainer regulierement le modele.
- Suivre la distribution des scores dans le temps.
- Comparer les taux de churn reels par decile de score.
- Verifier les performances par segment important: pays, age, activite.

