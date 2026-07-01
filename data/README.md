# Donnees attendues

Place le fichier source dans ce dossier:

```text
data/Caixa Banco.csv
```

Le script accepte aussi un autre chemin via l'option `--data`.

## Schema minimal

Colonnes d'identification optionnelles, supprimees avant modelisation:

- `RowNumber`
- `CustomerId`
- `Surname`

Colonnes explicatives attendues:

- `CreditScore`
- `Geography`
- `Gender`
- `Age`
- `Tenure`
- `Balance`
- `NumOfProducts`
- `HasCrCard`
- `IsActiveMember`
- `EstimatedSalary`

Cible:

- `Exited`: `0` pour client conserve, `1` pour client parti.

## Remarques qualite

- Verifier qu'il n'y a pas de doublons clients non souhaites.
- Verifier que `Exited` contient uniquement les valeurs `0` et `1`.
- Verifier les valeurs aberrantes sur `Age`, `Balance` et `EstimatedSalary`.
- Ne pas utiliser `CustomerId` ou `Surname` comme variables de prediction.

