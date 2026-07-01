# Audit du projet

## Diagnostic initial

Le depot contenait uniquement `BEST_MODEL.ipynb`. Le notebook repondait deja en
partie a la problematique de churn, car il incluait:

- une cible claire: `Exited`;
- une suppression des identifiants non predictifs;
- une validation croisee stratifiee;
- une baseline `DummyClassifier`;
- plusieurs modeles candidats;
- une metrique principale adaptee au desequilibre: PR-AUC;
- un seuil de decision optimise selon une precision cible;
- une sauvegarde du pipeline final.

## Points qui manquaient pour un vrai projet complet

- Pas de `README.md` expliquant la problematique, l'installation et l'usage.
- Pas de `requirements.txt`.
- Pas de structure `src/` reutilisable.
- Pas de script d'entrainement executable hors notebook.
- Pas d'application locale propre.
- Pas de documentation du schema de donnees.
- Pas de tests de non-regression.
- Cellules finales dependantes de Google Colab, `localtunnel` et chemins Drive.
- Donnee absente du depot.

## Corrections apportees

- Creation d'un package `churn_model`.
- Extraction de la logique ML dans `src/churn_model/training.py`.
- Ajout d'un script CLI `scripts/train_model.py`.
- Ajout d'une app Streamlit `app.py`.
- Ajout d'une fiche modele dans `docs/model_card.md`.
- Ajout de tests smoke dans `tests/test_training_smoke.py`.
- Ajout d'une documentation du CSV dans `data/README.md`.
- Ajout d'une configuration `.gitignore` pour eviter de versionner donnees et
  artefacts.

## Evaluation de la reponse a la problematique

Le projet repond maintenant mieux a la problematique parce qu'il ne se limite
plus a entrainer un modele. Il couvre aussi l'exploitation metier:

- score de risque par client;
- seuil de decision explicite;
- priorisation des clients;
- possibilite de scorer un fichier complet;
- interpretation et limites documentees.

## Points a finaliser avec les donnees reelles

- Relancer l'entrainement sur `data/Caixa Banco.csv`.
- Verifier les scores dans `reports/metrics.json`.
- Comparer le seuil 0.75 de precision avec le budget de campagne reel.
- Ajouter les graphiques finaux dans un rapport si le projet doit etre rendu
  sous forme academique.
- Ajouter une matrice cout/benefice si le jury attend une justification
  business plus quantitative.

