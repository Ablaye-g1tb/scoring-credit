# Scoring crédit pour des clients à historique bancaire limité

Modèle de probabilité de défaut, grille de score et règle d'acceptation, avec explication des décisions et contrôle de l'équité.
**Démo en ligne :** https://https://scoring-credit-dieng.streamlit.app/

## Contexte

Au Sénégal, la grande majorité des adultes utilise des services financiers, mais peu ont un compte bancaire. Selon le rapport 2025 de la BCEAO sur l'inclusion financière, le taux d'inclusion financière atteint 88 %, alors que le taux de bancarisation strict n'est que de 27,4 %. L'essentiel de l'activité financière passe par le mobile money et la microfinance.

Pour une banque, ces clients sont difficiles à évaluer : pas de bulletin de salaire, peu ou pas d'historique de crédit. Faute d'information, ils sont souvent refusés, y compris ceux qui auraient remboursé.

Ce projet pose la question suivante : peut-on estimer le risque de ces clients de façon fiable, et en déduire une politique de crédit qui accepte davantage de demandes sans dégrader la rentabilité ?

## Données

Home Credit Default Risk (Kaggle) : 307 511 demandes de crédit, dont 8,1 % ont abouti à un défaut de paiement. Home Credit prête justement à des clients peu bancarisés, et 14,3 % des demandeurs n'ont aucun historique auprès d'autres prêteurs.

Fichiers utilisés : `application_train.csv` (demandes de crédit) et `bureau.csv` (crédits passés auprès d'autres prêteurs), à placer dans `data/raw/`. Ils ne sont pas versionnés.

## Démarche

1. **Exploration** : taux de défaut, clients avec et sans historique, analyse des valeurs manquantes (le fait qu'une valeur manque est lui-même lié au défaut, test du khi-deux à l'appui).
2. **Variables métier** : taux d'endettement, montant emprunté par rapport au revenu et au prix du bien, durée du prêt, ancienneté dans l'emploi, résumé de l'historique auprès d'autres prêteurs.
3. **Modélisation** : régression logistique (modèle de référence en banque) et LightGBM, évalués avec l'AUC, le Gini et le KS.
4. **Explicabilité** : SHAP, pour l'ensemble des clients et pour un client donné.
5. **Grille de score** : conversion de la probabilité de défaut en score de 300 à 850 points et en cinq classes de risque.
6. **Seuil d'acceptation** : choisi pour maximiser le résultat de la banque (marge de 10 % sur un crédit remboursé, perte de 45 % du montant en cas de défaut).
7. **Équité** : comparaison des décisions entre hommes et femmes. Le sexe n'est pas utilisé par le modèle.

## Résultats

| Modèle | AUC | Gini | KS |
|---|---|---|---|
| Régression logistique | 0,747 | 0,494 | 0,364 |
| LightGBM | 0,769 | 0,539 | 0,401 |

LightGBM est retenu. Un Gini de 0,54 est un bon niveau pour un scoring de particuliers.

Grille de score (jeu de test) :

| Classe | Part des clients | Taux de défaut |
|---|---|---|
| A - Risque très faible | 28,5 % | 1,8 % |
| B - Risque faible | 27,8 % | 4,3 % |
| C - Risque modéré | 18,3 % | 7,7 % |
| D - Risque élevé | 16,7 % | 14,2 % |
| E - Risque très élevé | 8,6 % | 29,9 % |

Politique d'acceptation : avec un seuil de 16 % de probabilité de défaut, la banque accepte 87 % des demandes. Le taux de défaut des clients acceptés tombe à 5,4 %, contre 8,1 % si elle accepte tout le monde, et le résultat est supérieur d'environ 8,5 %.

Principaux facteurs de risque : les scores de crédit externes, la durée du prêt et l'ancienneté dans l'emploi. Emprunter plus que le prix du bien et avoir déjà plusieurs crédits en cours augmentent le risque. Les clients sans historique sont un peu plus risqués (10,1 % de défaut contre 7,7 %), mais 90 % d'entre eux remboursent : le modèle ne les exclut pas en bloc.

Équité : le rapport entre les taux d'acceptation des hommes et des femmes est de 0,93, au-dessus du seuil de 0,8 de la règle des 4/5. Le modèle classe aussi bien les deux groupes (AUC de 0,77 et 0,76). Parmi les bons clients, les hommes sont un peu moins souvent acceptés (86 % contre 91 %), un écart à suivre en cas d'utilisation réelle.

## Limites

- Les données proviennent d'un prêteur étranger : les chiffres ne sont pas transposables tels quels au marché sénégalais, la méthode l'est.
- Le modèle n'a pas été validé dans le temps, sur des crédits plus récents.
- Pour les clients du secteur informel, les données les plus utiles seraient d'autres sources, comme les flux de mobile money, le paiement des factures ou l'historique en microfinance.

## Structure du projet

```
scoring-credit/
├── data/raw/                  données Kaggle (non versionnées)
├── notebooks/
│   └── scoring_credit.ipynb   analyse complète, de l'exploration à la conclusion
├── src/
│   ├── config.py              chemins et hypothèses (marge, perte en cas de défaut, grille)
│   ├── data.py                chargement et résumé de l'historique de crédit
│   ├── features.py            variables métier
│   ├── train.py               entraînement des deux modèles
│   ├── evaluate.py            AUC, Gini, KS, choix du seuil
│   ├── scorecard.py           grille de score
│   └── fairness.py            audit d'équité
├── app/app.py                 simulateur Streamlit d'une demande de crédit
├── models/                    modèle entraîné (non versionné)
└── requirements.txt
```

## Lancer le projet

Sous Windows (PowerShell) :

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
# placer application_train.csv et bureau.csv dans data\raw\
python -m src.train          # entraîne et sauvegarde le modèle
streamlit run app/app.py     # lance le simulateur
```

## Auteur

Abdoulaye DIENG, Data Scientist · [LinkedIn](https://linkedin.com/in/abdoulaye-dieng-640935270) · [GitHub](https://github.com/Ablaye-g1tb)
