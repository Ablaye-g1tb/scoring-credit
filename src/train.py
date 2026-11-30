"""Entraînement d'une régression logistique (référence) et d'un LightGBM.

Usage : python -m src.train [--nrows 50000]
"""
import argparse

import joblib
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import MODELS_DIR, RANDOM_STATE
from .data import load_dataset
from .evaluate import discrimination_metrics, profit_curve, best_threshold
from .features import add_business_features, split_xy


def build_logreg(num_cols, cat_cols) -> Pipeline:
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Inconnu")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))]), cat_cols),
    ])
    return Pipeline([("prep", prep),
                     ("clf", LogisticRegression(max_iter=2000))])


def build_lgbm(num_cols, cat_cols) -> Pipeline:
    prep = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01,
                              sparse_output=False), cat_cols),
    ], verbose_feature_names_out=False)
    clf = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=31,
        min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_lambda=1.0,
        random_state=RANDOM_STATE, verbose=-1,
    )
    return Pipeline([("prep", prep), ("clf", clf)])


def main(nrows=None):
    df = add_business_features(load_dataset(nrows=nrows))
    X, y, sensitive, num_cols, cat_cols = split_xy(df)
    X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(
        X, y, sensitive, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    resultats = {}
    for nom, builder in [("logreg", build_logreg), ("lgbm", build_lgbm)]:
        model = builder(num_cols, cat_cols).fit(X_tr, y_tr)
        pd_te = model.predict_proba(X_te)[:, 1]
        m = discrimination_metrics(y_te, pd_te)
        resultats[nom] = (model, m, pd_te)
        print(f"{nom:7s} AUC={m['AUC']:.3f}  Gini={m['Gini']:.3f}  KS={m['KS']:.3f}")

    meilleur = max(resultats, key=lambda k: resultats[k][1]["AUC"])
    model, _, pd_te = resultats[meilleur]
    # Pas de pondération des classes : on garde des PD calibrées, indispensables
    # pour la grille de score et le calcul du résultat attendu.
    best = best_threshold(profit_curve(y_te, pd_te, X_te["AMT_CREDIT"]))
    print(f"\nModèle retenu : {meilleur}")
    print(f"Seuil optimal PD < {best['seuil_pd']:.2f} | acceptation {best['taux_acceptation']:.1%} "
          f"| défaut chez acceptés {best['taux_defaut_acceptes']:.1%}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "seuil": float(best["seuil_pd"]),
                 "num_cols": num_cols, "cat_cols": cat_cols},
                MODELS_DIR / "scoring.joblib")
    print(f"Modèle sauvegardé dans {MODELS_DIR / 'scoring.joblib'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nrows", type=int, default=None)
    main(p.parse_args().nrows)
