"""Nettoyage et construction de variables métier."""
import numpy as np
import pandas as pd

from .config import TARGET, ID_COL, SENSITIVE


def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 365243 jours = valeur sentinelle (retraités / sans emploi)
    df["EMPLOI_ANOMALIE"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    df["AGE_ANS"] = -df["DAYS_BIRTH"] / 365.25
    df["ANCIENNETE_EMPLOI_ANS"] = -df["DAYS_EMPLOYED"] / 365.25

    # Ratios utilisés par les analystes crédit
    df["TAUX_ENDETTEMENT"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_SUR_REVENU"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_SUR_BIEN"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    df["DUREE_ESTIMEE_MOIS"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]

    df["EXT_SOURCE_MOY"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    df["NB_EXT_SOURCE_MANQUANTES"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].isna().sum(axis=1)

    if "BUREAU_DETTE_TOTALE" in df:
        df["BUREAU_DETTE_SUR_REVENU"] = df["BUREAU_DETTE_TOTALE"] / df["AMT_INCOME_TOTAL"]

    df = df.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])
    return df.replace([np.inf, -np.inf], np.nan)


def split_xy(df: pd.DataFrame):
    """Sépare cible, variables explicatives et variables sensibles."""
    y = df[TARGET].astype(int)
    sensitive = df[[c for c in SENSITIVE if c in df]].copy()
    X = df.drop(columns=[TARGET, ID_COL] + list(sensitive.columns))
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    X = clean_categoricals(X, cat_cols)
    return X, y, sensitive, num_cols, cat_cols


def clean_categoricals(X: pd.DataFrame, cat_cols) -> pd.DataFrame:
    """Valeur manquante = catégorie « Inconnu » (à appliquer aussi en production)."""
    X = X.copy()
    X[cat_cols] = X[cat_cols].fillna("Inconnu").astype(str)
    return X
