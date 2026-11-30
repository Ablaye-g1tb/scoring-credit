"""Chargement des données Home Credit et agrégation du bureau de crédit."""
import pandas as pd

from .config import RAW_DIR, ID_COL

APP_COLS = [
    "SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "CODE_GENDER",
    "CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "AMT_GOODS_PRICE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "DAYS_BIRTH",
    "DAYS_EMPLOYED", "OCCUPATION_TYPE", "EXT_SOURCE_1", "EXT_SOURCE_2",
    "EXT_SOURCE_3", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
]


def load_application(path=None, nrows=None) -> pd.DataFrame:
    path = path or RAW_DIR / "application_train.csv"
    return pd.read_csv(path, usecols=APP_COLS, nrows=nrows)


def load_bureau_agg(path=None) -> pd.DataFrame:
    """Résume l'historique de chaque client auprès des autres prêteurs."""
    path = path or RAW_DIR / "bureau.csv"
    b = pd.read_csv(path, usecols=[
        "SK_ID_CURR", "CREDIT_ACTIVE", "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT", "CREDIT_DAY_OVERDUE", "DAYS_CREDIT",
    ])
    b["EST_ACTIF"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["EN_RETARD"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype(int)
    agg = b.groupby(ID_COL).agg(
        BUREAU_NB_CREDITS=("DAYS_CREDIT", "count"),
        BUREAU_NB_ACTIFS=("EST_ACTIF", "sum"),
        BUREAU_NB_EN_RETARD=("EN_RETARD", "sum"),
        BUREAU_DETTE_TOTALE=("AMT_CREDIT_SUM_DEBT", "sum"),
        BUREAU_CREDIT_TOTAL=("AMT_CREDIT_SUM", "sum"),
        BUREAU_ANCIENNETE_JOURS=("DAYS_CREDIT", "min"),
    ).reset_index()
    return agg


def load_dataset(nrows=None, with_bureau=True) -> pd.DataFrame:
    df = load_application(nrows=nrows)
    if with_bureau:
        df = df.merge(load_bureau_agg(), on=ID_COL, how="left")
        # Pas de ligne au bureau = client sans historique : information utile
        df["SANS_HISTORIQUE"] = df["BUREAU_NB_CREDITS"].isna().astype(int)
        df["BUREAU_NB_CREDITS"] = df["BUREAU_NB_CREDITS"].fillna(0)
        # Sans historique = 0 crédit, 0 retard, 0 dette (et non une valeur inconnue)
        for col in ["BUREAU_NB_ACTIFS", "BUREAU_NB_EN_RETARD",
                    "BUREAU_DETTE_TOTALE", "BUREAU_CREDIT_TOTAL"]:
            df[col] = df[col].fillna(0)
    return df