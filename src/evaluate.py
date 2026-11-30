"""Métriques de discrimination et choix du seuil en coût."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from .config import LGD, MARGE_BON_CLIENT


def discrimination_metrics(y_true, pd_pred) -> dict:
    auc = roc_auc_score(y_true, pd_pred)
    fpr, tpr, _ = roc_curve(y_true, pd_pred)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": float(np.max(tpr - fpr))}


def profit_curve(y_true, pd_pred, montants, lgd=LGD, marge=MARGE_BON_CLIENT,
                 seuils=None) -> pd.DataFrame:
    """Résultat attendu si l'on accepte les clients dont la PD < seuil.

    Bon client accepté  -> gain = marge * montant
    Défaut accepté      -> perte = LGD * montant
    Client refusé       -> 0
    """
    y_true = np.asarray(y_true)
    pd_pred = np.asarray(pd_pred)
    montants = np.asarray(montants)
    seuils = seuils if seuils is not None else np.linspace(0.01, 0.6, 60)
    lignes = []
    for s in seuils:
        acc = pd_pred < s
        gain = (marge * montants[acc & (y_true == 0)]).sum()
        perte = (lgd * montants[acc & (y_true == 1)]).sum()
        lignes.append({
            "seuil_pd": s,
            "taux_acceptation": acc.mean(),
            "taux_defaut_acceptes": y_true[acc].mean() if acc.any() else np.nan,
            "resultat": gain - perte,
        })
    out = pd.DataFrame(lignes)
    # Référence : accepter tout le monde
    out["resultat_tout_accepter"] = (
        (marge * montants[y_true == 0]).sum() - (lgd * montants[y_true == 1]).sum()
    )
    return out


def best_threshold(curve: pd.DataFrame) -> pd.Series:
    return curve.loc[curve["resultat"].idxmax()]
