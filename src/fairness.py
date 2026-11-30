"""Audit d'équité : le modèle traite-t-il hommes et femmes de façon comparable ?"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def fairness_report(y_true, pd_pred, groupe, seuil) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "pd": np.asarray(pd_pred),
                       "groupe": np.asarray(groupe)})
    df["accepte"] = df["pd"] < seuil
    lignes = []
    for g, d in df.groupby("groupe"):
        if d["y"].nunique() < 2:
            continue
        bons = d[d["y"] == 0]
        lignes.append({
            "groupe": g,
            "effectif": len(d),
            "taux_defaut_reel": d["y"].mean(),
            "taux_acceptation": d["accepte"].mean(),
            # Égalité des chances : un bon client a-t-il la même chance d'être accepté ?
            "acceptation_bons_clients": bons["accepte"].mean(),
            "AUC": roc_auc_score(d["y"], d["pd"]),
        })
    out = pd.DataFrame(lignes).set_index("groupe")
    # Règle des 4/5 : ratio entre le taux d'acceptation le plus bas et le plus haut
    out.attrs["ratio_impact_disparate"] = (
        out["taux_acceptation"].min() / out["taux_acceptation"].max()
    )
    return out
