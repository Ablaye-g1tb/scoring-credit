"""Conversion d'une probabilité de défaut en score à points.

score = offset + factor * ln(cotes), avec cotes = (1 - PD) / PD
factor = PDO / ln(2) : il faut PDO points pour doubler les cotes.
"""
import numpy as np

from .config import SCORE_BASE, ODDS_BASE, PDO, SCORE_MIN, SCORE_MAX

FACTOR = PDO / np.log(2)
OFFSET = SCORE_BASE - FACTOR * np.log(ODDS_BASE)


def pd_to_score(pd_pred):
    p = np.clip(np.asarray(pd_pred, dtype=float), 1e-6, 1 - 1e-6)
    score = OFFSET + FACTOR * np.log((1 - p) / p)
    return np.clip(np.round(score), SCORE_MIN, SCORE_MAX).astype(int)


def score_to_pd(score):
    odds = np.exp((np.asarray(score, dtype=float) - OFFSET) / FACTOR)
    return 1 / (1 + odds)


# Classes définies en PD, puis traduites en score (taux de défaut moyen ~8 %)
CLASSES = [(0.03, "A - Risque très faible"), (0.06, "B - Risque faible"),
           (0.10, "C - Risque modéré"), (0.20, "D - Risque élevé")]


def score_band(score) -> str:
    p = float(score_to_pd(score))
    for borne, libelle in CLASSES:
        if p < borne:
            return libelle
    return "E - Risque très élevé"
