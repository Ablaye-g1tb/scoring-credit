"""Chemins et hypothèses métier du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"

TARGET = "TARGET"          # 1 = défaut de paiement
ID_COL = "SK_ID_CURR"
RANDOM_STATE = 42

# --- Hypothèses métier pour le choix du seuil ---
LGD = 0.45                 # perte en cas de défaut (Bâle, approche fondation)
MARGE_BON_CLIENT = 0.10    # gain sur un crédit remboursé, en % du montant

# --- Grille de score ---
SCORE_BASE = 600           # score pour des cotes bon/mauvais de ODDS_BASE
ODDS_BASE = 50             # 50 bons pour 1 mauvais
PDO = 20                   # points pour doubler les cotes
SCORE_MIN, SCORE_MAX = 300, 850

# Variables exclues du modèle (utilisées seulement pour l'audit d'équité)
SENSITIVE = ["CODE_GENDER"]
