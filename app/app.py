"""Simulateur de demande de crédit.

Lancer depuis la racine du projet : streamlit run app/app.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import MODELS_DIR  # noqa: E402
from src.features import add_business_features, clean_categoricals  # noqa: E402
from src.scorecard import pd_to_score, score_band  # noqa: E402

st.set_page_config(page_title="Scoring crédit", page_icon="💳", layout="centered")
st.title("💳 Simulateur de demande de crédit")
st.caption("Probabilité de défaut, score et explication de la décision")


@st.cache_resource
def charger():
    return joblib.load(MODELS_DIR / "scoring.joblib")


try:
    bundle = charger()
except FileNotFoundError:
    st.error("Modèle introuvable. Lance d'abord : python -m src.train")
    st.stop()

model, seuil = bundle["model"], bundle["seuil"]

with st.form("demande"):
    c1, c2 = st.columns(2)
    revenu = c1.number_input("Revenu annuel", 10_000, 5_000_000, 180_000, step=10_000)
    credit = c2.number_input("Montant du crédit", 10_000, 5_000_000, 500_000, step=10_000)
    annuite = c1.number_input("Mensualité", 1_000, 500_000, 25_000, step=1_000)
    prix_bien = c2.number_input("Prix du bien", 10_000, 5_000_000, 450_000, step=10_000)
    age = c1.slider("Âge", 20, 70, 35)
    anciennete = c2.slider("Ancienneté dans l'emploi (ans)", 0, 40, 5)
    ext = c1.slider("Score externe (0 = mauvais, 1 = bon)", 0.0, 1.0, 0.5)
    nb_credits = c2.number_input("Crédits passés chez d'autres prêteurs", 0, 50, 0)
    education = c1.selectbox("Niveau d'études", [
        "Secondary / secondary special", "Higher education", "Incomplete higher",
        "Lower secondary", "Academic degree"])
    revenu_type = c2.selectbox("Type de revenu", [
        "Working", "Commercial associate", "Pensioner", "State servant"])
    envoyer = st.form_submit_button("Évaluer la demande")

if envoyer:
    brut = pd.DataFrame([{
        "NAME_CONTRACT_TYPE": "Cash loans", "CNT_CHILDREN": 0,
        "AMT_INCOME_TOTAL": revenu, "AMT_CREDIT": credit, "AMT_ANNUITY": annuite,
        "AMT_GOODS_PRICE": prix_bien, "NAME_INCOME_TYPE": revenu_type,
        "NAME_EDUCATION_TYPE": education, "NAME_FAMILY_STATUS": "Married",
        "NAME_HOUSING_TYPE": "House / apartment", "DAYS_BIRTH": -age * 365.25,
        "DAYS_EMPLOYED": -anciennete * 365.25, "OCCUPATION_TYPE": np.nan,
        "EXT_SOURCE_1": np.nan, "EXT_SOURCE_2": ext, "EXT_SOURCE_3": np.nan,
        "FLAG_OWN_CAR": "N", "FLAG_OWN_REALTY": "Y",
        "BUREAU_NB_CREDITS": nb_credits, "BUREAU_NB_ACTIFS": 0,
        "BUREAU_NB_EN_RETARD": 0, "BUREAU_DETTE_TOTALE": 0,
        "BUREAU_CREDIT_TOTAL": 0, "BUREAU_ANCIENNETE_JOURS": np.nan,
        "SANS_HISTORIQUE": int(nb_credits == 0),
    }])
    X = add_business_features(brut)
    X = X.reindex(columns=bundle["num_cols"] + bundle["cat_cols"])
    X = clean_categoricals(X, bundle["cat_cols"])
    pd_client = float(model.predict_proba(X)[:, 1][0])
    score = int(pd_to_score([pd_client])[0])

    m1, m2, m3 = st.columns(3)
    m1.metric("Probabilité de défaut", f"{pd_client:.1%}")
    m2.metric("Score", score)
    m3.metric("Classe", score_band(score).split(" - ")[0])
    st.write(f"**{score_band(score)}**")

    if pd_client < seuil:
        st.success(f"✅ Demande acceptée (seuil : PD < {seuil:.0%})")
    else:
        st.error(f"❌ Demande refusée (seuil : PD < {seuil:.0%})")

    # Explication locale : SHAP pour LightGBM, coefficient x valeur pour la logistique
    st.subheader("Pourquoi cette décision ?")
    try:
        prep, clf = model.named_steps["prep"], model.named_steps["clf"]
        Xt = prep.transform(X)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        noms = prep.get_feature_names_out()
        if hasattr(clf, "coef_"):
            contrib = clf.coef_[0] * Xt[0]
        else:
            import shap
            sv = shap.TreeExplainer(clf).shap_values(pd.DataFrame(Xt, columns=noms))
            contrib = (sv[1] if isinstance(sv, list) else sv)[0]
        top = pd.Series(contrib, index=noms).sort_values(key=abs, ascending=False).head(6)
        for var, val in top.items():
            sens = "augmente" if val > 0 else "diminue"
            st.write(f"- **{var}** {sens} le risque ({val:+.2f})")
    except Exception as e:  # noqa: BLE001
        st.info(f"Explication indisponible ({e.__class__.__name__}).")
