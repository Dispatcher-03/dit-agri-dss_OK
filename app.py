import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

st.set_page_config(
    page_title="DIT Agri DSS — Optimisation Rendement & Stress Hydrique",
    page_icon="🌾",
    layout="wide",
)

ZONES_LABELS = {
    "Z01": "Kousseri",
    "Z02": "Maga",
    "Z03": "Yagoua",
    "Z04": "Maroua",
    "Z05": "Mora",
    "Z06": "Mokolo",
}

FEATURES = [
    "decade",
    "pluie_10d",
    "et0_10d",
    "t_air",
    "bilan_hydrique_10d",
    "NDVI",
    "NDWI",
    "LST",
    "ndvi_lag1",
    "pluie_lag1",
]


@st.cache_data
def load_dataset():
    for path in ["data/demo_agro_sat.csv", "demo_agro_sat.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            if "zone_nom" not in df.columns and "zone_id" in df.columns:
                df["zone_nom"] = df["zone_id"].map(ZONES_LABELS).fillna(df["zone_id"])
            return df
    return None


@st.cache_resource
def load_models(df):
    clf_path = "models/model_stress.pkl" if os.path.exists("models/model_stress.pkl") else None
    reg_path = "models/model_rendement.pkl" if os.path.exists("models/model_rendement.pkl") else None

    if clf_path and reg_path:
        return joblib.load(clf_path), joblib.load(reg_path), "Modèles pré-entraînés (.pkl)"

    # Repli automatique si les fichiers .pkl ne sont pas encore dans le dépôt
    train_df = df[df["annee"] < 2025]
    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(train_df[FEATURES], train_df["stress_t1"])

    reg = RandomForestRegressor(n_estimators=200, random_state=42)
    reg.fit(train_df[FEATURES], train_df["rendement_tha"])
    return clf, reg, "Entraîné à la volée (2020–2024)"


st.title("🌾 Système d'Aide à la Décision Agricole (DIT Agri DSS)")
st.caption(
    "Anticipation du stress hydrique/thermique à t+1 et estimation du rendement (t/ha) — "
    "Extrême-Nord Cameroun (2020–2025, décades 15 à 32)"
)

df = load_dataset()
if df is None:
    st.error(
        "Le fichier `data/demo_agro_sat.csv` est introuvable dans le dépôt. "
        "Ajoutez-le depuis votre Google Drive (`dit_agri_dss_outputs/demo_agro_sat.csv`) pour activer la prédiction."
    )
    st.stop()

clf, reg, model_source = load_models(df)

# Barre latérale de filtrage et simulation
st.sidebar.header("Paramètres d'analyse")
zones_dispo = sorted(df["zone_nom"].dropna().unique().tolist())
zone_choisie = st.sidebar.selectbox("Commune / Zone", zones_dispo)

annees_dispo = sorted(df["annee"].dropna().unique().tolist(), reverse=True)
annee_choisie = st.sidebar.selectbox("Année", annees_dispo)

df_sub = df[(df["zone_nom"] == zone_choisie) & (df["annee"] == annee_choisie)].sort_values("decade")
decades_dispo = df_sub["decade"].tolist()
decade_choisie = st.sidebar.selectbox("Décade (15–32)", decades_dispo)

row = df_sub[df_sub["decade"] == decade_choisie].iloc[0]

st.sidebar.subheader("Simulation de scénario")
pluie_sim = st.sidebar.slider("Pluie décadaire (mm)", 0.0, 250.0, float(row["pluie_10d"]), step=1.0)
et0_sim = st.sidebar.slider("ET0 décadaire (mm)", 10.0, 90.0, float(row["et0_10d"]), step=0.5)
lst_sim = st.sidebar.slider("LST (°C)", 15.0, 50.0, float(row["LST"]), step=0.5)
ndvi_sim = st.sidebar.slider("NDVI", 0.0, 0.9, float(np.clip(row["NDVI"], 0.0, 0.9)), step=0.01)

bilan_sim = pluie_sim - et0_sim
x_input = pd.DataFrame(
    [
        {
            "decade": float(row["decade"]),
            "pluie_10d": pluie_sim,
            "et0_10d": et0_sim,
            "t_air": float(row["t_air"]),
            "bilan_hydrique_10d": bilan_sim,
            "NDVI": ndvi_sim,
            "NDWI": float(row["NDWI"]),
            "LST": lst_sim,
            "ndvi_lag1": float(row["ndvi_lag1"]),
            "pluie_lag1": float(row["pluie_lag1"]),
        }
    ]
)[FEATURES]

proba_stress = float(clf.predict_proba(x_input)[0][1])
pred_stress = int(clf.predict(x_input)[0])
pred_rdt = float(reg.predict(x_input)[0])

# Cartes indicateurs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Risque de stress (t+1)", "ÉLEVÉ (Alerte)" if pred_stress == 1 else "FAIBLE / NORMAL", f"{proba_stress*100:.1f}% proba")
col2.metric("Rendement estimé", f"{pred_rdt:.2f} t/ha", f"Référence obs. : {row['rendement_tha']:.2f} t/ha")
col3.metric("Bilan hydrique 10j", f"{bilan_sim:.1f} mm", f"Pluie {pluie_sim:.1f} - ET0 {et0_sim:.1f}")
col4.metric("NDVI / LST", f"{ndvi_sim:.2f} / {lst_sim:.1f} °C", f"Source modèle : {model_source}")

st.divider()

# Graphiques de suivi décadaire
st.subheader(f"Évolution décadaire — {zone_choisie} ({annee_choisie})")
c_left, c_right = st.columns(2)
with c_left:
    st.markdown("**NDVI et NDWI (décades 15 à 32)**")
    st.line_chart(df_sub.set_index("decade")[["NDVI", "NDWI"]])
with c_right:
    st.markdown("**Pluie 10j (mm) et Bilan hydrique (mm)**")
    st.line_chart(df_sub.set_index("decade")[["pluie_10d", "bilan_hydrique_10d"]])

with st.expander("Voir les données décadaires de la sélection"):
    st.dataframe(df_sub[["annee", "decade", "pluie_10d", "et0_10d", "bilan_hydrique_10d", "NDVI", "NDWI", "LST", "stress_t1", "rendement_tha"]], use_container_width=True)
