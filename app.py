import os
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

SIGNIFICATION_DECADES = {
    15: ("21–31 mai", "Installation / semis précoces (phase de levée)"),
    16: ("1–10 juin", "Installation / semis précoces (phase de levée)"),
    17: ("11–20 juin", "Installation / semis précoces (phase de levée)"),
    18: ("21–30 juin", "Fin d'installation et levée (semis tardifs / ressemis)"),
    19: ("1–10 juillet", "Croissance végétative active et tallage"),
    20: ("11–20 juillet", "Croissance végétative active et tallage"),
    21: ("21–31 juillet", "Croissance végétative / pic pluviométrique (début)"),
    22: ("1–10 août", "Croissance végétative et tallage (cœur d'hivernage)"),
    23: ("11–20 août", "Phase reproductive (montaison / épiaison / floraison)"),
    24: ("21–31 août", "Phase reproductive (floraison / fécondation — sensibilité max.)"),
    25: ("1–10 septembre", "Phase reproductive (floraison / fécondation — sensibilité max.)"),
    26: ("11–20 septembre", "Fin phase reproductive / début remplissage des grains"),
    27: ("21–30 septembre", "Remplissage des grains et maturation physiologique"),
    28: ("1–10 octobre", "Remplissage des grains et maturation physiologique"),
    29: ("11–20 octobre", "Maturation physiologique / retrait des pluies"),
    30: ("21–31 octobre", "Maturation / pré-récolte"),
    31: ("1–10 novembre", "Maturation tardive et récoltes"),
    32: ("11–20 novembre", "Fin de campagne agricole et récoltes"),
}


def formater_aide_decade(decade: int) -> str:
    periode, phase = SIGNIFICATION_DECADES.get(
        int(decade),
        ("Période décadaire (10 jours)", "Suivi agro-climatique et phénologique"),
    )
    return f"Décade {int(decade)} ({periode}) — {phase}."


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

SCENARIOS_FUTURS = {
    "Année normale (climatologie historique)": {
        "pluie_mult": 1.00,
        "et0_mult": 1.00,
        "lst_delta": 0.0,
        "t_air_delta": 0.0,
        "ndvi_mult": 1.00,
        "ndwi_delta": 0.0,
    },
    "Sécheresse sévère (-35% pluie, +2.5°C LST)": {
        "pluie_mult": 0.65,
        "et0_mult": 1.12,
        "lst_delta": 2.5,
        "t_air_delta": 1.5,
        "ndvi_mult": 0.88,
        "ndwi_delta": -0.08,
    },
    "Démarrage tardif / poche de sécheresse": {
        "pluie_mult": 0.75,
        "et0_mult": 1.08,
        "lst_delta": 1.8,
        "t_air_delta": 1.0,
        "ndvi_mult": 0.92,
        "ndwi_delta": -0.05,
    },
    "Hivernage humide (+20% pluie, -1.0°C LST)": {
        "pluie_mult": 1.20,
        "et0_mult": 0.95,
        "lst_delta": -1.0,
        "t_air_delta": -0.6,
        "ndvi_mult": 1.06,
        "ndwi_delta": 0.05,
    },
}


def enrichir_variations_historiques(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule automatiquement pour chaque commune (zone_nom) et décade (decade) :
    - la variation % par rapport à l'année précédente (N-1),
    - la variation % par rapport à la moyenne des années strictement antérieures.
    """
    df = df.copy()
    if not {"zone_nom", "annee", "decade"}.issubset(df.columns):
        return df

    df["annee"] = pd.to_numeric(df["annee"], errors="coerce")
    df["decade"] = pd.to_numeric(df["decade"], errors="coerce")
    df = df.sort_values(["zone_nom", "decade", "annee"]).reset_index(drop=True)

    colonnes_cibles = [
        c for c in ["rendement_tha", "pluie_10d", "bilan_hydrique_10d", "NDVI", "LST"] if c in df.columns
    ]

    for col in colonnes_cibles:
        var_prev_pct = []
        var_moy_ant_pct = []

        for _, grp in df.groupby(["zone_nom", "decade"], sort=False):
            s = grp[col].astype(float)
            prev_s = s.shift(1)

            cum_sum_prev = s.cumsum().shift(1)
            cum_cnt_prev = pd.Series(np.arange(len(s)), index=s.index, dtype=float)
            moy_prev_s = cum_sum_prev / cum_cnt_prev.replace(0, np.nan)

            pct_prev = np.where(
                prev_s.notna() & (prev_s.abs() > 1e-9),
                ((s - prev_s) / prev_s.abs()) * 100.0,
                np.nan,
            )
            pct_moy = np.where(
                moy_prev_s.notna() & (moy_prev_s.abs() > 1e-9),
                ((s - moy_prev_s) / moy_prev_s.abs()) * 100.0,
                np.nan,
            )

            var_prev_pct.extend(pct_prev.tolist())
            var_moy_ant_pct.extend(pct_moy.tolist())

        df[f"{col}_var_prev_pct"] = np.round(var_prev_pct, 1)
        df[f"{col}_var_moy_ant_pct"] = np.round(var_moy_ant_pct, 1)

    return df.sort_values(["zone_nom", "annee", "decade"]).reset_index(drop=True)


@st.cache_data
def load_dataset():
    for path in ["data/demo_agro_sat.csv", "demo_agro_sat.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            if "zone_nom" not in df.columns and "zone_id" in df.columns:
                df["zone_nom"] = df["zone_id"].map(ZONES_LABELS).fillna(df["zone_id"])
            return enrichir_variations_historiques(df)
    return None


@st.cache_resource
def load_models(df):
    annees_tri = sorted(df["annee"].dropna().unique().tolist())
    if len(annees_tri) >= 2 and annees_tri[-1] >= 2025:
        annee_cutoff = annees_tri[-1]
    else:
        annee_cutoff = 2025

    train_df = df[df["annee"] < annee_cutoff].dropna(subset=FEATURES + ["stress_t1", "rendement_tha"])
    if train_df.empty:
        train_df = df.dropna(subset=FEATURES + ["stress_t1", "rendement_tha"])

    clf = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
    clf.fit(train_df[FEATURES], train_df["stress_t1"])

    reg = RandomForestRegressor(n_estimators=150, random_state=42)
    reg.fit(train_df[FEATURES], train_df["rendement_tha"])

    min_an = int(train_df["annee"].min())
    max_an = int(train_df["annee"].max())
    return clf, reg, f"RandomForest (entraîné sur {min_an}–{max_an})"


def analyser_variation_historique(
    df: pd.DataFrame,
    zone_nom: str,
    decade: int,
    valeur_courante: float,
    colonne: str = "rendement_tha",
    annee_max_excluse: int | None = None,
    seuil_variation_pct: float = 15.0,
) -> dict:
    """
    Calcule un intervalle historique et une probabilité empirique de variation
    à partir de toutes les années précédentes disponibles pour une commune et une décade données.
    """
    masque = (df["zone_nom"] == zone_nom) & (df["decade"] == decade)
    if annee_max_excluse is not None and "annee" in df.columns:
        masque = masque & (df["annee"] < annee_max_excluse)

    hist = df.loc[masque, colonne].dropna()
    if hist.empty:
        return {
            "disponible": False,
            "message": "Historique antérieur insuffisant pour estimer la variation.",
        }

    moy = float(hist.mean())
    p25, p75 = [float(x) for x in np.percentile(hist, [25, 75])]
    val_min, val_max = float(hist.min()), float(hist.max())

    ecart_abs = valeur_courante - moy
    ecart_pct = (ecart_abs / abs(moy) * 100.0) if abs(moy) > 1e-9 else 0.0

    if abs(moy) > 1e-9:
        variations_pct = (hist - moy).abs() / abs(moy) * 100.0
        prob_variation_forte = float((variations_pct >= seuil_variation_pct).mean() * 100.0)
    else:
        prob_variation_forte = 0.0

    prob_inferieur_ou_egal = float((hist <= valeur_courante).mean() * 100.0)

    if ecart_pct <= -seuil_variation_pct:
        tendance = f"en retrait notable ({ecart_pct:+.1f}% vs moyenne des années précédentes : {moy:.2f})"
    elif ecart_pct >= seuil_variation_pct:
        tendance = f"en hausse notable ({ecart_pct:+.1f}% vs moyenne des années précédentes : {moy:.2f})"
    else:
        tendance = f"proche de la normale des années précédentes ({ecart_pct:+.1f}% vs moyenne : {moy:.2f})"

    message = (
        f"Sur {len(hist)} année(s) antérieure(s) (décade {decade} à {zone_nom}), "
        f"la valeur est {tendance}. Intervalle typique (P25–P75) : [{p25:.2f} ; {p75:.2f}] "
        f"(plage : {val_min:.2f} à {val_max:.2f}). "
        f"Fréquence historique d'un écart ≥ ±{seuil_variation_pct:.0f}% : {prob_variation_forte:.0f}% "
        f"(rang inférieur ou égal : {prob_inferieur_ou_egal:.0f}%)."
    )

    return {
        "disponible": True,
        "moyenne": moy,
        "p25": p25,
        "p75": p75,
        "min": val_min,
        "max": val_max,
        "prob_variation_forte": prob_variation_forte,
        "prob_inferieur_ou_egal": prob_inferieur_ou_egal,
        "message": message,
    }


def construire_serie_combinee_avec_projections(
    df_hist: pd.DataFrame,
    clf,
    reg,
    zone_nom: str,
    annee_cible: int,
    scenario_nom: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construit une projection chaînée année par année depuis la dernière année réelle
    jusqu'à `annee_cible` (chaque année N utilise l'année N-1 estimée en attendant les données réelles),
    puis retourne (df_projections_uniquement, df_combine_historique_et_futur).
    """
    params = SCENARIOS_FUTURS[scenario_nom]
    df_zone = df_hist[df_hist["zone_nom"] == zone_nom].sort_values(["annee", "decade"]).copy()

    hist_clean = df_zone.copy()
    hist_clean["type_donnee"] = "Historique (Réel)"
    hist_clean["proba_stress_pct"] = np.where(
        hist_clean["stress_t1"].notna(),
        np.where(hist_clean["stress_t1"] == 1, 80.0, 20.0),
        np.nan,
    )

    ref_decade = (
        df_zone.groupby("decade", as_index=False)[
            ["pluie_10d", "et0_10d", "t_air", "NDVI", "NDWI", "LST", "rendement_tha"]
        ]
        .mean()
        .sort_values("decade")
    )

    derniere_annee_reelle = int(df_zone["annee"].max()) if not df_zone.empty else 2025
    debut_projection = max(derniere_annee_reelle + 1, 2027)

    lignes_proj = []

    if annee_cible >= debut_projection:
        etat_n_moins_1 = {
            int(r["decade"]): {
                "pluie_10d": float(r["pluie_10d"]),
                "et0_10d": float(r["et0_10d"]),
                "t_air": float(r["t_air"]),
                "NDVI": float(r["NDVI"]),
                "NDWI": float
