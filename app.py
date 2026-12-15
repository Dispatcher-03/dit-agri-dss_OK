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
                "NDWI": float(r["NDWI"]),
                "LST": float(r["LST"]),
                "rendement_tha": float(r["rendement_tha"]),
            }
            for _, r in ref_decade.iterrows()
        }

        for an in range(debut_projection, int(annee_cible) + 1):
            prev_ndvi = None
            prev_pluie = None
            etat_annee_courante = {}

            for d in sorted(etat_n_moins_1.keys()):
                base_prev = etat_n_moins_1[d]

                pluie_sim = max(0.0, base_prev["pluie_10d"] * params["pluie_mult"])
                et0_sim = max(0.1, base_prev["et0_10d"] * params["et0_mult"])
                t_air_sim = base_prev["t_air"] + params["t_air_delta"]
                lst_sim = base_prev["LST"] + params["lst_delta"]
                ndvi_sim = float(np.clip(base_prev["NDVI"] * params["ndvi_mult"], -1.0, 1.0))
                ndwi_sim = float(np.clip(base_prev["NDWI"] + params["ndwi_delta"], -1.0, 1.0))
                bilan_sim = pluie_sim - et0_sim

                ndvi_lag1 = ndvi_sim if prev_ndvi is None else prev_ndvi
                pluie_lag1 = pluie_sim if prev_pluie is None else prev_pluie

                x_row = pd.DataFrame(
                    [
                        {
                            "decade": float(d),
                            "pluie_10d": pluie_sim,
                            "et0_10d": et0_sim,
                            "t_air": t_air_sim,
                            "bilan_hydrique_10d": bilan_sim,
                            "NDVI": ndvi_sim,
                            "NDWI": ndwi_sim,
                            "LST": lst_sim,
                            "ndvi_lag1": ndvi_lag1,
                            "pluie_lag1": pluie_lag1,
                        }
                    ]
                )[FEATURES]

                proba_stress = float(clf.predict_proba(x_row)[0][1])
                pred_stress = int(clf.predict(x_row)[0])
                pred_rdt = float(max(0.0, reg.predict(x_row)[0]))

                rdt_n1 = float(base_prev["rendement_tha"])
                pluie_n1 = float(base_prev["pluie_10d"])
                var_rdt_n1_pct = (
                    round(((pred_rdt - rdt_n1) / abs(rdt_n1)) * 100.0, 1)
                    if abs(rdt_n1) > 1e-9
                    else np.nan
                )
                var_pluie_n1_pct = (
                    round(((pluie_sim - pluie_n1) / abs(pluie_n1)) * 100.0, 1)
                    if abs(pluie_n1) > 1e-9
                    else np.nan
                )

                hist_rdt_d = df_zone[df_zone["decade"] == d]["rendement_tha"].dropna()
                moy_hist_rdt = float(hist_rdt_d.mean()) if not hist_rdt_d.empty else np.nan
                var_vs_hist_pct = (
                    round(((pred_rdt - moy_hist_rdt) / abs(moy_hist_rdt)) * 100.0, 1)
                    if pd.notna(moy_hist_rdt) and abs(moy_hist_rdt) > 1e-9
                    else np.nan
                )

                lignes_proj.append(
                    {
                        "zone_nom": zone_nom,
                        "annee": int(an),
                        "decade": int(d),
                        "type_donnee": f"Projection estimée ({an})",
                        "pluie_10d": round(pluie_sim, 2),
                        "et0_10d": round(et0_sim, 2),
                        "t_air": round(t_air_sim, 2),
                        "bilan_hydrique_10d": round(bilan_sim, 2),
                        "NDVI": round(ndvi_sim, 4),
                        "NDWI": round(ndwi_sim, 4),
                        "LST": round(lst_sim, 2),
                        "ndvi_lag1": round(ndvi_lag1, 4),
                        "pluie_lag1": round(pluie_lag1, 2),
                        "stress_t1": pred_stress,
                        "proba_stress_pct": round(proba_stress * 100, 1),
                        "rendement_tha": round(pred_rdt, 2),
                        "rendement_tha_var_prev_pct": var_rdt_n1_pct,
                        "pluie_10d_var_prev_pct": var_pluie_n1_pct,
                        "rendement_tha_var_moy_ant_pct": var_vs_hist_pct,
                    }
                )

                etat_annee_courante[d] = {
                    "pluie_10d": pluie_sim,
                    "et0_10d": et0_sim,
                    "t_air": t_air_sim,
                    "NDVI": ndvi_sim,
                    "NDWI": ndwi_sim,
                    "LST": lst_sim,
                    "rendement_tha": pred_rdt,
                }
                prev_ndvi = ndvi_sim
                prev_pluie = pluie_sim

            etat_n_moins_1 = etat_annee_courante

    df_proj = pd.DataFrame(lignes_proj)
    df_combine = (
        pd.concat([hist_clean, df_proj], ignore_index=True)
        .sort_values(["annee", "decade"])
        .reset_index(drop=True)
    )
    return df_proj, df_combine


st.title("🌾 Système d'Aide à la Décision Agricole (DIT Agri DSS)")
st.caption(
    "Anticipation du stress hydrique/thermique à t+1 et estimation du rendement (t/ha) — "
    "Extrême-Nord Cameroun (décades 15 à 32)"
)

df = load_dataset()
if df is None:
    st.error(
        "Le fichier `data/demo_agro_sat.csv` est introuvable dans le dépôt. "
        "Ajoutez-le depuis votre Google Drive (`dit_agri_dss_outputs/demo_agro_sat.csv`) pour activer la prédiction."
    )
    st.stop()

clf, reg, model_source = load_models(df)

st.sidebar.header("Paramètres d'analyse")
mode_analyse = st.sidebar.radio(
    "Mode d'analyse",
    ["Historique & Simulation", "Projection future (2027+)"],
)

zones_dispo = sorted(df["zone_nom"].dropna().unique().tolist())
zone_choisie = st.sidebar.selectbox("Commune / Zone", zones_dispo)

if mode_analyse == "Historique & Simulation":
    annees_dispo = sorted(df["annee"].dropna().unique().tolist(), reverse=True)
    annee_choisie = int(st.sidebar.selectbox("Année", annees_dispo))

    df_sub = df[(df["zone_nom"] == zone_choisie) & (df["annee"] == annee_choisie)].sort_values("decade")
    decades_dispo = df_sub["decade"].tolist()
    decade_choisie = int(
        st.sidebar.selectbox(
            "Décade (15–32)",
            decades_dispo,
            help="Décade agricole (période de 10 jours entre fin mai et fin novembre).",
        )
    )
    st.sidebar.caption(f"ℹ️ {formater_aide_decade(decade_choisie)}")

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

    var_prev_rdt = row.get("rendement_tha_var_prev_pct", np.nan)
    var_moy_ant_rdt = row.get("rendement_tha_var_moy_ant_pct", np.nan)
    delta_rdt_txt = (
        f"Réf. {row['rendement_tha']:.2f} t/ha | vs N-1: {var_prev_rdt:+.1f}%"
        if pd.notna(var_prev_rdt)
        else f"Référence obs. : {row['rendement_tha']:.2f} t/ha"
    )

    var_prev_pluie = row.get("pluie_10d_var_prev_pct", np.nan)
    delta_pluie_txt = (
        f"Pluie {pluie_sim:.1f} - ET0 {et0_sim:.1f} | Pluie vs N-1: {var_prev_pluie:+.1f}%"
        if pd.notna(var_prev_pluie)
        else f"Pluie {pluie_sim:.1f} - ET0 {et0_sim:.1f}"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Risque de stress (t+1)",
        "ÉLEVÉ (Alerte)" if pred_stress == 1 else "FAIBLE / NORMAL",
        f"{proba_stress*100:.1f}% proba",
    )
    col2.metric("Rendement estimé", f"{pred_rdt:.2f} t/ha", delta_rdt_txt)
    col3.metric("Bilan hydrique 10j", f"{bilan_sim:.1f} mm", delta_pluie_txt)
    col4.metric("NDVI / LST", f"{ndvi_sim:.2f} / {lst_sim:.1f} °C", f"Source modèle : {model_source}")

    if pd.notna(var_moy_ant_rdt):
        st.caption(
            f"📈 **Variation automatique vs moyenne des années précédentes (< {annee_choisie})** : "
            f"Rendement **{var_moy_ant_rdt:+.1f}%**"
        )

    diag_rdt = analyser_variation_historique(
        df=df,
        zone_nom=zone_choisie,
        decade=decade_choisie,
        valeur_courante=pred_rdt,
        colonne="rendement_tha",
        annee_max_excluse=annee_choisie,
        seuil_variation_pct=15.0,
    )
    if diag_rdt["disponible"]:
        st.caption(f"📊 **Rendement (t/ha)** — {diag_rdt['message']}")

    st.divider()

    st.subheader(f"Évolution décadaire — {zone_choisie} ({annee_choisie})")
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**NDVI et NDWI (décades 15 à 32)**")
        st.line_chart(df_sub.set_index("decade")[["NDVI", "NDWI"]])
    with c_right:
        st.markdown("**Pluie 10j (mm) et Bilan hydrique (mm)**")
        st.line_chart(df_sub.set_index("decade")[["pluie_10d", "bilan_hydrique_10d"]])

    with st.expander("Voir les données décadaires et variations vs années précédentes"):
        cols_affichage = [
            c
            for c in [
                "annee",
                "decade",
                "pluie_10d",
                "pluie_10d_var_prev_pct",
                "et0_10d",
                "bilan_hydrique_10d",
                "NDVI",
                "NDWI",
                "LST",
                "stress_t1",
                "rendement_tha",
                "rendement_tha_var_prev_pct",
                "rendement_tha_var_moy_ant_pct",
            ]
            if c in df_sub.columns
        ]
        st.dataframe(df_sub[cols_affichage], use_container_width=True)

else:
    annee_future = int(st.sidebar.selectbox("Année projetée", [2027, 2028, 2029, 2030]))
    scenario_choisi = st.sidebar.selectbox("Scénario climatique", list(SCENARIOS_FUTURS.keys()))
    decade_focus = int(
        st.sidebar.slider(
            "Décade d'inspection (15–32)",
            15,
            32,
            22,
            help=(
                "Passez la souris pour voir la signification de chaque décade (15 à 32) : "
                "15–18 = levée/semis ; 19–22 = croissance/tallage ; 23–26 = floraison/reproduction ; "
                "27–32 = remplissage/maturation/récoltes."
            ),
        )
    )
    st.sidebar.caption(f"ℹ️ {formater_aide_decade(decade_focus)}")

    st.info(
        f"**Projection chaînée jusqu'en {annee_future} — {zone_choisie}** : chaque année future est estimée "
        f"à partir de l'année précédente (N-1 estimée en attendant les données réelles) et du scénario "
        f"*« {scenario_choisi} »*, puis réunie avec l'historique complet."
    )

    df_proj, df_combine = construire_serie_combinee_avec_projections(
        df_hist=df,
        clf=clf,
        reg=reg,
        zone_nom=zone_choisie,
        annee_cible=annee_future,
        scenario_nom=scenario_choisi,
    )

    df_annee_cible = df_proj[df_proj["annee"] == annee_future].sort_values("decade")
    row_p = df_annee_cible[df_annee_cible["decade"] == decade_focus].iloc[0]

    var_n1_txt = (
        f"vs N-1 estimée : {row_p['rendement_tha_var_prev_pct']:+.1f}%"
        if pd.notna(row_p["rendement_tha_var_prev_pct"])
        else f"Déc. {decade_focus} : {row_p['rendement_tha']:.2f} t/ha"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        f"Risque stress t+1 ({annee_future}, déc. {decade_focus})",
        "ÉLEVÉ (Alerte)" if int(row_p["stress_t1"]) == 1 else "FAIBLE / NORMAL",
        f"{row_p['proba_stress_pct']:.1f}% proba",
    )
    col2.metric(
        f"Rendement moyen ({annee_future})",
        f"{df_annee_cible['rendement_tha'].mean():.2f} t/ha",
        var_n1_txt,
    )
    col3.metric(
        f"Décades en alerte ({annee_future})",
        f"{int(df_annee_cible['stress_t1'].sum())} / {len(df_annee_cible)}",
        f"Bilan déc. {decade_focus} : {row_p['bilan_hydrique_10d']:.1f} mm",
    )
    col4.metric(
        f"NDVI / LST (déc. {decade_focus})",
        f"{row_p['NDVI']:.2f} / {row_p['LST']:.1f} °C",
        f"Source modèle : {model_source}",
    )

    diag_proj = analyser_variation_historique(
        df=df,
        zone_nom=zone_choisie,
        decade=decade_focus,
        valeur_courante=float(row_p["rendement_tha"]),
        colonne="rendement_tha",
        annee_max_excluse=None,
        seuil_variation_pct=15.0,
    )
    if diag_proj["disponible"]:
        st.caption(f"📊 **Comparaison historique (décade {decade_focus}, t/ha)** — {diag_proj['message']}")

    st.divider()

    st.subheader(f"Série unifiée (Historique + Projections jusqu'en {annee_future}) — {zone_choisie}")
    df_annuel_combine = (
        df_combine.groupby(["annee", "type_donnee"], as_index=False)
        .agg(
            rendement_moy_tha=("rendement_tha", "mean"),
            pluie_cumulee_mm=("pluie_10d", "sum"),
            bilan_cumule_mm=("bilan_hydrique_10d", "sum"),
            decades_alerte=("stress_t1", "sum"),
        )
        .sort_values("annee")
    )
    df_annuel_combine["rendement_moy_tha"] = df_annuel_combine["rendement_moy_tha"].round(2)
    df_annuel_combine["pluie_cumulee_mm"] = df_annuel_combine["pluie_cumulee_mm"].round(1)
    df_annuel_combine["bilan_cumule_mm"] = df_annuel_combine["bilan_cumule_mm"].round(1)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Rendement moyen annuel (t/ha) — Historique & Futur**")
        st.line_chart(df_annuel_combine.set_index("annee")[["rendement_moy_tha"]])
    with c_right:
        st.markdown("**Pluie cumulée annuelle (mm) — Historique & Futur**")
        st.line_chart(df_annuel_combine.set_index("annee")[["pluie_cumulee_mm"]])

    st.markdown("**Synthèse annuelle combinée (Historique + Projections)**")
    st.dataframe(df_annuel_combine, use_container_width=True)

    with st.expander("Voir le détail décadaire complet (Historique + Projections)"):
        st.dataframe(df_combine, use_container_width=True)
