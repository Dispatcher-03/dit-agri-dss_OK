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

st.title("🌾 Système d'Aide à la Décision Agricole (DIT Agri DSS)")
st.caption(
    "Anticipation du stress hydrique/thermique à t+1 et estimation du rendement (t/ha) — "
    "Extrême-Nord Cameroun (décades 15 à 32, mois de Mai à Septembre)"
)


def afficher_dataframe_compatible(df_obj):
    try:
        st.dataframe(df_obj, width="stretch")
    except TypeError:
        st.dataframe(df_obj, use_container_width=True)


ZONES_LABELS = {
    "Z01": "Kousseri",
    "Z02": "Maga",
    "Z03": "Yagoua",
    "Z04": "Maroua",
    "Z05": "Mora",
    "Z06": "Mokolo",
}

# Mapping des décades 15 à 32 sur les mois de Mai à Septembre (3 décades par mois + décades de transition)
DECADES_MAI_SEPTEMBRE = {
    15: ("Mai", "Début / 21–31 mai", "Installation / semis précoces (phase de levée)"),
    16: ("Mai", "1–10 juin (période Mai–Juin)", "Installation / semis précoces (phase de levée)"),
    17: ("Juin", "11–20 juin", "Installation / semis précoces (phase de levée)"),
    18: ("Juin", "21–30 juin", "Fin d'installation et levée (semis tardifs / ressemis)"),
    19: ("Juin", "1–10 juillet (Juin–Juillet)", "Croissance végétative active et tallage"),
    20: ("Juillet", "11–20 juillet", "Croissance végétative active et tallage"),
    21: ("Juillet", "21–31 juillet", "Croissance végétative / pic pluviométrique (début)"),
    22: ("Juillet", "1–10 août (Juillet–Août)", "Croissance végétative et tallage (cœur d'hivernage)"),
    23: ("Août", "11–20 août", "Phase reproductive (montaison / épiaison / floraison)"),
    24: ("Août", "21–31 août", "Phase reproductive (floraison / fécondation — sensibilité max.)"),
    25: ("Août", "1–10 septembre (Août–Septembre)", "Phase reproductive (floraison / fécondation — sensibilité max.)"),
    26: ("Septembre", "11–20 septembre", "Fin phase reproductive / début remplissage des grains"),
    27: ("Septembre", "21–30 septembre", "Remplissage des grains et maturation physiologique"),
    28: ("Septembre", "1–10 octobre (fin Septembre)", "Remplissage des grains et maturation physiologique"),
    29: ("Septembre", "11–20 octobre (fin Septembre)", "Maturation physiologique / retrait des pluies"),
    30: ("Septembre", "21–31 octobre (fin Septembre)", "Maturation / pré-récolte"),
    31: ("Septembre", "1–10 novembre (fin Septembre)", "Maturation tardive et récoltes"),
    32: ("Septembre", "11–20 novembre (fin Septembre)", "Fin de campagne agricole et récoltes"),
}

MOIS_ORDRE = ["Mai", "Juin", "Juillet", "Août", "Septembre"]


def obtenir_mois_decade(decade: int) -> str:
    d = int(decade)
    if d in DECADES_MAI_SEPTEMBRE:
        return DECADES_MAI_SEPTEMBRE[d][0]
    if d <= 16:
        return "Mai"
    if d <= 19:
        return "Juin"
    if d <= 22:
        return "Juillet"
    if d <= 25:
        return "Août"
    return "Septembre"


def formater_aide_decade(decade: int) -> str:
    d = int(decade)
    mois, periode, phase = DECADES_MAI_SEPTEMBRE.get(
        d,
        (obtenir_mois_decade(d), "Période décadaire (10 jours)", "Suivi agro-climatique et phénologique"),
    )
    return f"Décade {d} — Mois : {mois} ({periode}) — {phase}."


def formater_libelle_decade_mois(decade: int) -> str:
    d = int(decade)
    return f"Déc. {d} ({obtenir_mois_decade(d)})"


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
    df = df.copy()
    if not {"zone_nom", "annee", "decade"}.issubset(df.columns):
        return df

    df["annee"] = pd.to_numeric(df["annee"], errors="coerce")
    df["decade"] = pd.to_numeric(df["decade"], errors="coerce")
    df = df.dropna(subset=["annee", "decade"]).sort_values(["zone_nom", "decade", "annee"]).reset_index(drop=True)
    df["mois_campagne"] = df["decade"].apply(lambda x: obtenir_mois_decade(int(x)))

    colonnes_cibles = [
        c for c in ["rendement_tha", "pluie_10d", "bilan_hydrique_10d", "NDVI", "LST"] if c in df.columns
    ]

    for col in colonnes_cibles:
        var_prev_pct = []
        var_moy_ant_pct = []

        for _, grp in df.groupby(["zone_nom", "decade"], sort=False):
            s = pd.to_numeric(grp[col], errors="coerce").astype(float)
            prev_s = s.shift(1)
            moy_prev_s = s.shift(1).expanding().mean()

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


def generer_dataset_secours() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    zones = ["Kousseri", "Maga", "Yagoua", "Maroua", "Mora", "Mokolo"]
    annees = [2020, 2021, 2022, 2023, 2024, 2025]
    decades = list(range(15, 33))
    rows = []
    for z in zones:
        for an in annees:
            prev_ndvi = 0.25
            prev_pluie = 10.0
            for d in decades:
                pic = np.exp(-0.5 * ((d - 23.0) / 3.5) ** 2)
                pluie = max(0.0, float(rng.normal(12.0 + 95.0 * pic, 18.0)))
                et0 = max(2.0, float(rng.normal(52.0 - 12.0 * pic, 5.0)))
                t_air = float(rng.normal(31.5 - 3.2 * pic, 1.5))
                lst = float(rng.normal(38.0 - 6.5 * pic, 2.5))
                ndvi = float(np.clip(0.18 + 0.45 * pic + rng.normal(0, 0.04), 0.05, 0.85))
                ndwi = float(np.clip(-0.15 + 0.35 * pic + rng.normal(0, 0.05), -0.5, 0.6))
                bilan = pluie - et0
                stress = 1 if (bilan < -15.0 or lst > 39.5) else 0
                rdt = max(
                    0.2,
                    float(
                        1.1
                        + 1.4 * pic
                        + 0.004 * bilan
                        - 0.03 * max(0.0, lst - 36.0)
                        + rng.normal(0, 0.15)
                    ),
                )
                rows.append(
                    {
                        "zone_nom": z,
                        "annee": an,
                        "decade": d,
                        "mois_campagne": obtenir_mois_decade(d),
                        "pluie_10d": round(pluie, 2),
                        "et0_10d": round(et0, 2),
                        "t_air": round(t_air, 2),
                        "bilan_hydrique_10d": round(bilan, 2),
                        "NDVI": round(ndvi, 4),
                        "NDWI": round(ndwi, 4),
                        "LST": round(lst, 2),
                        "ndvi_lag1": round(prev_ndvi, 4),
                        "pluie_lag1": round(prev_pluie, 2),
                        "stress_t1": stress,
                        "rendement_tha": round(rdt, 2),
                    }
                )
                prev_ndvi = ndvi
                prev_pluie = pluie
    return enrichir_variations_historiques(pd.DataFrame(rows))


@st.cache_data
def load_dataset():
    for path in [
        "data/demo_agro_sat_2026.csv",
        "demo_agro_sat_2026.csv",
        "data/demo_agro_sat.csv",
        "demo_agro_sat.csv",
    ]:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path, sep=None, engine="python")
                if df.empty:
                    continue
                if "zone_nom" not in df.columns and "zone_id" in df.columns:
                    df["zone_nom"] = df["zone_id"].map(ZONES_LABELS).fillna(df["zone_id"])
                return enrichir_variations_historiques(df)
            except Exception as exc:
                st.warning(f"Lecture impossible de `{path}` : {exc}")
                continue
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

    mois_label = obtenir_mois_decade(decade)
    message = (
        f"Sur {len(hist)} année(s) antérieure(s) (décade {decade} — {mois_label} à {zone_nom}), "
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


def simuler_annee_decade(
    df_zone: pd.DataFrame,
    base_etat: dict[int, dict[str, float]],
    clf,
    reg,
    zone_nom: str,
    annee: int,
    type_label: str,
    params: dict[str, float],
) -> tuple[list[dict], dict[int, dict[str, float]]]:
    lignes = []
    prev_ndvi = None
    prev_pluie = None
    etat_annee_courante: dict[int, dict[str, float]] = {}

    for d in sorted(base_etat.keys()):
        base_prev = base_etat[d]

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

        probs_row = clf.predict_proba(x_row)[0]
        if hasattr(clf, "classes_") and 1 in list(clf.classes_):
            idx_1 = list(clf.classes_).index(1)
            proba_stress = float(probs_row[idx_1])
        else:
            proba_stress = float(probs_row[-1])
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

        lignes.append(
            {
                "zone_nom": zone_nom,
                "annee": int(annee),
                "decade": int(d),
                "mois_campagne": obtenir_mois_decade(int(d)),
                "type_donnee": type_label,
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

    return lignes, etat_annee_courante


def construire_serie_combinee_avec_projections(
    df_hist: pd.DataFrame,
    clf,
    reg,
    zone_nom: str,
    annee_cible: int,
    scenario_nom: str,
    inclure_2026_precedent: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    params = SCENARIOS_FUTURS[scenario_nom]
    df_zone = df_hist[df_hist["zone_nom"] == zone_nom].sort_values(["annee", "decade"]).copy()
    df_zone["mois_campagne"] = df_zone["decade"].apply(lambda x: obtenir_mois_decade(int(x)))

    hist_clean = df_zone.copy()
    hist_clean["type_donnee"] = np.where(
        hist_clean["annee"] == 2026,
        "Historique 2026 (base N-1)",
        "Historique (Réel)",
    )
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

    etat_base: dict[int, dict[str, float]] = {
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

    lignes_2026_estimees: list[dict] = []
    a_2026_dans_hist = not hist_clean[hist_clean["annee"] == 2026].empty

    if a_2026_dans_hist:
        df_2026 = hist_clean[hist_clean["annee"] == 2026]
        etat_n_moins_1 = dict(etat_base)
        for _, r in df_2026.iterrows():
            d = int(r["decade"])
            etat_n_moins_1[d] = {
                "pluie_10d": float(r["pluie_10d"]),
                "et0_10d": float(r["et0_10d"]),
                "t_air": float(r["t_air"]),
                "NDVI": float(r["NDVI"]),
                "NDWI": float(r["NDWI"]),
                "LST": float(r["LST"]),
                "rendement_tha": float(r["rendement_tha"]),
            }
    elif inclure_2026_precedent and etat_base:
        df_2025 = hist_clean[hist_clean["annee"] == 2025]
        if not df_2025.empty:
            for _, r in df_2025.iterrows():
                d = int(r["decade"])
                if d in etat_base:
                    etat_base[d] = {
                        "pluie_10d": float(r["pluie_10d"]),
                        "et0_10d": float(r["et0_10d"]),
                        "t_air": float(r["t_air"]),
                        "NDVI": float(r["NDVI"]),
                        "NDWI": float(r["NDWI"]),
                        "LST": float(r["LST"]),
                        "rendement_tha": float(r["rendement_tha"]),
                    }
        lignes_2026_estimees, etat_2026 = simuler_annee_decade(
            df_zone=df_zone,
            base_etat=etat_base,
            clf=clf,
            reg=reg,
            zone_nom=zone_nom,
            annee=2026,
            type_label="Historique 2026 estimé (base N-1)",
            params=params,
        )
        etat_n_moins_1 = etat_2026
    else:
        etat_n_moins_1 = dict(etat_base)

    df_2026_df = pd.DataFrame(lignes_2026_estimees)
    df_precedent_et_hist = (
        pd.concat([hist_clean, df_2026_df], ignore_index=True)
        .sort_values(["annee", "decade"])
        .reset_index(drop=True)
    )

    lignes_proj: list[dict] = []
    debut_projection = 2027

    if annee_cible >= debut_projection and etat_n_moins_1:
        for an in range(debut_projection, int(annee_cible) + 1):
            lignes_an, etat_annee_courante = simuler_annee_decade(
                df_zone=df_precedent_et_hist,
                base_etat=etat_n_moins_1,
                clf=clf,
                reg=reg,
                zone_nom=zone_nom,
                annee=an,
                type_label=f"Projection estimée ({an})",
                params=params,
            )
            lignes_proj.extend(lignes_an)
            etat_n_moins_1 = etat_annee_courante

    df_proj = pd.DataFrame(lignes_proj)
    df_combine = (
        pd.concat([df_precedent_et_hist, df_proj], ignore_index=True)
        .sort_values(["annee", "decade"])
        .reset_index(drop=True)
    )
    return df_precedent_et_hist, df_proj, df_combine


try:
    df = load_dataset()
    if df is None or df.empty:
        st.warning(
            "Aucun fichier CSV trouvé (`data/demo_agro_sat_2026.csv` ou `data/demo_agro_sat.csv`). "
            "Affichage d'un jeu de données de démonstration intégré."
        )
        df = generer_dataset_secours()

    manquantes = [c for c in FEATURES + ["stress_t1", "rendement_tha", "zone_nom", "annee"] if c not in df.columns]
    if manquantes:
        st.error(f"Colonnes manquantes dans le jeu de données : {', '.join(manquantes)}")
        st.stop()

    clf, reg, model_source = load_models(df)

    st.sidebar.header("Paramètres d'analyse")
    zones_dispo = sorted(df["zone_nom"].dropna().unique().tolist())
    if not zones_dispo:
        st.error("Aucune commune / zone disponible dans le jeu de données.")
        st.stop()

    default_zone_idx = zones_dispo.index("Kousseri") if "Kousseri" in zones_dispo else 0
    zone_choisie = st.sidebar.selectbox("Commune / Zone", zones_dispo, index=default_zone_idx)

    annee_future = int(st.sidebar.selectbox("Année projetée", [2027, 2028, 2029, 2030]))
    scenario_choisi = st.sidebar.selectbox("Scénario climatique", list(SCENARIOS_FUTURS.keys()))

    mois_choisi = st.sidebar.selectbox(
        "Mois (Mai à Septembre)",
        ["Tous (Décades 15–32)"] + MOIS_ORDRE,
        index=0,
    )

    if mois_choisi == "Tous (Décades 15–32)":
        decades_filtrees = list(range(15, 33))
    else:
        decades_filtrees = [d for d in range(15, 33) if obtenir_mois_decade(d) == mois_choisi]
        if not decades_filtrees:
            decades_filtrees = list(range(15, 33))

    decade_focus = int(
        st.sidebar.slider(
            "Décade d'inspection (15–32)",
            min_value=min(decades_filtrees),
            max_value=max(decades_filtrees),
            value=22 if 22 in decades_filtrees else decades_filtrees[len(decades_filtrees) // 2],
            format="%d",
            help=(
                "Décades 15–32 réparties sur les mois de Mai à Septembre : "
                "Mai (15–16), Juin (17–19), Juillet (20–22), Août (23–25), Septembre (26–32)."
            ),
        )
    )
    st.sidebar.caption(f"ℹ️ {formater_aide_decade(decade_focus)}")

    df_precedent_et_hist, df_proj, df_combine = construire_serie_combinee_avec_projections(
        df_hist=df,
        clf=clf,
        reg=reg,
        zone_nom=zone_choisie,
        annee_cible=annee_future,
        scenario_nom=scenario_choisi,
        inclure_2026_precedent=True,
    )

    df_reel_zone = df_precedent_et_hist[df_precedent_et_hist["zone_nom"] == zone_choisie].sort_values(["annee", "decade"])
    with st.expander(f"Données historiques — {zone_choisie} (Mai–Septembre, décades 15–32)", expanded=False):
        if not df_reel_zone.empty:
            df_hist_annuel = (
                df_reel_zone.groupby(["annee", "type_donnee"], as_index=False)
                .agg(
                    rendement_moy_tha=("rendement_tha", "mean"),
                    pluie_cumulee_mm=("pluie_10d", "sum"),
                    bilan_cumule_mm=("bilan_hydrique_10d", "sum"),
                    ndvi_moy=("NDVI", "mean"),
                    lst_moy=("LST", "mean"),
                )
                .sort_values("annee")
            )
            df_hist_annuel["rendement_moy_tha"] = df_hist_annuel["rendement_moy_tha"].round(2)
            df_hist_annuel["pluie_cumulee_mm"] = df_hist_annuel["pluie_cumulee_mm"].round(1)
            df_hist_annuel["bilan_cumule_mm"] = df_hist_annuel["bilan_cumule_mm"].round(1)
            df_hist_annuel["ndvi_moy"] = df_hist_annuel["ndvi_moy"].round(3)
            df_hist_annuel["lst_moy"] = df_hist_annuel["lst_moy"].round(1)

            st.markdown("**Synthèse annuelle (Série jusqu'à 2026)**")
            afficher_dataframe_compatible(df_hist_annuel)

            st.markdown("**Synthèse mensuelle (Mai à Septembre — décades 15–32)**")
            df_hist_mois = (
                df_reel_zone.groupby(["mois_campagne", "type_donnee"], as_index=False)
                .agg(
                    decades_couvertes=("decade", "nunique"),
                    rendement_moy_tha=("rendement_tha", "mean"),
                    pluie_moy_10d_mm=("pluie_10d", "mean"),
                    bilan_moy_10d_mm=("bilan_hydrique_10d", "mean"),
                    ndvi_moy=("NDVI", "mean"),
                    lst_moy=("LST", "mean"),
                )
            )
            df_hist_mois["ordre_mois"] = df_hist_mois["mois_campagne"].apply(
                lambda m: MOIS_ORDRE.index(m) if m in MOIS_ORDRE else 99
            )
            df_hist_mois = df_hist_mois.sort_values(["ordre_mois", "type_donnee"]).drop(columns=["ordre_mois"])
            for col_r, nd in [("rendement_moy_tha", 2), ("pluie_moy_10d_mm", 1), ("bilan_moy_10d_mm", 1), ("ndvi_moy", 3), ("lst_moy", 1)]:
                df_hist_mois[col_r] = df_hist_mois[col_r].round(nd)
            afficher_dataframe_compatible(df_hist_mois)

            st.markdown("**Détail décadaire (Série jusqu'à 2026)**")
            afficher_dataframe_compatible(df_reel_zone)
        else:
            st.warning(f"Aucune donnée antérieure disponible pour {zone_choisie}.")

    st.divider()

    mois_focus = obtenir_mois_decade(decade_focus)
    st.subheader(f"📊 Tableau de bord — Projection {annee_future} ({zone_choisie} · {mois_focus}, déc. {decade_focus})")
    titre_plage = f"2027–{annee_future}" if annee_future > 2027 else f"{annee_future}"
    st.info(
        f"**Simulation exploratoire par scénarios ({titre_plage}) — {zone_choisie}** :  "
        f"décades 15 à 32 suivies sur la fenêtre Mai–Septembre, chaque année suivante étant simulée en chaîne "
        f"sous le scénario *« {scenario_choisi} »* (à titre exploratoire, distinct des métriques validées sur le passé). "
        f"Les années supérieures à 2027 sont estimées en considérant la progression de l'année N-1."
    )

    df_annee_cible = (
        df_proj[df_proj["annee"] == annee_future].sort_values("decade")
        if not df_proj.empty and "annee" in df_proj.columns
        else pd.DataFrame()
    )

    if not df_annee_cible.empty:
        sel_dec = df_annee_cible[df_annee_cible["decade"] == decade_focus]
        row_p = sel_dec.iloc[0] if not sel_dec.empty else df_annee_cible.iloc[0]
        decade_affichee = int(row_p["decade"])
        mois_affiche = obtenir_mois_decade(decade_affichee)

        var_n1_txt = (
            f"vs N-1 ({annee_future - 1}) : {row_p['rendement_tha_var_prev_pct']:+.1f}%"
            if pd.notna(row_p.get("rendement_tha_var_prev_pct"))
            else f"{formater_libelle_decade_mois(decade_affichee)} : {row_p['rendement_tha']:.2f} t/ha"
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            f"Risque stress t+1 ({annee_future}, {formater_libelle_decade_mois(decade_affichee)})",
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
            f"Bilan {formater_libelle_decade_mois(decade_affichee)} : {row_p['bilan_hydrique_10d']:.1f} mm",
        )
        col4.metric(
            f"NDVI / LST ({formater_libelle_decade_mois(decade_affichee)})",
            f"{row_p['NDVI']:.2f} / {row_p['LST']:.1f} °C",
            f"Source modèle : {model_source}",
        )

        diag_proj = analyser_variation_historique(
            df=df_precedent_et_hist,
            zone_nom=zone_choisie,
            decade=decade_affichee,
            valeur_courante=float(row_p["rendement_tha"]),
            colonne="rendement_tha",
            annee_max_excluse=None,
            seuil_variation_pct=15.0,
        )
        if diag_proj["disponible"]:
            st.caption(
                f"📈 **Comparaison aux années précédentes (décade {decade_affichee} — {mois_affiche}, t/ha)** — "
                f"{diag_proj['message']}"
            )
    else:
        st.warning("Aucune projection générée pour les paramètres sélectionnés.")

    st.divider()

    st.subheader(f"Série unifiée Projections {annee_future} — {zone_choisie} (Mai–Septembre)")
    if not df_combine.empty:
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

        df_graph_annuel = (
            df_combine.groupby("annee", as_index=False)
            .agg(
                rendement_moy_tha=("rendement_tha", "mean"),
                pluie_cumulee_mm=("pluie_10d", "sum"),
            )
            .sort_values("annee")
        )
        df_graph_annuel["rendement_moy_tha"] = df_graph_annuel["rendement_moy_tha"].round(2)
        df_graph_annuel["pluie_cumulee_mm"] = df_graph_annuel["pluie_cumulee_mm"].round(1)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Rendement moyen annuel (t/ha)**")
            st.line_chart(df_graph_annuel.set_index("annee")[["rendement_moy_tha"]])
        with c_right:
            st.markdown("**Pluie cumulée annuelle (mm)**")
            st.line_chart(df_graph_annuel.set_index("annee")[["pluie_cumulee_mm"]])

        st.markdown("**Synthèse annuelle combinée**")
        afficher_dataframe_compatible(df_annuel_combine)

        st.markdown(f"**Synthèse mensuelle (Mai à Septembre) — Année {annee_future}**")
        df_mois_cible = (
            df_combine[df_combine["annee"] == annee_future]
            .groupby(["mois_campagne", "type_donnee"], as_index=False)
            .agg(
                decades_couvertes=("decade", "nunique"),
                rendement_moy_tha=("rendement_tha", "mean"),
                pluie_cumulee_mm=("pluie_10d", "sum"),
                bilan_cumule_mm=("bilan_hydrique_10d", "sum"),
                decades_alerte=("stress_t1", "sum"),
            )
        )
        if not df_mois_cible.empty:
            df_mois_cible["ordre_mois"] = df_mois_cible["mois_campagne"].apply(
                lambda m: MOIS_ORDRE.index(m) if m in MOIS_ORDRE else 99
            )
            df_mois_cible = df_mois_cible.sort_values(["ordre_mois", "type_donnee"]).drop(columns=["ordre_mois"])
            df_mois_cible["rendement_moy_tha"] = df_mois_cible["rendement_moy_tha"].round(2)
            df_mois_cible["pluie_cumulee_mm"] = df_mois_cible["pluie_cumulee_mm"].round(1)
            df_mois_cible["bilan_cumule_mm"] = df_mois_cible["bilan_cumule_mm"].round(1)
            afficher_dataframe_compatible(df_mois_cible)

        st.download_button(
            label="⬇️ Télécharger la série unifiée (CSV)",
            data=df_combine.to_csv(index=False).encode("utf-8"),
            file_name=f"serie_{zone_choisie.lower()}_2026_{annee_future}.csv",
            mime="text/csv",
        )

        with st.expander("Voir le détail décadaire complet"):
            afficher_dataframe_compatible(df_combine)
    else:
        st.warning("Aucune donnée combinée à afficher.")
except Exception as exc:
    st.error(f"Erreur d'exécution de l'application : {exc}")
    st.exception(exc)
