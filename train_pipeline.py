import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score

ANNEES_TRAIN = [2020, 2021, 2022, 2023, 2024]
ANNEE_TEST = [2025]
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


def prepare_dataset(df_meteo: pd.DataFrame, df_sat: pd.DataFrame) -> pd.DataFrame:
    df = pd.merge(df_meteo, df_sat, on=["zone_id", "annee", "decade"], how="inner")
    df = df.sort_values(["zone_id", "annee", "decade"]).reset_index(drop=True)

    for col in ["NDVI", "NDWI", "LST", "pluie_10d", "et0_10d", "t_air"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df.groupby(["zone_id", "annee"])[col].transform(
            lambda s: s.interpolate(limit_direction="both")
        )
        df[col] = df[col].fillna(df[col].median())

    df["bilan_hydrique_10d"] = df["pluie_10d"] - df["et0_10d"]
    df["ndvi_lag1"] = df.groupby(["zone_id", "annee"])["NDVI"].shift(1).bfill()
    df["pluie_lag1"] = df.groupby(["zone_id", "annee"])["pluie_10d"].shift(1).bfill()

    stress_curr = (
        (df["bilan_hydrique_10d"] < -20) | (df["NDWI"] < 0.05) | (df["LST"] > 38)
    ).astype(int)
    df["stress_t1"] = (
        stress_curr.groupby([df["zone_id"], df["annee"]]).shift(-1).fillna(stress_curr).astype(int)
    )

    ndvi_max_zone = df.groupby("zone_id")["NDVI"].transform("max").replace(0, np.nan)
    ndvi_norm = (df["NDVI"] / ndvi_max_zone).clip(0.2, 1.0)
    facteur_eau = 1.0 + np.clip(df["bilan_hydrique_10d"] / 200.0, -0.35, 0.25)
    df["rendement_tha"] = np.round((1.1 + 2.4 * ndvi_norm) * facteur_eau, 3)

    return df


def train_and_evaluate(df: pd.DataFrame):
    train_df = df[df["annee"].isin(ANNEES_TRAIN)]
    test_df = df[df["annee"].isin(ANNEE_TEST)]

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(train_df[FEATURES], train_df["stress_t1"])

    reg = RandomForestRegressor(n_estimators=200, random_state=42)
    reg.fit(train_df[FEATURES], train_df["rendement_tha"])

    pred_stress = clf.predict(test_df[FEATURES])
    pred_rdt = reg.predict(test_df[FEATURES])

    metrics = {
        "stress_accuracy_2025": round(float(accuracy_score(test_df["stress_t1"], pred_stress)), 3),
        "stress_f1_2025": round(
            float(f1_score(test_df["stress_t1"], pred_stress, zero_division=0)), 3
        ),
        "rendement_mae_2025": round(float(mean_absolute_error(test_df["rendement_tha"], pred_rdt)), 3),
        "rendement_r2_2025": round(float(r2_score(test_df["rendement_tha"], pred_rdt)), 3),
    }

    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    joblib.dump(clf, "models/model_stress.pkl")
    joblib.dump(reg, "models/model_rendement.pkl")
    df.to_csv("data/demo_agro_sat.csv", index=False)

    return clf, reg, metrics


if __name__ == "__main__":
    meteo_path = (
        "data/meteo_decadal.csv" if os.path.exists("data/meteo_decadal.csv") else "meteo_decadal.csv"
    )
    sat_path = (
        "data/sat_decadal_2020_2025.csv"
        if os.path.exists("data/sat_decadal_2020_2025.csv")
        else "sat_decadal_2020_2025.csv"
    )

    df_m = pd.read_csv(meteo_path)
    df_s = pd.read_csv(sat_path)
    dataset = prepare_dataset(df_m, df_s)
    _, _, res = train_and_evaluate(dataset)
    print("Métriques 2025 :", res)
