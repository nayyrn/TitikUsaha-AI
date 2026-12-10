from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler
)


# ==========================================
# DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "MASTER_DATA_ML_VISTARA_FINAL_NAMA_LOKASI.xlsx"
)


# ==========================================
# FEATURE SELECTION
# ==========================================

FEATURES_LOG = [
    "total_aktivitas_500m",
    "sekolah_500m",
    "kampus_500m",
    "pasar_500m",
    "faskes_500m",
    "jumlah_halte_transjakarta_500m",
    "jarak_jalan_terdekat_m",
    "parkir_500m"
]

FEATURES_STANDARD = [
    "lebar_jalan_m_imputasi"
]

FEATURES_DEMOGRAFI = [
    "proporsi_usia_0_14",
    "proporsi_usia_15_24",
    "proporsi_usia_25_44",
    "proporsi_usia_65_plus"
]

FEATURES_A = (
    FEATURES_LOG
    + FEATURES_STANDARD
)

FEATURES_B = (
    FEATURES_A
    + FEATURES_DEMOGRAFI
)

SCENARIOS = {
    "A": FEATURES_A,
    "B": FEATURES_B
}


# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset():

    df = pd.read_excel(
        DATA_PATH,
        sheet_name="DATA_FINAL"
    )

    if df["location_id"].duplicated().any():
        raise ValueError(
            "Ditemukan duplikat location_id."
        )

    return df


# ==========================================
# VALIDASI FITUR
# ==========================================

def validate_features(df, features):

    missing_columns = [
        col for col in features
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom tidak tersedia: {missing_columns}"
        )

    X = df[features].copy()

    X = X.apply(
        pd.to_numeric,
        errors="raise"
    )

    if X.isna().any().any():
        raise ValueError(
            "Terdapat missing value pada fitur ML."
        )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Terdapat nilai tidak valid."
        )

    if (X < 0).any().any():
        raise ValueError(
            "Terdapat nilai negatif."
        )

    return X


# ==========================================
# PREPROCESSING PIPELINE
# ==========================================

def build_preprocessor(scenario):

    if scenario not in SCENARIOS:
        raise ValueError(
            "Skenario harus A atau B."
        )

    log_pipeline = Pipeline([
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        (
            "scaling",
            StandardScaler()
        )
    ])

    standard_features = FEATURES_STANDARD.copy()

    if scenario == "B":
        standard_features += FEATURES_DEMOGRAFI

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "log_features",
                log_pipeline,
                FEATURES_LOG
            ),
            (
                "standard_features",
                StandardScaler(),
                standard_features
            )
        ],
        remainder="drop"
    )

    return preprocessor


# ==========================================
# PREPARE DATA
# ==========================================

def prepare_data(df, scenario):

    if scenario not in SCENARIOS:
        raise ValueError(
            "Skenario harus A atau B."
        )

    features = SCENARIOS[scenario]

    X = validate_features(
        df,
        features
    )

    preprocessor = build_preprocessor(
        scenario
    )

    X_scaled = preprocessor.fit_transform(X)

    return X, X_scaled, preprocessor


# ==========================================
# PREPROCESSING TEST
# ==========================================

if __name__ == "__main__":

    df = load_dataset()

    print("=" * 60)
    print("VISTARA AI V2 - DATA PREPROCESSING")
    print("=" * 60)

    print(f"Total lokasi: {len(df)}")

    for scenario in SCENARIOS:

        X, X_scaled, preprocessor = prepare_data(
            df,
            scenario
        )

        print("\n" + "-" * 60)
        print(f"SKENARIO {scenario}")
        print("-" * 60)

        print(f"Jumlah fitur: {X.shape[1]}")
        print(f"Shape sebelum scaling: {X.shape}")
        print(f"Shape setelah scaling: {X_scaled.shape}")
        print(f"Missing value: {X.isna().sum().sum()}")

        print("\nDaftar fitur:")

        for feature in X.columns:
            print(f"- {feature}")

        print("\nMean setelah scaling:")
        print(np.round(X_scaled.mean(axis=0), 4))

        print("\nStd setelah scaling:")
        print(np.round(X_scaled.std(axis=0), 4))

        print(
            "\nSemua nilai valid:",
            np.isfinite(X_scaled).all()
        )

        print("STATUS: PREPROCESSING BERHASIL")

    print("\n" + "=" * 60)
    print("DATA SIAP UNTUK TRAINING K-MEANS")
    print("=" * 60)