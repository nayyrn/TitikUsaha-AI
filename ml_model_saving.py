from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score

from ml_preprocessing import (
    load_dataset,
    validate_features,
    build_preprocessor,
    SCENARIOS
)


# ==========================================
# KONFIGURASI MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

CANDIDATES = [
    ("A", 4),
    ("B", 2)
]

RANDOM_STATE = 42
N_INIT = 20


# ==========================================
# TRAINING & MODEL SAVING
# ==========================================

def train_and_save_model(df, scenario, k):

    features = SCENARIOS[scenario]

    X = validate_features(
        df,
        features
    )

    pipeline = Pipeline([
        (
            "preprocessing",
            build_preprocessor(scenario)
        ),
        (
            "kmeans",
            KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=N_INIT,
                max_iter=300,
                random_state=RANDOM_STATE
            )
        )
    ])

    # Training pipeline
    pipeline.fit(X)

    labels = pipeline.predict(X)

    X_scaled = (
        pipeline
        .named_steps["preprocessing"]
        .transform(X)
    )

    silhouette = silhouette_score(
        X_scaled,
        labels
    )

    cluster_sizes = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # Model dan metadata
    model_package = {
        "model": pipeline,
        "algorithm": "K-Means Clustering",
        "scenario": scenario,
        "n_clusters": k,
        "features": features,
        "total_locations": len(df),
        "silhouette_score": float(silhouette),
        "cluster_sizes": cluster_sizes,
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__
    }

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        MODEL_DIR
        / f"kmeans_{scenario}_k{k}.joblib"
    )

    # Simpan model
    joblib.dump(
        model_package,
        model_path,
        compress=3
    )

    # Load kembali untuk validasi
    loaded_package = joblib.load(model_path)

    loaded_model = loaded_package["model"]

    loaded_labels = loaded_model.predict(X)

    prediction_match = np.array_equal(
        labels,
        loaded_labels
    )

    if not prediction_match:
        raise RuntimeError(
            "Prediksi model setelah loading berbeda."
        )

    print("\n" + "=" * 60)
    print(f"MODEL SKENARIO {scenario} | K={k}")
    print("=" * 60)

    print(f"Total lokasi: {len(df)}")
    print(f"Jumlah fitur: {len(features)}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Cluster sizes: {cluster_sizes}")

    print(
        f"Model tersimpan: {model_path.name}"
    )

    print(
        f"Ukuran file: "
        f"{model_path.stat().st_size / 1024:.2f} KB"
    )

    print(
        f"Validasi load model: {prediction_match}"
    )

    print("STATUS: MODEL SAVING BERHASIL")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    df = load_dataset()

    for scenario, k in CANDIDATES:

        train_and_save_model(
            df,
            scenario,
            k
        )

    print("\n" + "=" * 60)
    print("SEMUA KANDIDAT MODEL BERHASIL DISIMPAN")
    print("=" * 60)