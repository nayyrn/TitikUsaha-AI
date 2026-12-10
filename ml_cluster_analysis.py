import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples

from ml_preprocessing import (
    load_dataset,
    prepare_data
)


# ==========================================
# KANDIDAT MODEL
# ==========================================

CANDIDATES = [
    ("A", 2),
    ("A", 4),
    ("A", 5),
    ("B", 2)
]

RANDOM_STATE = 42
N_INIT = 20


# ==========================================
# CLUSTER PROFILING
# ==========================================

def analyze_cluster(df, scenario, k):

    X, X_scaled, preprocessor = prepare_data(
        df,
        scenario
    )

    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=N_INIT,
        max_iter=300,
        random_state=RANDOM_STATE
    )

    model.fit(X_scaled)

    labels = model.labels_

    analysis = df.copy()
    analysis["cluster"] = labels

    analysis["silhouette"] = silhouette_samples(
        X_scaled,
        labels
    )

    print("\n" + "=" * 70)
    print(f"SKENARIO {scenario} | K={k}")
    print("=" * 70)

    # Distribusi anggota cluster
    print("\nJUMLAH LOKASI PER CLUSTER:")

    print(
        analysis["cluster"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Profil fitur berdasarkan median asli
    print("\nMEDIAN FITUR PER CLUSTER:")

    profile = (
        analysis
        .groupby("cluster")[X.columns.tolist()]
        .median()
        .T
    )

    print(profile.round(4).to_string())

    # Pusat cluster setelah preprocessing
    print("\nPUSAT CLUSTER (STANDARDIZED):")

    centers = pd.DataFrame(
        model.cluster_centers_,
        columns=preprocessor.get_feature_names_out()
    )

    print(centers.T.round(3).to_string())

    # Kualitas masing-masing cluster
    print("\nSILHOUETTE PER CLUSTER:")

    quality = (
        analysis
        .groupby("cluster")["silhouette"]
        .agg(["mean", "min", "max"])
    )

    print(quality.round(4).to_string())

    print(
        "\nLokasi dengan silhouette negatif:",
        int((analysis["silhouette"] < 0).sum())
    )

    # Distribusi wilayah
    print("\nDISTRIBUSI KOTA PER CLUSTER:")

    print(
        pd.crosstab(
            analysis["kota"],
            analysis["cluster"]
        ).to_string()
    )


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    df = load_dataset()

    for scenario, k in CANDIDATES:

        analyze_cluster(
            df,
            scenario,
            k
        )

    print("\n" + "=" * 70)
    print("STATUS: CLUSTER PROFILING SELESAI")
    print("=" * 70)