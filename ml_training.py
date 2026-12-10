import numpy as np
import pandas as pd

from sklearn.cluster import KMeans

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)

from ml_preprocessing import (
    load_dataset,
    prepare_data,
    SCENARIOS
)


# ==========================================
# KONFIGURASI TRAINING
# ==========================================

K_VALUES = range(2, 11)
RANDOM_STATE = 42
N_INIT = 20


# ==========================================
# TRAINING & EVALUATION
# ==========================================

def evaluate_scenario(df, scenario):

    X, X_scaled, preprocessor = prepare_data(
        df,
        scenario
    )

    results = []

    print("\n" + "=" * 70)
    print(f"TRAINING SKENARIO {scenario}")
    print("=" * 70)

    print(f"Jumlah lokasi: {X.shape[0]}")
    print(f"Jumlah fitur: {X.shape[1]}")

    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=N_INIT,
            max_iter=300,
            random_state=RANDOM_STATE
        )

        # Training model ML
        model.fit(X_scaled)

        labels = model.labels_

        if len(np.unique(labels)) != k:
            print(f"K={k}: jumlah cluster tidak valid")
            continue

        # Evaluasi kualitas clustering
        silhouette = silhouette_score(
            X_scaled,
            labels
        )

        davies_bouldin = davies_bouldin_score(
            X_scaled,
            labels
        )

        calinski_harabasz = calinski_harabasz_score(
            X_scaled,
            labels
        )

        cluster_sizes = np.bincount(
            labels,
            minlength=k
        )

        # Uji stabilitas terhadap random seed
        stability_scores = []

        for seed in [21, 123]:

            alternative_model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=N_INIT,
                max_iter=300,
                random_state=seed
            )

            alternative_labels = (
                alternative_model.fit_predict(X_scaled)
            )

            stability_scores.append(
                adjusted_rand_score(
                    labels,
                    alternative_labels
                )
            )

        stability = np.mean(stability_scores)

        results.append({
            "scenario": scenario,
            "features": X.shape[1],
            "k": k,
            "silhouette": silhouette,
            "davies_bouldin": davies_bouldin,
            "calinski_harabasz": calinski_harabasz,
            "inertia": model.inertia_,
            "stability_ari": stability,
            "min_cluster_size": int(cluster_sizes.min()),
            "max_cluster_size": int(cluster_sizes.max()),
            "cluster_sizes": cluster_sizes.tolist()
        })

        print(
            f"K={k} | "
            f"Silhouette={silhouette:.4f} | "
            f"DB={davies_bouldin:.4f} | "
            f"Stability={stability:.4f} | "
            f"Cluster={cluster_sizes.tolist()}"
        )

    return pd.DataFrame(results)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    df = load_dataset()

    all_results = []

    for scenario in SCENARIOS:

        result = evaluate_scenario(
            df,
            scenario
        )

        all_results.append(result)

    evaluation = pd.concat(
        all_results,
        ignore_index=True
    )

    print("\n" + "=" * 70)
    print("HASIL EVALUASI MODEL K-MEANS")
    print("=" * 70)

    print(
        evaluation.round(4).to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("3 KANDIDAT SILHOUETTE TERBAIK PER SKENARIO")
    print("=" * 70)

    for scenario in SCENARIOS:

        candidates = evaluation[
            evaluation["scenario"] == scenario
        ].sort_values(
            "silhouette",
            ascending=False
        ).head(3)

        print(f"\nSKENARIO {scenario}")
        print(
            candidates.round(4).to_string(
                index=False
            )
        )

    print("\nSTATUS: TRAINING DAN EVALUASI SELESAI")
    print("Model final belum ditetapkan.")