import joblib
import numpy as np
import pandas as pd

from ml_hybrid_evaluation import (
    df,
    MODEL_DIR,
    LOCATION_IDS,
    build_score_cache,
    build_profiles,
    calculate_scores,
    rank_locations
)

from ml_preprocessing import validate_features


# ==========================================
# KONFIGURASI
# ==========================================

MODEL_FILE = "kmeans_A_k4.joblib"

SCORE_TOLERANCES = [
    0.20,
    0.30,
    0.50
]


# ==========================================
# LOAD MODEL
# ==========================================

package = joblib.load(
    MODEL_DIR / MODEL_FILE
)

model = package["model"]

X = validate_features(
    df,
    package["features"]
)

labels = model.predict(X)


# ==========================================
# CLUSTER-AWARE RECOMMENDATION
# ==========================================

def diversify_top6(scores, baseline, tolerance):

    selected = baseline.copy()

    represented_clusters = set(
        labels[baseline]
    )

    # Kandidat dari cluster yang belum
    # terwakili dalam Top 6.

    alternative_positions = np.flatnonzero(
        ~np.isin(
            labels,
            list(represented_clusters)
        )
    )

    if len(alternative_positions) == 0:
        return selected

    alternatives = rank_locations(
        scores,
        alternative_positions
    )

    best_alternative = alternatives[0]

    # Cari anggota Top 6 dari ranking
    # terendah yang clusternya berulang.
    # Ranking pertama tidak boleh diganti.

    for i in range(len(selected) - 1, 0, -1):

        current = selected[i]

        cluster_count = np.sum(
            labels[selected] == labels[current]
        )

        if cluster_count < 2:
            continue

        score_gap = (
            scores[current]
            - scores[best_alternative]
        )

        if score_gap <= tolerance:

            selected[i] = best_alternative

            break

    # Ranking kembali berdasarkan
    # Match Score asli.

    return rank_locations(
        scores,
        selected
    )


# ==========================================
# EVALUASI
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("VISTARA AI V2 - DIVERSITY EVALUATION")
    print("=" * 60)

    cache = build_score_cache()

    profiles = build_profiles()

    results = []

    for usaha, target, prefs in profiles:

        scores = calculate_scores(
            usaha,
            target,
            prefs,
            cache
        )

        baseline = rank_locations(scores)

        baseline_diversity = len(
            np.unique(labels[baseline])
        )

        for tolerance in SCORE_TOLERANCES:

            hybrid = diversify_top6(
                scores,
                baseline,
                tolerance
            )

            hybrid_diversity = len(
                np.unique(labels[hybrid])
            )

            changed = not np.array_equal(
                baseline,
                hybrid
            )

            score_loss = (
                scores[baseline].mean()
                - scores[hybrid].mean()
            )

            results.append({
                "tolerance": tolerance,
                "changed": changed,
                "baseline_diversity":
                    baseline_diversity,
                "hybrid_diversity":
                    hybrid_diversity,
                "diversity_improved":
                    hybrid_diversity >
                    baseline_diversity,
                "top1_retained":
                    baseline[0] == hybrid[0],
                "mean_score_loss":
                    score_loss
            })

    evaluation = pd.DataFrame(results)

    summary = evaluation.groupby(
        "tolerance"
    ).agg(
        total_profiles=("changed", "size"),
        changed_profiles=("changed", "sum"),
        diversity_improved=(
            "diversity_improved", "sum"
        ),
        baseline_avg_clusters=(
            "baseline_diversity", "mean"
        ),
        hybrid_avg_clusters=(
            "hybrid_diversity", "mean"
        ),
        top1_retention=(
            "top1_retained", "mean"
        ),
        avg_score_loss=(
            "mean_score_loss", "mean"
        ),
        max_score_loss=(
            "mean_score_loss", "max"
        )
    )

    print("\nHASIL EVALUASI DIVERSITY:")

    print(
        summary.round(4).to_string()
    )

    print("\n" + "=" * 60)
    print("REGRESSION TEST")
    print("=" * 60)

    scores = calculate_scores(
        "Makanan & Minuman",
        "Pelajar / Mahasiswa",
        ["Dekat sekolah", "Area ramai"],
        cache
    )

    baseline = rank_locations(scores)

    print("\nBASELINE V1:")

    for rank, pos in enumerate(
        baseline, start=1
    ):

        print(
            f"{rank}. {LOCATION_IDS[pos]} | "
            f"Score: {scores[pos]:.2f} | "
            f"Cluster: {labels[pos]}"
        )

    for tolerance in SCORE_TOLERANCES:

        hybrid = diversify_top6(
            scores,
            baseline,
            tolerance
        )

        print(
            f"\nHYBRID V2 | "
            f"Tolerance: {tolerance}"
        )

        for rank, pos in enumerate(
            hybrid, start=1
        ):

            print(
                f"{rank}. {LOCATION_IDS[pos]} | "
                f"Score: {scores[pos]:.2f} | "
                f"Cluster: {labels[pos]}"
            )

    print("\nSTATUS: DIVERSITY EVALUATION SELESAI")