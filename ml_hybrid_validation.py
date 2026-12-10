from collections import Counter
from time import perf_counter

import joblib
import numpy as np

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
# LOAD MODEL K-MEANS
# ==========================================

package = joblib.load(
    MODEL_DIR / "kmeans_A_k4.joblib"
)

model = package["model"]

X = validate_features(
    df,
    package["features"]
)

labels = model.predict(X)

cluster_ids = np.unique(labels)


# ==========================================
# SCORE CACHE
# ==========================================

cache = build_score_cache()

usaha_cache, target_cache, pref_cache = cache

profiles = build_profiles()


# ==========================================
# CLUSTER SCORE CACHE
# ==========================================

def build_cluster_cache(component_cache):

    return {
        name: np.array([
            values[labels == c].mean()
            for c in cluster_ids
        ])
        for name, values in component_cache.items()
    }


cluster_usaha = build_cluster_cache(usaha_cache)
cluster_target = build_cluster_cache(target_cache)
cluster_pref = build_cluster_cache(pref_cache)


# ==========================================
# HYBRID RECOMMENDATION
# ==========================================

def hybrid_recommend(usaha, target, prefs):

    # Hitung kecocokan masing-masing cluster

    cluster_scores = (
        0.30 * cluster_usaha[usaha]
        + 0.30 * cluster_target[target]
    )

    for pref in prefs:

        cluster_scores += (
            0.40 / len(prefs)
        ) * cluster_pref[pref]

    order = np.lexsort((
        cluster_ids,
        -cluster_scores
    ))

    selected_clusters = cluster_ids[order[:3]]

    excluded_cluster = int(
        cluster_ids[order[-1]]
    )

    # Ambil kandidat berdasarkan model ML

    positions = np.flatnonzero(
        np.isin(labels, selected_clusters)
    )

    # Weighted scoring hanya untuk kandidat

    scores = (
        0.30 * usaha_cache[usaha][positions]
        + 0.30 * target_cache[target][positions]
    )

    for pref in prefs:

        scores += (
            0.40 / len(prefs)
        ) * pref_cache[pref][positions]

    scores *= 10

    ranking = np.lexsort((
        LOCATION_IDS[positions],
        -scores
    ))

    top6 = positions[ranking[:6]]

    return top6, excluded_cluster, len(positions)


# ==========================================
# VALIDATION
# ==========================================

exact_matches = 0
excluded_counts = Counter()
candidate_counts = []

baseline_time = 0
hybrid_time = 0

for usaha, target, prefs in profiles:

    start = perf_counter()

    baseline_scores = calculate_scores(
        usaha,
        target,
        prefs,
        cache
    )

    baseline = rank_locations(baseline_scores)

    baseline_time += perf_counter() - start

    start = perf_counter()

    hybrid, excluded, total = hybrid_recommend(
        usaha,
        target,
        prefs
    )

    hybrid_time += perf_counter() - start

    if np.array_equal(baseline, hybrid):

        exact_matches += 1

    excluded_counts[excluded] += 1

    candidate_counts.append(total)


# ==========================================
# REPORT
# ==========================================

print("\n" + "=" * 60)
print("VISTARA AI V2 - HYBRID VALIDATION")
print("=" * 60)

print(f"Total profil: {len(profiles)}")

print(
    f"Top 6 identik: "
    f"{exact_matches}/{len(profiles)}"
)

print("\nFREKUENSI CLUSTER DIKELUARKAN:")

for cluster in cluster_ids:

    print(
        f"Cluster {cluster}: "
        f"{excluded_counts[int(cluster)]} profil"
    )

print(
    f"\nMinimum kandidat: {min(candidate_counts)}"
)

print(
    f"Maksimum kandidat: {max(candidate_counts)}"
)

print(
    f"Rata-rata kandidat: "
    f"{np.mean(candidate_counts):.2f}"
)

print("\nWAKTU SCORING & RANKING:")

print(
    f"Baseline V1: {baseline_time:.6f} detik"
)

print(
    f"Hybrid V2: {hybrid_time:.6f} detik"
)

print("\nREGRESSION TEST:")

top6, excluded, total = hybrid_recommend(
    "Makanan & Minuman",
    "Pelajar / Mahasiswa",
    ["Dekat sekolah", "Area ramai"]
)

for rank, pos in enumerate(top6, start=1):

    print(f"{rank}. {LOCATION_IDS[pos]}")

print(f"\nCluster dikeluarkan: {excluded}")
print(f"Total kandidat: {total}")

print("\nSTATUS: HYBRID VALIDATION SELESAI")