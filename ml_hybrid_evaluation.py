from pathlib import Path
from itertools import combinations, product

import joblib
import numpy as np
import pandas as pd

from engine import (
    df,
    mapping_input,
    skor_jenis_usaha_v2,
    rata_skor,
    hitung_match_score_raw
)

from ml_preprocessing import validate_features


# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_FILES = [
    "kmeans_A_k4.joblib",
    "kmeans_B_k2.joblib"
]

TOP_N = 6

LOCATION_IDS = df["location_id"].astype(str).to_numpy()

JENIS_USAHA = list(mapping_input["jenis_usaha"])
TARGET_PELANGGAN = list(mapping_input["target_pelanggan"])
PREFERENSI = list(mapping_input["preferensi"])


# ==========================================
# CACHE KOMPONEN SCORING V1
# ==========================================

def build_score_cache():

    usaha_cache = {}
    target_cache = {}
    preferensi_cache = {}

    print("Menyiapkan skor jenis usaha...")

    for usaha in JENIS_USAHA:

        usaha_cache[usaha] = np.array([
            skor_jenis_usaha_v2(
                idx,
                usaha
            )["skor_jenis_usaha"]

            for idx in df.index
        ])

        print(f"  Selesai: {usaha}")

    print("\nMenyiapkan skor target pelanggan...")

    for target in TARGET_PELANGGAN:

        fitur = mapping_input[
            "target_pelanggan"
        ][target]["fitur"]

        target_cache[target] = np.array([
            rata_skor(idx, fitur)
            for idx in df.index
        ])

        print(f"  Selesai: {target}")

    print("\nMenyiapkan skor preferensi...")

    for pref in PREFERENSI:

        fitur = mapping_input[
            "preferensi"
        ][pref]["fitur"]

        preferensi_cache[pref] = np.array([
            rata_skor(idx, fitur)
            for idx in df.index
        ])

        print(f"  Selesai: {pref}")

    return usaha_cache, target_cache, preferensi_cache


# ==========================================
# BASELINE SCORING
# ==========================================

def calculate_scores(usaha, target, prefs, cache):

    usaha_cache, target_cache, pref_cache = cache

    scores = (
        0.30 * usaha_cache[usaha]
        + 0.30 * target_cache[target]
    )

    for pref in prefs:

        scores += (
            0.40 / len(prefs)
        ) * pref_cache[pref]

    return scores * 10


def rank_locations(scores, positions=None):

    if positions is None:
        positions = np.arange(len(df))

    order = np.lexsort((
        LOCATION_IDS[positions],
        -scores[positions]
    ))

    return positions[order[:TOP_N]]


# ==========================================
# VALIDASI BASELINE V1
# ==========================================

def validate_baseline(cache):

    usaha = "Makanan & Minuman"
    target = "Pelajar / Mahasiswa"

    prefs = [
        "Dekat sekolah",
        "Area ramai"
    ]

    scores = calculate_scores(
        usaha,
        target,
        prefs,
        cache
    )

    original_scores = np.array([
        hitung_match_score_raw(
            idx,
            usaha,
            target,
            prefs
        )
        for idx in df.index
    ])

    if not np.allclose(
        scores,
        original_scores,
        rtol=0,
        atol=1e-10
    ):
        raise RuntimeError(
            "Baseline berbeda dengan engine V1."
        )

    top6 = rank_locations(scores)
    original_top6 = rank_locations(original_scores)

    if not np.array_equal(top6, original_top6):
        raise RuntimeError(
            "Ranking baseline berbeda dengan V1."
        )

    print("\nVALIDASI BASELINE V1:")

    for rank, pos in enumerate(top6, start=1):

        print(
            f"{rank}. "
            f"{LOCATION_IDS[pos]} | "
            f"{scores[pos]:.2f}"
        )

    print("STATUS: BASELINE VALID")


# ==========================================
# PROFIL PENGUJIAN
# ==========================================

def build_profiles():

    pref_combinations = []

    for size in range(1, len(PREFERENSI) + 1):

        pref_combinations.extend(
            combinations(PREFERENSI, size)
        )

    return list(product(
        JENIS_USAHA,
        TARGET_PELANGGAN,
        pref_combinations
    ))


# ==========================================
# EVALUASI HYBRID
# ==========================================

def evaluate_model(model_file, profiles, cache):

    package = joblib.load(
        MODEL_DIR / model_file
    )

    model = package["model"]
    features = package["features"]
    k = package["n_clusters"]

    X = validate_features(df, features)

    labels = model.predict(X)

    results = []

    # Uji pemilihan 1 sampai K-1 cluster

    for usaha, target, prefs in profiles:

        scores = calculate_scores(
            usaha,
            target,
            prefs,
            cache
        )

        baseline = rank_locations(scores)

        baseline_ids = set(
            LOCATION_IDS[baseline]
        )

        # Urutkan cluster berdasarkan
        # rata-rata kecocokan profil usaha

        cluster_scores = {
            cluster: float(
                scores[labels == cluster].mean()
            )
            for cluster in range(k)
        }

        ranked_clusters = sorted(
            cluster_scores,
            key=lambda c: (
                -cluster_scores[c],
                c
            )
        )

        for n_clusters in range(1, k):

            selected = ranked_clusters[:n_clusters]

            positions = np.flatnonzero(
                np.isin(labels, selected)
            )

            hybrid_top6 = rank_locations(
                scores,
                positions
            )

            hybrid_ids = set(
                LOCATION_IDS[hybrid_top6]
            )

            recall = (
                len(baseline_ids & hybrid_ids)
                / TOP_N
            )

            top1_retained = (
                baseline[0] in hybrid_top6
            )

            results.append({
                "model": model_file,
                "selected_clusters": n_clusters,
                "recall_at_6": recall,
                "top1_retained": top1_retained,
                "full_top6_retained": recall == 1.0,
                "candidate_count": len(positions),
                "candidate_ratio": (
                    len(positions) / len(df)
                )
            })

    result = pd.DataFrame(results)

    summary = result.groupby(
        ["model", "selected_clusters"]
    ).agg(
        total_profiles=("recall_at_6", "size"),
        mean_recall_at_6=("recall_at_6", "mean"),
        worst_recall_at_6=("recall_at_6", "min"),
        top1_retention=("top1_retained", "mean"),
        full_top6_retention=("full_top6_retained", "mean"),
        mean_candidates=("candidate_count", "mean"),
        candidate_ratio=("candidate_ratio", "mean")
    ).reset_index()

    return summary


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("=" * 70)
    print("VISTARA AI V2 - HYBRID EVALUATION")
    print("=" * 70)

    cache = build_score_cache()

    validate_baseline(cache)

    profiles = build_profiles()

    print(f"\nTotal profil pengujian: {len(profiles)}")

    all_results = []

    for model_file in MODEL_FILES:

        print(f"\nMengevaluasi: {model_file}")

        summary = evaluate_model(
            model_file,
            profiles,
            cache
        )

        all_results.append(summary)

    evaluation = pd.concat(
        all_results,
        ignore_index=True
    )

    print("\n" + "=" * 70)
    print("HASIL EVALUASI HYBRID")
    print("=" * 70)

    print(
        evaluation.round(4).to_string(
            index=False
        )
    )

    print("\nSTATUS: EVALUASI HYBRID SELESAI")
    print("Model hybrid final belum ditetapkan.")