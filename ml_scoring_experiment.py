import numpy as np
import pandas as pd

from engine import (
    df,
    mapping_input,
    mapping_kategori_usaha,
    FITUR_NEGATIF_JARAK
)

from ml_hybrid_evaluation import (
    build_score_cache,
    calculate_scores,
    rank_locations
)


# ==========================================
# NORMALISASI ALTERNATIF
# ==========================================

def normalize_feature(feature):

    values = df[feature].astype(float)

    if values.isna().any():
        raise ValueError(
            f"Missing value pada {feature}"
        )

    percentile = (
        values.rank(method="average") - 0.5
    ) / len(values)

    if feature in FITUR_NEGATIF_JARAK:

        scores = 1 - percentile

    else:

        scores = percentile.copy()

        scores[values == 0] = 0

    return scores.to_numpy(dtype=float)


def average_features(features):

    scores = [
        normalize_feature(feature)
        for feature in features
    ]

    return np.mean(scores, axis=0)


# ==========================================
# SKOR EKOSISTEM USAHA
# ==========================================

def ecosystem_score(usaha):

    kategori = mapping_kategori_usaha[usaha]

    values = df[
        f"usaha_{kategori}_500m"
    ].astype(float)

    scores = pd.Series(
        0.0,
        index=df.index
    )

    positive = values[values > 0]

    if len(positive) > 0:

        scores.loc[positive.index] = (
            positive.rank(method="average") - 0.5
        ) / len(positive)

    return scores.to_numpy(dtype=float)


# ==========================================
# CACHE SCORING ALTERNATIF
# ==========================================

def build_alternative_cache():

    usaha_cache = {}
    target_cache = {}
    pref_cache = {}

    for usaha, config in mapping_input[
        "jenis_usaha"
    ].items():

        utama = average_features(
            config["fitur_utama"]
        )

        pendukung = average_features(
            config["fitur_pendukung"]
        )

        general = (
            0.70 * utama
            + 0.30 * pendukung
        )

        usaha_cache[usaha] = (
            0.80 * general
            + 0.20 * ecosystem_score(usaha)
        )

    for target, config in mapping_input[
        "target_pelanggan"
    ].items():

        target_cache[target] = average_features(
            config["fitur"]
        )

    for pref, config in mapping_input[
        "preferensi"
    ].items():

        pref_cache[pref] = average_features(
            config["fitur"]
        )

    return (
        usaha_cache,
        target_cache,
        pref_cache
    )


# ==========================================
# PROFIL PENGUJIAN
# ==========================================

PROFILES = [
    (
        "Makanan & Minuman",
        "Pelajar / Mahasiswa",
        ["Dekat sekolah", "Area ramai"]
    ),
    (
        "Kesehatan",
        "Usia 65+",
        ["Dekat transportasi"]
    ),
    (
        "Fashion & Aksesori",
        "Usia 25-44",
        ["Area ramai"]
    )
]


# ==========================================
# REPORT
# ==========================================

def print_result(name, scores):

    top6 = rank_locations(scores)

    print(f"\n{name}")

    print(
        pd.Series(scores).describe(
            percentiles=[0.50, 0.90, 0.95, 0.99]
        ).round(4).to_string()
    )

    print(
        "\nJumlah skor >= 9:",
        int((scores >= 9).sum())
    )

    print(
        "Jumlah skor maksimum:",
        int(np.isclose(
            scores, 10,
            rtol=0,
            atol=1e-10
        ).sum())
    )

    print("\nTOP 6:")

    for rank, pos in enumerate(top6, start=1):

        row = df.iloc[pos]

        print(
            f"{rank}. {row['location_id']} | "
            f"{scores[pos]:.4f} | "
            f"{row['nama_lokasi']}"
        )

    print(
        "\nSelisih skor Top 1 dan Top 6:",
        round(
            scores[top6[0]] - scores[top6[-1]],
            4
        )
    )

    return top6


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("VISTARA AI V2 - SCORING EXPERIMENT")

    print("\nMenyiapkan scoring lama...")
    old_cache = build_score_cache()

    print("\nMenyiapkan scoring alternatif...")
    new_cache = build_alternative_cache()

    for usaha, target, prefs in PROFILES:

        print("\n" + "=" * 70)

        print("Jenis usaha:", usaha)
        print("Target:", target)
        print("Preferensi:", prefs)

        old_scores = calculate_scores(
            usaha,
            target,
            prefs,
            old_cache
        )

        new_scores = calculate_scores(
            usaha,
            target,
            prefs,
            new_cache
        )

        old_top6 = print_result(
            "SCORING LAMA",
            old_scores
        )

        new_top6 = print_result(
            "SCORING ALTERNATIF",
            new_scores
        )

        overlap = len(
            set(old_top6) & set(new_top6)
        )

        print(
            f"\nKesamaan lokasi Top 6: {overlap}/6"
        )

        print("\nPERBANDINGAN SKOR LOKASI LAMA:")

        for pos in old_top6:

            print(
                f"{df.iloc[pos]['location_id']} | "
                f"Lama: {old_scores[pos]:.4f} | "
                f"Baru: {new_scores[pos]:.4f}"
            )

    print("\nSTATUS: SCORING EXPERIMENT SELESAI")