import numpy as np

from functools import lru_cache

from engine import (
    df,
    mapping_input,
    mapping_kategori_usaha,
    FITUR_NEGATIF_JARAK
)

from ml_hybrid_evaluation import (
    calculate_scores,
    rank_locations,
    build_profiles
)

from ml_diversity_evaluation import diversify_top6


# ==========================================
# KONFIGURASI
# ==========================================

TIME_FEATURES = {
    "jumlah_aktif_pagi_500m",
    "jumlah_aktif_siang_500m",
    "jumlah_aktif_sore_500m",
    "jumlah_aktif_malam_500m"
}

TIME_AVAILABLE = (
    df["flag_waktu_tidak_tersedia"]
    .eq(0)
)

SCORE_TOLERANCE = 0.20


# ==========================================
# NORMALISASI FITUR
# ==========================================

@lru_cache(maxsize=None)
def normalize_feature(feature):

    values = df[feature].astype(float)

    valid = values.notna()

    if feature in TIME_FEATURES:
        valid = valid & TIME_AVAILABLE

    scores = np.full(
        len(df),
        np.nan,
        dtype=float
    )

    available = values[valid]

    if len(available) == 0:
        return scores

    percentile = (
        available.rank(method="average") - 0.5
    ) / len(available)

    if feature in FITUR_NEGATIF_JARAK:

        normalized = 1 - percentile

    else:

        normalized = percentile.copy()

        normalized[available == 0] = 0

    scores[valid.to_numpy()] = (
        normalized.to_numpy()
    )

    return scores


# ==========================================
# RATA-RATA FITUR YANG TERSEDIA
# ==========================================

def average_features(features):

    matrix = np.vstack([
        normalize_feature(feature)
        for feature in features
    ])

    count = np.isfinite(matrix).sum(axis=0)

    total = np.nansum(matrix, axis=0)

    return np.divide(
        total,
        count,
        out=np.full(len(df), np.nan),
        where=count > 0
    )


# ==========================================
# EKOSISTEM USAHA
# ==========================================

def ecosystem_score(usaha):

    kategori = mapping_kategori_usaha[usaha]

    values = df[
        f"usaha_{kategori}_500m"
    ].astype(float)

    scores = np.zeros(len(df))

    positive = values > 0

    available = values[positive]

    if len(available) > 0:

        scores[positive.to_numpy()] = (
            (
                available.rank(method="average")
                - 0.5
            ) / len(available)
        ).to_numpy()

    return scores


# ==========================================
# SCORE CACHE V2
# ==========================================

def build_v2_score_cache():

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

        # Jika seluruh fitur pendukung
        # tidak tersedia, gunakan fitur utama.

        general = np.where(
            np.isfinite(pendukung),
            0.70 * utama + 0.30 * pendukung,
            utama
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
# VALIDASI 350 PROFIL
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("VISTARA AI V2 - SCORE VALIDATION")
    print("=" * 60)

    print(
        "Data waktu tersedia:",
        int(TIME_AVAILABLE.sum())
    )

    print(
        "Data waktu tidak tersedia:",
        int((~TIME_AVAILABLE).sum())
    )

    cache = build_v2_score_cache()

    profiles = build_profiles()

    valid_profiles = 0
    top1_retained = 0
    changed_profiles = 0
    score_losses = []

    for usaha, target, prefs in profiles:

        scores = calculate_scores(
            usaha,
            target,
            prefs,
            cache
        )

        if not np.isfinite(scores).all():

            raise ValueError(
                f"Skor tidak valid: "
                f"{usaha}, {target}, {prefs}"
            )

        if (scores < 0).any() or (scores > 10).any():

            raise ValueError(
                "Skor berada di luar skala 0-10."
            )

        baseline = rank_locations(scores)

        hybrid = diversify_top6(
            scores,
            baseline,
            SCORE_TOLERANCE
        )

        if len(set(hybrid)) != 6:

            raise ValueError(
                "Jumlah rekomendasi tidak valid."
            )

        valid_profiles += 1

        top1_retained += int(
            baseline[0] == hybrid[0]
        )

        changed_profiles += int(
            not np.array_equal(
                baseline,
                hybrid
            )
        )

        score_losses.append(
            scores[baseline].mean()
            - scores[hybrid].mean()
        )

    print("\nHASIL VALIDASI:")

    print("Total profil:", len(profiles))
    print("Profil valid:", valid_profiles)
    print("Top 1 dipertahankan:", top1_retained)
    print("Profil dengan diversifikasi:", changed_profiles)

    print(
        "Rata-rata penurunan skor:",
        round(np.mean(score_losses), 4)
    )

    print(
        "Penurunan maksimum rata-rata skor:",
        round(max(score_losses), 4)
    )

    tests = [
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

    for usaha, target, prefs in tests:

        scores = calculate_scores(
            usaha,
            target,
            prefs,
            cache
        )

        baseline = rank_locations(scores)

        hybrid = diversify_top6(
            scores,
            baseline,
            SCORE_TOLERANCE
        )

        print("\n" + "=" * 60)
        print("Jenis usaha:", usaha)
        print("Target:", target)
        print("Preferensi:", prefs)

        print("\nTOP 6 HYBRID V2:")

        for rank, pos in enumerate(
            hybrid,
            start=1
        ):

            row = df.iloc[pos]

            print(
                f"{rank}. "
                f"{row['location_id']} | "
                f"{scores[pos]:.4f} | "
                f"{row['nama_lokasi']} | "
                f"Flag waktu: "
                f"{row['flag_waktu_tidak_tersedia']}"
            )

    print("\nSTATUS: SCORE VALIDATION SELESAI")