import numpy as np
import pandas as pd

from engine import (
    df,
    hitung_match_score_raw
)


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


for usaha, target, preferensi in PROFILES:

    scores = pd.Series([
        hitung_match_score_raw(
            idx,
            usaha,
            target,
            preferensi
        )
        for idx in df.index
    ], index=df.index)

    print("\n" + "=" * 60)
    print("JENIS USAHA:", usaha)
    print("TARGET:", target)
    print("PREFERENSI:", preferensi)
    print("=" * 60)

    print("\nDISTRIBUSI MATCH SCORE:")

    print(
        scores.describe(
            percentiles=[
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
                0.99
            ]
        ).round(4).to_string()
    )

    print("\nJUMLAH LOKASI BERDASARKAN SKOR:")

    bins = [
        -np.inf,
        2,
        4,
        6,
        8,
        9,
        10,
        np.inf
    ]

    print(
        pd.cut(
            scores,
            bins=bins,
            right=False
        ).value_counts(
            sort=False
        ).to_string()
    )

    print(
        "\nJumlah lokasi skor >= 9:",
        int((scores >= 9).sum())
    )

    print(
        "Jumlah lokasi skor maksimum:",
        int(np.isclose(
            scores,
            10,
            rtol=0,
            atol=1e-10
        ).sum())
    )

    q95 = scores.quantile(0.95)

    print(
        "Batas Sangat Cocok:",
        round(q95, 4)
    )

    print(
        "Jumlah lokasi Sangat Cocok:",
        int((scores >= q95).sum())
    )

    ranking = df[
        ["location_id", "nama_lokasi"]
    ].copy()

    ranking["match_score"] = scores

    ranking = ranking.sort_values(
        ["match_score", "location_id"],
        ascending=[False, True]
    )

    print("\nTOP 6 BASELINE:")

    print(
        ranking.head(6)
        .round(4)
        .to_string(index=False)
    )


print("\nSTATUS: SCORE ANALYSIS SELESAI")