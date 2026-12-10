from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = (
    BASE_DIR
    / "exports"
    / "DATA_EXPLORE_SCORE_WEB.xlsx"
)

OUTPUT_PATH = (
    BASE_DIR
    / "exports"
    / "DATA_EXPLORE_SCORE_WEB_FINAL.xlsx"
)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_excel(
    INPUT_PATH,
    sheet_name="EXPLORE_SCORE"
)

score_columns = [
    col for col in df.columns
    if col.startswith("score_")
]

assert len(df) == 2147
assert df["location_id"].is_unique
assert df["location_id"].notna().all()
assert len(score_columns) == 10
assert not df[score_columns].isna().any().any()

original_scores = df[score_columns].copy()

thresholds = []


# ==========================================
# CATEGORY-BASED LABEL
# ==========================================

print("=" * 60)
print("VISTARA - FINAL EXPLORE SCORING")
print("=" * 60)

for col in score_columns:

    scores = df[col]

    kategori = col.removeprefix("score_")

    label_column = f"label_{kategori}"

    q50 = float(scores.quantile(0.50))
    q90 = float(scores.quantile(0.90))

    df[label_column] = np.select(
        [
            scores >= q90,
            scores >= q50
        ],
        [
            "Potensi Tinggi",
            "Potensi Sedang"
        ],
        default="Potensi Rendah"
    )

    tinggi = int(
        (df[label_column] == "Potensi Tinggi").sum()
    )

    sedang = int(
        (df[label_column] == "Potensi Sedang").sum()
    )

    rendah = int(
        (df[label_column] == "Potensi Rendah").sum()
    )

    thresholds.append({
        "kategori": kategori,
        "q50": q50,
        "q90": q90,
        "potensi_tinggi": tinggi,
        "potensi_sedang": sedang,
        "potensi_rendah": rendah
    })

    print(f"\nKategori: {kategori}")
    print(f"Q50: {q50:.4f}")
    print(f"Q90: {q90:.4f}")
    print(f"Potensi Tinggi: {tinggi}")
    print(f"Potensi Sedang: {sedang}")
    print(f"Potensi Rendah: {rendah}")

    top4 = df.sort_values(
        [col, "location_id"],
        ascending=[False, True]
    ).head(4)

    print("\nTOP 4:")

    print(
        top4[
            [
                "location_id",
                "nama_lokasi",
                col,
                label_column
            ]
        ].to_string(index=False)
    )


# ==========================================
# VALIDASI
# ==========================================

label_columns = [
    col for col in df.columns
    if col.startswith("label_")
]

assert len(label_columns) == 10

assert not df[label_columns].isna().any().any()

assert df[score_columns].equals(original_scores)

assert np.isfinite(
    df[score_columns].to_numpy()
).all()

assert df[score_columns].ge(0).all().all()
assert df[score_columns].le(10).all().all()


# ==========================================
# EXPORT FINAL
# ==========================================

with pd.ExcelWriter(
    OUTPUT_PATH,
    engine="openpyxl"
) as writer:

    df.to_excel(
        writer,
        sheet_name="EXPLORE_SCORE",
        index=False
    )

    pd.DataFrame(thresholds).to_excel(
        writer,
        sheet_name="LABEL_THRESHOLD",
        index=False
    )


# ==========================================
# VALIDASI HASIL EXPORT
# ==========================================

exported = pd.read_excel(
    OUTPUT_PATH,
    sheet_name="EXPLORE_SCORE"
)

assert len(exported) == len(df)
assert exported["location_id"].equals(df["location_id"])
assert exported[label_columns].equals(df[label_columns])

assert np.allclose(
    exported[score_columns].to_numpy(),
    original_scores.to_numpy(),
    rtol=0,
    atol=1e-10
)

print("\n" + "=" * 60)
print("FINAL EXPORT VALIDATION")
print("=" * 60)

print("Total lokasi:", len(exported))
print("Total kategori:", len(score_columns))
print("Total kolom skor:", len(score_columns))
print("Total kolom label:", len(label_columns))

print("Duplicate ID:", exported["location_id"].duplicated().sum())

print("Missing score:", exported[score_columns].isna().sum().sum())

print("Missing label:", exported[label_columns].isna().sum().sum())

print("\nSkor asli: TIDAK BERUBAH")

print("\nFile tersimpan:")
print(OUTPUT_PATH)

print("\nSTATUS: FINAL EXPORT SUCCESS")