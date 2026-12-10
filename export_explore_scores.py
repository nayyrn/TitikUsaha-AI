from pathlib import Path

import numpy as np
import pandas as pd

from engine import (
    df,
    mapping_kategori_usaha
)

from hybrid_engine import USAHA_CACHE


# ==========================================
# OUTPUT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "exports"

OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = (
    OUTPUT_DIR / "DATA_EXPLORE_SCORE_WEB.xlsx"
)


# ==========================================
# DATA IDENTITAS LOKASI
# ==========================================

result = df[
    ["location_id", "nama_lokasi"]
].copy()


# ==========================================
# SCORING 10 KATEGORI USAHA
# ==========================================

print("=" * 60)
print("VISTARA V2 - EXPLORE LOCATION SCORING")
print("=" * 60)

score_columns = []

for usaha, kategori in mapping_kategori_usaha.items():

    column = f"score_{kategori}"

    scores = USAHA_CACHE[usaha] * 10

    if not np.isfinite(scores).all():

        raise ValueError(
            f"Skor tidak valid: {usaha}"
        )

    if (scores < 0).any() or (scores > 10).any():

        raise ValueError(
            f"Skor di luar rentang: {usaha}"
        )

    result[column] = np.round(scores, 2)

    score_columns.append(column)

    print(f"\nKategori: {usaha}")
    print(f"Minimum: {scores.min():.4f}")
    print(f"Maksimum: {scores.max():.4f}")
    print(f"Rata-rata: {scores.mean():.4f}")


# ==========================================
# VALIDASI DATA
# ==========================================

assert len(result) == 2147

assert result["location_id"].notna().all()

assert result["location_id"].is_unique

assert len(score_columns) == 10

assert not result[score_columns].isna().any().any()


# ==========================================
# EXPORT EXCEL
# ==========================================

result.to_excel(
    OUTPUT_PATH,
    sheet_name="EXPLORE_SCORE",
    index=False
)


# ==========================================
# VALIDASI FILE HASIL EXPORT
# ==========================================

exported = pd.read_excel(
    OUTPUT_PATH,
    sheet_name="EXPLORE_SCORE"
)

assert len(exported) == 2147

assert exported["location_id"].is_unique

assert not exported[score_columns].isna().any().any()

assert exported["location_id"].equals(
    result["location_id"].reset_index(drop=True)
)

assert np.allclose(
    exported[score_columns].to_numpy(),
    result[score_columns].to_numpy(),
    rtol=0,
    atol=1e-10
)


# ==========================================
# REPORT
# ==========================================

print("\n" + "=" * 60)
print("EXPORT VALIDATION")
print("=" * 60)

print("Total lokasi:", len(exported))

print("Total kategori:", len(score_columns))

print(
    "Total skor:",
    len(exported) * len(score_columns)
)

print(
    "Duplicate ID:",
    exported["location_id"].duplicated().sum()
)

print(
    "Missing score:",
    exported[score_columns].isna().sum().sum()
)

print("\nCONTOH DATA:")

print(exported.head(5).to_string(index=False))

print("\nFile tersimpan:")
print(OUTPUT_PATH)

print("\nSTATUS: EXPORT SUCCESS")