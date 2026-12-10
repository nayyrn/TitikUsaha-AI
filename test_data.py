import pandas as pd

file_path = "data/MASTER_DATA_ML_VISTARA_FINAL_REVIEW.xlsx"

df = pd.read_excel(
    file_path,
    sheet_name="DATA_FINAL"
)

print("Dataset berhasil dibaca.")
print("Jumlah baris:", len(df))
print("Jumlah kolom:", len(df.columns))

print("\n5 kolom pertama:")
print(df.columns[:5].tolist())

print("\n5 data pertama location_id:")
print(df["location_id"].head().tolist())