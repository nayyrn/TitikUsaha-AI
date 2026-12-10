from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# MAPPING INPUT FINAL VISTARA
# ==========================================

mapping_input = {

    # ======================================
    # 1. JENIS USAHA
    # ======================================

    "jenis_usaha": {

        "Makanan & Minuman": {
            "fitur_utama": [
                "jumlah_kuliner_500m"
            ],
            "fitur_pendukung": [
                "jumlah_aktif_pagi_500m",
                "jumlah_aktif_siang_500m",
                "jumlah_aktif_sore_500m",
                "jumlah_aktif_malam_500m"
            ]
        },

        "Elektronik & Gadget": {
            "fitur_utama": [
                "jumlah_perdagangan_500m"
            ],
            "fitur_pendukung": [
                "jumlah_aktif_siang_500m",
                "jumlah_aktif_sore_500m"
            ]
        },

        "Fashion & Aksesori": {
            "fitur_utama": [
                "jumlah_perdagangan_500m"
            ],
            "fitur_pendukung": [
                "jumlah_aktif_siang_500m",
                "jumlah_aktif_sore_500m",
                "jumlah_aktif_malam_500m"
            ]
        },

        "Hobi & Lainnya": {
            "fitur_utama": [
                "jumlah_rekreasi_500m"
            ],
            "fitur_pendukung": [
                "jumlah_perdagangan_500m",
                "jumlah_aktif_sore_500m",
                "jumlah_aktif_malam_500m"
            ]
        },

        "Jasa": {
            "fitur_utama": [
                "jumlah_perdagangan_500m"
            ],
            "fitur_pendukung": [
                "jumlah_aktif_pagi_500m",
                "jumlah_aktif_siang_500m"
            ]
        },

        "Kecantikan & Perawatan": {
            "fitur_utama": [
                "jumlah_perdagangan_500m"
            ],
            "fitur_pendukung": [
                "jumlah_aktif_siang_500m",
                "jumlah_aktif_sore_500m"
            ]
        },

        "Kesehatan": {
            "fitur_utama": [
                "jumlah_kesehatan_500m",
                "faskes_500m"
            ],
            "fitur_pendukung": [
                "jumlah_aktif_pagi_500m",
                "jumlah_aktif_siang_500m"
            ]
        },

        "Otomotif": {
            "fitur_utama": [
                "jarak_jalan_terdekat_m",
                "lebar_jalan_m_imputasi",
                "parkir_500m"
            ],
            "fitur_pendukung": [
                "jumlah_transportasi_500m"
            ]
        },

        "Retail Harian": {
            "fitur_utama": [
                "jumlah_perdagangan_500m",
                "pasar_500m"
            ],
            "fitur_pendukung": [
                "jumlah_aktif_pagi_500m",
                "jumlah_aktif_siang_500m",
                "jumlah_aktif_sore_500m"
            ]
        },

        "Rumah & Perlengkapan": {
            "fitur_utama": [
                "jumlah_perdagangan_500m"
            ],
            "fitur_pendukung": [
                "pasar_500m",
                "jumlah_aktif_siang_500m"
            ]
        }
    },


    # ======================================
    # 2. TARGET PELANGGAN
    # ======================================

    "target_pelanggan": {

        "Pelajar / Mahasiswa": {
            "fitur": [
                "proporsi_usia_15_24",
                "kampus_500m",
                "sekolah_500m"
            ]
        },

        "Usia 0-14": {
            "fitur": [
                "proporsi_usia_0_14"
            ]
        },

        "Usia 25-44": {
            "fitur": [
                "proporsi_usia_25_44"
            ]
        },

        "Usia 45-64": {
            "fitur": [
                "proporsi_usia_45_64"
            ]
        },

        "Usia 65+": {
            "fitur": [
                "proporsi_usia_65_plus"
            ]
        }
    },


    # ======================================
    # 3. PREFERENSI
    # ======================================

    "preferensi": {

        "Dekat transportasi": {
            "fitur": [
                "jumlah_halte_transjakarta_500m",
                "jarak_halte_transjakarta_terdekat_m",
                "jumlah_transportasi_500m"
            ]
        },

        "Area ramai": {
            "fitur": [
                "jumlah_kuliner_500m",
                "jumlah_perdagangan_500m",
                "jumlah_rekreasi_500m",
                "jumlah_aktif_siang_500m",
                "jumlah_aktif_sore_500m",
                "jumlah_aktif_malam_500m"
            ]
        },

        "Dekat sekolah": {
            "fitur": [
                "sekolah_500m"
            ]
        }
    }
}


# ==========================================
# MAPPING KATEGORI USAHA
# ==========================================

mapping_kategori_usaha = {

    "Makanan & Minuman": "kuliner_minuman",
    "Elektronik & Gadget": "elektronik_gadget",
    "Fashion & Aksesori": "fashion_aksesori",
    "Hobi & Lainnya": "hobi_lainnya",
    "Jasa": "jasa",
    "Kecantikan & Perawatan": "kecantikan_perawatan",
    "Kesehatan": "kesehatan",
    "Otomotif": "otomotif",
    "Retail Harian": "retail_harian",
    "Rumah & Perlengkapan": "rumah_perlengkapan"
}


# ==========================================
# LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "MASTER_DATA_ML_VISTARA_FINAL_NAMA_LOKASI.xlsx"
)

df = pd.read_excel(
    DATA_PATH,
    sheet_name="DATA_FINAL"
)


# ==========================================
# VALIDASI DATASET
# ==========================================

required_columns = set()


for data_usaha in mapping_input["jenis_usaha"].values():

    required_columns.update(
        data_usaha["fitur_utama"]
    )

    required_columns.update(
        data_usaha["fitur_pendukung"]
    )


for data_target in mapping_input[
    "target_pelanggan"
].values():

    required_columns.update(
        data_target["fitur"]
    )


for data_preferensi in mapping_input[
    "preferensi"
].values():

    required_columns.update(
        data_preferensi["fitur"]
    )


for kategori in mapping_kategori_usaha.values():

    required_columns.add(
        f"usaha_{kategori}_500m"
    )

    required_columns.add(
        f"jarak_{kategori}_terdekat_m"
    )

    required_columns.add(
        f"flag_tidak_ada_{kategori}_500m"
    )


required_columns.update([
    "location_id",
    "nama_lokasi",
    "kelurahan",
    "kecamatan",
    "kota",
    "latitude",
    "longitude",
    "tempat_ibadah_500m"
])


missing_columns = sorted(
    required_columns
    - set(df.columns)
)


if missing_columns:

    print(
        "\n❌ Ada kolom yang tidak ditemukan:"
    )

    for column in missing_columns:
        print("-", column)

    raise ValueError(
        "Dataset belum sesuai mapping Vistara."
    )


# ==========================================
# ARAH FITUR
# ==========================================

FITUR_POSITIF = {

    "jumlah_kuliner_500m",
    "jumlah_perdagangan_500m",
    "jumlah_kesehatan_500m",
    "jumlah_rekreasi_500m",

    "jumlah_aktif_pagi_500m",
    "jumlah_aktif_siang_500m",
    "jumlah_aktif_sore_500m",
    "jumlah_aktif_malam_500m",

    "proporsi_usia_0_14",
    "proporsi_usia_15_24",
    "proporsi_usia_25_44",
    "proporsi_usia_45_64",
    "proporsi_usia_65_plus",

    "kampus_500m",
    "sekolah_500m",

    "jumlah_halte_transjakarta_500m",
    "jumlah_transportasi_500m",

    "faskes_500m",
    "pasar_500m",
    "parkir_500m",

    "lebar_jalan_m_imputasi"
}


FITUR_NEGATIF_JARAK = {

    "jarak_halte_transjakarta_terdekat_m",
    "jarak_jalan_terdekat_m"
}


# ==========================================
# THRESHOLD FITUR
# ==========================================

threshold = {}


for fitur in FITUR_POSITIF:

    threshold[fitur] = {

        "q50":
            float(
                df[fitur].quantile(0.50)
            ),

        "q75":
            float(
                df[fitur].quantile(0.75)
            ),

        "q90":
            float(
                df[fitur].quantile(0.90)
            )
    }


for fitur in FITUR_NEGATIF_JARAK:

    threshold[fitur] = {

        "q25":
            float(
                df[fitur].quantile(0.25)
            ),

        "q50":
            float(
                df[fitur].quantile(0.50)
            ),

        "q75":
            float(
                df[fitur].quantile(0.75)
            ),

        "q90":
            float(
                df[fitur].quantile(0.90)
            )
    }


# ==========================================
# THRESHOLD EKOSISTEM
# ==========================================

threshold_ekosistem = {}


for (
    jenis_usaha,
    kategori
) in mapping_kategori_usaha.items():

    kolom = (
        f"usaha_{kategori}_500m"
    )

    data_positif = df.loc[
        df[kolom] > 0,
        kolom
    ]

    threshold_ekosistem[
        jenis_usaha
    ] = {

        "q50":
            float(
                data_positif.quantile(0.50)
            ),

        "q75":
            float(
                data_positif.quantile(0.75)
            ),

        "q90":
            float(
                data_positif.quantile(0.90)
            )
    }


# ==========================================
# SCORING POSITIF
# ==========================================

def skor_fitur_positif(
    nilai,
    q50,
    q75,
    q90
):

    nilai = float(nilai)


    if nilai <= 0:
        return 0.0


    if q50 == 0:

        if (
            q75 > 0
            and nilai <= q75
        ):

            return min(
                0.8 * (nilai / q75),
                0.8
            )


        if (
            q90 > q75
            and nilai < q90
        ):

            return (
                0.8
                + (
                    (nilai - q75)
                    / (q90 - q75)
                ) * 0.2
            )


        return 1.0


    if nilai <= q50:

        return (
            0.5
            * (nilai / q50)
        )


    if nilai <= q75:

        if q75 == q50:
            return 0.8

        return (
            0.5
            + (
                (nilai - q50)
                / (q75 - q50)
            ) * 0.3
        )


    if nilai < q90:

        if q90 == q75:
            return 1.0

        return (
            0.8
            + (
                (nilai - q75)
                / (q90 - q75)
            ) * 0.2
        )


    return 1.0


# ==========================================
# SCORING JARAK
# ==========================================

def skor_fitur_jarak(
    nilai,
    q25,
    q50,
    q75,
    q90
):

    nilai = float(nilai)


    if nilai <= q25:
        return 1.0


    if nilai <= q50:

        if q50 == q25:
            return 0.8

        return (
            1.0
            - (
                (nilai - q25)
                / (q50 - q25)
            ) * 0.2
        )


    if nilai <= q75:

        if q75 == q50:
            return 0.5

        return (
            0.8
            - (
                (nilai - q50)
                / (q75 - q50)
            ) * 0.3
        )


    if nilai <= q90:

        if q90 == q75:
            return 0.2

        return (
            0.5
            - (
                (nilai - q75)
                / (q90 - q75)
            ) * 0.3
        )


    return 0.0


# ==========================================
# SKOR SATU FITUR
# ==========================================

def skor_satu_fitur(
    index_lokasi,
    fitur
):

    nilai = df.loc[
        index_lokasi,
        fitur
    ]


    if pd.isna(nilai):
        return None


    if fitur in FITUR_POSITIF:

        t = threshold[fitur]

        return skor_fitur_positif(
            nilai,
            t["q50"],
            t["q75"],
            t["q90"]
        )


    if fitur in FITUR_NEGATIF_JARAK:

        t = threshold[fitur]

        return skor_fitur_jarak(
            nilai,
            t["q25"],
            t["q50"],
            t["q75"],
            t["q90"]
        )


    return None


# ==========================================
# RATA-RATA SKOR
# ==========================================

def rata_skor(
    index_lokasi,
    daftar_fitur
):

    skor = []


    for fitur in daftar_fitur:

        nilai = skor_satu_fitur(
            index_lokasi,
            fitur
        )


        if nilai is not None:

            skor.append(
                float(nilai)
            )


    if len(skor) == 0:
        return 0.0


    return float(
        np.mean(skor)
    )


# ==========================================
# SKOR EKOSISTEM
# ==========================================

def skor_ekosistem_usaha(
    index_lokasi,
    jenis_usaha
):

    kategori = (
        mapping_kategori_usaha[
            jenis_usaha
        ]
    )


    kolom = (
        f"usaha_{kategori}_500m"
    )


    jumlah = df.loc[
        index_lokasi,
        kolom
    ]


    if pd.isna(jumlah):
        return 0.0


    if jumlah == 0:
        return 0.0


    t = threshold_ekosistem[
        jenis_usaha
    ]


    return skor_fitur_positif(
        jumlah,
        t["q50"],
        t["q75"],
        t["q90"]
    )


# ==========================================
# SKOR JENIS USAHA V2
# ==========================================

def skor_jenis_usaha_v2(
    index_lokasi,
    jenis_usaha
):

    data_usaha = mapping_input[
        "jenis_usaha"
    ][jenis_usaha]


    fitur_utama = data_usaha.get(
        "fitur_utama",
        []
    )


    fitur_pendukung = data_usaha.get(
        "fitur_pendukung",
        []
    )


    skor_utama = rata_skor(
        index_lokasi,
        fitur_utama
    )


    skor_pendukung = rata_skor(
        index_lokasi,
        fitur_pendukung
    )


    if (
        len(fitur_utama) > 0
        and len(fitur_pendukung) > 0
    ):

        skor_general = (
            0.70 * skor_utama
            + 0.30 * skor_pendukung
        )


    elif len(fitur_utama) > 0:

        skor_general = skor_utama


    else:

        skor_general = skor_pendukung


    skor_ekosistem = (
        skor_ekosistem_usaha(
            index_lokasi,
            jenis_usaha
        )
    )


    skor_final = (
        0.80 * skor_general
        + 0.20 * skor_ekosistem
    )


    return {

        "skor_utama":
            float(skor_utama),

        "skor_pendukung":
            float(skor_pendukung),

        "skor_general":
            float(skor_general),

        "skor_ekosistem":
            float(skor_ekosistem),

        "skor_jenis_usaha":
            float(skor_final)
    }


# ==========================================
# MATCH SCORE RAW
# ==========================================

def hitung_match_score_raw(
    index_lokasi,
    jenis_usaha,
    target_pelanggan,
    preferensi
):

    hasil_usaha = (
        skor_jenis_usaha_v2(
            index_lokasi,
            jenis_usaha
        )
    )


    skor_usaha = (
        hasil_usaha[
            "skor_jenis_usaha"
        ]
    )


    fitur_target = mapping_input[
        "target_pelanggan"
    ][target_pelanggan][
        "fitur"
    ]


    skor_target = rata_skor(
        index_lokasi,
        fitur_target
    )


    bobot_usaha = 0.30
    bobot_target = 0.30
    bobot_preferensi = 0.40


    skor_total = (
        skor_usaha * bobot_usaha
        + skor_target * bobot_target
    )


    if len(preferensi) > 0:

        bobot_per_preferensi = (
            bobot_preferensi
            / len(preferensi)
        )


        for pilihan in preferensi:

            fitur_pref = mapping_input[
                "preferensi"
            ][pilihan][
                "fitur"
            ]


            skor_pref = rata_skor(
                index_lokasi,
                fitur_pref
            )


            skor_total += (
                skor_pref
                * bobot_per_preferensi
            )


    return float(
        skor_total * 10
    )


# ==========================================
# MATCH SCORE DETAIL
# ==========================================

def hitung_match_score_v2(
    index_lokasi,
    jenis_usaha,
    target_pelanggan,
    preferensi
):

    hasil_usaha = (
        skor_jenis_usaha_v2(
            index_lokasi,
            jenis_usaha
        )
    )


    fitur_target = mapping_input[
        "target_pelanggan"
    ][target_pelanggan][
        "fitur"
    ]


    skor_target = rata_skor(
        index_lokasi,
        fitur_target
    )


    skor_preferensi = {}


    for pilihan in preferensi:

        fitur_pref = mapping_input[
            "preferensi"
        ][pilihan][
            "fitur"
        ]


        skor_preferensi[
            pilihan
        ] = rata_skor(
            index_lokasi,
            fitur_pref
        )


    score_raw = (
        hitung_match_score_raw(
            index_lokasi,
            jenis_usaha,
            target_pelanggan,
            preferensi
        )
    )


    return {

        "skor_jenis_usaha":
            round(
                hasil_usaha[
                    "skor_jenis_usaha"
                ] * 10,
                2
            ),

        "skor_utama":
            round(
                hasil_usaha[
                    "skor_utama"
                ] * 10,
                2
            ),

        "skor_pendukung":
            round(
                hasil_usaha[
                    "skor_pendukung"
                ] * 10,
                2
            ),

        "skor_ekosistem":
            round(
                hasil_usaha[
                    "skor_ekosistem"
                ] * 10,
                2
            ),

        "skor_target":
            round(
                skor_target * 10,
                2
            ),

        "skor_preferensi": {

            pilihan:
                round(
                    float(nilai) * 10,
                    2
                )

            for pilihan, nilai
            in skor_preferensi.items()
        },

        "match_score":
            round(
                score_raw,
                2
            ),

        "score_raw":
            float(score_raw)
    }


# ==========================================
# RECOMMENDATION ENGINE
# ==========================================

def rekomendasi_vistara(
    jenis_usaha,
    target_pelanggan,
    preferensi,
    top_n=6
):

    if jenis_usaha not in mapping_input[
        "jenis_usaha"
    ]:

        raise ValueError(
            "Jenis usaha tidak tersedia."
        )


    if target_pelanggan not in mapping_input[
        "target_pelanggan"
    ]:

        raise ValueError(
            "Target pelanggan tidak tersedia."
        )


    if len(preferensi) == 0:

        raise ValueError(
            "Pilih minimal 1 preferensi lokasi."
        )


    preferensi_invalid = [

        pilihan

        for pilihan in preferensi

        if pilihan
        not in mapping_input["preferensi"]
    ]


    if preferensi_invalid:

        raise ValueError(
            "Preferensi belum didukung engine: "
            f"{preferensi_invalid}"
        )


    kandidat = []


    for idx in df.index:

        score_raw = (
            hitung_match_score_raw(
                index_lokasi=idx,
                jenis_usaha=jenis_usaha,
                target_pelanggan=
                    target_pelanggan,
                preferensi=preferensi
            )
        )


        kandidat.append({

            "index_df":
                int(idx),

            "location_id":
                str(
                    df.loc[
                        idx,
                        "location_id"
                    ]
                ),

            "nama_lokasi":
                str(
                    df.loc[
                        idx,
                        "nama_lokasi"
                    ]
                ),

            "kelurahan":
                str(
                    df.loc[
                        idx,
                        "kelurahan"
                    ]
                ),

            "kecamatan":
                str(
                    df.loc[
                        idx,
                        "kecamatan"
                    ]
                ),

            "score_raw":
                float(score_raw)
        })


    kandidat_df = (
        pd.DataFrame(kandidat)

        .sort_values(

            by=[
                "score_raw",
                "location_id"
            ],

            ascending=[
                False,
                True
            ],

            kind="mergesort"
        )

        .head(top_n)

        .reset_index(drop=True)
    )


    hasil = []


    for rank, row in kandidat_df.iterrows():

        idx = int(
            row["index_df"]
        )


        detail = (
            hitung_match_score_v2(
                index_lokasi=idx,
                jenis_usaha=jenis_usaha,
                target_pelanggan=
                    target_pelanggan,
                preferensi=preferensi
            )
        )


        hasil.append({

            "ranking":
                rank + 1,

            "location_id":
                row["location_id"],

            "nama_lokasi":
                row["nama_lokasi"],

            "kelurahan":
                row["kelurahan"],

            "kecamatan":
                row["kecamatan"],

            "match_score":
                round(
                    float(
                        row["score_raw"]
                    ),
                    2
                ),

            "score_raw":
                float(
                    row["score_raw"]
                ),

            "detail":
                detail
        })


    return hasil


# ==========================================
# THRESHOLD LABEL MATCH
# ==========================================

def buat_threshold_label(
    jenis_usaha,
    target_pelanggan,
    preferensi
):

    semua_score = []


    for idx in df.index:

        score = (
            hitung_match_score_raw(
                index_lokasi=idx,
                jenis_usaha=jenis_usaha,
                target_pelanggan=
                    target_pelanggan,
                preferensi=preferensi
            )
        )


        semua_score.append(
            score
        )


    semua_score = pd.Series(
        semua_score
    )


    return {

        "q50":
            float(
                semua_score.quantile(
                    0.50
                )
            ),

        "q75":
            float(
                semua_score.quantile(
                    0.75
                )
            ),

        "q95":
            float(
                semua_score.quantile(
                    0.95
                )
            )
    }


def get_match_label_data_driven(
    score,
    threshold_label
):

    if score >= threshold_label["q95"]:
        return "Sangat Cocok"

    if score >= threshold_label["q75"]:
        return "Cocok"

    if score >= threshold_label["q50"]:
        return "Cukup Cocok"

    return "Pertimbangkan"


# ==========================================
# HELPER PERSENTIL
# ==========================================

def midrank_percentile(
    series,
    nilai
):

    data = series.dropna()


    return float(

        (data < nilai).mean()

        + 0.5
        * (data == nilai).mean()
    )


# ==========================================
# LABEL METRIK
# ==========================================

def label_level_umum(
    score
):

    if score >= 0.90:
        return "Sangat Tinggi"

    if score >= 0.75:
        return "Tinggi"

    if score >= 0.50:
        return "Sedang"

    return "Rendah"


def label_fasilitas(
    score
):

    if score >= 0.90:
        return "Sangat Lengkap"

    if score >= 0.75:
        return "Lengkap"

    if score >= 0.50:
        return "Cukup Lengkap"

    return "Terbatas"


def label_akses(
    score
):

    if score >= 0.90:
        return "Sangat Baik"

    if score >= 0.75:
        return "Baik"

    if score >= 0.50:
        return "Cukup Baik"

    return "Terbatas"


# ==========================================
# LEVEL KOMPETISI
# ==========================================

def level_kompetisi(
    index_lokasi,
    jenis_usaha
):

    kategori = (
        mapping_kategori_usaha[
            jenis_usaha
        ]
    )


    kolom_jumlah = (
        f"usaha_{kategori}_500m"
    )

    kolom_jarak = (
        f"jarak_{kategori}_terdekat_m"
    )

    kolom_flag = (
        f"flag_tidak_ada_{kategori}_500m"
    )


    jumlah = df.loc[
        index_lokasi,
        kolom_jumlah
    ]


    jarak = df.loc[
        index_lokasi,
        kolom_jarak
    ]


    flag = df.loc[
        index_lokasi,
        kolom_flag
    ]


    if (
        int(flag) == 1
        or int(jumlah) == 0
    ):

        return {

            "jumlah_kompetitor":
                0,

            "jarak_terdekat_m":
                None,

            "level":
                "TIDAK DITEMUKAN"
        }


    data_positif = df.loc[
        df[kolom_jumlah] > 0,
        kolom_jumlah
    ]


    persentil = float(
        (
            data_positif
            <= jumlah
        ).mean()
    )


    if persentil <= 0.50:

        level = "RENDAH"


    elif persentil <= 0.75:

        level = "SEDANG"


    elif persentil <= 0.90:

        level = "TINGGI"


    else:

        level = "SANGAT TINGGI"


    jarak_output = (

        None

        if pd.isna(jarak)

        else round(
            float(jarak),
            1
        )
    )


    return {

        "jumlah_kompetitor":
            int(jumlah),

        "jarak_terdekat_m":
            jarak_output,

        "level":
            level
    }


# ==========================================
# RINGKASAN FRONTEND
# ==========================================

def buat_ringkasan_frontend(
    index_lokasi,
    jenis_usaha,
    target_pelanggan
):

    # ======================================
    # TARGET
    # ======================================

    fitur_target = mapping_input[
        "target_pelanggan"
    ][target_pelanggan][
        "fitur"
    ]


    skor_target = rata_skor(
        index_lokasi,
        fitur_target
    )


    if skor_target >= 0.90:

        highlight_target = (
            "Sangat sesuai dengan "
            "target pelanggan"
        )


    elif skor_target >= 0.80:

        highlight_target = (
            "Sesuai dengan "
            "target pelanggan"
        )


    else:

        highlight_target = (
            "Cukup sesuai dengan "
            "target pelanggan"
        )


    # ======================================
    # POLA AKTIVITAS
    # ======================================

    aktivitas_semua = df[
        [
            "jumlah_aktif_pagi_500m",
            "jumlah_aktif_siang_500m",
            "jumlah_aktif_sore_500m",
            "jumlah_aktif_malam_500m"
        ]
    ].sum(
        axis=1
    )


    aktivitas_lokasi = float(
        aktivitas_semua.loc[
            index_lokasi
        ]
    )


    level_aktivitas = (
        label_level_umum(
            midrank_percentile(
                aktivitas_semua,
                aktivitas_lokasi
            )
        )
    )


    # ======================================
    # POTENSI KERAMAIAN
    # ======================================

    fitur_ramai = mapping_input[
        "preferensi"
    ][
        "Area ramai"
    ][
        "fitur"
    ]


    level_keramaian = (
        label_level_umum(
            rata_skor(
                index_lokasi,
                fitur_ramai
            )
        )
    )


    # ======================================
    # FASILITAS
    # ======================================

    kolom_fasilitas = [

        "sekolah_500m",
        "kampus_500m",
        "pasar_500m",
        "faskes_500m",
        "tempat_ibadah_500m"
    ]


    fasilitas_semua = (

        df[
            kolom_fasilitas
        ]

        .fillna(0)

        .sum(axis=1)
    )


    fasilitas_lokasi = float(
        fasilitas_semua.loc[
            index_lokasi
        ]
    )


    level_fasilitas = (
        label_fasilitas(
            midrank_percentile(
                fasilitas_semua,
                fasilitas_lokasi
            )
        )
    )


    # ======================================
    # AKSESIBILITAS
    # ======================================

    fitur_akses = [

        "jumlah_halte_transjakarta_500m",
        "jarak_halte_transjakarta_terdekat_m",
        "jumlah_transportasi_500m",
        "lebar_jalan_m_imputasi",
        "parkir_500m"
    ]


    level_akses = (
        label_akses(
            rata_skor(
                index_lokasi,
                fitur_akses
            )
        )
    )


    # ======================================
    # KOMPETITOR
    # ======================================

    kompetisi = (
        level_kompetisi(
            index_lokasi,
            jenis_usaha
        )
    )


    level_kompetitor = (
        kompetisi["level"]
    )


    jumlah_kompetitor = (
        kompetisi[
            "jumlah_kompetitor"
        ]
    )


    if level_kompetitor == (
        "TIDAK DITEMUKAN"
    ):

        highlight_kompetitor = (
            "Belum ditemukan usaha sejenis "
            "dalam radius 500 m"
        )


    elif level_kompetitor == "RENDAH":

        highlight_kompetitor = (
            "Kompetitor usaha sejenis "
            "relatif sedikit"
        )


    elif level_kompetitor == "SEDANG":

        highlight_kompetitor = (
            "Kompetitor usaha sejenis "
            "pada tingkat sedang"
        )


    elif level_kompetitor == "TINGGI":

        highlight_kompetitor = (
            "Kompetitor usaha sejenis "
            "cukup banyak"
        )


    else:

        highlight_kompetitor = (
            "Kompetitor usaha sejenis "
            "sangat banyak"
        )


    return {

        "highlights": [

            highlight_target,

            (
                "Pola aktivitas "
                f"{level_aktivitas.lower()}"
            ),

            (
                "Fasilitas sekitar "
                f"{level_fasilitas.lower()}"
            ),

            (
                "Aksesibilitas "
                f"{level_akses.lower()}"
            ),

            highlight_kompetitor
        ],


        "comparison_metrics": {

            "pola_aktivitas":
                level_aktivitas,

            "potensi_keramaian":
                level_keramaian,

            "aksesibilitas":
                level_akses,

            "fasilitas_sekitar":
                level_fasilitas,

            "kompetitor":
                level_kompetitor
        },


        "market_context": {

            "jumlah_usaha_sejenis":
                int(
                    jumlah_kompetitor
                ),

            "level_kompetisi":
                str(
                    level_kompetitor
                ),

            "jarak_kompetitor_terdekat_m":
                kompetisi[
                    "jarak_terdekat_m"
                ]
        }
    }


# ==========================================
# MATCH RESULT FINAL
# ==========================================

def buat_match_result_final(
    jenis_usaha,
    target_pelanggan,
    preferensi
):

    threshold_label = (
        buat_threshold_label(
            jenis_usaha,
            target_pelanggan,
            preferensi
        )
    )


    hasil_internal = (
        rekomendasi_vistara(
            jenis_usaha,
            target_pelanggan,
            preferensi,
            top_n=6
        )
    )


    rekomendasi = []


    for lokasi in hasil_internal:

        location_id = (
            lokasi["location_id"]
        )


        idx = int(

            df.index[
                df["location_id"]
                == location_id
            ][0]
        )


        ringkasan = (
            buat_ringkasan_frontend(
                idx,
                jenis_usaha,
                target_pelanggan
            )
        )


        score_raw = float(
            lokasi["score_raw"]
        )


        rekomendasi.append({

            "ranking":
                int(
                    lokasi["ranking"]
                ),

            "location_id":
                location_id,

            "nama_lokasi":
                lokasi[
                    "nama_lokasi"
                ],

            "kelurahan":
                lokasi[
                    "kelurahan"
                ],

            "kecamatan":
                lokasi[
                    "kecamatan"
                ],

            "kota":
                str(
                    df.loc[
                        idx,
                        "kota"
                    ]
                ),

            "latitude":
                float(
                    df.loc[
                        idx,
                        "latitude"
                    ]
                ),

            "longitude":
                float(
                    df.loc[
                        idx,
                        "longitude"
                    ]
                ),

            "match_score":
                round(
                    score_raw,
                    2
                ),

            "score_raw":
                score_raw,

            "match_label":
                get_match_label_data_driven(
                    score_raw,
                    threshold_label
                ),

            "highlights":
                ringkasan[
                    "highlights"
                ],

            "comparison_metrics":
                ringkasan[
                    "comparison_metrics"
                ],

            "market_context":
                ringkasan[
                    "market_context"
                ]
        })


    return {

        "input": {

            "jenis_usaha":
                jenis_usaha,

            "target_pelanggan":
                target_pelanggan,

            "preferensi":
                list(preferensi)
        },


        "threshold_label": {

            "q50":
                round(
                    threshold_label[
                        "q50"
                    ],
                    2
                ),

            "q75":
                round(
                    threshold_label[
                        "q75"
                    ],
                    2
                ),

            "q95":
                round(
                    threshold_label[
                        "q95"
                    ],
                    2
                )
        },


        "rekomendasi":
            rekomendasi,


        "allowed_compare_location_ids": [

            lokasi[
                "location_id"
            ]

            for lokasi
            in rekomendasi
        ]
    }


# ==========================================
# STEP 10A
# KELEBIHAN DAN KEKURANGAN
# ==========================================

def buat_kelebihan_kekurangan(
    lokasi
):

    metrics = lokasi[
        "comparison_metrics"
    ]

    market = lokasi[
        "market_context"
    ]


    kelebihan = []
    kekurangan = []


    # ======================================
    # AKTIVITAS
    # ======================================

    if metrics[
        "pola_aktivitas"
    ] in [
        "Tinggi",
        "Sangat Tinggi"
    ]:

        kelebihan.append(
            "Pola aktivitas masyarakat kuat"
        )


    elif metrics[
        "pola_aktivitas"
    ] == "Rendah":

        kekurangan.append(
            "Pola aktivitas masyarakat relatif rendah"
        )


    # ======================================
    # KERAMAIAN
    # ======================================

    if metrics[
        "potensi_keramaian"
    ] in [
        "Tinggi",
        "Sangat Tinggi"
    ]:

        kelebihan.append(
            "Potensi keramaian area tinggi"
        )


    elif metrics[
        "potensi_keramaian"
    ] == "Rendah":

        kekurangan.append(
            "Potensi keramaian area relatif rendah"
        )


    # ======================================
    # AKSESIBILITAS
    # ======================================

    if metrics[
        "aksesibilitas"
    ] in [
        "Baik",
        "Sangat Baik"
    ]:

        kelebihan.append(
            "Aksesibilitas lokasi baik"
        )


    elif metrics[
        "aksesibilitas"
    ] == "Terbatas":

        kekurangan.append(
            "Aksesibilitas lokasi terbatas"
        )


    # ======================================
    # FASILITAS
    # ======================================

    if metrics[
        "fasilitas_sekitar"
    ] in [
        "Lengkap",
        "Sangat Lengkap"
    ]:

        kelebihan.append(
            "Fasilitas sekitar mendukung"
        )


    elif metrics[
        "fasilitas_sekitar"
    ] == "Terbatas":

        kekurangan.append(
            "Fasilitas sekitar masih terbatas"
        )


    # ======================================
    # KOMPETITOR
    # ======================================

    if metrics[
        "kompetitor"
    ] == "SANGAT TINGGI":

        kekurangan.append(
            "Persaingan usaha sejenis sangat tinggi"
        )


    elif metrics[
        "kompetitor"
    ] == "TINGGI":

        kekurangan.append(
            "Persaingan usaha sejenis cukup tinggi"
        )


    elif metrics[
        "kompetitor"
    ] == "RENDAH":

        kelebihan.append(
            "Persaingan usaha sejenis relatif rendah"
        )


    elif metrics[
        "kompetitor"
    ] == "TIDAK DITEMUKAN":

        kelebihan.append(
            "Belum ditemukan kompetitor sejenis "
            "dalam radius 500 m"
        )


    if len(kelebihan) == 0:

        kelebihan.append(
            "Memiliki kecocokan yang cukup baik "
            "terhadap kebutuhan pengguna"
        )


    if len(kekurangan) == 0:

        kekurangan.append(
            "Tidak ditemukan kelemahan utama "
            "dari indikator yang dianalisis"
        )


    return {

        "kelebihan":
            kelebihan,

        "kekurangan":
            kekurangan,

        "jumlah_usaha_sejenis":
            market[
                "jumlah_usaha_sejenis"
            ],

        "jarak_kompetitor_terdekat_m":
            market[
                "jarak_kompetitor_terdekat_m"
            ]
    }


# ==========================================
# STEP 10B
# ALASAN REKOMENDASI TERBAIK
# ==========================================

def buat_alasan_rekomendasi_compare(
    lokasi_terbaik,
    lokasi_lain
):

    alasan = []


    # ======================================
    # SELISIH MATCH SCORE
    # ======================================

    score_terbaik = float(
        lokasi_terbaik[
            "match_score"
        ]
    )


    score_lain = [

        float(
            lokasi[
                "match_score"
            ]
        )

        for lokasi
        in lokasi_lain
    ]


    if len(score_lain) > 0:

        alternatif_terdekat = max(
            score_lain
        )


        selisih = round(
            score_terbaik
            - alternatif_terdekat,
            2
        )


        alasan.append(
            f"Match Score tertinggi yaitu "
            f"{score_terbaik:.2f}, unggul "
            f"{selisih:.2f} dari alternatif "
            f"terdekat."
        )


    # ======================================
    # METRIK TERBAIK
    # ======================================

    metrics = lokasi_terbaik[
        "comparison_metrics"
    ]


    if metrics[
        "pola_aktivitas"
    ] in [
        "Tinggi",
        "Sangat Tinggi"
    ]:

        alasan.append(
            "Pola aktivitas di lokasi ini "
            f"tergolong "
            f"{metrics['pola_aktivitas'].lower()}."
        )


    if metrics[
        "potensi_keramaian"
    ] in [
        "Tinggi",
        "Sangat Tinggi"
    ]:

        alasan.append(
            "Potensi keramaian di sekitar "
            f"lokasi tergolong "
            f"{metrics['potensi_keramaian'].lower()}."
        )


    if metrics[
        "fasilitas_sekitar"
    ] in [
        "Lengkap",
        "Sangat Lengkap"
    ]:

        alasan.append(
            "Fasilitas sekitar tergolong "
            f"{metrics['fasilitas_sekitar'].lower()}."
        )


    if metrics[
        "aksesibilitas"
    ] in [
        "Baik",
        "Sangat Baik"
    ]:

        alasan.append(
            "Aksesibilitas lokasi tergolong "
            f"{metrics['aksesibilitas'].lower()}."
        )


    # ======================================
    # WARNING KOMPETISI
    # ======================================

    market = lokasi_terbaik[
        "market_context"
    ]


    if market[
        "level_kompetisi"
    ] in [
        "TINGGI",
        "SANGAT TINGGI"
    ]:

        alasan.append(
            "Persaingan usaha tetap perlu "
            "diperhatikan karena terdapat "
            f"{market['jumlah_usaha_sejenis']} "
            "usaha sejenis dalam radius 500 meter."
        )


    return alasan


# ==========================================
# STEP 10C
# COMPARISON ENGINE
# ==========================================

def bandingkan_lokasi(
    hasil_match,
    selected_location_ids
):

    """
    Membandingkan 2 sampai 3 lokasi
    yang berasal dari hasil Top 6 AI Match.
    """


    # ======================================
    # VALIDASI JUMLAH
    # ======================================

    if not (
        2
        <= len(selected_location_ids)
        <= 3
    ):

        raise ValueError(
            "Pilih 2 sampai 3 lokasi "
            "untuk dibandingkan."
        )


    # ======================================
    # TIDAK BOLEH DUPLIKAT
    # ======================================

    if (
        len(set(selected_location_ids))
        != len(selected_location_ids)
    ):

        raise ValueError(
            "Lokasi yang dibandingkan "
            "harus berbeda."
        )


    allowed_ids = set(
        hasil_match[
            "allowed_compare_location_ids"
        ]
    )


    # ======================================
    # HARUS DARI TOP 6
    # ======================================

    invalid_ids = [

        location_id

        for location_id
        in selected_location_ids

        if location_id
        not in allowed_ids
    ]


    if invalid_ids:

        raise ValueError(
            "Lokasi berikut bukan bagian "
            "dari 6 rekomendasi AI: "
            f"{invalid_ids}"
        )


    # ======================================
    # AMBIL DATA LOKASI
    # ======================================

    rekomendasi_map = {

        lokasi["location_id"]:
            lokasi

        for lokasi
        in hasil_match[
            "rekomendasi"
        ]
    }


    lokasi_dipilih = [

        rekomendasi_map[
            location_id
        ]

        for location_id
        in selected_location_ids
    ]


    # ======================================
    # URUTKAN BERDASARKAN RANKING ASLI AI
    # ======================================

    lokasi_dipilih = sorted(

        lokasi_dipilih,

        key=lambda lokasi:
            lokasi["ranking"]
    )


    # ======================================
    # BUAT OUTPUT COMPARE
    # ======================================

    comparison = []


    for lokasi in lokasi_dipilih:

        plus_minus = (
            buat_kelebihan_kekurangan(
                lokasi
            )
        )


        comparison.append({

            "ranking_asli":
                lokasi["ranking"],

            "location_id":
                lokasi["location_id"],

            "nama_lokasi":
                lokasi["nama_lokasi"],

            "kelurahan":
                lokasi["kelurahan"],

            "kecamatan":
                lokasi["kecamatan"],

            "match_score":
                lokasi["match_score"],

            "match_label":
                lokasi["match_label"],

            "pola_aktivitas":
                lokasi[
                    "comparison_metrics"
                ][
                    "pola_aktivitas"
                ],

            "potensi_keramaian":
                lokasi[
                    "comparison_metrics"
                ][
                    "potensi_keramaian"
                ],

            "aksesibilitas":
                lokasi[
                    "comparison_metrics"
                ][
                    "aksesibilitas"
                ],

            "fasilitas_sekitar":
                lokasi[
                    "comparison_metrics"
                ][
                    "fasilitas_sekitar"
                ],

            "kompetitor":
                lokasi[
                    "comparison_metrics"
                ][
                    "kompetitor"
                ],

            "jumlah_usaha_sejenis":
                lokasi[
                    "market_context"
                ][
                    "jumlah_usaha_sejenis"
                ],

            "jarak_kompetitor_terdekat_m":
                lokasi[
                    "market_context"
                ][
                    "jarak_kompetitor_terdekat_m"
                ],

            "kelebihan":
                plus_minus[
                    "kelebihan"
                ],

            "kekurangan":
                plus_minus[
                    "kekurangan"
                ]
        })


    # ======================================
    # PILIH LOKASI TERBAIK
    # ======================================

    lokasi_terbaik = (
        lokasi_dipilih[0]
    )


    lokasi_lain = (
        lokasi_dipilih[1:]
    )


    alasan_ai = (
        buat_alasan_rekomendasi_compare(
            lokasi_terbaik,
            lokasi_lain
        )
    )


    return {

        "jumlah_lokasi_dibandingkan":
            len(
                selected_location_ids
            ),

        "selected_location_ids":
            list(
                selected_location_ids
            ),

        "comparison":
            comparison,

        "rekomendasi_ai": {

            "location_id":
                lokasi_terbaik[
                    "location_id"
                ],

            "nama_lokasi":
                lokasi_terbaik[
                    "nama_lokasi"
                ],

            "match_score":
                lokasi_terbaik[
                    "match_score"
                ],

            "match_label":
                lokasi_terbaik[
                    "match_label"
                ],

            "alasan":
                alasan_ai
        }
    }


# ==========================================
# TEST ENGINE
# ==========================================

if __name__ == "__main__":

    print(
        "✅ Vistara Engine - dataset loaded"
    )

    print(
        "Jumlah lokasi:",
        len(df)
    )

    print(
        "Jumlah fitur:",
        len(df.columns)
    )


    print(
        "\n✅ Validasi dataset berhasil"
    )

    print(
        "Jumlah kolom yang dibutuhkan engine:",
        len(required_columns)
    )


    # ======================================
    # AI MATCH
    # ======================================

    hasil_match = (
        buat_match_result_final(

            jenis_usaha=
                "Makanan & Minuman",

            target_pelanggan=
                "Pelajar / Mahasiswa",

            preferensi=[
                "Dekat sekolah",
                "Area ramai"
            ]
        )
    )


    print(
        "\n✅ STEP 9 - TOP 6"
    )


    for lokasi in hasil_match[
        "rekomendasi"
    ]:

        print(
            f"{lokasi['ranking']}. "
            f"{lokasi['location_id']} | "
            f"{lokasi['match_score']} | "
            f"{lokasi['match_label']}"
        )


    # ======================================
    # COMPARE
    # ======================================

    selected_ids = [
        "LOC_2147",
        "LOC_0247",
        "LOC_2132"
    ]


    hasil_compare = (
        bandingkan_lokasi(
            hasil_match,
            selected_ids
        )
    )


    print(
        "\n✅ STEP 10 - COMPARISON ENGINE"
    )


    for lokasi in hasil_compare[
        "comparison"
    ]:

        print(
            "\n"
            + "=" * 70
        )

        print(
            "Location ID :",
            lokasi[
                "location_id"
            ]
        )

        print(
            "Nama        :",
            lokasi[
                "nama_lokasi"
            ]
        )

        print(
            "Match Score :",
            lokasi[
                "match_score"
            ]
        )

        print(
            "Aktivitas   :",
            lokasi[
                "pola_aktivitas"
            ]
        )

        print(
            "Keramaian   :",
            lokasi[
                "potensi_keramaian"
            ]
        )

        print(
            "Akses       :",
            lokasi[
                "aksesibilitas"
            ]
        )

        print(
            "Fasilitas   :",
            lokasi[
                "fasilitas_sekitar"
            ]
        )

        print(
            "Kompetitor  :",
            lokasi[
                "kompetitor"
            ]
        )

        print(
            "Jumlah      :",
            lokasi[
                "jumlah_usaha_sejenis"
            ]
        )

        print(
            "Jarak       :",
            lokasi[
                "jarak_kompetitor_terdekat_m"
            ]
        )


        print(
            "Kelebihan:"
        )

        for item in lokasi[
            "kelebihan"
        ]:

            print(
                "-",
                item
            )


        print(
            "Kekurangan:"
        )

        for item in lokasi[
            "kekurangan"
        ]:

            print(
                "-",
                item
            )


    # ======================================
    # REKOMENDASI AI
    # ======================================

    terbaik = hasil_compare[
        "rekomendasi_ai"
    ]


    print(
        "\n"
        + "=" * 70
    )

    print(
        "🤖 REKOMENDASI AI"
    )

    print(
        "Location ID :",
        terbaik[
            "location_id"
        ]
    )

    print(
        "Nama        :",
        terbaik[
            "nama_lokasi"
        ]
    )

    print(
        "Match Score :",
        terbaik[
            "match_score"
        ]
    )

    print(
        "Alasan:"
    )


    for alasan in terbaik[
        "alasan"
    ]:

        print(
            "-",
            alasan
        )