"""Vistara V2: weighted scoring + K-Means diversity reranking."""
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import sklearn

from engine import (
    df,
    mapping_input,
    mapping_kategori_usaha,
    FITUR_NEGATIF_JARAK,
    label_level_umum,
    label_akses,
    label_fasilitas,
    level_kompetisi,
    bandingkan_lokasi as compare_original,
    get_match_label_data_driven,
)
from ml_preprocessing import validate_features, SCENARIOS

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "kmeans_A_k4.joblib"
TOP_N = 6
SCORE_TOLERANCE = 0.20
LOCATION_IDS = df["location_id"].astype(str).to_numpy()

# Hanya load model lokal yang dibuat sendiri; joblib bukan format aman
# untuk file model dari pihak yang tidak dipercaya.
package = joblib.load(MODEL_PATH)
model = package["model"]
features = package["features"]
if (
    package["scenario"] != "A"
    or package["n_clusters"] != 4
    or list(features) != list(SCENARIOS["A"])
    or package["total_locations"] != len(df)
    or package["sklearn_version"] != sklearn.__version__
):
    raise RuntimeError("Model K-Means tidak sesuai dengan konfigurasi V2.")

X = validate_features(df, features)
CLUSTER_LABELS = model.predict(X)
if len(np.unique(CLUSTER_LABELS)) != 4:
    raise RuntimeError("Jumlah cluster model tidak sesuai.")

# Normalisasi yang telah diuji di ml_scoring_v2.py.
# Cache dibangun sekali, bukan training ulang saat request.
TIME_FEATURES = {
    "jumlah_aktif_pagi_500m", "jumlah_aktif_siang_500m",
    "jumlah_aktif_sore_500m", "jumlah_aktif_malam_500m",
}
TIME_AVAILABLE = df["flag_waktu_tidak_tersedia"].eq(0).to_numpy()


@lru_cache(maxsize=None)
def normalize_feature(feature):
    values = df[feature].astype(float)
    valid = values.notna()
    if feature in TIME_FEATURES:
        valid = valid & TIME_AVAILABLE
    result = np.full(len(df), np.nan)
    available = values[valid]
    if len(available):
        percentile = (available.rank(method="average") - 0.5) / len(available)
        if feature in FITUR_NEGATIF_JARAK:
            normalized = 1 - percentile
        else:
            normalized = percentile.copy()
            normalized[available == 0] = 0
        result[valid.to_numpy()] = normalized.to_numpy()
    result.setflags(write=False)
    return result


def average_features(features):
    matrix = np.vstack([normalize_feature(f) for f in features])
    count = np.isfinite(matrix).sum(axis=0)
    return np.divide(np.nansum(matrix, axis=0), count,
                     out=np.full(len(df), np.nan), where=count > 0)


def ecosystem_score(usaha):
    values = df[f"usaha_{mapping_kategori_usaha[usaha]}_500m"].astype(float)
    result = np.zeros(len(df))
    positive = values > 0
    available = values[positive]
    if len(available):
        result[positive.to_numpy()] = ((available.rank(method="average") - 0.5)
                                        / len(available)).to_numpy()
    return result


USAHA_CACHE = {}
for usaha, config in mapping_input["jenis_usaha"].items():
    utama = average_features(config["fitur_utama"])
    pendukung = average_features(config["fitur_pendukung"])
    general = np.where(np.isfinite(pendukung), 0.70 * utama + 0.30 * pendukung, utama)
    USAHA_CACHE[usaha] = 0.80 * general + 0.20 * ecosystem_score(usaha)

TARGET_CACHE = {t: average_features(c["fitur"])
                for t, c in mapping_input["target_pelanggan"].items()}
PREF_CACHE = {p: average_features(c["fitur"])
              for p, c in mapping_input["preferensi"].items()}

for cache in (USAHA_CACHE, TARGET_CACHE, PREF_CACHE):
    for values in cache.values():
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise RuntimeError("Terdapat skor komponen tidak valid.")
        values.setflags(write=False)

# Indikator untuk keterangan; bukan bobot tambahan Match Score.
FASILITAS = df[["sekolah_500m", "kampus_500m", "pasar_500m", "faskes_500m",
               "tempat_ibadah_500m"]].sum(axis=1)
FACILITY_SCORE = ((FASILITAS.rank(method="average") - 0.5) / len(df)).to_numpy()
ACCESS_SCORE = average_features(["jumlah_halte_transjakarta_500m",
    "jarak_halte_transjakarta_terdekat_m", "jumlah_transportasi_500m",
    "lebar_jalan_m_imputasi", "parkir_500m"])
TIME_TOTAL = df[sorted(TIME_FEATURES)].sum(axis=1)
ACTIVITY_SCORE = np.full(len(df), np.nan)
available = TIME_TOTAL[TIME_AVAILABLE]
if len(available):
    ACTIVITY_SCORE[TIME_AVAILABLE] = ((available.rank(method="average") - 0.5)
                                      / len(available)).to_numpy()

POSITION = {location_id: pos for pos, location_id in enumerate(LOCATION_IDS)}
PREF_TEXT = {
    "Dekat transportasi": "Kecocokan dengan akses transportasi",
    "Area ramai": "Potensi aktivitas sekitar",
    "Dekat sekolah": "Kecocokan dengan preferensi dekat sekolah",
}


def profile_components(pos, usaha, target, prefs):
    return {"Kecocokan lingkungan usaha": float(USAHA_CACHE[usaha][pos]),
            "Kecocokan target pelanggan": float(TARGET_CACHE[target][pos]),
            **{PREF_TEXT[p]: float(PREF_CACHE[p][pos]) for p in prefs}}


def market_text(level):
    return {
        "SANGAT TINGGI": "Jumlah usaha sejenis tergolong sangat tinggi untuk kategori ini",
        "TINGGI": "Jumlah usaha sejenis tergolong tinggi untuk kategori ini",
        "SEDANG": "Jumlah usaha sejenis tergolong sedang untuk kategori ini",
        "RENDAH": "Jumlah usaha sejenis tergolong rendah untuk kategori ini",
        "TIDAK DITEMUKAN": "Usaha sejenis belum ditemukan dalam data sekitar",
    }[level]


BUSINESS_NAMES = {
    "Makanan & Minuman": "kuliner", "Elektronik & Gadget": "elektronik dan gadget",
    "Fashion & Aksesori": "fashion", "Hobi & Lainnya": "hobi dan rekreasi",
    "Jasa": "jasa", "Kecantikan & Perawatan": "kecantikan dan perawatan",
    "Kesehatan": "kesehatan", "Otomotif": "otomotif",
    "Retail Harian": "retail harian", "Rumah & Perlengkapan": "perlengkapan rumah",
}
AGE_NAMES = {
    "Usia 0-14": "usia 0–14 tahun", "Usia 25-44": "usia 25–44 tahun",
    "Usia 45-64": "usia 45–64 tahun", "Usia 65+": "lansia",
}


def component_text(name, value, usaha, target):
    high = value >= 0.75
    if name == "Kecocokan lingkungan usaha":
        return (f"Indikator lingkungan usaha {BUSINESS_NAMES[usaha]} mendukung" if high else
                f"Dukungan lingkungan usaha {BUSINESS_NAMES[usaha]} {'cukup baik' if value >= 0.50 else 'terbatas'}")
    if name == "Kecocokan target pelanggan":
        if target in AGE_NAMES:
            return f"Proporsi penduduk {AGE_NAMES[target]} relatif {label_level_umum(value).lower()}"
        return ("Indikator pendidikan dan usia muda mendukung" if high else
                "Kesesuaian lingkungan pendidikan dan usia muda cukup baik" if value >= 0.50 else
                "Dukungan lingkungan pendidikan dan usia muda terbatas")
    if name == PREF_TEXT["Dekat sekolah"]:
        return ("Didukung sekolah sekitar" if high else
                "Dukungan sekolah sekitar cukup baik" if value >= 0.50 else
                "Dukungan sekolah sekitar terbatas")
    if name == PREF_TEXT["Dekat transportasi"]:
        return ("Didukung akses transportasi umum" if high else
                "Akses transportasi umum cukup mendukung" if value >= 0.50 else
                "Dukungan transportasi umum terbatas")
    if name == PREF_TEXT["Area ramai"]:
        return f"Potensi keramaian {label_level_umum(value).lower()}"
    if name == "Fasilitas sekitar":
        return f"Fasilitas sekitar {label_fasilitas(value).lower()}"
    if name == "Aksesibilitas":
        return f"Aksesibilitas keseluruhan {label_akses(value).lower()}"
    return f"{name} {label_level_umum(value).lower()}"


def build_summary(pos, usaha, target, prefs):
    idx = df.index[pos]
    market = level_kompetisi(idx, usaha)
    activity = (label_level_umum(ACTIVITY_SCORE[pos]) if TIME_AVAILABLE[pos]
                else "Tidak tersedia")
    metrics = {
        "pola_aktivitas": activity,
        "potensi_keramaian": label_level_umum(PREF_CACHE["Area ramai"][pos]),
        "aksesibilitas": label_akses(ACCESS_SCORE[pos]),
        "fasilitas_sekitar": label_fasilitas(FACILITY_SCORE[pos]),
        "kompetitor": market["level"],
    }
    components = profile_components(pos, usaha, target, prefs)
    ordered = sorted(components.items(), key=lambda pair: -pair[1])
    highlights = [component_text(name, value, usaha, target) for name, value in ordered[:3]]
    if not TIME_AVAILABLE[pos]:
        highlights.append("Data aktivitas berdasarkan waktu belum tersedia")
    elif metrics["aksesibilitas"] == "Terbatas":
        highlights.append("Aksesibilitas terbatas")
    elif metrics["fasilitas_sekitar"] == "Sangat Lengkap":
        highlights.append("Fasilitas sekitar sangat lengkap")
    else:
        highlights.append(f"Aksesibilitas {metrics['aksesibilitas'].lower()}")
    highlights.append(market_text(market["level"]))
    return {"highlights": highlights, "comparison_metrics": metrics,
            "market_context": {"jumlah_usaha_sejenis": market["jumlah_kompetitor"],
                               "level_kompetisi": market["level"],
                               "jarak_kompetitor_terdekat_m": market["jarak_terdekat_m"]}}


def validate_profile(jenis_usaha, target_pelanggan, preferensi):
    if jenis_usaha not in USAHA_CACHE:
        raise ValueError("Jenis usaha tidak tersedia.")
    if target_pelanggan not in TARGET_CACHE:
        raise ValueError("Target pelanggan tidak tersedia.")
    if not preferensi:
        raise ValueError("Pilih minimal 1 preferensi lokasi.")
    invalid = [p for p in preferensi if p not in PREF_CACHE]
    if invalid:
        raise ValueError(f"Preferensi belum didukung engine: {invalid}")


def calculate_scores(jenis_usaha, target_pelanggan, preferensi):
    validate_profile(jenis_usaha, target_pelanggan, preferensi)
    scores = (
        0.30 * USAHA_CACHE[jenis_usaha]
        + 0.30 * TARGET_CACHE[target_pelanggan]
    )
    # Urutan input dipertahankan seperti engine V1 dan eksperimen.
    for pref in preferensi:
        scores += (0.40 / len(preferensi)) * PREF_CACHE[pref]
    return scores * 10


def rank_locations(scores, positions=None):
    if positions is None:
        positions = np.arange(len(df))
    positions = np.asarray(positions, dtype=int)
    order = np.lexsort((LOCATION_IDS[positions], -scores[positions]))
    return positions[order[:TOP_N]]


def diversify_top6(scores, baseline):
    selected = baseline.copy()
    represented = np.unique(CLUSTER_LABELS[baseline])
    alternatives = np.flatnonzero(~np.isin(CLUSTER_LABELS, represented))
    if len(alternatives) == 0:
        return selected

    alternative = rank_locations(scores, alternatives)[0]
    for i in range(len(selected) - 1, 0, -1):
        current = selected[i]
        count = np.count_nonzero(
            CLUSTER_LABELS[selected] == CLUSTER_LABELS[current]
        )
        if count < 2:
            continue
        if scores[current] - scores[alternative] <= SCORE_TOLERANCE:
            selected[i] = alternative
            break
    return rank_locations(scores, selected)


# ==========================================
# CONTEXTUAL EXPLANATION (bukan bobot skor)
# ==========================================
# Perbedaan dibanding median lokasi pembanding. Ambang ini heuristik
# untuk mencegah perbedaan kecil ditampilkan sebagai keunggulan.
# Jumlah fasilitas/aktivitas adalah data terpetakan, bukan jumlah pengunjung.
# Satu tema per poin. Pembeda hanya berasal dari indikator yang relevan
# dengan profil, dan dibandingkan dengan median lokasi pembanding.
# Ambang di bawah adalah heuristik, bukan batas kelayakan bisnis.
# feature: (tema, positif relatif, negatif relatif, batas selisih, arah)
SIGNAL_SPECS = {
    "jumlah_kuliner_500m": ("kuliner", "Titik kuliner terpetakan lebih banyak", "Titik kuliner terpetakan lebih sedikit", 2, 1),
    "jumlah_perdagangan_500m": ("perdagangan", "Kegiatan perdagangan terpetakan lebih banyak", "Kegiatan perdagangan terpetakan lebih sedikit", 2, 1),
    "jumlah_kesehatan_500m": ("kesehatan", "Layanan kesehatan terpetakan lebih banyak", "Layanan kesehatan terpetakan lebih sedikit", 1, 1),
    "faskes_500m": ("kesehatan", "Fasilitas kesehatan sekitar lebih banyak", "Fasilitas kesehatan sekitar lebih sedikit", 1, 1),
    "jumlah_rekreasi_500m": ("rekreasi", "Fasilitas rekreasi sekitar lebih banyak", "Fasilitas rekreasi sekitar lebih sedikit", 2, 1),
    "pasar_500m": ("pasar", "Pasar sekitar lebih banyak", "Pasar sekitar lebih sedikit", 1, 1),
    "sekolah_500m": ("pendidikan", "Sekolah sekitar lebih banyak", "Sekolah sekitar lebih sedikit", 2, 1),
    "kampus_500m": ("pendidikan", "Kampus sekitar lebih banyak", "Kampus sekitar lebih sedikit", 1, 1),
    "parkir_500m": ("parkir", "Titik parkir terdata lebih banyak", "Titik parkir terdata lebih sedikit", 2, 1),
    "lebar_jalan_m_imputasi": ("jalan", "Estimasi lebar jalan lebih besar", "Estimasi lebar jalan lebih kecil", 1, 1),
    "jarak_jalan_terdekat_m": ("jalan", "Lebih dekat ke jalan terpetakan", "Lebih jauh dari jalan terpetakan", 15, -1),
    "jumlah_halte_transjakarta_500m": ("transportasi", "Halte TransJakarta sekitar lebih banyak", "Halte TransJakarta sekitar lebih sedikit", 1, 1),
    "jumlah_transportasi_500m": ("transportasi", "Titik transportasi terpetakan lebih banyak", "Titik transportasi terpetakan lebih sedikit", 2, 1),
    "jarak_halte_transjakarta_terdekat_m": ("transportasi", "Lebih dekat ke halte TransJakarta", "Lebih jauh dari halte TransJakarta", 100, -1),
    "total_aktivitas_500m": ("keramaian", "Aktivitas sekitar terpetakan lebih banyak", "Aktivitas sekitar terpetakan lebih sedikit", 10, 1),
}
for feature, name in [("proporsi_usia_0_14", "usia 0–14 tahun"),
                      ("proporsi_usia_15_24", "usia 15–24 tahun"),
                      ("proporsi_usia_25_44", "usia 25–44 tahun"),
                      ("proporsi_usia_45_64", "usia 45–64 tahun"),
                      ("proporsi_usia_65_plus", "lansia")]:
    SIGNAL_SPECS[feature] = ("demografi", f"Proporsi penduduk {name} lebih tinggi", f"Proporsi penduduk {name} lebih rendah", 0.01, 1)

CONTEXT_VALUES = {f: df[f].to_numpy(dtype=float) for f in SIGNAL_SPECS}


def contextual_signals(pos, peers, usaha, target, prefs):
    peers = [int(p) for p in peers if int(p) != pos]
    if not peers:
        return [], []
    main = set(mapping_input["jenis_usaha"][usaha]["fitur_utama"])
    support = set(mapping_input["jenis_usaha"][usaha]["fitur_pendukung"])
    relevant = main | support | set(mapping_input["target_pelanggan"][target]["fitur"])
    # Area ramai adalah preferensi umum: gunakan indikator agregat,
    # jangan tiba-tiba menonjolkan kuliner untuk profil fashion.
    for pref in prefs:
        if pref == "Area ramai":
            relevant.add("total_aktivitas_500m")
        else:
            relevant.update(mapping_input["preferensi"][pref]["fitur"])
    candidates = []
    for f in sorted(relevant & SIGNAL_SPECS.keys()):
        group, positive, negative, min_gap, direction = SIGNAL_SPECS[f]
        own = CONTEXT_VALUES[f][pos]
        other = CONTEXT_VALUES[f][peers]
        other = other[np.isfinite(other)]
        if not len(other) or not np.isfinite(own):
            continue
        median = float(np.median(other))
        gap = float((own - median) * direction)
        relative = 0.15 if group == "demografi" else 0.25
        if abs(gap) < max(min_gap, relative * abs(median)):
            continue
        priority = min(abs(gap) / max(abs(median), min_gap), 2.0) + (0.5 if f in main else 0)
        text = positive if gap > 0 else negative
        if text.startswith("Lebih "):
            text = text.replace("Lebih ", "Relatif lebih ", 1)
        else:
            text = text.replace(" lebih ", " relatif lebih ", 1)
        candidates.append((priority, group, gap > 0, text))
    # Tidak mengeluarkan dua klaim bertentangan dari satu tema.
    used = set()
    positives, negatives = [], []
    for _, group, positive, text in sorted(candidates, key=lambda item: -item[0]):
        if group not in used:
            (positives if positive else negatives).append((group, text))
            used.add(group)
    return positives, negatives


def profile_signals(pos, usaha, target, prefs):
    """Fallback absolut yang relevan jika perbedaan antarlokasi kecil."""
    main = mapping_input["jenis_usaha"][usaha]["fitur_utama"]
    items = []
    # Gunakan indikator utama yang memang memiliki nilai tinggi.
    for f in sorted(main, key=lambda f: -normalize_feature(f)[pos]):
        if f not in SIGNAL_SPECS or normalize_feature(f)[pos] < 0.75:
            continue
        group = SIGNAL_SPECS[f][0]
        descriptions = {
            "kuliner": "Aktivitas kuliner sekitar tergolong tinggi",
            "perdagangan": "Lingkungan perdagangan mendukung",
            "kesehatan": "Didukung fasilitas atau layanan kesehatan sekitar",
            "rekreasi": "Didukung fasilitas rekreasi sekitar",
            "pasar": "Didukung pasar sekitar",
            "parkir": "Ketersediaan titik parkir terdata relatif tinggi",
            "jalan": "Indikator akses jalan mendukung usaha otomotif",
        }
        if group in descriptions:
            items.append((group, descriptions[group]))
    if TARGET_CACHE[target][pos] >= 0.75:
        group = "demografi" if target in AGE_NAMES else "pendidikan"
        items.append((group, component_text("Kecocokan target pelanggan", TARGET_CACHE[target][pos], usaha, target)))
    for p in prefs:
        if PREF_CACHE[p][pos] >= 0.75:
            group = {"Dekat sekolah": "pendidikan", "Dekat transportasi": "transportasi", "Area ramai": "keramaian"}[p]
            items.append((group, component_text(PREF_TEXT[p], PREF_CACHE[p][pos], usaha, target)))
    return items


def take_signals(items, limit, used=None):
    used = set() if used is None else set(used)
    result = []
    for group, text in items:
        if group not in used:
            result.append((group, text))
            used.add(group)
            if len(result) >= limit:
                break
    return result


def contextual_highlights(pos, peers, usaha, target, prefs, summary):
    positives, negatives = contextual_signals(pos, peers, usaha, target, prefs)
    fallback = profile_signals(pos, usaha, target, prefs)
    # Keunggulan relatif dahulu; alasan absolut sebagai pelengkap.
    # Jika tema relatif lebih lemah, jangan menyebutnya keunggulan di sini.
    neg_groups = {g for g, _ in negatives}
    chosen = take_signals(positives + [(g,t) for g,t in fallback if g not in neg_groups], 3)
    result = [text for _,text in chosen]
    used = {g for g,_ in chosen}
    if not TIME_AVAILABLE[pos]:
        result.append("Data aktivitas berdasarkan waktu belum tersedia")
    elif negatives:
        result.extend(t for _, t in take_signals(negatives, 1, used))
    else:
        result.append(f"Aksesibilitas keseluruhan {summary['comparison_metrics']['aksesibilitas'].lower()}")
    result.append(market_text(summary["market_context"]["level_kompetisi"]))
    return result[:5]


def buat_match_result_final(jenis_usaha, target_pelanggan, preferensi):
    """Kontrak output internal sama dengan engine V1 untuk Compare."""
    scores = calculate_scores(jenis_usaha, target_pelanggan, preferensi)
    baseline = rank_locations(scores)
    selected = diversify_top6(scores, baseline)

    # Threshold tetap dihitung dari SEMUA lokasi, bukan hanya 6 hasil.
    series = pd.Series(scores)
    threshold = {
        "q50": float(series.quantile(0.50)),
        "q75": float(series.quantile(0.75)),
        "q95": float(series.quantile(0.95)),
    }

    rekomendasi = []
    for ranking, pos in enumerate(selected, start=1):
        row = df.iloc[int(pos)]
        idx = df.index[int(pos)]
        raw = float(scores[pos])
        ringkasan = build_summary(int(pos), jenis_usaha, target_pelanggan, preferensi)
        rekomendasi.append({
            "ranking": ranking,
            "location_id": str(row["location_id"]),
            "nama_lokasi": str(row["nama_lokasi"]),
            "kelurahan": str(row["kelurahan"]),
            "kecamatan": str(row["kecamatan"]),
            "kota": str(row["kota"]),
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "match_score": round(raw, 2),
            "score_raw": raw,
            "match_label": get_match_label_data_driven(raw, threshold),
            "highlights": contextual_highlights(int(pos), selected, jenis_usaha, target_pelanggan, preferensi, ringkasan),
            "comparison_metrics": ringkasan["comparison_metrics"],
            "market_context": ringkasan["market_context"],
        })

    return {
        "input": {
            "jenis_usaha": jenis_usaha,
            "target_pelanggan": target_pelanggan,
            "preferensi": list(preferensi),
        },
        "threshold_label": {k: round(v, 2) for k, v in threshold.items()},
        "rekomendasi": rekomendasi,
        "allowed_compare_location_ids": [r["location_id"] for r in rekomendasi],
    }


def comparison_components(pos, usaha, target, prefs):
    return {**profile_components(pos, usaha, target, prefs),
            "Fasilitas sekitar": float(FACILITY_SCORE[pos]),
            "Aksesibilitas": float(ACCESS_SCORE[pos])}


RELATIVE_TEXT = {
    "Kecocokan lingkungan usaha": ("Lingkungan lebih mendukung jenis usaha", "Dukungan lingkungan usaha relatif lebih rendah"),
    "Kecocokan target pelanggan": ("Lebih sesuai dengan target pelanggan", "Kesesuaian target pelanggan relatif lebih rendah"),
    PREF_TEXT["Dekat sekolah"]: ("Dukungan sekolah sekitar lebih baik", "Dukungan sekolah sekitar relatif lebih rendah"),
    PREF_TEXT["Dekat transportasi"]: ("Dukungan transportasi lebih baik", "Dukungan transportasi relatif lebih rendah"),
    PREF_TEXT["Area ramai"]: ("Potensi keramaian lebih tinggi", "Potensi keramaian relatif lebih rendah"),
    "Fasilitas sekitar": ("Fasilitas sekitar lebih lengkap", "Fasilitas sekitar relatif kurang lengkap"),
    "Aksesibilitas": ("Aksesibilitas relatif lebih baik", "Aksesibilitas relatif lebih terbatas"),
}


def bandingkan_lokasi(hasil_match, selected_location_ids):
    # Kontrak API dan validasi ID tetap sama dengan versi sebelumnya.
    result = compare_original(hasil_match, selected_location_ids)
    profile = hasil_match["input"]
    usaha, target, prefs = (profile["jenis_usaha"], profile["target_pelanggan"], profile["preferensi"])
    locations = {r["location_id"]: r for r in hasil_match["rekomendasi"]}
    facility_levels = {"Terbatas": 0, "Cukup Lengkap": 1, "Lengkap": 2, "Sangat Lengkap": 3}
    for row in result["comparison"]:
        loc_id = row["location_id"]
        loc = locations[loc_id]
        pos = POSITION[loc_id]
        other_ids = [i for i in selected_location_ids if i != loc_id]
        peer_positions = [POSITION[i] for i in other_ids]
        positives, negatives = contextual_signals(pos, peer_positions, usaha, target, prefs)
        market = loc["market_context"]
        count = market["jumlah_usaha_sejenis"]
        other_counts = [locations[i]["market_context"]["jumlah_usaha_sejenis"] for i in other_ids]
        relative_market = min(other_counts) - count >= 1 and count <= 0.75 * min(other_counts)
        if relative_market:
            positives.insert(0, ("kompetisi", "Usaha sejenis terdata lebih sedikit dibanding pilihan lain"))
        facility = facility_levels[loc["comparison_metrics"]["fasilitas_sekitar"]]
        if facility > max(facility_levels[locations[i]["comparison_metrics"]["fasilitas_sekitar"]] for i in other_ids):
            positives.insert(0, ("fasilitas", "Fasilitas sekitar lebih lengkap"))
        blocked = {g for g, _ in negatives}
        fallback = [(g,t) for g,t in profile_signals(pos, usaha, target, prefs) if g not in blocked]
        chosen = take_signals(positives + fallback, 2)
        row["kelebihan"] = [t for _,t in chosen] or ["Belum ada keunggulan menonjol pada indikator terdata"]
        critical = []
        if not TIME_AVAILABLE[pos]:
            critical.append(("data_waktu", "Data aktivitas berdasarkan waktu belum tersedia"))
        if loc["comparison_metrics"]["aksesibilitas"] == "Terbatas":
            critical.append(("akses", "Aksesibilitas keseluruhan terbatas"))
        if market["level_kompetisi"] in ("TINGGI", "SANGAT TINGGI"):
            critical.append(("kompetisi", market_text(market["level_kompetisi"])))
        # Jika relatif sedikit tetapi tetap tinggi secara kategori, jelaskan
        # kedua fakta di satu poin, bukan dua poin yang tampak bertentangan.
        if any(g == "kompetisi" for g,_ in chosen) and market["level_kompetisi"] in ("TINGGI", "SANGAT TINGGI"):
            row["kelebihan"] = [t + ", meski relatif tinggi untuk kategorinya" if g == "kompetisi" else t for g,t in chosen]
            critical = [(g,t) for g,t in critical if g != "kompetisi"]
        row["kekurangan"] = [t for _,t in take_signals(critical + negatives, 3)] or ["Belum ada keterbatasan menonjol pada indikator terdata"]

    winner_id = result["rekomendasi_ai"]["location_id"]
    winner = locations[winner_id]
    runner = max(locations[i]["score_raw"] for i in selected_location_ids if i != winner_id)
    gap = winner["score_raw"] - runner
    if gap <= 1e-10:
        reason = "Skor kecocokan setara dengan alternatif terdekat"
    elif gap <= 0.50:
        reason = "Skor kecocokan tertinggi, namun alternatif terdekat hampir setara"
    else:
        reason = "Skor kecocokan tertinggi untuk profil usaha pilihan"
    reasons = [reason]
    # Jelaskan komponen yang benar-benar memberi selisih skor terhadap runner-up.
    pos = POSITION[winner_id]
    runner_id = max((i for i in selected_location_ids if i != winner_id),
                    key=lambda i: locations[i]["score_raw"])
    own = profile_components(pos, usaha, target, prefs)
    other = profile_components(POSITION[runner_id], usaha, target, prefs)
    weights = {"Kecocokan lingkungan usaha": 0.30, "Kecocokan target pelanggan": 0.30,
               **{PREF_TEXT[p]: 0.40 * prefs.count(p) / len(prefs) for p in prefs}}
    # Ambang kontribusi 0.05 poin pada skala 0-10; bukan signifikansi statistik.
    advantages = sorted(((name, 10 * weights[name] * (value - other[name]))
                         for name, value in own.items()), key=lambda item: -item[1])
    for name, delta in advantages[:2]:
        if delta < 0.05:
            continue
        if name == "Kecocokan lingkungan usaha":
            reasons.append(f"Indikator lingkungan usaha {BUSINESS_NAMES[usaha]} lebih mendukung")
        elif name == "Kecocokan target pelanggan" and target in AGE_NAMES:
            reasons.append(f"Proporsi penduduk {AGE_NAMES[target]} lebih tinggi")
        else:
            reasons.append(RELATIVE_TEXT[name][0])
    if len(reasons) == 1:
        reasons.append("Komponen kecocokan relatif berdekatan dengan alternatif terdekat")
    if winner["market_context"]["level_kompetisi"] in ("TINGGI", "SANGAT TINGGI"):
        reasons.append("Jumlah usaha sejenis relatif tinggi untuk kategorinya; persaingan aktual perlu ditinjau")
    if not TIME_AVAILABLE[pos]:
        reasons.append("Data aktivitas berdasarkan waktu belum tersedia")
    result["rekomendasi_ai"]["alasan"] = reasons
    return result
