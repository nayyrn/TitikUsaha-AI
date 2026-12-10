from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from engine import (
    df,
    mapping_input,
)
from hybrid_engine import buat_match_result_final, bandingkan_lokasi, SCORE_TOLERANCE
import logging

logger = logging.getLogger(__name__)

# ==========================================
# FASTAPI APP
# ==========================================
app = FastAPI(
    title="Vistara Recommendation API",
    description=(
        "Backend API untuk Vistara Location "
        "Recommendation Engine V2 (K-Means + weighted scoring)."
    ),
    version="2.0.0",
)
# ==========================================
# CORS
#
# Origin React/Vite development.
#
# Nanti saat frontend production sudah punya
# domain final, domain tersebut ditambahkan
# ke daftar ini.
# ==========================================
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=[
        "GET",
        "POST",
        "OPTIONS",
    ],
    allow_headers=[
        "Content-Type",
        "Authorization",
    ],
)
# ==========================================
# REQUEST SCHEMA - RECOMMEND
# ==========================================
class RecommendRequest(BaseModel):
    jenis_usaha: str = Field(
        ...,
        examples=[
            "Makanan & Minuman"
        ],
    )
    target_pelanggan: str = Field(
        ...,
        examples=[
            "Pelajar / Mahasiswa"
        ],
    )
    preferensi: list[str] = Field(
        ...,
        min_length=1,
        examples=[
            [
                "Dekat sekolah",
                "Area ramai",
            ]
        ],
    )
# ==========================================
# REQUEST SCHEMA - COMPARE
# ==========================================
class CompareRequest(BaseModel):
    jenis_usaha: str = Field(
        ...,
        examples=[
            "Makanan & Minuman"
        ],
    )
    target_pelanggan: str = Field(
        ...,
        examples=[
            "Pelajar / Mahasiswa"
        ],
    )
    preferensi: list[str] = Field(
        ...,
        min_length=1,
        examples=[
            [
                "Dekat sekolah",
                "Area ramai",
            ]
        ],
    )
    selected_location_ids: list[str] = Field(
        ...,
        min_length=2,
        max_length=3,
        examples=[
            [
                "LOC_2147",
                "LOC_0247",
                "LOC_2132",
            ]
        ],
    )
# ==========================================
# VALIDASI INPUT AI MATCH
# ==========================================
def validasi_input_ai(
    jenis_usaha,
    target_pelanggan,
    preferensi,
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
        if pilihan not in mapping_input[
            "preferensi"
        ]
    ]
    if preferensi_invalid:
        raise ValueError(
            "Preferensi belum didukung engine: "
            f"{preferensi_invalid}"
        )
# ==========================================
# ROOT
# ==========================================
@app.get("/")
def root():
    return {
        "service":
            "Vistara Recommendation API",
        "status":
            "running",
        "docs":
            "/docs",
        "version":
            "2.0.0",
    }
# ==========================================
# HEALTH CHECK
# ==========================================
@app.get("/health")
def health_check():
    return {
        "status":
            "ok",
        "service":
            "Vistara Recommendation API",
        "engine":
            "Vistara Hybrid Recommendation Engine V2",
        "algorithm": "K-Means + Weighted Scoring",
        "n_clusters": 4,
        "score_tolerance": SCORE_TOLERANCE,
        "locations_loaded":
            int(
                len(df)
            ),
    }
# ==========================================
# RECOMMENDATION
# ==========================================
@app.post("/recommend")
def recommend(
    request: RecommendRequest
):
    try:
        # ==================================
        # VALIDASI SEBELUM ENGINE
        # ==================================
        validasi_input_ai(
            jenis_usaha=
                request.jenis_usaha,
            target_pelanggan=
                request.target_pelanggan,
            preferensi=
                request.preferensi,
        )
        # ==================================
        # JALANKAN ENGINE
        # ==================================
        hasil_internal = (
            buat_match_result_final(
                jenis_usaha=
                    request.jenis_usaha,
                target_pelanggan=
                    request.target_pelanggan,
                preferensi=
                    request.preferensi,
            )
        )
        # ==================================
        # OUTPUT FRONTEND
        #
        # score_raw dan threshold internal
        # tidak dikirim.
        # ==================================
        rekomendasi_frontend = []
        for lokasi in hasil_internal[
            "rekomendasi"
        ]:
            rekomendasi_frontend.append({
                "ranking":
                    lokasi[
                        "ranking"
                    ],
                "location_id":
                    lokasi[
                        "location_id"
                    ],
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
                    lokasi[
                        "kota"
                    ],
                "latitude":
                    lokasi[
                        "latitude"
                    ],
                "longitude":
                    lokasi[
                        "longitude"
                    ],
                "match_score":
                    lokasi[
                        "match_score"
                    ],
                "match_label":
                    lokasi[
                        "match_label"
                    ],
                "highlights":
                    lokasi[
                        "highlights"
                    ],
                "comparison_metrics":
                    lokasi[
                        "comparison_metrics"
                    ],
                "market_context":
                    lokasi[
                        "market_context"
                    ],
            })
        return {
            "status":
                "success",
            "input": {
                "jenis_usaha":
                    request.jenis_usaha,
                "target_pelanggan":
                    request.target_pelanggan,
                "preferensi":
                    request.preferensi,
            },
            "total_rekomendasi":
                len(
                    rekomendasi_frontend
                ),
            "rekomendasi":
                rekomendasi_frontend,
            "allowed_compare_location_ids":
                hasil_internal[
                    "allowed_compare_location_ids"
                ],
        }
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(
                error
            ),
        )
    except Exception:
        logger.exception("Vistara API internal error")
        raise HTTPException(
            status_code=500,
            detail=(
                "Terjadi kesalahan pada "
                "Vistara Recommendation Engine."
            ),
        )
# ==========================================
# COMPARE
# ==========================================
@app.post("/compare")
def compare(
    request: CompareRequest
):
    try:
        # ==================================
        # VALIDASI INPUT
        # ==================================
        validasi_input_ai(
            jenis_usaha=
                request.jenis_usaha,
            target_pelanggan=
                request.target_pelanggan,
            preferensi=
                request.preferensi,
        )
        # ==================================
        # HITUNG ULANG TOP 6 DI BACKEND
        # ==================================
        hasil_match = (
            buat_match_result_final(
                jenis_usaha=
                    request.jenis_usaha,
                target_pelanggan=
                    request.target_pelanggan,
                preferensi=
                    request.preferensi,
            )
        )
        # ==================================
        # COMPARE
        #
        # Engine memvalidasi:
        # - 2 sampai 3 lokasi
        # - tidak duplikat
        # - harus berasal dari Top 6
        # ==================================
        hasil_compare = (
            bandingkan_lokasi(
                hasil_match=
                    hasil_match,
                selected_location_ids=
                    request.selected_location_ids,
            )
        )
        return {
            "status":
                "success",
            "input": {
                "jenis_usaha":
                    request.jenis_usaha,
                "target_pelanggan":
                    request.target_pelanggan,
                "preferensi":
                    request.preferensi,
            },
            "jumlah_lokasi_dibandingkan":
                hasil_compare[
                    "jumlah_lokasi_dibandingkan"
                ],
            "selected_location_ids":
                hasil_compare[
                    "selected_location_ids"
                ],
            "comparison":
                hasil_compare[
                    "comparison"
                ],
            "rekomendasi_ai":
                hasil_compare[
                    "rekomendasi_ai"
                ],
        }
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(
                error
            ),
        )
    except Exception:
        logger.exception("Vistara API internal error")
        raise HTTPException(
            status_code=500,
            detail=(
                "Terjadi kesalahan pada "
                "Vistara Comparison Engine."
            ),
        )
