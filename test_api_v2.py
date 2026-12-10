import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError


BASE_URL = "http://127.0.0.1:8001"

passed = 0
failed = 0


def request_api(path, payload=None):

    data = None

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    request = Request(
        BASE_URL + path,
        data=data,
        headers={
            "Content-Type": "application/json"
        }
    )

    try:
        with urlopen(request, timeout=30) as response:

            return (
                response.status,
                json.loads(response.read())
            )

    except HTTPError as error:

        return (
            error.code,
            json.loads(error.read())
        )


def check(name, condition):

    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name}")

    else:
        failed += 1
        print(f"[FAIL] {name}")


PROFILES = [
    {
        "jenis_usaha": "Makanan & Minuman",
        "target_pelanggan": "Pelajar / Mahasiswa",
        "preferensi": [
            "Dekat sekolah",
            "Area ramai"
        ]
    },
    {
        "jenis_usaha": "Kesehatan",
        "target_pelanggan": "Usia 65+",
        "preferensi": [
            "Dekat transportasi"
        ]
    },
    {
        "jenis_usaha": "Fashion & Aksesori",
        "target_pelanggan": "Usia 25-44",
        "preferensi": [
            "Area ramai"
        ]
    }
]


print("=" * 60)
print("VISTARA AI V2 - FINAL API TEST")
print("=" * 60)


# ==========================================
# HEALTH CHECK
# ==========================================

status, health = request_api("/health")

check(
    "Health check",
    status == 200
    and health.get("status") == "ok"
)

check(
    "Dataset 2147 lokasi",
    health.get("locations_loaded") == 2147
)

check(
    "Model 4 cluster",
    health.get("n_clusters") == 4
)


# ==========================================
# RECOMMEND & COMPARE
# ==========================================

for profile in PROFILES:

    print("\n" + "-" * 60)
    print(profile["jenis_usaha"])
    print("-" * 60)

    status, result = request_api(
        "/recommend",
        profile
    )

    check("Recommend API", status == 200)

    if status != 200:
        print(result)
        continue

    locations = result["rekomendasi"]

    ids = [
        item["location_id"]
        for item in locations
    ]

    scores = [
        item["match_score"]
        for item in locations
    ]

    check(
        "Jumlah rekomendasi = 6",
        len(locations) == 6
    )

    check(
        "Tidak ada lokasi duplikat",
        len(set(ids)) == 6
    )

    check(
        "Skor dalam rentang 0-10",
        all(0 <= score <= 10 for score in scores)
    )

    check(
        "Ranking sesuai urutan skor",
        scores == sorted(scores, reverse=True)
    )

    check(
        "Allowed compare IDs sesuai",
        result["allowed_compare_location_ids"] == ids
    )

    check(
        "Highlights tersedia",
        all(item.get("highlights") for item in locations)
    )

    for item in locations:

        print(
            f"  {item['ranking']}. "
            f"{item['location_id']} | "
            f"{item['match_score']}"
        )

    if len(ids) != 6:
        continue

    for selected_ids in [
        ids[:2],
        [ids[0], ids[3], ids[5]]
    ]:

        status, comparison = request_api(
            "/compare",
            {
                **profile,
                "selected_location_ids": selected_ids
            }
        )

        check(
            f"Compare {len(selected_ids)} lokasi",
            status == 200
        )

        if status == 200:

            check(
                "Jumlah lokasi Compare sesuai",
                len(comparison["comparison"])
                == len(selected_ids)
            )

            check(
                "Rekomendasi AI sesuai ranking",
                comparison["rekomendasi_ai"]["location_id"]
                == selected_ids[0]
            )

            check(
                "Alasan rekomendasi tersedia",
                bool(comparison["rekomendasi_ai"]["alasan"])
            )


# ==========================================
# INVALID INPUT
# ==========================================

print("\n" + "-" * 60)
print("ERROR HANDLING")
print("-" * 60)

profile = PROFILES[0]

status, result = request_api(
    "/recommend",
    {
        **profile,
        "jenis_usaha": "Kategori Tidak Valid"
    }
)

check(
    "Jenis usaha invalid ditolak",
    status == 400
)

status, result = request_api(
    "/recommend",
    {
        **profile,
        "preferensi": []
    }
)

check(
    "Preferensi kosong ditolak",
    status == 422
)

status, result = request_api(
    "/compare",
    {
        **profile,
        "selected_location_ids": [
            "LOC_2147",
            "LOC_9999"
        ]
    }
)

check(
    "Location ID invalid ditolak",
    status == 400
)

status, result = request_api(
    "/compare",
    {
        **profile,
        "selected_location_ids": [
            "LOC_2147",
            "LOC_2147"
        ]
    }
)

check(
    "Lokasi duplikat ditolak",
    status == 400
)


# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 60)
print("FINAL TEST RESULT")
print("=" * 60)

print("Total test:", passed + failed)
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("STATUS: ALL TESTS PASSED")
else:
    print("STATUS: SOME TESTS FAILED")