import pandas as pd

from engine import df


scores = pd.read_excel(
    "exports/DATA_EXPLORE_SCORE_WEB_FINAL.xlsx",
    sheet_name="EXPLORE_SCORE"
)

data = df[
    ["location_id", "kota"]
].merge(
    scores,
    on="location_id",
    validate="one_to_one"
)


def filter_locations(categories=None, wilayah=None):

    result = data.copy()

    if wilayah:
        result = result[result["kota"] == wilayah]

    if not categories:

        return result.sort_values(
            "location_id"
        ).reset_index(drop=True)

    columns = [
        f"score_{category}"
        for category in categories
    ]

    result["display_score"] = result[columns].max(axis=1)

    result["display_category"] = (
        result[columns]
        .idxmax(axis=1)
        .str.removeprefix("score_")
    )

    result["display_label"] = [
        row[f"label_{row['display_category']}"]
        for _, row in result.iterrows()
    ]

    return result.sort_values(
        ["display_score", "location_id"],
        ascending=[False, True]
    ).reset_index(drop=True)


tests = [
    ("Semua", [], None, 2147),
    ("Jakarta Pusat", [], "JAKARTA PUSAT", 547),
    ("Jakarta Selatan", [], "JAKARTA SELATAN", 1600),
    ("Kuliner", ["kuliner_minuman"], None, 2147),
    (
        "Kuliner + Fashion",
        ["kuliner_minuman", "fashion_aksesori"],
        None,
        2147
    ),
    (
        "Kuliner + Fashion + Jakarta Pusat",
        ["kuliner_minuman", "fashion_aksesori"],
        "JAKARTA PUSAT",
        547
    )
]


print("=" * 60)
print("VISTARA - EXPLORE FILTER TEST")
print("=" * 60)


for name, categories, wilayah, expected in tests:

    result = filter_locations(categories, wilayah)

    assert len(result) == expected
    assert result["location_id"].is_unique

    if wilayah:
        assert result["kota"].eq(wilayah).all()

    print("\n" + "-" * 60)
    print("FILTER:", name)
    print("Total lokasi:", len(result))
    print("Total halaman:", (len(result) + 3) // 4)

    columns = [
        "location_id",
        "nama_lokasi",
        "kota"
    ]

    if categories:

        assert result["display_score"].between(0, 10).all()

        assert result["display_score"].is_monotonic_decreasing

        columns += [
            "display_score",
            "display_category",
            "display_label"
        ]

    else:

        assert "display_score" not in result.columns

    print("\nHALAMAN 1:")
    print(result.iloc[:4][columns].to_string(index=False))

    print("\nHALAMAN 2:")
    print(result.iloc[4:8][columns].to_string(index=False))

    assert set(
        result.iloc[:4]["location_id"]
    ).isdisjoint(
        result.iloc[4:8]["location_id"]
    )

    print("\nSTATUS: PASS")


print("\n" + "=" * 60)
print("STATUS: ALL EXPLORE FILTER TESTS PASSED")
print("=" * 60)