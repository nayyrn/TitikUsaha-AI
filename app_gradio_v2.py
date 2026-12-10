"""Local Vistara V2 demo. Run FastAPI on port 8001 first."""
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import html

import gradio as gr
import pandas as pd

BASE = Path(__file__).resolve().parent
API = "http://127.0.0.1:8001"
CATEGORIES = {
    "Makanan & Minuman": "kuliner_minuman",
    "Jasa": "jasa",
    "Fashion & Aksesori": "fashion_aksesori",
    "Kesehatan": "kesehatan",
    "Elektronik & Gadget": "elektronik_gadget",
    "Hobi & Lainnya": "hobi_lainnya",
    "Kecantikan & Perawatan": "kecantikan_perawatan",
    "Otomotif": "otomotif",
    "Retail Harian": "retail_harian",
    "Rumah & Perlengkapan": "rumah_perlengkapan",
}
EXPLORE_CHOICES = [("Kuliner" if k == "Makanan & Minuman" else "Fashion" if k == "Fashion & Aksesori" else k, v) for k, v in CATEGORIES.items()]
CATEGORY_NAMES = {v: k for k, v in EXPLORE_CHOICES}
TARGETS = ["Pelajar / Mahasiswa", "Usia 0-14", "Usia 25-44", "Usia 45-64", "Usia 65+"]
PREFERENCES = ["Dekat transportasi", "Area ramai", "Dekat sekolah"]
REGIONS = ["Semua wilayah", "JAKARTA PUSAT", "JAKARTA SELATAN"]
PAGE_SIZE = 4


def load_explore():
    scores = pd.read_excel(BASE / "exports" / "DATA_EXPLORE_SCORE_WEB_FINAL.xlsx", sheet_name="EXPLORE_SCORE")
    region = pd.read_excel(BASE / "data" / "MASTER_DATA_ML_VISTARA_FINAL_NAMA_LOKASI.xlsx", sheet_name="DATA_FINAL", usecols=["location_id", "kota", "kecamatan", "kelurahan"])
    data = region.merge(scores, on="location_id", how="outer", validate="one_to_one", indicator=True)
    required = [f"{prefix}_{cat}" for cat in CATEGORIES.values() for prefix in ("score", "label")]
    if len(data) != 2147 or not data["_merge"].eq("both").all() or data[required].isna().any().any():
        raise ValueError("Dataset Explore tidak lengkap atau ID tidak sesuai.")
    return data.drop(columns="_merge")


def call_api(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(API + path, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=60) as res:
            return json.loads(res.read())
    except HTTPError as exc:
        try:
            detail = json.loads(exc.read()).get("detail", str(exc))
        except (ValueError, AttributeError):
            detail = str(exc)
        raise gr.Error(f"API {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise gr.Error("Backend V2 tidak dapat dihubungi. Pastikan FastAPI berjalan di port 8001.") from exc


def md(value):
    return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ")


def bullets(values):
    return "\n".join(f"- {md(value)}" for value in values) or "- Tidak ada keterangan tambahan."


def health_text():
    try:
        result = call_api("/health")
        return f"**Backend:** {md(result.get('engine', '-'))} · {md(result.get('locations_loaded', '-'))} lokasi · {md(result.get('n_clusters', '-'))} cluster"
    except gr.Error:
        return "**Backend belum terhubung.** Jalankan FastAPI V2 di port 8001."


def recommend(usaha, target, prefs):
    if not prefs:
        raise gr.Error("Pilih minimal satu preferensi lokasi.")
    profile = {"jenis_usaha": usaha, "target_pelanggan": target, "preferensi": prefs}
    result = call_api("/recommend", profile)
    items = result["rekomendasi"]
    sections = []
    choices = []
    for item in items:
        sections.append(f"### {item['ranking']}. {md(item['nama_lokasi'])}\n"
                        f"{md(item['kota'])} · `{md(item['location_id'])}`\n\n"
                        f"**Match Score: {item['match_score']:.2f}/10 · {md(item['match_label'])}**\n\n"
                        + bullets(item["highlights"]))
        choices.append((f"{item['ranking']}. {item['nama_lokasi']} ({item['match_score']:.2f})", item["location_id"]))
    state = {"profile": profile, "ids": result["allowed_compare_location_ids"]}
    summary = f"**Profil aktif:** {md(usaha)} · {md(target)} · {md(', '.join(prefs))}"
    return "\n\n---\n\n".join(sections), state, gr.Dropdown(choices=choices, value=[], multiselect=True, max_choices=3, interactive=True), summary, "Pilih 2–3 lokasi untuk dibandingkan."


def compare(ids, state):
    if not state:
        raise gr.Error("Jalankan AI Match terlebih dahulu.")
    if not ids or not 2 <= len(ids) <= 3 or len(set(ids)) != len(ids) or not set(ids).issubset(state["ids"]):
        raise gr.Error("Pilih 2–3 lokasi berbeda dari rekomendasi terakhir.")
    response = call_api("/compare", {**state["profile"], "selected_location_ids": ids})
    items = response["comparison"]
    winner = response["rekomendasi_ai"]
    sections = [f"## Rekomendasi AI: {md(winner['nama_lokasi'])}\n\n**{winner['match_score']:.2f}/10 · {md(winner['match_label'])}**\n\n" + bullets(winner["alasan"])]
    table = ["| Indikator | " + " | ".join(md(i["nama_lokasi"]) for i in items) + " |", "|---|" + "---|" * len(items)]
    for key, label in [("match_score", "Match Score"), ("pola_aktivitas", "Pola aktivitas"), ("potensi_keramaian", "Potensi keramaian"), ("aksesibilitas", "Aksesibilitas"), ("fasilitas_sekitar", "Fasilitas sekitar"), ("kompetitor", "Kompetitor")]:
        table.append(f"| {label} | " + " | ".join(md(i[key]) for i in items) + " |")
    sections.append("\n".join(table))
    for i in items:
        sections.append(f"### {md(i['nama_lokasi'])}\n\n**Kelebihan**\n\n{bullets(i['kelebihan'])}\n\n**Kekurangan**\n\n{bullets(i['kekurangan'])}")
    return "\n\n---\n\n".join(sections)


def filter_explore(data, categories, region, query):
    result = data.copy()
    if region != "Semua wilayah":
        result = result[result["kota"].eq(region)].copy()
    if query and query.strip():
        found = pd.Series(False, index=result.index)
        for col in ["nama_lokasi", "kota", "kecamatan", "kelurahan", "location_id"]:
            found |= result[col].astype(str).str.contains(query.strip(), case=False, regex=False, na=False)
        result = result[found].copy()
    categories = [cat for cat in CATEGORIES.values() if cat in (categories or [])]
    if categories:
        cols = [f"score_{cat}" for cat in categories]
        result["display_score"] = result[cols].max(axis=1)
        result["display_category"] = result[cols].idxmax(axis=1).str.removeprefix("score_") if len(result) else pd.Series(dtype=str, index=result.index)
        result["display_label"] = [row[f"label_{row['display_category']}"] for _, row in result.iterrows()]
        result = result.sort_values(["display_score", "location_id"], ascending=[False, True])
    else:
        result = result.sort_values("location_id")
    return result.to_dict("records")


def render_page(rows, page):
    total = len(rows)
    pages = max(1, math.ceil(total / PAGE_SIZE))
    page = max(0, min(int(page), pages - 1))
    start = page * PAGE_SIZE
    cards = []
    for row in rows[start:start + PAGE_SIZE]:
        text = f"### {md(row['nama_lokasi'])}\n{md(row['kota'])} · `{md(row['location_id'])}`"
        if "display_score" in row:
            text += f"\n\n**{row['display_score']:.2f}/10 · {md(row['display_label'])}**\n\nKategori dasar: {md(CATEGORY_NAMES[row['display_category']])}"
        cards.append(text)
    caption = f"Halaman {page + 1}/{pages} · Menampilkan {start + 1 if total else 0}–{min(start + PAGE_SIZE, total)} dari {total} lokasi"
    return "\n\n---\n\n".join(cards) or "Tidak ada lokasi yang sesuai dengan pencarian.", caption, page


def make_app(data):
    initial = filter_explore(data, [], "Semua wilayah", "")
    initial_text, initial_caption, _ = render_page(initial, 0)
    with gr.Blocks(title="Vistara AI V2") as demo:
        gr.Markdown("# Vistara AI V2\nHybrid Recommendation System — K-Means + Weighted Scoring\n\nDemo lokal pengujian AI TitikUsaha. Skor merupakan indikator relatif, bukan jaminan keberhasilan bisnis.")
        health = gr.Markdown("Memeriksa backend...")
        gr.Button("Periksa koneksi backend").click(health_text, outputs=health)
        demo.load(health_text, outputs=health)
        match_state = gr.State(None)
        with gr.Tab("AI Match"):
            with gr.Row():
                usaha = gr.Dropdown(list(CATEGORIES), value="Makanan & Minuman", label="Jenis usaha")
                target = gr.Dropdown(TARGETS, value=TARGETS[0], label="Target pelanggan")
            prefs = gr.CheckboxGroup(PREFERENCES, value=["Dekat sekolah", "Area ramai"], label="Preferensi lokasi")
            match_button = gr.Button("Cari rekomendasi", variant="primary")
            match_output = gr.Markdown("Masukkan profil usaha untuk melihat rekomendasi.")
        with gr.Tab("Compare Location"):
            active = gr.Markdown("Belum ada profil AI Match aktif.")
            selected = gr.Dropdown(choices=[], value=[], multiselect=True, max_choices=3, label="Pilih 2–3 lokasi", interactive=True)
            compare_button = gr.Button("Bandingkan lokasi", variant="primary")
            compare_output = gr.Markdown("Jalankan AI Match terlebih dahulu.")
        match_button.click(recommend, inputs=[usaha, target, prefs], outputs=[match_output, match_state, selected, active, compare_output])
        compare_button.click(compare, inputs=[selected, match_state], outputs=compare_output)
        with gr.Tab("Explore Location"):
            gr.Markdown("Pilih kategori untuk menampilkan skor potensi. Tanpa kategori, skor dan label tidak ditampilkan. Jika beberapa kategori dipilih, skor yang digunakan adalah skor tertinggi dari kategori pilihan.")
            cats = gr.CheckboxGroup(EXPLORE_CHOICES, value=[], label="Kategori usaha")
            with gr.Row():
                region = gr.Dropdown(REGIONS, value=REGIONS[0], label="Wilayah")
                query = gr.Textbox(label="Cari lokasi", placeholder="Nama jalan, kecamatan, atau kelurahan")
            with gr.Row():
                apply = gr.Button("Terapkan filter", variant="primary")
                reset = gr.Button("Reset")
            rows_state = gr.State(initial)
            page_state = gr.State(0)
            page_caption = gr.Markdown(initial_caption)
            explore_output = gr.Markdown(initial_text)
            with gr.Row():
                prev = gr.Button("← Sebelumnya")
                nxt = gr.Button("Berikutnya →")
            def apply_filter(c, r, q):
                rows = filter_explore(data, c, r, q)
                text, caption, p = render_page(rows, 0)
                return rows, p, text, caption
            apply.click(apply_filter, [cats, region, query], [rows_state, page_state, explore_output, page_caption])
            query.submit(apply_filter, [cats, region, query], [rows_state, page_state, explore_output, page_caption])
            def go_page(rows, page, delta):
                text, caption, p = render_page(rows, page + delta)
                return p, text, caption
            prev.click(lambda rows, p: go_page(rows, p, -1), [rows_state, page_state], [page_state, explore_output, page_caption])
            nxt.click(lambda rows, p: go_page(rows, p, 1), [rows_state, page_state], [page_state, explore_output, page_caption])
            def reset_filter():
                return [], REGIONS[0], "", initial, 0, initial_text, initial_caption
            reset.click(reset_filter, outputs=[cats, region, query, rows_state, page_state, explore_output, page_caption])
    return demo


if __name__ == "__main__":
    demo = make_app(load_explore())
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True, theme=gr.themes.Soft(primary_hue="violet"))
