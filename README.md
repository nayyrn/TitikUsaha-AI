
# TitikUsaha — Sistem Rekomendasi Lokasi Usaha Berbasis AI

**Tim Vistara | Infinite Learning | Massive Challenge 2026**

Temukan Titik, Kembangkan Usaha.

## Gambaran Umum Proyek

TitikUsaha merupakan platform rekomendasi lokasi usaha berbasis data dan AI yang membantu calon pelaku usaha dan UMKM dalam menemukan serta membandingkan lokasi sesuai kebutuhan bisnis.

Sistem menggunakan pendekatan Hybrid Recommendation System dengan menggabungkan K-Means Clustering dan Weighted Scoring.

## Dataset

Dataset yang digunakan dalam pengembangan sistem mencakup:

- 2.147 kandidat lokasi
- 87 kolom pada master dataset
- 10 kategori usaha
- 5 kategori target pelanggan
- 3 preferensi lokasi
- Wilayah Jakarta Pusat dan Jakarta Selatan

Dataset mencakup karakteristik lingkungan, demografi, aktivitas sekitar, fasilitas publik, aksesibilitas, transportasi, dan kompetitor usaha.

## Metode Pengembangan AI

### K-Means Clustering

K-Means merupakan algoritma Unsupervised Machine Learning yang digunakan untuk mengelompokkan lokasi berdasarkan kemiripan karakteristiknya.

Model dilatih menggunakan 9 fitur dengan konfigurasi akhir sebanyak 4 cluster.

Hasil clustering digunakan untuk membantu diversifikasi alternatif lokasi pada sistem rekomendasi dengan toleransi selisih skor sebesar 0,20 poin.

### Weighted Scoring

Weighted Scoring merupakan metode penilaian berbobot yang digunakan untuk menghitung tingkat kecocokan lokasi berdasarkan profil pengguna, meliputi:

- Jenis usaha
- Target pelanggan
- Preferensi lokasi

Kombinasi K-Means Clustering dan Weighted Scoring menghasilkan rekomendasi lokasi berdasarkan profil usaha pengguna sekaligus mempertimbangkan keberagaman karakteristik lokasi.

## Fitur Utama AI

### AI Match

- Menghasilkan enam rekomendasi kandidat lokasi.
- Menampilkan Match Score dengan skala 0–10.
- Menampilkan label kecocokan lokasi.
- Memberikan informasi karakteristik dan alasan rekomendasi lokasi.
- Mempertimbangkan keberagaman rekomendasi berdasarkan hasil clustering.

### Compare Location

- Membandingkan dua hingga tiga lokasi.
- Menampilkan perbandingan karakteristik lingkungan.
- Memberikan informasi kelebihan dan kekurangan lokasi.
- Memberikan rekomendasi AI beserta alasannya.

## Informasi Model

| Parameter | Keterangan |
|---|---|
| Algoritma | K-Means Clustering |
| Jenis pembelajaran | Unsupervised Learning |
| Jumlah data training | 2.147 lokasi |
| Jumlah fitur training | 9 fitur |
| Jumlah cluster | 4 cluster |
| Random State | 42 |
| N-init | 20 |
| Silhouette Score | 0,1451 |
| Format model | Joblib (.joblib) |
| Versi Scikit-learn | 1.9.1 |

### Fitur Training Model

1. Total aktivitas dalam radius 500 meter.
2. Jumlah sekolah dalam radius 500 meter.
3. Jumlah kampus dalam radius 500 meter.
4. Jumlah pasar dalam radius 500 meter.
5. Jumlah fasilitas kesehatan dalam radius 500 meter.
6. Jumlah halte TransJakarta dalam radius 500 meter.
7. Jarak jalan terdekat.
8. Jumlah titik parkir dalam radius 500 meter.
9. Lebar jalan hasil imputasi.

### Distribusi Cluster

| Cluster | Jumlah Lokasi |
|---|---:|
| Cluster 0 | 455 |
| Cluster 1 | 379 |
| Cluster 2 | 489 |
| Cluster 3 | 824 |
| Total | 2.147 |

Model final yang digunakan dalam sistem rekomendasi tersimpan pada file `models/kmeans_A_k4.joblib`.

Model `kmeans_B_k2.joblib` disertakan sebagai model eksperimen untuk keperluan perbandingan dan evaluasi, bukan sebagai model yang digunakan pada sistem rekomendasi final.

## Tahapan Pengembangan dan Evaluasi Model

Pengembangan sistem AI dilakukan melalui beberapa tahapan berikut:

1. Seleksi fitur.
2. Preprocessing data.
3. Transformasi logaritmik.
4. Standardisasi fitur.
5. Training model K-Means.
6. Evaluasi dan analisis karakteristik cluster.
7. Penyimpanan model.
8. Evaluasi sistem rekomendasi hybrid.
9. Evaluasi keberagaman rekomendasi.
10. Pengujian fungsional API.

### Metrik Evaluasi

Metrik yang digunakan dalam proses evaluasi model meliputi:

- Silhouette Score.
- Davies-Bouldin Index.
- Calinski-Harabasz Index.
- Adjusted Rand Index untuk mengukur stabilitas hasil clustering.

### Hasil Pengujian Lokal

| Pengujian | Hasil |
|---|---|
| Validasi dataset | Berhasil |
| Pemuatan ulang model | Berhasil |
| Kombinasi profil pengguna dalam evaluasi | 350 kombinasi |
| Pengujian fungsional API | 52/52 berhasil |

Hasil pengujian fungsional menunjukkan bahwa sistem dapat menjalankan fungsi yang diuji sesuai rancangan. Hasil tersebut bukan merupakan persentase akurasi model maupun tingkat keberhasilan usaha.

## Teknologi yang Digunakan

- Python
- Scikit-learn
- Pandas
- NumPy
- Joblib
- FastAPI
- Uvicorn
- Pydantic
- OpenPyXL

## Struktur Repository

```text
TitikUsaha-AI/
├── data/
│   └── MASTER_DATA_ML_VISTARA_FINAL_NAMA_LOKASI.xlsx
├── models/
│   ├── kmeans_A_k4.joblib
│   └── kmeans_B_k2.joblib
├── api.py
├── engine.py
├── hybrid_engine.py
├── ml_preprocessing.py
├── ml_training.py
├── ml_cluster_analysis.py
├── ml_model_saving.py
├── ml_hybrid_evaluation.py
├── ml_hybrid_validation.py
├── ml_diversity_evaluation.py
├── ml_score_analysis.py
├── ml_scoring_experiment.py
├── ml_scoring_v2.py
├── test_api_v2.py
├── test_data.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Instalasi

Versi Python yang digunakan dalam pengembangan dan pengujian lokal adalah Python 3.14.7.

Buat virtual environment:

```powershell
python -m venv .venv
```

Aktifkan virtual environment pada Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instal seluruh library yang dibutuhkan:

```powershell
python -m pip install -r requirements.txt
```

Periksa kompatibilitas library:

```powershell
python -m pip check
```

## Menjalankan Backend AI

Jalankan perintah berikut melalui terminal:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

Setelah backend berhasil dijalankan, dokumentasi dan status API dapat diakses melalui:

- Swagger UI: http://127.0.0.1:8001/docs
- Health Check: http://127.0.0.1:8001/health

Alamat tersebut merupakan alamat lokal dan hanya dapat diakses ketika backend sedang berjalan pada perangkat yang digunakan.

## Endpoint API

| Metode | Endpoint | Keterangan |
|---|---|---|
| GET | / | Informasi layanan API |
| GET | /health | Pemeriksaan status backend |
| POST | /recommend | Rekomendasi lokasi berdasarkan profil pengguna |
| POST | /compare | Perbandingan lokasi usaha |

### Contoh Request Rekomendasi

Endpoint `POST /recommend` menerima input profil usaha dalam format JSON berikut:

```json
{
  "jenis_usaha": "Makanan & Minuman",
  "target_pelanggan": "Pelajar / Mahasiswa",
  "preferensi": [
    "Dekat sekolah",
    "Area ramai"
  ]
}
```

### Request Perbandingan Lokasi

Endpoint `POST /compare` menggunakan profil usaha yang sama dengan menambahkan parameter `selected_location_ids`.

Parameter tersebut berisi dua atau tiga ID lokasi unik yang berasal dari `allowed_compare_location_ids` pada hasil rekomendasi sebelumnya.

Dokumentasi mengenai struktur input dan output API dapat dilihat melalui Swagger UI.

## Pengujian API

Pastikan backend berjalan pada port 8001.

Buka terminal baru, kemudian jalankan:

```powershell
python test_api_v2.py
```

Pengujian mencakup pemeriksaan status backend, rekomendasi lokasi, perbandingan lokasi, validasi input, dan penanganan kesalahan.

## Mengakses Model Hasil Training

File model dengan format `.joblib` merupakan file binary hasil serialisasi model Machine Learning sehingga tidak dapat ditampilkan secara langsung melalui text editor.

Model dapat dimuat menggunakan Python dan library Joblib melalui kode berikut:

```python
import joblib

package = joblib.load("models/kmeans_A_k4.joblib")

print(package["algorithm"])
print(package["n_clusters"])
print(package["features"])
print(package["silhouette_score"])
print(package["model"])
```

Dataset dan model hasil training telah disertakan dalam repository ini sehingga training ulang tidak diperlukan untuk menjalankan backend AI.

Pastikan file Joblib hanya dimuat dari sumber yang tepercaya.

Penggunaan dan distribusi dataset harus mengikuti ketentuan serta izin dari sumber data yang digunakan.

## Keterbatasan Sistem

- Cakupan wilayah saat ini terbatas pada Jakarta Pusat dan Jakarta Selatan.
- Hasil rekomendasi bergantung pada ketersediaan dan kualitas dataset.
- Pemisahan antarcluster masih relatif lemah berdasarkan nilai Silhouette Score.
- Match Score merupakan indikator kecocokan relatif, bukan probabilitas atau jaminan keberhasilan usaha.
- Informasi kompetitor terbatas pada data usaha yang tercatat.
- Validasi terhadap hasil keberhasilan usaha di dunia nyata masih diperlukan.

## Pengembang

Tim Vistara

Massive Challenge — Infinite Learning 2026

**TitikUsaha — Temukan Titik, Kembangkan Usaha.**
