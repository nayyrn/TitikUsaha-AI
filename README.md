
# TitikUsaha — AI Recommendation System

**Vistara Team | Infinite Learning 

Temukan Titik, Kembangkan Usaha.

## Project Overview

TitikUsaha merupakan platform rekomendasi lokasi usaha berbasis data dan AI yang membantu calon pelaku usaha dan UMKM dalam menemukan serta membandingkan lokasi sesuai kebutuhan bisnis.

Sistem menggunakan pendekatan Hybrid Recommendation System dengan menggabungkan K-Means Clustering dan Weighted Scoring.

## Dataset

Dataset yang digunakan mencakup:

- 2.147 kandidat lokasi
- 87 kolom pada master dataset
- 10 kategori usaha
- 5 kategori target pelanggan
- 3 preferensi lokasi
- Wilayah Jakarta Pusat dan Jakarta Selatan

Dataset mencakup karakteristik lingkungan, demografi, aktivitas sekitar, fasilitas publik, aksesibilitas, transportasi, dan kompetitor usaha.

## AI Methodology

### K-Means Clustering

K-Means merupakan algoritma Unsupervised Machine Learning yang digunakan untuk mengelompokkan lokasi berdasarkan kemiripan karakteristiknya.

Model dilatih menggunakan 9 fitur dengan konfigurasi akhir 4 cluster.

Hasil clustering digunakan untuk membantu diversifikasi alternatif lokasi pada sistem rekomendasi.

### Weighted Scoring

Weighted Scoring digunakan untuk menghitung tingkat kecocokan lokasi berdasarkan profil pengguna, meliputi:

- Jenis usaha
- Target pelanggan
- Preferensi lokasi

Kombinasi kedua metode menghasilkan rekomendasi lokasi yang dipersonalisasi berdasarkan kebutuhan pengguna.

## Main Features

### Explore Location

- Scoring berdasarkan 10 kategori usaha
- Label potensi lokasi
- Filter kategori dan wilayah
- Pagination

### AI Match

- Rekomendasi 6 kandidat lokasi
- Match Score dengan skala 0–10
- Label kecocokan
- Highlight karakteristik lokasi
- Diversifikasi rekomendasi berbasis clustering

### Compare Location

- Perbandingan 2–3 lokasi
- Perbandingan karakteristik lingkungan
- Kelebihan dan kekurangan lokasi
- Rekomendasi AI beserta alasan

## Model Information

| Parameter | Value |
|---|---|
| Algorithm | K-Means Clustering |
| Learning Type | Unsupervised Learning |
| Training Data | 2.147 locations |
| Training Features | 9 features |
| Number of Clusters | 4 |
| Random State | 42 |
| N-init | 20 |
| Silhouette Score | 0.1451 |
| Model Format | Joblib |
| Scikit-learn Version | 1.9.1 |

### Cluster Distribution

| Cluster | Total Locations |
|---|---:|
| Cluster 0 | 455 |
| Cluster 1 | 379 |
| Cluster 2 | 489 |
| Cluster 3 | 824 |
| Total | 2147 |

The final model is stored in `models/kmeans_A_k4.joblib`.

The B scenario model is included for experimental comparison and is not used as the final production model.

## Model Evaluation

The model development process includes:

- Feature selection
- Data preprocessing
- Log transformation
- Feature scaling
- K-Means training
- Cluster evaluation
- Cluster profiling
- Model serialization
- Hybrid recommendation evaluation
- Recommendation diversity evaluation
- API functional testing

Evaluation metrics:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
- Adjusted Rand Index

Previous local validation results:

| Testing | Result |
|---|---|
| User Profile Validation | 350/350 |
| Top Recommendation Retention | 350/350 |
| API Functional Testing | 52/52 |
| Explore Filter Testing | Passed |

Functional testing results do not represent prediction accuracy or business success rates.

## Technology Stack

- Python
- Scikit-learn
- Pandas
- NumPy
- Joblib
- FastAPI
- Uvicorn
- Pydantic
- OpenPyXL
- Gradio

## Repository Structure

```text
TitikUsaha-AI/
├── data/
│   └── MASTER_DATA_ML_VISTARA_FINAL_NAMA_LOKASI.xlsx
├── models/
│   ├── kmeans_A_k4.joblib
│   └── kmeans_B_k2.joblib
├── exports/
│   ├── DATA_EXPLORE_SCORE_WEB.xlsx
│   └── DATA_EXPLORE_SCORE_WEB_FINAL.xlsx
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
├── export_explore_scores.py
├── finalize_explore_scores.py
├── app_gradio_v2.py
├── test_api_v2.py
├── test_data.py
├── test_explore_filter.py
├── requirements.txt
├── requirements-demo.txt
├── .gitignore
└── README.md
```

## Installation

Python 3.14.7 was used in the local testing environment.

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Running the AI Backend

```powershell
python -m uvicorn api:app --port 8001
```

API documentation:

- Swagger UI: http://127.0.0.1:8001/docs
- Health Check: http://127.0.0.1:8001/health

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Backend health check |
| POST | /recommend | Personalized recommendations |
| POST | /compare | Location comparison |

### Example Recommendation Request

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

## Running the Gradio Demo

Install additional demo dependencies:

```powershell
python -m pip install -r requirements-demo.txt
```

Keep the FastAPI backend running and open a separate terminal:

```powershell
python app_gradio_v2.py
```

Local demo:

http://127.0.0.1:7860

## Running API Tests

With the backend running:

```powershell
python test_api_v2.py
```

## Loading the Trained Model

The Joblib file is a serialized binary model and cannot be previewed directly using a text editor.

Load the trusted model included in this repository using Python:

```python
import joblib

package = joblib.load("models/kmeans_A_k4.joblib")

print(package["algorithm"])
print(package["n_clusters"])
print(package["features"])
print(package["silhouette_score"])
print(package["model"])
```

## Limitations

- Geographic coverage is currently limited to Central Jakarta and South Jakarta.
- Recommendations depend on the availability and quality of the dataset.
- Cluster separation is relatively weak based on the Silhouette Score.
- Match Score represents relative suitability, not the probability of business success.
- Competitor information is limited to available recorded data.
- Real-world business outcome validation is still required.

## Developed By

Vistara Team

Massive Challenge — Infinite Learning 2026

**TitikUsaha — Temukan Titik, Kembangkan Usaha.**
 