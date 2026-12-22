# End-to-End Diabetes Risk Prediction MLOps Pipeline (TFX & TensorFlow Serving)

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TFX 1.15.1](https://img.shields.io/badge/TFX-1.15.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/tfx)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Docker](https://img.shields.io/badge/Docker-TF%20Serving-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Prometheus](https://img.shields.io/badge/Monitoring-Prometheus-E6522C?logo=prometheus&logoColor=white)](https://prometheus.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Production-grade Healthcare MLOps Pipeline** built with **TensorFlow Extended (TFX)**, **KerasTuner**, **TensorFlow Model Analysis (TFMA)**, **Dockerized TensorFlow Serving**, **Prometheus observability**, **automated CI tests**, and a **real-time REST CLI client** for early clinical diabetes risk screening.

---

## Ringkasan Proyek (Dokumentasi Submission 1 MLOps Dicoding)

Nama: Faishal Anwar Hasyim

Username dicoding: anwarfaishal86

| | Deskripsi |
| ----------- | ----------- |
| Dataset | [Diabetes Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) — 100.000 rekam medis klinis (96.146 data pasien unik setelah deduplikasi, 0 *missing values*) yang mencakup 8 fitur demografis, gaya hidup, dan biomarker klinis (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`) dengan target klasifikasi biner `diabetes` (`0` = Non-Diabetes, `1` = Diabetes). |
| Masalah | Diabetes merupakan salah satu penyebab utama kematian dini dan komplikasi kronis serius (gagal ginjal, stroke, penyakit kardiovaskular, dan kebutaan) yang memengaruhi lebih dari 537 juta orang dewasa secara global. Di fasilitas kesehatan, keterlambatan identifikasi pasien berisiko tinggi serta ketidakseragaman proses pengolahan data dan pemantauan kualitas model (*training-serving skew* dan *model regression*) sering menghambat pemanfaatan model prediktif secara andal di lingkungan produksi. |
| Solusi machine learning | Membangun *end-to-end production-ready Machine Learning Pipeline* berbasis **TensorFlow Extended (TFX)** dengan `InteractiveContext` yang mengotomatisasi validasi data (`CsvExampleGen`, `StatisticsGen`, `SchemaGen`, `ExampleValidator`), transformasi fitur terintegrasi (`Transform`), pencarian *hyperparameter* otomatis (`Tuner`), pelatihan model (`Trainer`), evaluasi dan *fairness validation* terhadap *baseline* (`Resolver`, `Evaluator`), hingga perilisan model tervalidasi (`Pusher`) ke **TensorFlow Serving** di dalam container **Docker** yang dilengkapi *monitoring* Prometheus, CLI prediction client (`predict_client.py`), unit test (`pytest`), GitHub Actions CI, dan notebook pengujian REST API (`anwarfaishal86-testing.ipynb`). Target performa ditetapkan pada **BinaryAccuracy ≥ 0,85** dan **AUC ≥ 0,90** pada keseluruhan populasi maupun *slice* klinis utama. |
| Metode pengolahan | 1. **Data Cleaning (EDA)**: Menghapus 3.854 baris duplikat identik sebelum *ingestion* untuk mencegah kebocoran data (*data leakage*) antar split `train`/`eval`, menyisakan 96.146 sampel unik.<br>2. **Data Splitting**: Pembagian deterministik 80% `train` (8 *hash buckets*) dan 20% `eval` (2 *hash buckets*) oleh `CsvExampleGen`.<br>3. **TensorFlow Transform (`modules/diabetes_transform.py`)**: Fitur kategorikal (`gender`, `smoking_history`) dipetakan melalui `tft.compute_and_apply_vocabulary` (dengan 1 *OOV bucket*) dan diubah menjadi representasi *one-hot encoding*; fitur numerik kontinu (`age`, `bmi`, `HbA1c_level`, `blood_glucose_level`) distandardisasi dengan `tft.scale_to_z_score`; indikator biner (`hypertension`, `heart_disease`) dikonversi ke `tf.float32`. Seluruh graf transformasi ditanamkan langsung ke dalam `SavedModel` (`serving_default`) untuk menghilangkan *training-serving skew*. |
| Arsitektur model | **Tabular Deep Neural Network (Multi-Layer Perceptron)** menggunakan Keras Functional API yang menerima 8 input tensor hasil transformasi (total 17 dimensi gabungan setelah *concatenation*), diikuti blok lapisan tersembunyi `Dense(ReLU) → BatchNormalization → Dropout` dengan penurunan jumlah unit bertahap, serta lapisan output `Dense(1, activation='sigmoid')`. Konfigurasi optimal diperoleh otomatis melalui **TFX Tuner** (`KerasTuner RandomSearch`, 6 *trials*, objektif `val_auc`): **`num_layers = 3`**, **`dense_units = 32`**, **`dropout_rate = 0.1`**, dan **`learning_rate = 0.01`** (optimizer `Adam`, loss `binary_crossentropy`, callbacks `EarlyStopping`, `ReduceLROnPlateau`, dan `TensorBoard`). |
| Metrik evaluasi | Evaluasi dilakukan melalui **TensorFlow Model Analysis (TFMA)** secara keseluruhan (**Overall**) serta per segmen populasi (*fairness slicing* berdasarkan `gender` dan `hypertension`) menggunakan metrik: **BinaryAccuracy**, **AUC (Area Under ROC Curve)**, **Precision**, **Recall**, serta komponen *confusion matrix* (`TruePositives`, `FalsePositives`, `TrueNegatives`, `FalseNegatives`, `ExampleCount`). Karena distribusi kelas klinis tidak seimbang (~8,8% positif), **AUC** dan **Precision/Recall** digunakan bersama **BinaryAccuracy** dengan ambang batas *blessing* ketat (`per_slice_thresholds`: `AUC ≥ 0,90` dan `BinaryAccuracy ≥ 0,85` pada Overall, `gender=Female`, `gender=Male`, dan seluruh slice `hypertension`). |
| Performa model | Model lolos seluruh kriteria validasi (**Status: `Blessed = True`**) pada 19.000 data evaluasi TFMA dengan performa:<br>• **Overall**: **BinaryAccuracy = 97,04%**, **AUC = 0,9770**, **Precision = 100,00%** (0 *False Positives*), **Recall = 67,34%** (`TP=1.161`, `TN=17.276`, `FP=0`, `FN=563`).<br>• **Fairness Slicing**: `gender=Female` (Acc **97,36%**, AUC **0,9785**), `gender=Male` (Acc **96,57%**, AUC **0,9747**), `hypertension=0` (Acc **97,61%**, AUC **0,9764**), `hypertension=1` (Acc **90,04%**, AUC **0,9504**).<br>• **Production Serving**: Berhasil di-deploy via Docker TensorFlow Serving (`version 1797969809`, `HTTP 200 OK`) dengan latensi *batch inference* **3,02 ms** untuk 20 sampel pasien dan *monitoring* Prometheus aktif. |

---

## Arsitektur End-to-End MLOps Pipeline

```mermaid
flowchart LR
    A[Raw Clinical CSV<br/>100k rows] --> B[EDA & Deduplication<br/>96,146 unique rows]
    B --> C[CsvExampleGen<br/>80% Train / 20% Eval]
    C --> D[StatisticsGen]
    D --> E[SchemaGen]
    E --> F[ExampleValidator<br/>0 Anomalies]
    C --> G[Transform<br/>Embedded TFT Graph]
    E --> G
    G --> H[Tuner<br/>KerasTuner RandomSearch]
    G --> I[Trainer<br/>Tabular DNN + Serving Sig]
    H --> I
    I --> J[Evaluator<br/>TFMA + Fairness Slicing]
    K[Resolver<br/>LatestBlessedModel] --> J
    J -->|Blessed = True| L[Pusher<br/>serving_model_dir]
    L --> M[Docker TensorFlow Serving<br/>REST :8080 / gRPC :8500]
    M --> N[Prometheus<br/>:9091 Metrics Scraping]
    M --> O[Testing Notebook & CLI Client<br/>anwarfaishal86-testing.ipynb / predict_client.py]
```

### Sorotan Engineering Utama
- **Zero Training-Serving Skew**: Seluruh transformasi fitur (`tft.scale_to_z_score` dan `tft.compute_and_apply_vocabulary` + OOV bucket) ditanamkan langsung sebagai *Transform Graph* di dalam signature `serving_default` pada `SavedModel`.
- **Automated Data & Model Quality Gates**: Validasi skema & anomali data (`TFDV`) serta gerbang validasi model otomatis (`Resolver` + `TFMA Evaluator` dengan `per_slice_thresholds`) mencegah model yang mengalami degradasi atau bias populasi masuk ke produksi.
- **Production Serving + Observability**: Siap dijalankan satu perintah dengan `docker compose up -d` (TensorFlow Serving + Prometheus scraping) serta teruji melalui `pytest` dan **GitHub Actions CI** (`.github/workflows/ci.yml`).

---

## Exploratory Data Analysis (EDA)

![EDA Overview](assets/eda_overview.png)

- Dataset bersih memiliki **96.146 pasien unik** (3.854 duplikat identik dihapus sebelum split untuk mencegah *data leakage*) dengan distribusi kelas **91,2% Non-Diabetes** dan **8,8% Diabetes**.
- Biomarker **`HbA1c_level`** dan **`blood_glucose_level`** menunjukkan pemisahan distribusi yang sangat jelas antara pasien non-diabetes dan pasien diabetes.

---

## Hasil Hyperparameter Tuning (`TFX Tuner`)

Pencarian otomatis menggunakan `KerasTuner RandomSearch` (objektif `val_auc` *maximize*, 6 *trials*) menghasilkan konfigurasi terbaik pada **Trial 0** dengan **`val_auc = 0.9766`**:

| Hyperparameter | Search Space | Nilai Optimal |
| --- | --- | --- |
| `num_layers` | `2, 3, 4` | **3** |
| `dense_units` | `32, 64, 96, 128` | **32** |
| `dropout_rate` | `0.1, 0.2, 0.3` | **0.1** |
| `learning_rate` | `0.01, 0.001, 0.0005` | **0.01** |

---

## Evaluasi Model & Fairness Slicing (`TFMA Evaluator`)

![TFMA Fairness Slicing Metrics](assets/tfma_fairness_metrics.png)

| Slice | Example Count | Binary Accuracy | AUC | Precision | Recall | TP | FP | TN | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 19.000 | **0,9704** | **0,9770** | **1,0000** | 0,6734 | 1.161 | 0 | 17.276 | 563 |
| `gender=Female` | 11.250 | 0,9736 | 0,9785 | 1,0000 | 0,6820 | 637 | 0 | 10.316 | 297 |
| `gender=Male` | 7.748 | 0,9657 | 0,9747 | 1,0000 | 0,6633 | 524 | 0 | 6.958 | 266 |
| `hypertension=0` | 17.554 | 0,9761 | 0,9764 | 1,0000 | 0,6804 | 892 | 0 | 16.243 | 419 |
| `hypertension=1` | 1.446 | 0,9004 | 0,9504 | 1,0000 | 0,6513 | 269 | 0 | 1.033 | 144 |
| `gender=Other` | 2 | 1,0000 | 0,0000* | N/A | N/A | 0 | 0 | 2 | 0 |

*\*Slice `gender=Other` hanya memiliki 2 sampel di himpunan evaluasi dan seluruhnya berlabel negatif (`0`), sehingga AUC tidak terdefinisi; validasi otomatis diterapkan menggunakan `per_slice_thresholds` pada seluruh slice yang representatif secara statistik.*

---

## Quickstart: Deployment, CLI Prediction & Testing

### 1. Menjalankan Stack TensorFlow Serving + Prometheus (Docker Compose)

```bash
docker compose up -d --build
```

Atau menjalankan container TensorFlow Serving secara langsung dengan Docker:

```bash
docker build -t diabetes-prediction-serving .
docker run -d --name diabetes-serving-container -p 8080:8080 diabetes-prediction-serving
```

Endpoint yang tersedia:
- **Model Status**: `http://localhost:8080/v1/models/diabetes-prediction-model`
- **Model Metadata**: `http://localhost:8080/v1/models/diabetes-prediction-model/metadata`
- **Predict REST API**: `POST http://localhost:8080/v1/models/diabetes-prediction-model:predict`
- **Prometheus Metrics**: `http://localhost:8080/monitoring/prometheus/metrics` (Prometheus UI di `http://localhost:9091` saat menggunakan `docker compose`)

### 2. Mengirim Request Prediksi via CLI (`predict_client.py`)

```bash
python predict_client.py \
  --gender Male \
  --age 67 \
  --hypertension 1 \
  --heart-disease 1 \
  --smoking-history current \
  --bmi 34.2 \
  --hba1c 8.2 \
  --glucose 240
```

### 3. Menjalankan Automated Unit & SavedModel Integration Tests

```bash
pytest -v tests/test_pipeline.py
```

### Tangkapan Layar Endpoint Metadata TensorFlow Serving

![TensorFlow Serving Model Metadata](tf_serving_metadata.png)

### Ringkasan Pengujian REST API (`anwarfaishal86-testing.ipynb`)
- **Pasien Risiko Rendah** (`age=26`, `bmi=21.8`, `HbA1c=4.8`, `glucose=92`): probabilitas **0,00%** (Non-Diabetes).
- **Pasien Pra-diabetes / Borderline** (`age=52`, `bmi=30.5`, `HbA1c=6.2`, `glucose=155`, hipertensi): probabilitas **22,85%** (Risiko Menengah).
- **Pasien Risiko Tinggi** (`age=67`, `bmi=34.2`, `HbA1c=8.2`, `glucose=240`, hipertensi & penyakit jantung): probabilitas **100,00%** (Diabetes).
- **Batch Inference (20 sampel seimbang)**: latensi **3,02 ms**, status `HTTP 200 OK`, metrik Prometheus aktif.

---

## Struktur Direktori Proyek

```text
.
├── .github/workflows/ci.yml           # GitHub Actions CI (unit test, SavedModel test, Docker build)
├── anwarfaishal86-pipeline/           # Direktori artefak seluruh komponen TFX InteractiveContext
├── assets/
│   ├── eda_overview.png               # Visualisasi EDA dataset klinis
│   └── tfma_fairness_metrics.png      # Visualisasi metrik evaluasi & fairness slicing TFMA
├── config/
│   ├── prometheus.config              # Konfigurasi endpoint monitoring TF Serving
│   └── prometheus_scrape.yml          # Konfigurasi Prometheus scraper (Docker Compose)
├── data/
│   └── diabetes_clean.csv             # Dataset bersih hasil deduplikasi (96.146 baris)
├── raw_data/
│   └── diabetes_prediction_dataset.csv # Dataset mentah asli (100.000 baris)
├── modules/
│   ├── __init__.py
│   ├── diabetes_constants.py          # Definisi fitur & helper nama transformasi
│   ├── diabetes_transform.py          # Modul TensorFlow Transform (preprocessing_fn)
│   ├── diabetes_tuner.py              # Modul KerasTuner hyperparameter tuning (tuner_fn)
│   └── diabetes_trainer.py            # Modul pelatihan model & serving signature (run_fn)
├── serving_model_dir/
│   └── 1797969809/                    # SavedModel tervalidasi hasil komponen Pusher
├── tests/
│   └── test_pipeline.py               # Unit & integration test (termasuk SavedModel TFT inference)
├── diabetes_prediction_pipeline.ipynb # Notebook utama TFX pipeline (sudah dieksekusi)
├── anwarfaishal86-testing.ipynb       # Notebook pengujian REST API TF Serving (sudah dieksekusi)
├── predict_client.py                  # Standalone CLI client untuk inferensi REST API
├── Dockerfile                         # Konfigurasi image Docker TensorFlow Serving
├── docker-compose.yml                 # Stack TensorFlow Serving + Prometheus
├── .dockerignore                      # Filter build context Docker
├── tf_serving_metadata.png            # Screenshot endpoint metadata TF Serving
├── requirements.txt                   # Daftar dependensi Python 3.10 + TFX 1.15.1
├── LICENSE                            # Lisensi MIT
└── README.md                          # Dokumentasi lengkap proyek
```
