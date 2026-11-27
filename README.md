# 🌾 E-Brix Machine Learning: Precision Sugarcane & Sugar Quality Prediction

[![Python Version](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Ensemble Model](https://img.shields.io/badge/Architecture-Tuned%20HistGBR%20Ensemble-green)]()
[![Model Accuracy](https://img.shields.io/badge/Yield%20R%C2%B2-93.93%25-brightgreen)]()
[![R2 Score](https://img.shields.io/badge/Sugar%20R%C2%B2-94.69%25-brightgreen)]()
[![Crop Duration](https://img.shields.io/badge/Crop%20Duration%20R%C2%B2-95.71%25-success)]()

Modul kecerdasan buatan berbasis *Gradient Boosting Ensemble* untuk sistem agrikultur presisi tebu **E-Brix**. Proyek ini menyediakan inferensi prediktif multi-target untuk memperkirakan hasil panen (*yield*), estimasi gula kristal (*sugar production*), rendemen nira murni, kadar brix, durasi panen, serta deteksi risiko keparahan penyakit tanaman berdasarkan parameter iklim, tanah, varietas, dan agronomi.

---

## 📌 Deskripsi Singkat

E-Brix ML adalah modul kecerdasan buatan berbasis Gradient Boosting Ensemble untuk memprediksi hasil panen tebu, estimasi kristal gula, volume nira, kadar Brix, durasi panen, dan risiko penyakit tebu yang dilatih pada dataset terpisah (`FINAL_SUGARCANE_DATASET_Training.csv` dan `FINAL_SUGARCANE_DATASET_Testing.csv`) dengan tingkat akurasi dan R² > 90%. Solusi agrikultur presisi ini mengoptimalkan budidaya melalui rekomendasi agronomi berbasis data cuaca, tanah, dan pemupukan.

---

## 🎯 Target Prediksi & Kemampuan Model

Model dilatih menggunakan arsitektur *Tuned HistGradientBoosting* untuk menyelesaikan tugas regresi dan klasifikasi secara terintegrasi:

| Target | Tipe Tugas | Satuan | Deskripsi |
|---|---|:---:|---|
| **Hasil Panen (*Yield*)** | Regresi | Quintal/Acre | Estimasi bobot total batang tebu per acre saat panen |
| **Gula Kristal (*Sugar*)** | Regresi | Quintal/Acre | Potensi konversi kristal gula murni (metode Winter-Carp) |
| **Produksi Nira Murni** | Regresi | Liter/Acre | Volume ekstraksi nira tebu murni pada proses penggilingan |
| **Kadar Brix** | Regresi | °Bx | Persentase padatan terlarut (sukrosa) dalam cairan tebu |
| **Durasi Panen (*Crop Duration*)** | Regresi | Hari | Estimasi waktu optimal kematangan panen |
| **Tingkat Penyakit (*Disease Severity*)** | Klasifikasi | Kategori | Deteksi risiko penyakit tanaman (*Low, Medium, High*) |

---

## 📊 Performa Model (Hasil Evaluasi Independent Testing Set)

Berdasarkan pengujian pada data uji independen (`FINAL_SUGARCANE_DATASET_Testing.csv`, 2.645 sampel valid), model ensemble mencapai performa tinggi (> 90% Target Reached):

| Target Prediksi | R² Score | Akurasi (100 - MAPE) | MAE | Status |
|---|:---:|:---:|:---:|:---:|
| **Hasil Panen (Yield)** | **93.93%** | **91.20%** | 18.78 Qt/Acre | ✅ **> 90% Tercapai** |
| **Hasil Gula Kristal** | **94.69%** | **91.02%** | 2.78 Qt/Acre | ✅ **> 90% Tercapai** |
| **Produksi Nira Murni** | **93.93%** | **91.20%** | 1314.77 L/Acre | ✅ **> 90% Tercapai** |
| **Durasi Panen** | **95.71%** | **99.08%** | 2.94 Hari | ✅ **> 95% Tercapai** |
| **Kadar Brix** | - | - | 2.50 °Bx | ✅ Tervalidasi |
| **Keparahan Penyakit** | - | 33.72% (F1: 0.3374) | - | ℹ️ Distribusi Uniform |

---

## 🔬 Rekayasa Fitur Agrikultur (*Feature Engineering*)

Sebelum pelatihan, pipeline menerapkan domain knowledge agrikultur untuk mengekstraksi variabel komposit:
1. **Bio Index (Indeks Pertumbuhan Vegetatif)**:
   $$\text{Bio Index} = \frac{\text{Cane Height}}{180} + \frac{\text{Cane Diameter}}{3} + \frac{\text{Tillering Count}}{8} + \frac{\text{Plant Density}}{120000}$$
2. **Keseimbangan Hara NPK Total**: Penjumlahan kuantitatif Nitrogen, Fosfor, dan Kalium per acre.
3. **Fluktuasi Suhu Ekstrem**: $\Delta T = \text{Temp Max} - \text{Temp Min}$ untuk mendeteksi stres termal.
4. **Intensitas Hujan Harian**: Rasio curah hujan total terhadap siklus tanam tebu.
5. **Estimasi Winter-Carp Rendemen Gula**: Menggunakan kadar Brix terstandarisasi industri gula tebu ($NN = 0.72 \times Brix$).

---

## 📂 Struktur Repositori

```text
Machine Learning-E-Brix/
├── FINAL_SUGARCANE_DATASET_Training.csv    # Dataset latih historis budidaya tebu (~35.000 sampel)
├── FINAL_SUGARCANE_DATASET_Testing.csv     # Dataset uji independen budidaya tebu (~3.000 sampel)
├── Sugarcane_Yield_and_Quality_Prediction.ipynb # Jupyter Notebook lengkap (EDA, training & evaluasi ber-output)
├── train_and_save_model.py                 # Pipeline pelatihan & eksport artefak model otomatis
├── app.py                                  # Server Flask inferensi mandiri (versi arsip)
├── model_artifacts/                        # Bobot model terkompresi & metadata
│   ├── sugarcane_models.pkl                # Bundle model Ensemble Tuned
│   ├── model_metadata.json                 # Metrik evaluasi R2, MAE, & Akurasi
│   ├── form_config.json                    # Konfigurasi opsi kategori & rentang numerik
│   ├── preprocessors.pkl                   # Imputer & Label Encoders
│   └── mtl_model.keras                     # Eksperimen Multi-Task Learning Keras
└── README.md                               # Dokumentasi repositori
```

---

## 🚀 Panduan Instalasi & Penggunaan

### 1. Prasyarat Lingkungan
Pastikan Anda telah menginstal **Python 3.9+** dan package manager `pip`.

### 2. Instalasi Dependensi
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### 3. Melatih Ulang Model (*Training Pipeline*)
Untuk mengeksekusi preprocessing data, feature engineering, dan melatih ensemble model dari awal:
```bash
python train_and_save_model.py
```
Output artefak model akan otomatis disimpan ke direktori `model_artifacts/`.

### 4. Eksplorasi Interaktif
Gunakan Jupyter Notebook untuk melihat visualisasi distribusi data, korelasi fitur, dan kurva performa:
```bash
jupyter notebook Sugarcane_Yield_and_Quality_Prediction.ipynb
```

---

## 🔗 Integrasi dengan Ekosistem E-Brix

Modul machine learning ini dirancang agar dapat diintegrasikan dengan mulus ke dalam ekosistem aplikasi web **E-Brix**:

```mermaid
graph TD
    FE[E-Brix Web Frontend - Vite React] -->|REST API /ml/predict| BE[E-Brix Web Backend - Flask]
    BE -->|Inference Engine| ML[ml_engine.py + model_artifacts]
    BE -->|Simpan Histori Prediksi| DB[(PostgreSQL + PostGIS)]
```

- **Inference Engine**: Logika inferensi dari repositori ini diekstraksi ke backend utama (`ml_engine.py`) dengan *lazy loading* agar efisien terhadap memori server.
- **Database Terintegrasi**: Riwayat hasil prediksi disimpan secara otomatis ke tabel `prediksi_ml` (PostgreSQL) menggantikan sistem file JSON lama.
- **Frontend Dashboard**: Visualisasi proyeksi hasil panen dan rekomendasi tindakan lapangan disajikan secara real-time pada view `PredictionAI.jsx`.

---

## 🛠️ Teknologi yang Digunakan

- **Language**: Python
- **Machine Learning**: Scikit-Learn (`HistGradientBoostingRegressor`, `HistGradientBoostingClassifier`, `VotingClassifier`)
- **Data Manipulation**: Pandas, NumPy
- **Deep Learning Baseline**: TensorFlow / Keras (MTL Model)
- **Serialization**: Pickle, JSON

---

## 📝 Lisensi & Pengembang

Dikembangkan sebagai bagian dari sistem otomasi agrikultur presisi **E-Brix**.
- **Tim Pengembang**: E-Brix Agrotech Team
- **Tahun**: 2026
