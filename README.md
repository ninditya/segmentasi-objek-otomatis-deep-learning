# GeoAI — Segmentasi Objek Otomatis dengan Deep Learning (U-Net)

> Pipeline end-to-end segmentasi semantik objek geospasial dari citra satelit/udara menggunakan arsitektur **U-Net** berbasis TensorFlow/Keras — mulai tiling GeoTIFF, augmentasi data, training, hingga export mosaic prediksi georeferenced.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-deep%20learning-red?logo=keras&logoColor=white)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/)

---

## Hasil Eksperimen

| Model | F1-Score (Dice) | IoU | Overall Accuracy |
|-------|:-----------:|:---:|:----------------:|
| U-Net baseline | **35.3%** | **21.5%** | **87.9%** |
| U-Net + Grid Search (LR × Filters × Dropout) | 33.3% | 20.0% | — |

> Dataset: citra satelit simulasi · 1 kelas objek (binary) · threshold optimal 0.90 · 190 sampel → 1,140 setelah augmentasi

![Prediksi vs Ground Truth](assets/prediction_comparison.png)

*Kiri: Citra input · Tengah: Ground truth · Kanan: Hasil prediksi model*

---

## Highlights

- **Pipeline GIS lengkap** — raw GeoTIFF + Shapefile → mosaic prediksi georeferenced (GeoTIFF)
- **Augmentasi 6× lipat** — 190 tile asli → 1,140 sampel (Albumentations: flip, rotasi, affine, brightness/contrast)
- **Grid Search hyperparameter** — sweep 8 kombinasi LR × Filters × Dropout dengan 5-fold mini
- **Output siap GIS** — mosaic prediksi tersimpan sebagai GeoTIFF bergeoreferensi untuk analisis lanjutan

---

## Kurva Training

![Training Curve](assets/training_curve.png)

---

## Metrik Evaluasi

![Metrics Chart](assets/metrics_chart.png)

| Metrik | Nilai | Keterangan |
|--------|:-----:|------------|
| **Precision** | 17.6% | Banyak FP — data simulasi terbatas |
| **Recall** | 77.7% | Model mampu mendeteksi sebagian besar objek |
| **F1-Score (Dice)** | 35.3% | Best threshold = 0.90 |
| **IoU (Jaccard)** | 21.5% | Overlap prediksi vs GT |
| **Overall Accuracy** | 87.9% | Termasuk latar belakang (dominan) |

---

## Mosaic Prediksi

![Mosaic Prediction](assets/mosaic_prediction.png)

*Heatmap confidence model pada citra test georeferenced*

---

## Arsitektur U-Net

```
Input (256×256×3)
│
├── Encoder Block 1: Conv×2(32) → MaxPool  ──→ skip1
├── Encoder Block 2: Conv×2(32) → MaxPool  ──→ skip2
├── Encoder Block 3: Conv×2(64) → MaxPool  ──→ skip3
│
├── Bottleneck: Conv×2(64)
│
├── Decoder Block 1: TranspConv×2(64) + Concat(skip3)
├── Decoder Block 2: TranspConv×2(64) + Concat(skip2)
├── Decoder Block 3: TranspConv×2(32) + Concat(skip1)
│
└── Output Head: Conv(1×1) → Sigmoid → Mask (256×256×1)
```

Loss function: **BCE + Dice Loss** (kombinasi binary cross-entropy dan Dice untuk menangani class imbalance)

---

## Teknologi

| Kategori | Library |
|----------|---------|
| Deep Learning | TensorFlow 2.x, Keras |
| Geospatial | Rasterio, GDAL, GeoTile, Fiona |
| Augmentasi | Albumentations |
| Numerik | NumPy, Scikit-learn |

---

## Cara Menggunakan

### Opsi A — Google Colab (Direkomendasikan)

1. Upload folder project ke Google Drive
2. Buka `notebooks/GeoAI_Segmentasi_Objek.ipynb` di Colab
3. Aktifkan GPU: Runtime → Change runtime type → **T4 GPU**
4. Sesuaikan `DRIVE_ROOT` di **STEP 2**
5. Jalankan semua sel secara berurutan

> Notebook sudah-dieksekusi tersedia di `notebooks/GeoAI_Segmentasi_Objek_executed.ipynb` untuk preview hasil tanpa menjalankan ulang.

### Opsi B — Lokal (Python ≥ 3.10)

```bash
pip install -r requirements.txt

# 1. Edit src/config.py — sesuaikan PATH_TRAIN_X, PATH_TRAIN_Y, dll.

# 2. Persiapan data (tiling + rasterisasi)
python src/data_preparation.py

# 3. Training
python src/train.py

# 4. Prediksi pada citra baru
python src/predict.py /path/ke/citra.tif

# 5. Evaluasi metrik
python src/accuracy_assessment.py
```

---

## Pipeline Lengkap

| Step | File | Deskripsi |
|:----:|------|-----------|
| 1 | `data_preparation.py` | Tiling citra GeoTIFF & rasterisasi label Shapefile |
| 2 | `data_preparation.py` | Normalisasi piksel → simpan sebagai numpy array |
| 3 | `augmentation.py` | Flip, rotasi, affine, brightness/contrast |
| 4 | `model_unet.py` | Definisi arsitektur U-Net |
| 5 | `train.py` | Training dengan EarlyStopping & ReduceLROnPlateau |
| 6 | `predict.py` | Inferensi per tile pada citra baru |
| 7 | `accuracy_assessment.py` | Hitung IoU, Dice/F1, Precision, Recall, OA |
| 8 | `predict.py` | Gabungkan tile prediksi → mosaic GeoTIFF |

---

## Konfigurasi (`src/config.py`)

```python
TILE_SIZE         = 256   # Ukuran tile dalam piksel
INPUT_CHANNELS    = 3     # RGB=3; multispektral: sesuaikan
EPOCHS            = 50    # Maksimum epoch
BATCH_SIZE        = 8     # Kurangi jika VRAM tidak cukup
PATIENCE          = 5     # Early stopping patience
THRESHOLD         = 0.5   # Default binarisasi (override saat predict)
NUM_AUGMENTATIONS = 3     # Jumlah augmentasi per sampel
```

---

## Struktur Project

```
segmentasi-objek-otomatis-deep-learning/
├── assets/                         ← Visualisasi hasil (untuk README)
├── Data Simulasi/                  ← Data input (.tif, .shp)
├── Hasil/                          ← Model, tiles, prediksi output
├── notebooks/
│   ├── GeoAI_Segmentasi_Objek.ipynb          ← Notebook utama
│   ├── GeoAI_Segmentasi_Objek_executed.ipynb ← Sudah dieksekusi
│   ├── GeoAI_Grid_Search.ipynb               ← Hyperparameter tuning
│   └── GeoAI_Grid_Search_executed.ipynb      ← Grid search results
├── src/
│   ├── config.py             ← Konfigurasi terpusat
│   ├── data_preparation.py   ← Tiling & rasterisasi
│   ├── augmentation.py       ← Augmentasi Albumentations
│   ├── model_unet.py         ← Arsitektur U-Net
│   ├── train.py              ← Pipeline training
│   ├── predict.py            ← Inferensi & mosaic
│   └── accuracy_assessment.py ← Evaluasi metrik
└── requirements.txt
```

---

## Referensi

- Ronneberger, O., Fischer, P., & Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). MICCAI.
- [GeoTile](https://github.com/geoai-lab/geotile) — Tiling & mosaicking GeoTIFF
- [Albumentations](https://albumentations.ai) — Fast image augmentation library
# segmentasi-objek-otomatis-deep-learning
