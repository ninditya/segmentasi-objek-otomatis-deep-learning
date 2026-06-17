"""
Konfigurasi terpusat untuk project GeoAI Segmentasi Objek.
Ubah nilai di sini sesuai dengan path data dan kebutuhan training.

MODE:
  - "gpu_local"  → GPU Apple Metal M-series (direkomendasikan untuk lokal)
  - "gpu_colab"  → Google Colab T4/A100
  - "cpu_local"  → CPU only, epoch sedikit, untuk debugging cepat
"""

import os

# ─── MODE EKSEKUSI ────────────────────────────────────────────────────────────
# "gpu_local" untuk M4 Metal, "gpu_colab" untuk Colab, "cpu_local" untuk debug
MODE = "gpu_local"

# ─── PATHS ────────────────────────────────────────────────────────────────────

# Root project (otomatis dihitung dari lokasi file ini)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HASIL_DIR = os.path.join(BASE_DIR, "Hasil")

# Input raster dan vektor
PATH_TRAIN_X = os.path.join(BASE_DIR, "Data Simulasi", "Training", "train.tif")
PATH_TRAIN_Y = os.path.join(BASE_DIR, "Data Simulasi", "Training", "train.shp")
PATH_TEST_X  = os.path.join(BASE_DIR, "Data Simulasi", "Testing",  "test.tif")
PATH_TEST_Y  = os.path.join(BASE_DIR, "Data Simulasi", "Testing",  "test.shp")

# Direktori tile hasil tiling
TRAIN_X_TILES = os.path.join(HASIL_DIR, "train_x_tiles")
TRAIN_Y_TILES = os.path.join(HASIL_DIR, "train_y_tiles")
TEST_X_TILES  = os.path.join(HASIL_DIR, "test_x_tiles")
TEST_Y_TILES  = os.path.join(HASIL_DIR, "test_y_tiles")

# File numpy terproses
X_TRAIN_NPY = os.path.join(HASIL_DIR, "X_train.npy")
Y_TRAIN_NPY = os.path.join(HASIL_DIR, "y_train.npy")
X_TEST_NPY  = os.path.join(HASIL_DIR, "X_test.npy")
Y_TEST_NPY  = os.path.join(HASIL_DIR, "y_test.npy")

# Output model dan prediksi
MODEL_PATH      = os.path.join(HASIL_DIR, "best_weight.h5")
PRED_TILES_DIR  = os.path.join(HASIL_DIR, "prediction_tiles")
MOSAIC_OUTPUT   = os.path.join(HASIL_DIR, "hasil_prediksi.tif")

# ─── PREPROCESSING ────────────────────────────────────────────────────────────

TILE_SIZE   = 256       # ukuran tile (piksel)
STRIDE_X    = 128       # 50% overlap → ~3.5x lebih banyak tile (naikkan ke 256 jika RAM terbatas)
STRIDE_Y    = 128

# ─── AUGMENTASI ───────────────────────────────────────────────────────────────

NUM_AUGMENTATIONS = 5   # lebih banyak variasi augmentasi per tile
FILTER_EMPTY_TILES = True  # buang tile yang 100% background saat training

# ─── MODEL & TRAINING ─────────────────────────────────────────────────────────

INPUT_CHANNELS = 3      # jumlah band (RGB = 3, multispektral sesuaikan)
INPUT_SHAPE    = (TILE_SIZE, TILE_SIZE, INPUT_CHANNELS)

# Setting otomatis berdasarkan MODE
if MODE == "cpu_local":
    EPOCHS     = 10
    BATCH_SIZE = 4
    PATIENCE   = 3
elif MODE == "gpu_local":   # Apple M-series Metal
    EPOCHS     = 50
    BATCH_SIZE = 8
    PATIENCE   = 7
else:                       # gpu_colab
    EPOCHS     = 100
    BATCH_SIZE = 16
    PATIENCE   = 10

LEARNING_RATE = 1e-3

# ─── PREDIKSI ─────────────────────────────────────────────────────────────────

# Threshold 0.5 adalah default; akan di-tune otomatis saat evaluasi
# (lihat STEP 9 notebook — cari threshold yang maksimalkan F1)
THRESHOLD = 0.5
