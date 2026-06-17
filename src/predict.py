"""
Modul 6 & 8: Prediksi Hasil dan Penggabungan Tiles

Pipeline:
  1. Load model terlatih (.h5)
  2. Generate tile dari citra baru (full scene)
  3. Prediksi per tile → binerisasi (threshold)
  4. Simpan tile prediksi ke disk
  5. Gabungkan tile menjadi mosaic raster GeoTIFF
  6. Visualisasi hasil akhir
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from tensorflow.keras.models import load_model
from geotile import GeoTile, mosaic as geotile_mosaic

from config import (
    MODEL_PATH, PRED_TILES_DIR, MOSAIC_OUTPUT,
    THRESHOLD, STRIDE_X, STRIDE_Y,
)


def prediksi_citra(
    path_citra: str,
    model_path: str = MODEL_PATH,
    threshold: float = THRESHOLD,
    stride_x: int = STRIDE_X,
    stride_y: int = STRIDE_Y,
) -> np.ndarray:
    """
    Prediksi segmentasi untuk satu scene citra GeoTIFF.

    Returns:
        pred: array biner (N, H, W, 1) hasil prediksi per tile
    """
    print(f"[INFO] Memuat model dari: {model_path}")
    model = load_model(model_path)

    print(f"[INFO] Membaca citra: {path_citra}")
    gt = GeoTile(path_citra)
    print(f"      Metadata: {gt.meta}")

    gt.generate_tiles(save_tiles=False, stride_x=stride_x, stride_y=stride_y)
    gt.convert_nan_to_zero()
    gt.normalize_tiles()

    print(f"      Shape tile data: {gt.tile_data.shape}")
    print(f"      Rentang nilai  : {gt.tile_data.min():.4f} – {gt.tile_data.max():.4f}")

    print("[INFO] Melakukan prediksi …")
    pred = model.predict(gt.tile_data, verbose=1)
    pred = (pred > threshold).astype(np.uint8)
    print(f"[INFO] Shape prediksi: {pred.shape}")

    return pred, gt


def simpan_dan_mosaic(
    pred: np.ndarray,
    gt: GeoTile,
    pred_tiles_dir: str = PRED_TILES_DIR,
    mosaic_output: str = MOSAIC_OUTPUT,
) -> str:
    """
    Simpan tile prediksi ke disk, lalu gabungkan jadi satu raster mosaic.

    Returns:
        path file mosaic hasil
    """
    os.makedirs(pred_tiles_dir, exist_ok=True)

    gt.tile_data = pred
    gt.save_tiles(pred_tiles_dir)
    print(f"[INFO] Tile prediksi tersimpan di: {pred_tiles_dir}")

    print("[INFO] Menggabungkan tile menjadi mosaic …")
    geotile_mosaic(pred_tiles_dir, mosaic_output)
    print(f"[INFO] Mosaic tersimpan di: {mosaic_output}")

    return mosaic_output


def plot_prediksi_acak(
    pred: np.ndarray,
    y_true: np.ndarray | None = None,
    n: int = 3,
) -> None:
    """Tampilkan n tile prediksi (opsional: bandingkan dengan ground truth)."""
    kolom = 3 if y_true is not None else 1
    fig, axes = plt.subplots(n, kolom, figsize=(5 * kolom, 4 * n))
    if n == 1:
        axes = [axes]

    for row in range(n):
        idx = np.random.randint(0, pred.shape[0])
        axes[row][0].imshow(pred[idx, :, :, 0], cmap="gray")
        axes[row][0].set_title(f"Prediksi #{idx}")
        axes[row][0].axis("off")

        if y_true is not None and kolom > 1:
            axes[row][1].imshow(y_true[idx, :, :, 0], cmap="gray")
            axes[row][1].set_title(f"Ground Truth #{idx}")
            axes[row][1].axis("off")

    plt.tight_layout()
    plt.show()


def plot_mosaic(mosaic_path: str) -> None:
    """Tampilkan hasil mosaic akhir."""
    with rasterio.open(mosaic_path) as src:
        img = src.read(1)

    plt.figure(figsize=(10, 10))
    plt.imshow(img, cmap="gray")
    plt.colorbar(label="Kelas (0=Background, 1=Objek)")
    plt.title("Hasil Prediksi Mosaic", fontsize=14)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def jalankan_prediksi(path_citra: str, path_ground_truth_npy: str | None = None) -> None:
    pred, gt = prediksi_citra(path_citra)

    y_true = None
    if path_ground_truth_npy and os.path.exists(path_ground_truth_npy):
        y_true = np.load(path_ground_truth_npy).astype("uint8")

    plot_prediksi_acak(pred, y_true)
    simpan_dan_mosaic(pred, gt)
    plot_mosaic(MOSAIC_OUTPUT)


if __name__ == "__main__":
    import sys
    path_input = sys.argv[1] if len(sys.argv) > 1 else None
    if path_input is None:
        print("[ERROR] Berikan path citra sebagai argumen: python predict.py /path/ke/citra.tif")
    else:
        jalankan_prediksi(path_input)
