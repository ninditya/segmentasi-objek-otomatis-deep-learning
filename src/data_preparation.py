"""
Modul 1 & 2: Persiapan Data dan Generate Tiles & Mask

Alur:
  1. Tiling citra raster (.tif) menggunakan GeoTile
  2. Rasterisasi vektor label (.shp) menjadi raster mask
  3. Normalisasi dan simpan ke format numpy (.npy)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from geotile import GeoTile

from config import (
    PATH_TRAIN_X, PATH_TRAIN_Y, PATH_TEST_X, PATH_TEST_Y,
    HASIL_DIR, TRAIN_X_TILES, TRAIN_Y_TILES, TEST_X_TILES, TEST_Y_TILES,
    X_TRAIN_NPY, Y_TRAIN_NPY, X_TEST_NPY, Y_TEST_NPY,
    TILE_SIZE, STRIDE_X, STRIDE_Y,
)


def _buat_direktori(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def generate_tiles_dan_mask(
    path_x: str,
    path_y: str,
    tile_dir_x: str,
    tile_dir_y: str,
    raster_mask_path: str,
    prefix: str = "tile_",
) -> tuple[GeoTile, GeoTile]:
    """
    Potong citra dan label menjadi tile, lalu simpan ke disk.

    Returns: (gt_x, gt_y) — objek GeoTile untuk citra dan mask.
    """
    _buat_direktori(tile_dir_x, tile_dir_y)

    gt_x = GeoTile(path_x)
    print(f"[INFO] Metadata citra: {gt_x.meta}")

    # Tiling citra
    gt_x.generate_tiles(tile_dir_x, prefix=prefix)

    # Rasterisasi label shapefile → raster mask
    gt_x.rasterization(path_y, raster_mask_path)

    # Tiling mask
    gt_y = GeoTile(raster_mask_path)
    gt_y.generate_tiles(tile_dir_y, prefix=prefix)

    return gt_x, gt_y


def proses_ke_numpy(
    gt_x: GeoTile,
    gt_y: GeoTile,
    save_path_x: str,
    save_path_y: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate tile dalam memori, normalisasi, dan simpan ke .npy.
    """
    gt_x.generate_tiles(save_tiles=False, stride_x=STRIDE_X, stride_y=STRIDE_Y)
    gt_y.generate_tiles(save_tiles=False, stride_x=STRIDE_X, stride_y=STRIDE_Y)

    gt_x.convert_nan_to_zero()
    gt_y.convert_nan_to_zero()

    gt_x.normalize_tiles()

    print(f"[INFO] Rentang nilai X: min={gt_x.tile_data.min():.4f}, max={gt_x.tile_data.max():.4f}")
    print(f"[INFO] Shape X: {gt_x.tile_data.shape} | Shape Y: {gt_y.tile_data.shape}")

    gt_x.save_numpy(save_path_x)
    gt_y.save_numpy(save_path_y)

    print(f"[INFO] Tersimpan → {save_path_x}")
    print(f"[INFO] Tersimpan → {save_path_y}")

    return gt_x.tile_data, gt_y.tile_data


def load_data(
    x_path: str = X_TRAIN_NPY,
    y_path: str = Y_TRAIN_NPY,
) -> tuple[np.ndarray, np.ndarray]:
    X = np.load(x_path)
    y = np.load(y_path)
    print(f"[INFO] X: shape={X.shape}, dtype={X.dtype}, min={X.min():.4f}, max={X.max():.4f}")
    print(f"[INFO] y: shape={y.shape}, dtype={y.dtype}")
    return X, y


def plot_sampel(X: np.ndarray, y: np.ndarray, n: int = 3) -> None:
    """Tampilkan n pasang citra–mask acak."""
    indices = np.random.randint(0, X.shape[0], size=n)
    fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n))
    for row, idx in enumerate(indices):
        axes[row, 0].imshow(X[idx, :, :, :3])
        axes[row, 0].set_title(f"Citra #{idx}")
        axes[row, 0].axis("off")
        axes[row, 1].imshow(y[idx, :, :, 0], cmap="gray")
        axes[row, 1].set_title(f"Mask #{idx}")
        axes[row, 1].axis("off")
    plt.tight_layout()
    plt.show()


def jalankan_persiapan_data() -> None:
    """Eksekusi lengkap pipeline persiapan data (train + test)."""
    _buat_direktori(HASIL_DIR)

    raster_mask_train = os.path.join(HASIL_DIR, "y_train_raster.tif")
    raster_mask_test  = os.path.join(HASIL_DIR, "y_test_raster.tif")

    print("=" * 50)
    print(">>> PROSES DATA TRAINING")
    gt_train_x, gt_train_y = generate_tiles_dan_mask(
        PATH_TRAIN_X, PATH_TRAIN_Y,
        TRAIN_X_TILES, TRAIN_Y_TILES,
        raster_mask_train, prefix="train_",
    )
    proses_ke_numpy(gt_train_x, gt_train_y, X_TRAIN_NPY, Y_TRAIN_NPY)

    print("=" * 50)
    print(">>> PROSES DATA TEST")
    gt_test_x, gt_test_y = generate_tiles_dan_mask(
        PATH_TEST_X, PATH_TEST_Y,
        TEST_X_TILES, TEST_Y_TILES,
        raster_mask_test, prefix="test_",
    )
    proses_ke_numpy(gt_test_x, gt_test_y, X_TEST_NPY, Y_TEST_NPY)

    print("=" * 50)
    print(">>> VERIFIKASI DATA")
    X_train, y_train = load_data(X_TRAIN_NPY, Y_TRAIN_NPY)
    plot_sampel(X_train, y_train)


if __name__ == "__main__":
    jalankan_persiapan_data()
