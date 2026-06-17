"""
Modul 4: Augmentasi Data

Menerapkan transformasi geometrik dan radiometrik pada tile citra
training untuk memperbanyak dan memperkaya dataset.
"""

import numpy as np
import matplotlib.pyplot as plt
import albumentations as A

from config import NUM_AUGMENTATIONS


# Pipeline augmentasi standar untuk citra geospasial
TRANSFORM = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=45, p=0.5),
    A.Affine(scale=(0.8, 1.2), p=0.4),
    A.Affine(translate_percent=(-0.1, 0.1), p=0.4),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2),
])


def augmentasi_dataset(
    X: np.ndarray,
    y: np.ndarray,
    num_augmentations: int = NUM_AUGMENTATIONS,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Buat versi ter-augmentasi dari X dan y, lalu gabungkan dengan data asli.

    Args:
        X: array citra  (N, H, W, C), float32 ternormalisasi
        y: array mask   (N, H, W, 1), int/float
        num_augmentations: jumlah sampel augmentasi per gambar asli
        seed: random seed untuk reproducibility

    Returns:
        X_aug, y_aug — array gabungan (asli + augmentasi), sudah diacak
    """
    np.random.seed(seed)

    aug_images: list[np.ndarray] = []
    aug_masks:  list[np.ndarray] = []

    total = X.shape[0]
    for i in range(total):
        image = X[i]
        mask  = y[i].astype(np.int32)

        for _ in range(num_augmentations):
            augmented = TRANSFORM(image=image, mask=mask)
            aug_images.append(augmented["image"])
            aug_masks.append(augmented["mask"])

        if (i + 1) % max(1, total // 5) == 0:
            print(f"  [augmentasi] {i + 1}/{total} gambar diproses")

    aug_images_arr = np.array(aug_images, dtype=X.dtype)
    aug_masks_arr  = np.array(aug_masks,  dtype=y.dtype)

    # Gabungkan data asli + augmentasi
    X_combined = np.concatenate([X, aug_images_arr], axis=0)
    y_combined = np.concatenate([y, aug_masks_arr],  axis=0)

    # Acak urutan
    idx = np.random.permutation(X_combined.shape[0])
    X_combined = X_combined[idx]
    y_combined = y_combined[idx]

    print(f"[INFO] Sebelum augmentasi: {X.shape[0]} sampel")
    print(f"[INFO] Setelah augmentasi : {X_combined.shape[0]} sampel")

    return X_combined, y_combined


def plot_hasil_augmentasi(
    X_ori: np.ndarray,
    y_ori: np.ndarray,
    X_aug: np.ndarray,
    y_aug: np.ndarray,
    n: int = 3,
) -> None:
    """Bandingkan n tile asli dengan versi augmentasinya."""
    fig, axes = plt.subplots(n, 4, figsize=(14, 4 * n))
    kolom = ["Citra Asli", "Mask Asli", "Citra Augmentasi", "Mask Augmentasi"]
    for ax, col in zip(axes[0], kolom):
        ax.set_title(col, fontweight="bold")

    for row in range(n):
        idx_ori = np.random.randint(0, X_ori.shape[0])
        idx_aug = np.random.randint(X_ori.shape[0], X_aug.shape[0])

        axes[row, 0].imshow(X_ori[idx_ori, :, :, :3])
        axes[row, 1].imshow(y_ori[idx_ori, :, :, 0], cmap="gray")
        axes[row, 2].imshow(X_aug[idx_aug, :, :, :3])
        axes[row, 3].imshow(y_aug[idx_aug, :, :, 0], cmap="gray")

        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    import numpy as np
    from config import X_TRAIN_NPY, Y_TRAIN_NPY

    X = np.load(X_TRAIN_NPY)
    y = np.load(Y_TRAIN_NPY)

    X_aug, y_aug = augmentasi_dataset(X, y)
    plot_hasil_augmentasi(X, y, X_aug, y_aug)
