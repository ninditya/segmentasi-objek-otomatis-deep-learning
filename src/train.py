"""
Modul 5 (lanjutan): Training Model U-Net

Pipeline lengkap:
  1. Load data numpy (train + test)
  2. Augmentasi data training
  3. Bangun model U-Net
  4. Training dengan EarlyStopping + ModelCheckpoint
  5. Plot kurva loss
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from config import (
    X_TRAIN_NPY, Y_TRAIN_NPY, X_TEST_NPY, Y_TEST_NPY,
    MODEL_PATH, EPOCHS, BATCH_SIZE, PATIENCE,
)
from augmentation import augmentasi_dataset
from model_unet import buat_unet


def _callbacks(model_path: str = MODEL_PATH) -> list:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        model_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
        mode="min",
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        verbose=1,
        mode="min",
        restore_best_weights=True,
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=max(2, PATIENCE // 2),
        verbose=1,
        min_lr=1e-6,
    )
    return [checkpoint, early_stop, reduce_lr]


def plot_kurva_loss(history: tf.keras.callbacks.History) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"],     label="Loss Training",   linewidth=2)
    plt.plot(history.history["val_loss"], label="Loss Validasi",   linewidth=2, linestyle="--")
    plt.title("Kurva Loss Model U-Net", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (Binary Cross-Entropy)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(os.path.dirname(MODEL_PATH), "kurva_loss.png")
    plt.savefig(plot_path, dpi=150)
    print(f"[INFO] Kurva loss disimpan → {plot_path}")
    plt.show()


def jalankan_training(
    lakukan_augmentasi: bool = True,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> tf.keras.callbacks.History:
    # 1. Load data
    print("[1/4] Memuat data numpy …")
    X_train = np.load(X_TRAIN_NPY)
    y_train = np.load(Y_TRAIN_NPY)
    X_test  = np.load(X_TEST_NPY)
    y_test  = np.load(Y_TEST_NPY)
    print(f"      Train: {X_train.shape} | Test: {X_test.shape}")

    # 2. Augmentasi
    if lakukan_augmentasi:
        print("[2/4] Augmentasi data training …")
        X_train, y_train = augmentasi_dataset(X_train, y_train)
    else:
        print("[2/4] Augmentasi dilewati.")

    # 3. Bangun model
    print("[3/4] Membangun model U-Net …")
    model = buat_unet()
    model.summary()

    # 4. Training
    print("[4/4] Training dimulai …")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
        callbacks=_callbacks(),
    )

    print(f"\n[SELESAI] Model terbaik tersimpan di: {MODEL_PATH}")
    plot_kurva_loss(history)

    return history


if __name__ == "__main__":
    jalankan_training()
