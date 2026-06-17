"""
Modul 7: Accuracy Assessment

Menghitung metrik evaluasi standar segmentasi:
  - Precision (Presisi)
  - Recall    (Sensitivitas)
  - F1-Score  (Dice)
  - IoU       (Intersection over Union / Jaccard Index)
  - Overall Accuracy
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def hitung_metrik(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """
    Hitung metrik dari dua array biner (nilai 0 atau 1).

    Args:
        y_true: ground truth, sembarang shape
        y_pred: prediksi,     sembarang shape (harus sama dengan y_true)

    Returns:
        dict berisi precision, recall, f1_score, iou, overall_accuracy
    """
    gt   = y_true.ravel().astype(np.uint8)
    pred = y_pred.ravel().astype(np.uint8)

    TP = int(np.sum((gt == 1) & (pred == 1)))
    FP = int(np.sum((gt == 0) & (pred == 1)))
    FN = int(np.sum((gt == 1) & (pred == 0)))
    TN = int(np.sum((gt == 0) & (pred == 0)))

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    iou       = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0.0
    oa        = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0.0

    return {
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "Precision":          round(precision, 4),
        "Recall":             round(recall,    4),
        "F1-Score (Dice)":    round(f1,        4),
        "IoU (Jaccard)":      round(iou,       4),
        "Overall Accuracy":   round(oa,        4),
    }


def tampilkan_metrik(metrik: dict) -> None:
    """Cetak tabel metrik ke konsol."""
    print("\n" + "=" * 42)
    print("        HASIL ACCURACY ASSESSMENT")
    print("=" * 42)
    label_map = {
        "Precision":        "Precision        ",
        "Recall":           "Recall           ",
        "F1-Score (Dice)":  "F1-Score (Dice)  ",
        "IoU (Jaccard)":    "IoU (Jaccard)    ",
        "Overall Accuracy": "Overall Accuracy ",
    }
    for key, label in label_map.items():
        nilai = metrik[key]
        bar   = "█" * int(nilai * 20)
        print(f"  {label}: {nilai:.4f}  {bar}")
    print("-" * 42)
    print(f"  TP={metrik['TP']:,}  FP={metrik['FP']:,}  FN={metrik['FN']:,}  TN={metrik['TN']:,}")
    print("=" * 42 + "\n")


def plot_metrik(metrik: dict) -> None:
    """Bar chart metrik akurasi."""
    keys   = ["Precision", "Recall", "F1-Score (Dice)", "IoU (Jaccard)", "Overall Accuracy"]
    values = [metrik[k] for k in keys]
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#937860"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(keys, values, color=colors, edgecolor="white", linewidth=1.2)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Nilai Metrik", fontsize=12)
    ax.set_title("Accuracy Assessment – Segmentasi Objek", fontsize=14, fontweight="bold")
    ax.axhline(y=0.8, color="gray", linestyle="--", alpha=0.5, label="Target 0.80")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(metrik: dict) -> None:
    """Visualisasi confusion matrix 2×2."""
    cm = np.array([
        [metrik["TN"], metrik["FP"]],
        [metrik["FN"], metrik["TP"]],
    ])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im)

    tick_labels = ["Background (0)", "Objek (1)"]
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=tick_labels, yticklabels=tick_labels,
        xlabel="Prediksi", ylabel="Ground Truth",
        title="Confusion Matrix",
    )
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12)

    plt.tight_layout()
    plt.show()


def jalankan_evaluasi(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    y_true = y_true.astype("uint8")
    y_pred = y_pred.astype("uint8")

    metrik = hitung_metrik(y_true, y_pred)
    tampilkan_metrik(metrik)
    plot_metrik(metrik)
    plot_confusion_matrix(metrik)
    return metrik


if __name__ == "__main__":
    import numpy as np
    from config import Y_TEST_NPY, MODEL_PATH, X_TEST_NPY, THRESHOLD
    from tensorflow.keras.models import load_model

    X_test = np.load(X_TEST_NPY)
    y_test = np.load(Y_TEST_NPY).astype("uint8")

    model   = load_model(MODEL_PATH)
    y_pred  = model.predict(X_test, verbose=1)
    y_pred  = (y_pred > THRESHOLD).astype("uint8")

    jalankan_evaluasi(y_test, y_pred)
