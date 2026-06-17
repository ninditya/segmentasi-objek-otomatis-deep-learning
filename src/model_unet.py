"""
Modul 5: Arsitektur U-Net untuk Segmentasi Geospasial

U-Net (Ronneberger et al., 2015) — arsitektur encoder-decoder
dengan skip connections untuk segmentasi semantik citra resolusi tinggi.

Struktur:
  Encoder (3 blok): Conv2D → Dropout → Conv2D → MaxPool
  Bottleneck      : Conv2D × 2
  Decoder (3 blok): Conv2DTranspose × 2 + Concatenate (skip)
  Output head     : Conv2D(1×1) → sigmoid
"""

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D,
    Conv2DTranspose, Concatenate, Dropout,
)

from config import INPUT_SHAPE


def _blok_encoder(x, filters: int, dropout: float = 0.25):
    """Dua Conv2D + simpan skip connection sebelum MaxPool."""
    x = Conv2D(filters, (3, 3), activation="relu", padding="same")(x)
    x = Dropout(dropout)(x)
    skip = Conv2D(filters, (3, 3), activation="relu", padding="same")(x)
    out  = MaxPooling2D((2, 2))(skip)
    return out, skip


def _blok_decoder(x, skip, filters: int, dropout: float = 0.5):
    """Conv2DTranspose (upsample) + skip connection + Conv2DTranspose."""
    x = Conv2DTranspose(filters, (3, 3), activation="relu", padding="same")(x)
    x = Dropout(dropout)(x)
    x = Conv2DTranspose(filters, (3, 3), strides=(2, 2), activation="relu", padding="same")(x)
    x = Concatenate()([x, skip])
    return x


def buat_unet(input_shape: tuple = INPUT_SHAPE) -> Model:
    """
    Bangun dan compile model U-Net.

    Args:
        input_shape: (tinggi, lebar, jumlah_band), default dari config

    Returns:
        model Keras yang sudah di-compile
    """
    x_in = Input(shape=input_shape)

    # ── Encoder ──────────────────────────────────────────────────────────────
    x, skip1 = _blok_encoder(x_in, filters=32, dropout=0.25)
    x, skip2 = _blok_encoder(x,    filters=32, dropout=0.25)
    x, skip3 = _blok_encoder(x,    filters=64, dropout=0.25)

    # ── Bottleneck ────────────────────────────────────────────────────────────
    x = Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = Dropout(0.5)(x)
    x = Conv2D(64, (3, 3), activation="relu", padding="same")(x)

    # ── Decoder ───────────────────────────────────────────────────────────────
    x = _blok_decoder(x, skip3, filters=64)
    x = _blok_decoder(x, skip2, filters=64)
    x = _blok_decoder(x, skip1, filters=32)

    # Lapisan output tambahan sebelum head
    x = Conv2DTranspose(32, (3, 3), activation="relu", padding="same")(x)
    x = Dropout(0.5)(x)
    x = Conv2DTranspose(32, (3, 3), activation="relu", padding="same")(x)

    # ── Output head ───────────────────────────────────────────────────────────
    x = Conv2D(32, (1, 1), activation="relu",    padding="same")(x)
    x = Conv2D(32, (1, 1), activation="relu",    padding="same")(x)
    x_out = Conv2D(1,  (1, 1), activation="sigmoid", padding="same")(x)

    model = Model(inputs=x_in, outputs=x_out, name="UNet_GeoAI")
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model = buat_unet()
    model.summary()
