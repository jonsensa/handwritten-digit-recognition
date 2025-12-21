import sys
from pathlib import Path
# Add project root to Python path BEFORE importing preprocess
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))
import json
import tensorflow as tf
import tensorflow_datasets as tfds

from preprocess import fix_emnist_orientation

MODELS_DIR = BASE_DIR / "models"
MODEL_OUT = MODELS_DIR / "lettersrecognise.keras"
META_OUT = MODELS_DIR / "letters_meta.json"


def load_emnist_letters():
    """
    TFDS EMNIST letters:
    - Images: 28x28x1
    - Labels: usually 1..26 so we shift to 0..25
    """
    ds_train, ds_test = tfds.load(
        "emnist/letters",
        split=["train", "test"],
        as_supervised=True
    )

    def prep(image, label):
        # image: (28,28,1) -> (28,28)
        image = tf.squeeze(image, axis=-1)
        image = tf.cast(image, tf.uint8)

        # Fix orientation (common EMNIST rotation/flip issue)
        image = tf.numpy_function(lambda x: fix_emnist_orientation(x), [image], tf.uint8)
        image.set_shape((28, 28))

        # Normalize to [0,1], add channel back
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.expand_dims(image, axis=-1)  # (28,28,1)

        # 1..26 -> 0..25
        label = tf.cast(label, tf.int32) - 1
        return image, label

    ds_train = (
        ds_train
        .map(prep, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(10000)
        .batch(256)
        .prefetch(tf.data.AUTOTUNE)
    )

    ds_test = (
        ds_test
        .map(prep, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(256)
        .prefetch(tf.data.AUTOTUNE)
    )

    return ds_train, ds_test


def build_cnn():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(26, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def main():
    MODELS_DIR.mkdir(exist_ok=True)

    ds_train, ds_test = load_emnist_letters()
    model = build_cnn()

    model.fit(
        ds_train,
        validation_data=ds_test,
        epochs=8,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)]
    )

    model.save(MODEL_OUT)

    meta = {
        "classes": [chr(ord("A") + i) for i in range(26)],
        "notes": "labels 0..25 -> A..Z; applied EMNIST rotate+flip fix"
    }
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("Saved:", MODEL_OUT)
    print("Saved:", META_OUT)


if __name__ == "__main__":
    main()
