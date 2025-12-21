import sys
from pathlib import Path

# Make project root importable
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

import numpy as np
import joblib
import tensorflow_datasets as tfds

from sklearn.linear_model import LogisticRegression
from skimage.feature import hog

from preprocess import fix_emnist_orientation

MODELS_DIR = BASE_DIR / "models"
MODEL_OUT = MODELS_DIR / "letters_logreg.pkl"


def hog_features(img28):
    return hog(
        img28,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    ).astype(np.float32)


def main():
    MODELS_DIR.mkdir(exist_ok=True)

    ds_train, _ = tfds.load("emnist/letters", split=["train", "test"], as_supervised=True)

    X, y = [], []
    for img, label in tfds.as_numpy(ds_train.take(60000)):
        img = np.squeeze(img).astype(np.uint8)
        img = fix_emnist_orientation(img)
        X.append(hog_features(img))
        y.append(int(label) - 1)  # 1..26 -> 0..25

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    clf = LogisticRegression(max_iter=2000, n_jobs=-1, multi_class="multinomial")
    clf.fit(X, y)

    joblib.dump(clf, MODEL_OUT)
    print("Saved:", MODEL_OUT)


if __name__ == "__main__":
    main()
