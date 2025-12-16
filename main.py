#Neural network that recognises digits.
import os
import numpy as np # numpy arrays
import matplotlib.pyplot as plt # for visualisation
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
from PIL import Image

mnist = tf.keras.datasets.mnist
def load_custom_digits(folder="custom_digits"):
    images = []
    labels = []

    for digit in range(10):
        digit_folder = os.path.join(folder, str(digit))
        if not os.path.exists(digit_folder):
            continue

        for file in os.listdir(digit_folder):
            if file.endswith(".png"):
                path = os.path.join(digit_folder, file)

                img = Image.open(path).convert("L")
                img = img.resize((28, 28))
                img = tf.keras.utils.normalize(
                    np.array(img).astype("float32"), axis=0
                )

                # invert if background is white
                if np.mean(img) > 0.5:
                    img = 1.0 - img

                images.append(img)
                labels.append(digit)

    return np.array(images), np.array(labels)


(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = tf.keras.utils.normalize(x_train, axis=1)
custom_x, custom_y = load_custom_digits()

if len(custom_x) > 0:
    print(f"Loaded {len(custom_x)} custom handwritten samples")

    # reshape MNIST for CNN
    x_train_cnn = x_train.reshape(-1, 28, 28, 1)

    # reshape custom data
    custom_x = custom_x.reshape(-1, 28, 28, 1)

    # combine MNIST + custom
    x_train_cnn = np.concatenate([x_train_cnn, custom_x])
    y_train_combined = np.concatenate([y_train, custom_y])
else:
    x_train_cnn = x_train.reshape(-1, 28, 28, 1)
    y_train_combined = y_train

x_test = tf.keras.utils.normalize(x_test, axis=1)

model = tf.keras.models.Sequential([
    tf.keras.layers.Reshape((28,28,1), input_shape=(28,28)),
    tf.keras.layers.Conv2D(32, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.history = model.fit(
    x_train_cnn,
    y_train_combined,
    epochs=3,          # small number is IMPORTANT
    validation_split=0.2,
    shuffle=True
)
 #Adding validation, which enables learning curves. Training call

dl_preds = model.predict(x_test)
dl_preds = np.argmax(dl_preds, axis=1)

print("Deep Learning Accuracy:", accuracy_score(y_test, dl_preds))
print(classification_report(y_test, dl_preds))
print(confusion_matrix(y_test, dl_preds))

# Baseline Machine Learning model
X_train_ml = x_train.reshape(len(x_train), -1)
X_test_ml = x_test.reshape(len(x_test), -1)

ml_model = LogisticRegression(max_iter=1000)
ml_model.fit(X_train_ml, y_train)

ml_preds = ml_model.predict(X_test_ml)
print("Logistic Regression Accuracy:", accuracy_score(y_test, ml_preds))

# Cross-validation
cv_scores = cross_val_score(ml_model, X_train_ml, y_train, cv=5)
print("Logistic Regression CV Accuracy:", cv_scores.mean())

model.save('digitsrecognise.keras')
model.save("digitsrecognise_finetuned.keras")


#png loading
image_number = 1
# while os.path.isfile(f"digits/digit{image_number}.png"):
#     try:
#         img = tf.keras.utils.load_img(
#             f"digits/digit{image_number}.png",
#             color_mode="grayscale",
#             target_size=(28, 28)
#         )

#         img = tf.keras.utils.img_to_array(img)
#         img = img / 255.0

#         # invert first (based on original grayscale)
#         if np.mean(img) > 0.5:
#             img = 1.0 - img

#         # then binarize
#         img = (img > 0.3).astype("float32")


#         img = np.expand_dims(img, axis=0)

#         prediction = model.predict(img)
#         print(f"This digit is probably a {np.argmax(prediction)}")

#         plt.imshow(img[0, :, :, 0], cmap=plt.cm.binary)
#         plt.show()

#     except Exception as e:
#         print("Error!", e)

#     finally:
#         image_number += 1
import joblib
joblib.dump(ml_model, "logreg_model.pkl")
