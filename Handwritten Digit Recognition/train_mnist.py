import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models


def load_preprocess_mnist():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    return (x_train, y_train), (x_test, y_test)


def build_cnn_model(input_shape):
    model = models.Sequential(
        [
            layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_sample_predictions(x_test, y_test, y_pred):
    plt.figure(figsize=(10, 8))
    indices = np.arange(16)
    for i, idx in enumerate(indices):
        plt.subplot(4, 4, i + 1)
        plt.imshow(x_test[idx].squeeze(), cmap="gray")
        plt.title(f"True: {y_test[idx]} / Pred: {y_pred[idx]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def main():
    (x_train, y_train), (x_test, y_test) = load_preprocess_mnist()
    print("Training samples:", x_train.shape)
    print("Test samples:", x_test.shape)

    model = build_cnn_model(input_shape=x_train.shape[1:])
    model.summary()

    history = model.fit(
        x_train,
        y_train,
        epochs=8,
        batch_size=128,
        validation_split=0.15,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(x_test), axis=1)
    print("Classification report:\n", classification_report(y_test, y_pred))
    print("Confusion matrix shape:", confusion_matrix(y_test, y_pred).shape)

    os.makedirs("saved_models", exist_ok=True)
    model_path = os.path.join("saved_models", "mnist_cnn.h5")
    model.save(model_path)
    print(f"Saved model to {model_path}")

    plot_sample_predictions(x_test, y_test, y_pred)


if __name__ == "__main__":
    main()
