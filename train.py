"""
Wheat Seeds - End-to-End ML project
Steps: load data -> explore (charts) -> prepare -> train Keras model
       -> evaluate -> track with MLflow -> save best model for the app.

Run:  python train.py
Then: mlflow ui --backend-store-uri sqlite:///mlflow.db   (open http://localhost:5000)
"""
import os

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

FEATURES = ["area", "perimeter", "compactness", "kernel_length",
            "kernel_width", "asymmetry", "groove_length"]
CLASSES = ["Kama", "Rosa", "Canadian"]
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt"
os.makedirs("plots", exist_ok=True)
os.makedirs("model", exist_ok=True)


# ---------------- 1. LOAD DATA ----------------
def load_data():
    kaggle_file = "data/Seed_Data.csv"  # file from the Kaggle link, if you put it here
    if os.path.exists(kaggle_file):
        df = pd.read_csv(kaggle_file)
        df.columns = FEATURES + ["target"]          # Kaggle target is already 0,1,2
    else:
        df = pd.read_csv(UCI_URL, sep=r"\s+", header=None, names=FEATURES + ["target"])
        df["target"] = df["target"] - 1             # UCI target is 1,2,3 -> 0,1,2
    return df


df = load_data()
print(df.head())
print("Shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))


# ---------------- 2. EXPLORE (VISUALIZATION) ----------------
df["target"].map(dict(enumerate(CLASSES))).value_counts().plot(kind="bar", title="Seeds per class")
plt.tight_layout(); plt.savefig("plots/class_counts.png"); plt.close()

df[FEATURES].hist(figsize=(10, 8), bins=20)
plt.suptitle("Feature distributions")
plt.tight_layout(); plt.savefig("plots/histograms.png"); plt.close()

plt.figure(figsize=(8, 6))
corr = df[FEATURES].corr()
plt.imshow(corr, cmap="coolwarm"); plt.colorbar()
plt.xticks(range(7), FEATURES, rotation=45, ha="right"); plt.yticks(range(7), FEATURES)
plt.title("Feature correlation")
plt.tight_layout(); plt.savefig("plots/correlation.png"); plt.close()


# ---------------- 3. PREPARE ----------------
X = df[FEATURES].values.astype("float32")
y = df["target"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


# ---------------- 4. MODEL ----------------
def build_model(units, learning_rate):
    norm = tf.keras.layers.Normalization()   # scaling is built into the model,
    norm.adapt(X_train)                      # so the app needs no extra scaler file
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(7,)),
        norm,
        tf.keras.layers.Dense(units, activation="relu"),
        tf.keras.layers.Dense(units // 2, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# ---------------- 5. TRAIN + TRACK WITH MLFLOW ----------------
# Try a few settings (simple hyperparameter tuning). Each one is an MLflow run.
experiments = [
    {"units": 16, "learning_rate": 0.01, "epochs": 50},
    {"units": 32, "learning_rate": 0.01, "epochs": 50},
    {"units": 64, "learning_rate": 0.001, "epochs": 100},
]

mlflow.set_tracking_uri("sqlite:///mlflow.db")   # runs are stored in mlflow.db in this folder
mlflow.set_experiment("wheat-seeds")
best_acc, best_model = -1, None

for params in experiments:
    with mlflow.start_run():
        tf.keras.utils.set_random_seed(42)
        model = build_model(params["units"], params["learning_rate"])
        history = model.fit(X_train, y_train, validation_split=0.2,
                            epochs=params["epochs"], verbose=0)

        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"{params} -> test accuracy {acc:.3f}")

        mlflow.log_params(params)
        mlflow.log_metric("test_accuracy", acc)
        mlflow.log_metric("test_loss", loss)
        for epoch, (a, va) in enumerate(zip(history.history["accuracy"],
                                            history.history["val_accuracy"])):
            mlflow.log_metric("train_accuracy", a, step=epoch)
            mlflow.log_metric("val_accuracy", va, step=epoch)

        # Training curve chart
        plt.plot(history.history["accuracy"], label="train")
        plt.plot(history.history["val_accuracy"], label="validation")
        plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.title("Training curve")
        plt.savefig("plots/training_curve.png"); plt.close()

        # Confusion matrix chart
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=CLASSES).plot()
        plt.title("Confusion matrix (test set)")
        plt.savefig("plots/confusion_matrix.png"); plt.close()

        mlflow.log_artifacts("plots", artifact_path="plots")

        if acc > best_acc:
            best_acc, best_model = acc, model


# ---------------- 6. SAVE BEST MODEL (used by app.py) ----------------
best_model.save("model/seeds_model.keras")
print(f"Saved best model (test accuracy {best_acc:.3f}) to model/seeds_model.keras")
