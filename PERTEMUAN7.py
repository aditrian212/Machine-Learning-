import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1️⃣ Baca data
df = pd.read_csv("processed_kelulusan.csv")

# 2️⃣ Pisahkan fitur dan label
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# 3️⃣ Standarisasi fitur
sc = StandardScaler()
Xs = sc.fit_transform(X)

# 4️⃣ Cek apakah semua kelas punya minimal 2 data
min_class_count = y.value_counts().min()
if min_class_count < 2:
    print("⚠️ Ada kelas dengan kurang dari 2 data, stratify dimatikan.")
    stratify_option = None
else:
    stratify_option = y

# 5️⃣ Split data train-val-test
X_train, X_temp, y_train, y_temp = train_test_split(
    Xs, y, test_size=0.3, stratify=stratify_option, random_state=42
)

# Untuk split kedua (val dan test), cek ulang
if stratify_option is not None:
    min_class_count_temp = y_temp.value_counts().min()
    if min_class_count_temp < 2:
        print("⚠️ Ada kelas dengan kurang dari 2 data di subset, stratify dimatikan pada split kedua.")
        stratify_temp = None
    else:
        stratify_temp = y_temp
else:
    stratify_temp = None

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=stratify_temp, random_state=42
)

# 6️⃣ Tampilkan hasil
print("Ukuran data:")
print("Train :", X_train.shape)
print("Val   :", X_val.shape)
print("Test  :", X_test.shape)

print("\nDistribusi label:")
print("Train:\n", y_train.value_counts())
print("\nVal:\n", y_val.value_counts())
print("\nTest:\n", y_test.value_counts())

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")  # klasifikasi biner
])

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=["accuracy","AUC"])
model.summary()

#langkah3
es = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=32,
    callbacks=[es], verbose=1
)
    #lANKAG 4

from sklearn.metrics import classification_report, confusion_matrix

loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print("Test Acc:", acc, "AUC:", auc)

y_proba = model.predict(X_test).ravel()
y_pred = (y_proba >= 0.5).astype(int)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=3))

#LANGKAG 5
import matplotlib.pyplot as plt

plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Learning Curve")
plt.tight_layout(); plt.savefig("learning_curve.png", dpi=120)