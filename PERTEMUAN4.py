import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Pastikan file ada di folder yang sama
print("Lokasi kerja:", os.getcwd())
df = pd.read_csv(r"D:\Machine_Learning\latihan pertemuan 4\kelulusan_mahasiswa.csv")


print("\n=== Informasi Dataset ===")
print(df.info())
print(df.head(), "\n")

# ================================================================
# Langkah 3 — Data Cleaning
# ================================================================
print("=== Jumlah Missing Value ===")
print(df.isnull().sum())

# Hapus duplikat (kalau ada)
df = df.drop_duplicates()

# Tampilkan boxplot untuk melihat outlier
sns.boxplot(x=df["IPK"])
plt.title("Boxplot IPK (Mendeteksi Outlier)")
plt.show()

# ================================================================
# Langkah 4 — Exploratory Data Analysis (EDA)
# ================================================================
print("\n=== Statistik Deskriptif ===")
print(df.describe())

# Histogram distribusi IPK
sns.histplot(df["IPK"], bins=10, kde=True)
plt.title("Distribusi IPK Mahasiswa")
plt.show()

# Scatterplot IPK vs Waktu Belajar
sns.scatterplot(x="IPK", y="Waktu_Belajar_Jam", data=df, hue="Lulus")
plt.title("Hubungan IPK dan Waktu Belajar")
plt.show()

# Heatmap korelasi
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Korelasi Antar Fitur")
plt.show()

# ================================================================
# Langkah 5 — Feature Engineering
# ================================================================
df["Rasio_Absensi"] = df["Jumlah_Absensi"] / 14
df["IPK_x_Study"] = df["IPK"] * df["Waktu_Belajar_Jam"]

# Simpan dataset hasil preprocessing
df.to_csv("processed_kelulusan.csv", index=False)
print("\nDataset berhasil disimpan ke 'processed_kelulusan.csv'")

# ================================================================
# Langkah 6 — Splitting Dataset
# ================================================================
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# Karena data hanya 10 baris, stratify kadang gagal
# Jadi kita tambahkan pemeriksaan agar tidak error
if y.value_counts().min() < 2:
    print("\n⚠️ Data terlalu sedikit untuk stratify, split tanpa stratify digunakan.")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42)
else:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print("\n=== Ukuran Dataset ===")
print("Train :", X_train.shape)
print("Valid :", X_val.shape)
print("Test  :", X_test.shape)