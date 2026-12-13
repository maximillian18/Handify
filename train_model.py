"""
Melatih model isyarat STATIS (huruf & angka) dari dataset_tangan.csv.
Fitur dinormalisasi terhadap ukuran tangan (lihat dynamic_core.normalize_static_features).

Cara pakai (root project, venv aktif, dynamic_core.py satu folder):
  python train_model.py
Hasil: bisindo_model.pkl  (dict berisi model + feature_version)
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from dynamic_core import FEATURE_VERSION, normalize_static_features

CSV_FILE = "dataset_tangan.csv"
OUT_FILE = "bisindo_model.pkl"

df = pd.read_csv(CSV_FILE)
y = np.array([str(v) for v in df["label"]])          # array numpy biasa (aman untuk semua versi pandas)
X = normalize_static_features(df.drop("label", axis=1).to_numpy(dtype=np.float64))

print(f"{len(y)} sampel, {len(set(y))} kelas")

# Pembagian uji per BLOK: 20% baris TERAKHIR tiap kelas dijadikan data uji.
# Gambar direkam berurutan, jadi pembagian acak membuat gambar yang hampir sama
# masuk ke data latih dan uji sekaligus (angka akurasi jadi terlalu optimis).
test_mask = np.zeros(len(y), dtype=bool)
for lab in np.unique(y):
    idx = np.where(y == lab)[0]
    n_test = max(1, int(len(idx) * 0.2))
    test_mask[idx[-n_test:]] = True

def balanced_weights(labels):
    """Bobot per sampel agar kelas dengan data sedikit (mis. U) tidak kalah suara.
    Dihitung manual (setara class_weight="balanced") supaya aman di semua versi sklearn."""
    uniq, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return (len(labels) / (len(uniq) * counts))[inv]


clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf.fit(X[~test_mask], y[~test_mask], sample_weight=balanced_weights(y[~test_mask]))
proba = clf.predict_proba(X[test_mask])
pred = clf.classes_[proba.argmax(1)]
acc = (pred == y[test_mask])

print(f"\nAkurasi uji (blok terakhir tiap kelas): {acc.mean() * 100:.1f}%")
print(f"Confidence rata-rata pada data uji   : {proba.max(1).mean():.2f}")

per_class = pd.Series(acc, index=y[test_mask]).groupby(level=0).mean().sort_values()
print("Kelas dengan akurasi terendah:")
for lab, v in per_class.head(5).items():
    print(f"  {lab}: {v * 100:.0f}%")
print("\nCatatan: data uji tetap dari sesi rekaman yang sama dengan data latih,")
print("jadi performa di webcam saat demo bisa lebih rendah. Uji live tetap wajib.")

clf.fit(X, y, sample_weight=balanced_weights(y))
joblib.dump({"model": clf, "feature_version": FEATURE_VERSION}, OUT_FILE)
print(f"\nModel disimpan ke {OUT_FILE}")
