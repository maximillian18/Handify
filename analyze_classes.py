"""
Bantu menebak kelas mana yang statis dan mana yang dinamis (bergerak).

Cara pakai (dari root project, venv aktif):
  python analyze_classes.py            -> tabel akurasi & sebaran per kelas
  python analyze_classes.py montage    -> gambar contoh per kelas di folder montage/

PENTING: ini heuristik, bukan bukti. Keputusan akhir tetap harus dicek dengan
melihat montage dan, idealnya, referensi resmi BISINDO.
"""

import os
import random
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

CSV_FILE = "dataset_tangan.csv"
DATASET_DIR = "dataset_gambar"
OUT_CSV = "hasil_analisis_kelas.csv"
MONTAGE_DIR = "montage"


def analyze():
    df = pd.read_csv(CSV_FILE)
    X = df.drop("label", axis=1).values
    y = df["label"].astype(str).values

    classes = sorted(set(y))
    counts = pd.Series(y).value_counts()
    min_count = int(counts.min())
    n_splits = max(2, min(5, min_count))

    print(f"{len(y)} sampel, {len(classes)} kelas, cross-validation {n_splits}-fold")
    print("Menghitung (bisa memakan waktu beberapa menit)...")

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = cross_val_predict(model, X, y, cv=cv)

    cm = confusion_matrix(y, pred, labels=classes)

    global_std = X.std(axis=0).mean()

    rows = []
    for i, c in enumerate(classes):
        total = cm[i].sum()
        recall = cm[i, i] / total if total else 0.0

        off = cm[i].copy()
        off[i] = 0
        confused_with = classes[int(off.argmax())] if off.sum() > 0 else "-"

        within_std = X[y == c].std(axis=0).mean()
        spread = within_std / global_std if global_std else 0.0

        rows.append({
            "label": c,
            "jumlah": int(total),
            "akurasi": round(float(recall), 3),
            "sering_tertukar_dengan": confused_with,
            "sebaran": round(float(spread), 3),
        })

    res = pd.DataFrame(rows)

    # Heuristik: akurasi rendah DAN sebaran di atas median -> curiga dinamis
    med_spread = res["sebaran"].median()
    res["dugaan"] = np.where(
        (res["akurasi"] < 0.85) & (res["sebaran"] > med_spread),
        "curiga dinamis",
        np.where(res["akurasi"] < 0.85, "tidak jelas (akurasi rendah)", "kemungkinan statis"),
    )

    res = res.sort_values("akurasi").reset_index(drop=True)
    res.to_csv(OUT_CSV, index=False)

    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 200)
    print()
    print(res.to_string(index=False))
    print(f"\nAkurasi keseluruhan (CV): {(pred == y).mean() * 100:.1f}%")
    print(f"Tabel disimpan ke {OUT_CSV}")
    print("Catatan: ambang 0.85 dan median sebaran bersifat sembarang; baca sebagai petunjuk.")


def make_montage(per_label=8, size=160):
    if not os.path.isdir(DATASET_DIR):
        print(f"Folder {DATASET_DIR} tidak ditemukan")
        return

    os.makedirs(MONTAGE_DIR, exist_ok=True)
    random.seed(42)

    for label in sorted(os.listdir(DATASET_DIR)):
        folder = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(folder):
            continue

        files = [f for f in os.listdir(folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not files:
            continue

        pick = random.sample(files, min(per_label, len(files)))
        tiles = []
        for name in pick:
            img = cv2.imread(os.path.join(folder, name))
            if img is None:
                continue
            tiles.append(cv2.resize(img, (size, size)))

        if not tiles:
            continue

        while len(tiles) < per_label:
            tiles.append(np.zeros((size, size, 3), dtype=np.uint8))

        # 2 baris x (per_label/2) kolom
        half = per_label // 2
        row1 = np.hstack(tiles[:half])
        row2 = np.hstack(tiles[half:per_label])
        sheet = np.vstack([row1, row2])

        cv2.putText(sheet, str(label), (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)

        out_path = os.path.join(MONTAGE_DIR, f"{label}.jpg")
        cv2.imwrite(out_path, sheet)

    print(f"Montage disimpan di folder {MONTAGE_DIR}/ (satu gambar per label)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "montage":
        make_montage()
    else:
        analyze()