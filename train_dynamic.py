"""
Melatih model KATA (dinamis) dari dataset.csv milikmu.

Cara pakai (root project, venv aktif, dynamic_core.py satu folder):
  python train_dynamic.py                 # memakai dataset.csv di folder ini
  python train_dynamic.py path/ke/dataset.csv

Hasil: bisindo_words.pkl

Perubahan: fitur dinormalisasi (posisi + ukuran tangan) di dynamic_core.py, dan data
latih ditambah salinan "augmentasi" (gerakan dipotong acak + noise kecil) supaya model
tahan terhadap jendela waktu yang tidak pas dengan awal gerakan.
"""

import sys
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold

from dynamic_core import FEATURE_VERSION, N_FEATURES, N_FRAMES, sequence_features

CSV_FILE = sys.argv[1] if len(sys.argv) > 1 else "dataset.csv"
OUT_FILE = "bisindo_words.pkl"

# Huruf bergerak yang dibuang (fokus ke kata).
DROP_LABELS = {"j", "r", "y", "z"}

N_AUG = 2                # jumlah salinan augmentasi per take latih
rng = np.random.default_rng(0)


def augment(frames):
    """Potong acak awal/akhir (maks 15% tiap sisi) + noise kecil pada koordinat tangan."""
    n = len(frames)
    start = int(rng.integers(0, int(n * 0.15) + 1))
    end = n - int(rng.integers(0, int(n * 0.15) + 1))
    a = frames[start:end].copy()
    for s in (0, 1):
        m = a[:, 126 + s] > 0.5
        if m.any():
            a[m, s * 63:(s + 1) * 63] += rng.normal(0, 0.003, size=(int(m.sum()), 63))
    return a


def simulate_shift(frames, dx=0.0, dy=0.0, sc=1.0):
    """Hanya untuk UJI: geser/jauhkan tangan seperti kondisi di depan webcam."""
    a = frames.copy()
    for s in (0, 1):
        m = a[:, 126 + s] > 0.5
        for k in range(21):
            xi = s * 63 + k * 3
            a[m, xi] = (a[m, xi] - 0.5) * sc + 0.5 + dx
            a[m, xi + 1] = (a[m, xi + 1] - 0.5) * sc + 0.5 + dy
            a[m, xi + 2] = a[m, xi + 2] * sc
    return a


def crop_partial(frames, frac=0.75):
    """Hanya untuk UJI: jendela yang hanya menangkap sebagian gerakan."""
    n = len(frames)
    m = int(n * frac)
    start = int(rng.integers(0, n - m + 1))
    return frames[start:start + m]


df = pd.read_csv(CSV_FILE, low_memory=False)
df["label"] = df["label"].astype(str)
df = df[(df["kind"] == "dynamic") & (~df["label"].isin(DROP_LABELS))]

feat_cols = [f"f{i}" for i in range(N_FEATURES)]

takes, y, groups = [], [], []
for take_id, take in df.groupby("take_id"):
    take = take.sort_values("frame_idx")
    if len(take) < 10:
        continue
    takes.append(take[feat_cols].values.astype(np.float64))
    y.append(take["label"].iloc[0])
    groups.append(take_id)

y = np.array(y)
groups = np.array(groups)
X0 = np.array([sequence_features(a) for a in takes])

print(f"{len(y)} take, {len(set(y))} kata, {X0.shape[1]} fitur per take")
print("Kata:", ", ".join(sorted(set(y))))


def build_train(idx):
    X = [X0[i] for i in idx]
    labels = [y[i] for i in idx]
    for i in idx:
        for _ in range(N_AUG):
            X.append(sequence_features(augment(takes[i])))
            labels.append(y[i])
    return np.array(X), np.array(labels)


def new_clf():
    return ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=-1)


# Validasi: dipisah per TAKE (bukan per frame), supaya tidak bocor.
# Augmentasi hanya dipakai pada take latih, tidak pada take uji.
n_splits = min(5, min(Counter(y).values()))
res = {"normal": [], "jendela terpotong (75%)": [], "tangan geser + lebih jauh": []}
wrong = Counter()

for tr, te in GroupKFold(n_splits=n_splits).split(X0, y, groups):
    Xtr, ytr = build_train(tr)
    clf = new_clf().fit(Xtr, ytr)
    tests = {
        "normal": X0[te],
        "jendela terpotong (75%)": np.array([sequence_features(crop_partial(takes[i])) for i in te]),
        "tangan geser + lebih jauh": np.array(
            [sequence_features(simulate_shift(takes[i], 0.08, 0.05, 0.75)) for i in te]),
    }
    for name, Xt in tests.items():
        p = clf.predict_proba(Xt)
        pred = clf.classes_[p.argmax(1)]
        res[name].append(((pred == y[te]), p.max(1)))
        if name == "normal":
            wrong.update((a, b) for a, b in zip(y[te], pred) if a != b)

print(f"\nValidasi per take ({n_splits}-fold):")
for name, parts in res.items():
    ok = np.concatenate([a for a, _ in parts])
    conf = np.concatenate([c for _, c in parts])
    print(f"  {name:28s} akurasi {ok.mean() * 100:5.1f}% | confidence rata-rata {conf.mean():.2f}")

if wrong:
    print("\nKesalahan tersering (asli -> tebakan, jumlah):")
    for (a, b), n in wrong.most_common(10):
        print(f"  {a} -> {b}: {n}")

print("\nCatatan: semua data kemungkinan dari satu sumber/orang, jadi angka ini")
print("cenderung lebih tinggi daripada performa pada orang lain.")

Xall, yall = build_train(np.arange(len(y)))
clf = new_clf().fit(Xall, yall)
joblib.dump({"model": clf, "labels": list(clf.classes_), "n_frames": N_FRAMES,
             "feature_version": FEATURE_VERSION}, OUT_FILE)
print(f"\nModel disimpan ke {OUT_FILE}")
