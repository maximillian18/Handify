import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

from dynamic_core import N_FEATURES, N_FRAMES, sequence_array
from lstm_model import WordLSTM, WordPredictor

CSV_FILE = sys.argv[1] if len(sys.argv) > 1 else "dataset.csv"
OUT_FILE = "bisindo_words.pt"

DROP_LABELS = {"j", "r", "y", "z"}

N_AUG = 20
EPOCHS = 40
BATCH = 64
LR = 3e-3
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.05
INPUT_NOISE = 0.05
SEED = 0

rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)


def augment(frames):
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
    n = len(frames)
    m = int(n * frac)
    start = int(rng.integers(0, n - m + 1))
    return frames[start:start + m]


def load_takes(csv_file):
    df = pd.read_csv(csv_file, low_memory=False)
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
    n_person = df["person"].nunique() if "person" in df.columns else "?"
    return takes, np.array(y), np.array(groups), n_person


def build_train(takes, y_int, idx):
    X = [sequence_array(takes[i]) for i in idx]
    labels = [y_int[i] for i in idx]
    for i in idx:
        for _ in range(N_AUG):
            X.append(sequence_array(augment(takes[i])))
            labels.append(y_int[i])
    return np.stack(X), np.array(labels)


def fit(X, y, labels):
    flat = X.reshape(-1, N_FEATURES)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-3] = 1.0

    Xt = torch.from_numpy(((X - mean) / std).astype(np.float32))
    yt = torch.from_numpy(y.astype(np.int64))

    net = WordLSTM(len(labels))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = len(range(0, len(Xt), BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_per_epoch)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            xb = Xt[b]
            xb = xb + INPUT_NOISE * torch.randn_like(xb)
            loss = loss_fn(net(xb), yt[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"    epoch {ep + 1:3d}/{EPOCHS}  loss {total / len(Xt):.3f}", flush=True)

    return WordPredictor(net, labels, mean, std)


def main():
    takes, y, groups, n_person = load_takes(CSV_FILE)
    labels = sorted(set(y))
    y_int = np.array([labels.index(v) for v in y])
    X0 = np.stack([sequence_array(a) for a in takes])

    print(f"{len(y)} take, {len(labels)} kata, tiap take = {X0.shape[1]} frame x {X0.shape[2]} fitur, "
          f"{n_person} orang di dataset")
    print("Kata:", ", ".join(labels))

    n_splits = min(5, min(Counter(y).values()))
    res = {"normal": [], "jendela terpotong (75%)": [], "tangan geser + lebih jauh": []}
    wrong = Counter()
    t_start = time.time()

    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X0, y, groups), 1):
        print(f"\n[fold {fold}/{n_splits}] latih {len(tr)} take (+augmentasi), uji {len(te)} take")
        Xtr, ytr = build_train(takes, y_int, tr)
        model = fit(Xtr, ytr, labels)
        tests = {
            "normal": X0[te],
            "jendela terpotong (75%)": np.stack([sequence_array(crop_partial(takes[i])) for i in te]),
            "tangan geser + lebih jauh": np.stack(
                [sequence_array(simulate_shift(takes[i], 0.08, 0.05, 0.75)) for i in te]),
        }
        for name, Xt in tests.items():
            p = model.predict_proba(Xt)
            pred = model.classes_[p.argmax(1)]
            res[name].append(((pred == y[te]), p.max(1)))
            if name == "normal":
                wrong.update((a, b) for a, b in zip(y[te], pred) if a != b)

    print(f"\nValidasi per take ({n_splits}-fold, {time.time() - t_start:.0f} detik):")
    for name, parts in res.items():
        ok = np.concatenate([a for a, _ in parts])
        conf = np.concatenate([c for _, c in parts])
        print(f"  {name:28s} akurasi {ok.mean() * 100:5.1f}% | confidence rata-rata {conf.mean():.2f}")

    if wrong:
        print("\nKesalahan tersering (asli -> tebakan, jumlah):")
        for (a, b), n in wrong.most_common(10):
            print(f"  {a} -> {b}: {n}")

    print("\nCatatan: validasi dipisah per take, bukan per orang. Jika semua data dari satu orang,")
    print("angka ini cenderung lebih tinggi daripada performa pada orang lain.")

    print("\nMelatih model akhir pada semua data...")
    Xall, yall = build_train(takes, y_int, np.arange(len(y)))
    final = fit(Xall, yall, labels)
    torch.save(final.to_bundle(N_FRAMES), OUT_FILE)
    print(f"\nModel disimpan ke {OUT_FILE}")


if __name__ == "__main__":
    main()