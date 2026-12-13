"""
Logika bersama untuk model KATA (dinamis) dan normalisasi fitur isyarat statis.
Dipakai oleh train_dynamic.py, train_model.py, DAN server_bisindo.py supaya cara membentuk
fitur saat training dan saat inferensi dijamin sama. Hanya butuh numpy.

Format fitur per frame (sama dengan dataset.csv, 128 angka):
  f0..f62    : tangan slot 1 (label MediaPipe "Left")  -> 21 titik x (x,y,z)
  f63..f125  : tangan slot 2 (label MediaPipe "Right") -> 21 titik x (x,y,z)
  f126, f127 : flag 1/0 apakah tangan slot 1 / slot 2 terdeteksi

VERSI 2: fitur dinormalisasi terhadap POSISI dan UKURAN tangan, supaya hasil tidak
bergantung pada letak tangan di frame atau jaraknya ke kamera. Model lama (versi 1)
TIDAK kompatibel dan harus dilatih ulang.
"""

from collections import deque

import numpy as np

# Dicatat di dalam file .pkl, dan diperiksa server saat memuat model.
FEATURE_VERSION = 2

N_FEATURES = 128
N_FRAMES = 16               # tiap gerakan di-resample ke jumlah frame tetap

# Durasi jendela (detik). Isi dengan durasi SATU take di rekamanmu:
# 90 frame / fps rekaman (30 fps -> 3.0 detik). Perlu kamu pastikan sendiri.
WINDOW_SECONDS = 3.0
MIN_SPAN_FRACTION = 0.8     # prediksi baru jalan jika jendela terisi >= 80%
GAP_RESET_SECONDS = 1.0     # tangan hilang selama ini -> buffer dikosongkan

HAND_SIZE_EPS = 1e-3


def normalize_frames(frames):
    """
    frames: (n, 128). Untuk tiap tangan yang terdeteksi:
      - koordinat x,y dikurangi posisi pergelangan RATA-RATA dalam gerakan ini
        (gerakan tangan tetap terbaca, posisi di layar tidak berpengaruh)
      - semua koordinat dibagi ukuran tangan (jarak pergelangan ke pangkal jari tengah)
        (jarak ke kamera tidak berpengaruh)
    Slot yang tidak terdeteksi tetap 0.
    """
    a = np.array(frames, dtype=np.float64, copy=True)
    for s in (0, 1):
        present = a[:, 126 + s] > 0.5
        if not present.any():
            continue
        base = s * 63
        blk = a[:, base:base + 63].reshape(-1, 21, 3).copy()
        wrist = blk[present, 0, :2].mean(axis=0)
        size = np.linalg.norm(blk[present, 9, :2] - blk[present, 0, :2], axis=1).mean()
        size = max(float(size), HAND_SIZE_EPS)
        blk[present, :, 0] = (blk[present, :, 0] - wrist[0]) / size
        blk[present, :, 1] = (blk[present, :, 1] - wrist[1]) / size
        blk[present, :, 2] = blk[present, :, 2] / size
        a[:, base:base + 63] = blk.reshape(-1, 63)
    return a


def sequence_features(frames):
    """frames: array (n, 128) berurutan waktu -> 1 vektor fitur per gerakan."""
    a = normalize_frames(frames)
    idx = np.linspace(0, len(a) - 1, N_FRAMES).round().astype(int)
    return np.concatenate([a[idx].ravel(), a.mean(axis=0), a.std(axis=0)])


def normalize_static_features(flat):
    """
    Isyarat statis: 126 angka (2 tangan x 21 titik x xyz, sudah relatif ke pergelangan).
    Tiap tangan dibagi ukurannya (jarak pergelangan ke pangkal jari tengah), jadi hasil
    tidak bergantung pada jarak tangan ke kamera. Menerima 1 baris (126,) atau (n, 126).
    """
    a = np.array(flat, dtype=np.float64, copy=True)
    single = a.ndim == 1
    X = a.reshape(1, -1) if single else a
    for s in (0, 1):
        base = s * 63
        size = np.linalg.norm(X[:, [base + 27, base + 28]], axis=1)   # titik 9: (x,y)
        ok = size > 1e-6
        X[ok, base:base + 63] = X[ok, base:base + 63] / size[ok, None]
    return X[0] if single else X


class WordWindow:
    """Menyimpan frame terakhir (hanya yang ada tangannya) dalam jendela waktu."""

    def __init__(self, window_seconds=WINDOW_SECONDS,
                 min_span_fraction=MIN_SPAN_FRACTION,
                 gap_reset=GAP_RESET_SECONDS):
        self.window_seconds = window_seconds
        self.min_span_fraction = min_span_fraction
        self.gap_reset = gap_reset
        self.buf = deque()          # isi: (waktu, fitur128)
        self.last_seen = None

    def clear(self):
        self.buf.clear()
        self.last_seen = None

    def add(self, t, feat):
        """feat=None berarti tidak ada tangan pada frame ini."""
        if feat is None:
            if self.last_seen is not None and t - self.last_seen > self.gap_reset:
                self.clear()
            return
        self.last_seen = t
        self.buf.append((t, np.asarray(feat, dtype=np.float64)))
        while self.buf and t - self.buf[0][0] > self.window_seconds:
            self.buf.popleft()

    def span(self):
        if len(self.buf) < 2:
            return 0.0
        return self.buf[-1][0] - self.buf[0][0]

    def ready(self):
        return len(self.buf) >= 4 and self.span() >= self.window_seconds * self.min_span_fraction

    def features(self):
        return sequence_features([f for _, f in self.buf])
