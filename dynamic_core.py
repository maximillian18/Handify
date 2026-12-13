from collections import deque

import numpy as np

FEATURE_VERSION = 2
WORD_FEATURE_VERSION = 3

N_FEATURES = 128
N_FRAMES = 16

WINDOW_SECONDS = 3.0
MIN_SPAN_FRACTION = 0.8
GAP_RESET_SECONDS = 1.0

HAND_SIZE_EPS = 1e-3


def normalize_frames(frames):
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
    a = normalize_frames(frames)
    idx = np.linspace(0, len(a) - 1, N_FRAMES).round().astype(int)
    return np.concatenate([a[idx].ravel(), a.mean(axis=0), a.std(axis=0)])


def sequence_array(frames):
    a = normalize_frames(frames)
    idx = np.linspace(0, len(a) - 1, N_FRAMES).round().astype(int)
    return a[idx].astype(np.float32)


def normalize_static_features(flat):
    a = np.array(flat, dtype=np.float64, copy=True)
    single = a.ndim == 1
    X = a.reshape(1, -1) if single else a
    for s in (0, 1):
        base = s * 63
        size = np.linalg.norm(X[:, [base + 27, base + 28]], axis=1)
        ok = size > 1e-6
        X[ok, base:base + 63] = X[ok, base:base + 63] / size[ok, None]
    return X[0] if single else X


class WordWindow:

    def __init__(self, window_seconds=WINDOW_SECONDS,
                 min_span_fraction=MIN_SPAN_FRACTION,
                 gap_reset=GAP_RESET_SECONDS):
        self.window_seconds = window_seconds
        self.min_span_fraction = min_span_fraction
        self.gap_reset = gap_reset
        self.buf = deque()
        self.last_seen = None

    def clear(self):
        self.buf.clear()
        self.last_seen = None

    def add(self, t, feat):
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

    def sequence(self):
        return sequence_array([f for _, f in self.buf])