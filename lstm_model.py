import numpy as np
import torch
import torch.nn as nn

from dynamic_core import N_FEATURES, WORD_FEATURE_VERSION

HIDDEN = 96
LAYERS = 2
DROPOUT = 0.3


class WordLSTM(nn.Module):
    def __init__(self, n_classes, n_in=N_FEATURES, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, n_classes)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.fc(self.drop(h.mean(dim=1)))


class WordPredictor:

    def __init__(self, net, labels, mean, std):
        self.net = net.eval()
        self.classes_ = np.array(labels)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def predict_proba(self, x):
        x = (np.asarray(x, dtype=np.float32) - self.mean) / self.std
        with torch.no_grad():
            logits = self.net(torch.from_numpy(x))
            return torch.softmax(logits, dim=1).numpy().astype(np.float64)

    def to_bundle(self, n_frames):
        return {
            "state_dict": self.net.state_dict(),
            "labels": [str(c) for c in self.classes_],
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "n_frames": int(n_frames),
            "hidden": HIDDEN,
            "layers": LAYERS,
            "feature_version": WORD_FEATURE_VERSION,
        }


def load_word_model(path):
    bundle = torch.load(path, map_location="cpu")
    if bundle.get("feature_version") != WORD_FEATURE_VERSION:
        raise RuntimeError(f"{path} bukan model LSTM versi {WORD_FEATURE_VERSION}. "
                           "Jalankan: python train_dynamic.py")
    net = WordLSTM(len(bundle["labels"]), hidden=bundle["hidden"], layers=bundle["layers"])
    net.load_state_dict(bundle["state_dict"])
    return WordPredictor(net, bundle["labels"], bundle["mean"], bundle["std"])