"""
Server WebSocket untuk frontend Handify (React) dengan DUA model:

  - bisindo_model.pkl  : huruf & angka (Random Forest dari project_bisindo, satu frame)
                         -> opsional; jika file tidak ada, hanya kata yang aktif
  - bisindo_words.pkl  : kata (dinamis, urutan frame), hasil train_dynamic.py
                         -> wajib

Protokol (sesuai CustomerPage.jsx):
  Frontend -> server : {"frame": "data:image/jpeg;base64,...."}
  Server -> frontend : {"type": "result", "n_hands": int,
                        "static": [label, confidence] | null,
                        "dynamic": [label, confidence] | null,
                        "landmarks": [[[x, y] x 21], ...]}   # untuk gambar kerangka tangan

Cara jalan (root project, venv aktif):
  pip install fastapi "uvicorn[standard]"
  uvicorn server_bisindo:app --port 8000
Hentikan dulu server lama yang memakai port 8000.
"""

import base64
import os
import time
from collections import deque

import cv2
import joblib
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from dynamic_core import (FEATURE_VERSION, N_FEATURES, WINDOW_SECONDS as DEFAULT_WINDOW_SECONDS,
                          WordWindow, normalize_static_features)


def env_bool(name, default):
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes")


def env_float(name, default):
    v = os.environ.get(name)
    return default if v is None else float(v)


# ---------------- Pengaturan ----------------
# Semua bisa diubah tanpa edit kode, mis. di PowerShell sebelum uvicorn:
#   $env:WORDS_FLIP="0"; $env:WORD_MIN_CONF="0.3"; uvicorn server_bisindo:app --port 8000
#
# Frame dari frontend TIDAK di-mirror. Datasetmu (kata) tampaknya direkam dalam
# tampilan mirror/selfie, jadi default True. Kalau kata tidak pernah terbaca
# padahal gerakannya benar, coba "0".
WORDS_FLIP = env_bool("WORDS_FLIP", True)
# Samakan dengan FLIP_FRAME di realtime_detection.py yang hasilnya bagus.
STATIC_FLIP = env_bool("STATIC_FLIP", True)

WORD_MIN_CONF = env_float("WORD_MIN_CONF", 0.6)     # naikkan jika muncul kata palsu
STATIC_MIN_CONF = env_float("STATIC_MIN_CONF", 0.6)
STATIC_SMOOTH = max(1, int(env_float("STATIC_SMOOTH", 5)))   # rata-rata probabilitas N frame terakhir
COOLDOWN_SECONDS = env_float("COOLDOWN_SECONDS", 1.5)
WINDOW_SECONDS = env_float("WINDOW_SECONDS", DEFAULT_WINDOW_SECONDS)
DEBUG_WORDS = env_bool("DEBUG_WORDS", True)         # cetak tebakan kata ke terminal
DEBUG_TIMING = env_bool("DEBUG_TIMING", True)       # cetak rata-rata waktu proses per frame
# --------------------------------------------

BASE = os.path.dirname(os.path.abspath(__file__))

words_bundle = joblib.load(os.path.join(BASE, "bisindo_words.pkl"))
if words_bundle.get("feature_version") != FEATURE_VERSION:
    raise RuntimeError("bisindo_words.pkl adalah model LAMA (fitur belum dinormalisasi). "
                       "Jalankan: python train_dynamic.py")
words_model = words_bundle["model"]
words_model.n_jobs = 1   # satu sampel per prediksi: thread pool justru menambah overhead

static_model = None
static_path = os.path.join(BASE, "bisindo_model.pkl")
if os.path.exists(static_path):
    _static_obj = joblib.load(static_path)
    if not isinstance(_static_obj, dict) or _static_obj.get("feature_version") != FEATURE_VERSION:
        raise RuntimeError("bisindo_model.pkl adalah model LAMA (fitur belum dinormalisasi). "
                           "Jalankan: python train_model.py")
    static_model = _static_obj["model"]
else:
    print("PERINGATAN: bisindo_model.pkl tidak ditemukan, huruf/angka dinonaktifkan.")

mp_hands = mp.solutions.hands


def make_hands():
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )


hands_words = make_hands()
# Jika flip untuk huruf/angka berbeda, perlu satu deteksi tambahan.
hands_static = hands_words if STATIC_FLIP == WORDS_FLIP else make_hands()


def detect(hands_obj, frame_bgr, flip):
    img = cv2.flip(frame_bgr, 1) if flip else frame_bgr
    return hands_obj.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def slot_features(results):
    """
    Fitur 128 angka sama dengan dataset.csv:
    slot 1 = tangan berlabel "Left", slot 2 = "Right", lalu 2 flag keberadaan.
    """
    feat = np.zeros(N_FEATURES)
    handed = results.multi_handedness or []
    for lm, hd in zip(results.multi_hand_landmarks, handed):
        slot = 0 if hd.classification[0].label == "Left" else 1
        coords = []
        for p in lm.landmark:
            coords.extend([p.x, p.y, p.z])
        feat[slot * 63:(slot + 1) * 63] = coords
        feat[126 + slot] = 1.0
    return feat


def static_features(multi_hand_landmarks):
    """Fitur mentah sama dengan build_features di extract_landmark.py, lalu dinormalisasi
    dengan fungsi yang sama seperti di train_model.py."""
    hands_feats = []
    for hand_landmarks in multi_hand_landmarks:
        wrist = hand_landmarks.landmark[0]
        feats = []
        for lm in hand_landmarks.landmark:
            feats.append(lm.x - wrist.x)
            feats.append(lm.y - wrist.y)
            feats.append(lm.z - wrist.z)
        hands_feats.append((wrist.x, feats))
    hands_feats.sort(key=lambda t: t[0])
    flat = []
    for _, feats in hands_feats:
        flat.extend(feats)
    flat.extend([0] * (126 - len(flat)))
    return normalize_static_features(flat[:126])


def decode_frame(data_url):
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    arr = np.frombuffer(base64.b64decode(data_url), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def top_prediction(model, x):
    probs = model.predict_proba(x)[0]
    i = int(np.argmax(probs))
    return str(model.classes_[i]), float(probs[i])


def process(frame_bgr, window, state, now):
    t_mp = time.perf_counter()
    res_w = detect(hands_words, frame_bgr, WORDS_FLIP)
    state["t_mp"] = (time.perf_counter() - t_mp) * 1000
    n_hands = len(res_w.multi_hand_landmarks) if res_w.multi_hand_landmarks else 0

    # Landmark untuk digambar frontend, dalam koordinat frame ASLI (sebelum di-flip).
    landmarks = []
    if n_hands:
        for lm in res_w.multi_hand_landmarks:
            landmarks.append([
                [round(1 - p.x if WORDS_FLIP else p.x, 4), round(p.y, 4)]
                for p in lm.landmark
            ])

    dynamic_guess = None   # tebakan terbaik walau di bawah ambang (untuk debugging UI)
    static_guess = None

    # ----- kata (dinamis) -----
    dynamic = None
    if n_hands:
        window.add(now, slot_features(res_w))
        if now >= state["cooldown_until"] and window.ready():
            probs = words_model.predict_proba(window.features().reshape(1, -1))[0]
            order = np.argsort(probs)[::-1][:3]
            label = str(words_model.classes_[order[0]])
            conf = float(probs[order[0]])
            dynamic_guess = [label, conf]
            if DEBUG_WORDS:
                top = " | ".join(f"{words_model.classes_[i]} {probs[i]:.2f}" for i in order)
                print(f"[kata] {top}   (ambang {WORD_MIN_CONF})")
            if conf >= WORD_MIN_CONF:
                if state["pending"] == label:      # harus sama 2x berturut-turut
                    dynamic = [label, conf]
                    window.clear()
                    state["pending"] = None
                    state["cooldown_until"] = now + COOLDOWN_SECONDS
                else:
                    state["pending"] = label
            else:
                state["pending"] = None
        elif DEBUG_WORDS and now >= state["cooldown_until"]:
            state["tick"] = state.get("tick", 0) + 1
            if state["tick"] % 5 == 0:
                need = window.window_seconds * window.min_span_fraction
                print(f"[kata] menunggu jendela terisi: {window.span():.1f}s dari {need:.1f}s "
                      f"({len(window.buf)} frame)")
    else:
        window.add(now, None)
        state["pending"] = None

    # ----- huruf / angka (statis) -----
    static = None
    if dynamic is None and static_model is not None:
        res_s = res_w if hands_static is hands_words else detect(hands_static, frame_bgr, STATIC_FLIP)
        if res_s.multi_hand_landmarks:
            x = np.array(static_features(res_s.multi_hand_landmarks)).reshape(1, -1)
            # Rata-ratakan probabilitas beberapa frame terakhir supaya confidence stabil.
            buf = state.setdefault("static_buf", deque(maxlen=STATIC_SMOOTH))
            buf.append(static_model.predict_proba(x)[0])
            avg = np.mean(buf, axis=0)
            i = int(np.argmax(avg))
            label, conf = str(static_model.classes_[i]), float(avg[i])
            static_guess = [label, conf]
            if conf >= STATIC_MIN_CONF:
                static = [label, conf]
        else:
            state.pop("static_buf", None)

    return {
        "type": "result",
        "n_hands": n_hands,
        "static": static,
        "dynamic": dynamic,
        "landmarks": landmarks,
        "static_guess": static_guess,
        "dynamic_guess": dynamic_guess,
    }


app = FastAPI()


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    window = WordWindow(window_seconds=WINDOW_SECONDS)
    state = {"pending": None, "cooldown_until": 0.0}
    try:
        while True:
            msg = await ws.receive_json()
            data_url = msg.get("frame")
            if not data_url:
                continue
            t0 = time.perf_counter()
            frame = decode_frame(data_url)
            if frame is None:
                continue
            t1 = time.perf_counter()
            result = process(frame, window, state, time.monotonic())
            t2 = time.perf_counter()
            await ws.send_json(result)
            if DEBUG_TIMING:
                acc = state.setdefault("acc", {"n": 0, "dec": 0.0, "mp": 0.0, "tot": 0.0})
                acc["n"] += 1
                acc["dec"] += (t1 - t0) * 1000
                acc["mp"] += state.get("t_mp", 0.0)
                acc["tot"] += (t2 - t0) * 1000
                if acc["n"] >= 30:
                    n = acc["n"]
                    print(f"[waktu] rata-rata/frame: decode {acc['dec']/n:.0f} ms | mediapipe {acc['mp']/n:.0f} ms "
                          f"| total server {acc['tot']/n:.0f} ms | ukuran frame {frame.shape[1]}x{frame.shape[0]}")
                    state["acc"] = {"n": 0, "dec": 0.0, "mp": 0.0, "tot": 0.0}
    except WebSocketDisconnect:
        pass


# ---------------- Chat kasir <-> pelanggan ----------------
# Riwayat disimpan di memori server (hilang jika server di-restart).
# Satu ruang percakapan bersama untuk semua halaman yang terhubung.
chat_history = []
chat_clients = set()
CHAT_MAX_MESSAGES = 200
CHAT_MAX_LENGTH = 500


async def broadcast_history():
    payload = {"type": "history", "messages": chat_history}
    dead = []
    for client in list(chat_clients):
        try:
            await client.send_json(payload)
        except Exception:
            dead.append(client)
    for client in dead:
        chat_clients.discard(client)


@app.websocket("/chat")
async def chat_endpoint(ws: WebSocket):
    await ws.accept()
    chat_clients.add(ws)
    try:
        await ws.send_json({"type": "history", "messages": chat_history})
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type")
            if kind == "send":
                sender = msg.get("from")
                text = str(msg.get("text", "")).strip()[:CHAT_MAX_LENGTH]
                if sender in ("kasir", "pelanggan") and text:
                    chat_history.append({"from": sender, "text": text, "ts": time.time()})
                    del chat_history[:-CHAT_MAX_MESSAGES]
                    await broadcast_history()
            elif kind == "clear":
                chat_history.clear()
                await broadcast_history()
    except WebSocketDisconnect:
        pass
    finally:
        chat_clients.discard(ws)