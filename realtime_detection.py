import cv2
import mediapipe as mp
import numpy as np
import joblib

from dynamic_core import normalize_static_features

# Set False jika gambar dataset TIDAK di-mirror (lihat catatan di bawah).
# collect_dataset.py memakai cv2.flip, jadi data buatan sendiri = True.
FLIP_FRAME = True

_obj = joblib.load("bisindo_model.pkl")
model = _obj["model"] if isinstance(_obj, dict) else _obj   # model baru = dict

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


def build_features(multi_hand_landmarks):
    """
    Ubah landmark tangan menjadi 126 fitur (2 tangan x 21 titik x xyz).
    Tangan diurutkan dari kiri ke kanan di layar (berdasarkan x pergelangan),
    BUKAN berdasarkan label handedness atau urutan deteksi.
    Jika hanya 1 tangan, sisa fitur diisi 0.
    FUNGSI INI HARUS IDENTIK DENGAN YANG ADA DI extract_landmark.py.
    """
    hands_feats = []

    for hand_landmarks in multi_hand_landmarks:
        wrist = hand_landmarks.landmark[0]
        feats = []

        for lm in hand_landmarks.landmark:
            feats.append(lm.x - wrist.x)
            feats.append(lm.y - wrist.y)
            feats.append(lm.z - wrist.z)

        hands_feats.append((wrist.x, feats))

    # Urutkan kiri -> kanan di layar
    hands_feats.sort(key=lambda t: t[0])

    flat = []
    for _, feats in hands_feats:
        flat.extend(feats)

    # Padding jika hanya 1 tangan
    flat.extend([0] * (126 - len(flat)))

    return flat[:126]


cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if FLIP_FRAME:
        frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    prediction_text = "Tidak terdeteksi"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

        final_data = build_features(results.multi_hand_landmarks)

        landmarks = normalize_static_features(np.array(final_data)).reshape(1, -1)

        probs = model.predict_proba(landmarks)[0]
        i = int(np.argmax(probs))
        prediction_text = f"{model.classes_[i]} ({probs[i] * 100:.0f}%)"

    cv2.putText(
        frame,
        f"Hasil: {prediction_text}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Deteksi BISINDO", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# CATATAN:
# Jika gambar dataset Kaggle tidak mirror (tidak di-flip) sedangkan webcam
# di-flip, koordinat x akan terbalik dan akurasi webcam turun. Dalam kasus itu
# set FLIP_FRAME = False, atau tambahkan cv2.flip(img, 1) di extract_landmark.py
# sebelum cvtColor.