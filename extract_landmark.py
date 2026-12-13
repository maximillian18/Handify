import cv2
import mediapipe as mp
import os
import csv

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

dataset_path = "dataset_gambar"
csv_file = "dataset_tangan.csv"


def build_features(multi_hand_landmarks):
    """
    Ubah landmark tangan menjadi 126 fitur (2 tangan x 21 titik x xyz).
    Tangan diurutkan dari kiri ke kanan di layar (berdasarkan x pergelangan),
    BUKAN berdasarkan label handedness atau urutan deteksi.
    Jika hanya 1 tangan, sisa fitur diisi 0.
    FUNGSI INI HARUS IDENTIK DENGAN YANG ADA DI realtime_detection.py.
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


with open(csv_file, mode='w', newline='') as f:

    writer = csv.writer(f)

    # Header CSV
    header = ["label"]

    for i in range(126):
        header.append(f"x{i}")

    writer.writerow(header)

    for label in sorted(os.listdir(dataset_path)):

        label_path = os.path.join(dataset_path, label)

        # Skip jika bukan folder
        if not os.path.isdir(label_path):
            continue

        print(f"\nProcessing Label: {label}")

        total = 0
        berhasil = 0

        for img_name in os.listdir(label_path):

            img_path = os.path.join(label_path, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            total += 1

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            result = hands.process(rgb)

            if result.multi_hand_landmarks:

                data = build_features(result.multi_hand_landmarks)

                writer.writerow([label] + data)
                berhasil += 1

        print(f"Label {label}: {berhasil}/{total} gambar berhasil diekstrak")

print("\nEkstraksi landmark selesai!")