import cv2
import os

label = input("Masukkan label gesture: ")

DATASET_DIR = "dataset_gambar"

save_dir = os.path.join(DATASET_DIR, label)

os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)

count = len(os.listdir(save_dir))

print("===================================")
print(f"Label : {label}")
print("Tekan S untuk simpan gambar")
print("Tekan Q untuk keluar")
print("===================================")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    cv2.putText(
        frame,
        f"Jumlah Data: {count}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Collect Dataset BISINDO", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):

        img_name = f"{count}.jpg"

        img_path = os.path.join(save_dir, img_name)

        cv2.imwrite(img_path, frame)

        count += 1

        print(f"Gambar disimpan: {img_path}")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()