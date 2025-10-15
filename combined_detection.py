from ultralytics import YOLO
import cv2
import numpy as np
import os

# === 1️⃣ Load model YOLOv8 hasil training ===
model = YOLO("best.pt")  # pastikan file best.pt ada di direktori yang sama

def detect_rail_with_canny(image_path, save_path="yolo_canny_result.jpg", show=False):
    """
    Deteksi jalur rel menggunakan YOLOv8, lalu terapkan Canny Edge Detection
    pada area rel yang terdeteksi.
    """
    # === 2️⃣ Baca gambar input ===
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Gambar tidak ditemukan: {image_path}")
        return

    # === 3️⃣ Jalankan deteksi YOLO ===
    results = model(image)

    # === 4️⃣ Ambil hasil segmentasi YOLO ===
    annotated_frame = results[0].plot()  # hasil deteksi berlabel
    masks = results[0].masks  # hasil segmentasi (jika model instance segmentation)

    if masks is None:
        print("⚠️ Model tidak menghasilkan mask segmentasi, mungkin model deteksi biasa.")
        cv2.imwrite(save_path, annotated_frame)
        return

    # === 5️⃣ Gabungkan semua mask jadi satu area rel ===
    combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for mask in masks.data:
        mask_resized = mask.cpu().numpy().astype(np.uint8) * 255
        combined_mask = cv2.bitwise_or(combined_mask, mask_resized)

    # === 6️⃣ Terapkan Canny hanya pada area rel ===
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # === 7️⃣ Terapkan mask agar hanya tepi rel yang ditampilkan ===
    masked_edges = cv2.bitwise_and(edges, combined_mask)

    # === 8️⃣ Gabungkan hasil deteksi YOLO dengan tepi rel ===
    edges_colored = cv2.cvtColor(masked_edges, cv2.COLOR_GRAY2BGR)
    combined_result = cv2.addWeighted(annotated_frame, 0.8, edges_colored, 1.0, 0)

    # === 9️⃣ Simpan dan tampilkan hasil ===
    cv2.imwrite(save_path, combined_result)
    print(f"✅ Hasil YOLO + Canny disimpan di: {os.path.abspath(save_path)}")

    if show:
        cv2.imshow("YOLO + Canny Rail Detection", combined_result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# === 🔍 Contoh penggunaan ===
detect_rail_with_canny(
    "rail_segmentation/train/images/1000195092_0008-0_jpeg.rf.21e457dca177843e81765e546f0ccd21.jpg",
    show=True
)
