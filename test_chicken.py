from ultralytics import YOLO
import cv2

# Load model đã train
model = YOLO("runs/detect/train/weights/best.pt")

# Video đầu vào
video_path = "Download1.mp4"
cap = cv2.VideoCapture(video_path)

# Chuẩn bị ghi video đầu ra
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(
    "result.mp4",
    fourcc,
    cap.get(cv2.CAP_PROP_FPS),
    (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
)

max_chickens = 0              # tổng số gà duy nhất
seen_ids = set()              # lưu ID các con gà đã thấy

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Dùng tracking để có ID (ByteTrack mặc định)
    results = model.track(frame, persist=True, verbose=False)

    if results[0].boxes.id is not None:  # có ID được gán
        for box_id in results[0].boxes.id.int().cpu().tolist():
            if box_id not in seen_ids:
                seen_ids.add(box_id)
                max_chickens += 1  # chỉ tăng khi gặp ID mới

    annotated = results[0].plot()

    # Ghi CHỈ số lượng gà hiện tại trong video
    current_count = len(results[0].boxes)
    cv2.putText(
        annotated,
        f"Current: {current_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    out.write(annotated)
    cv2.imshow("Chicken Tracking", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):  # nhấn Q để thoát
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("🐔 Tổng số gà duy nhất trong video:", max_chickens)
