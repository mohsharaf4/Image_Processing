import cv2
from ultralytics import YOLO

model_path = "runs/detect/runs/train/blue_red_box_detector-7/weights/best.pt"

kfs_color ={ "Blue_KFS": (255, 0,   0),
             "Red_KFS":  (0,   0, 255)}

if __name__ == '__main__':
    model = YOLO(model_path)

    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("Error: Cannot open camera.")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame = cv2.GaussianBlur(frame, (5, 5), 0)

        results = model.track(frame, conf=0.5, tracker="botsort.yaml", persist=True, verbose=False)

        blue_count = 0
        red_count  = 0

        for result in results:
            for box in result.boxes:
                cls_id     = int(box.cls)
                class_name = model.names[cls_id]
                confidence = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                track_id   = int(box.id) if box.id is not None else -1

                if class_name == "Blue_KFS":
                    blue_count += 1
                elif class_name == "Red_KFS":
                    red_count += 1

                color = kfs_color.get(class_name, (0, 255, 0))
                label = f"{class_name} ID#{track_id} {confidence:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.putText(frame, f"Blue: {blue_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(frame, f"Red :  {red_count}" , (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("KFS Box Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
