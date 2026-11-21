import cv2, time
from collections import Counter
from ultralytics import YOLO

model = YOLO("/home/jetson/selfdrivingcar_ws/src/autonomous_vehicle/imageprocessing/yolov8n.engine")          # or your YOLO11-seg best.pt, or a .engine built on this Colab GPU

cap = cv2.VideoCapture("/home/jetson/selfdrivingcar_ws/src/autonomous_vehicle/utils/moving_vehicles.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
out = cv2.VideoWriter("output_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

counts, n, t0 = Counter(), 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = model(frame, conf=0.50, verbose=False)[0]
    out.write(r.plot())                      # draws boxes (or masks for -seg)
    for c in r.boxes.cls:
        counts[model.names[int(c)]] += 1
    n += 1
    if n % 100 == 0:
        print(f"{n}/{total} frames")

cap.release(); out.release()
elapsed = time.time() - t0
print(f"Done: {n} frames in {elapsed:.1f}s ({n/elapsed:.1f} FPS)")
print("Detections per class:", dict(counts))
