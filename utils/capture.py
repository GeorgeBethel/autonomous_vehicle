import os
import sys
import time
import cv2

# ---- Settings ----
CAM_INDEX = 1              # Astra Pro color camera (USB 2.0 Camera)
WIDTH, HEIGHT = 640, 480  # must match the resolution you'll use at runtime
PATTERN = (8, 5)           # INNER corners (cols, rows): 9x6 squares -> 8x5 corners
OUT_DIR = "calib_images"
DETECT_EVERY = 3           # run corner detection on every Nth frame only
DETECT_WIDTH = 640         # detect on a frame downscaled to this width (live preview only)

os.makedirs(OUT_DIR, exist_ok=True)

backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_V4L2
cap = cv2.VideoCapture(CAM_INDEX, backend)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # avoid lag from queued frames

if not cap.isOpened():
    raise SystemExit("Could not open camera. Try another CAM_INDEX.")

actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
print(f"Camera running at {actual[0]}x{actual[1]}, driver FPS setting: {cap.get(cv2.CAP_PROP_FPS):.1f}")
if actual != (WIDTH, HEIGHT):
    print("WARNING: requested resolution not granted. Calibrate at what you actually get.")

scale = min(1.0, DETECT_WIDTH / actual[0])
count = len(os.listdir(OUT_DIR))
print("SPACE = save frame (only if corners found), q = quit")

frame_i = 0
found, corners = False, None
t0, fps = time.time(), 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        print("Frame grab failed")
        break

    # Cheap live detection: every Nth frame, on a downscaled image
    if frame_i % DETECT_EVERY == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        found, corners = cv2.findChessboardCorners(
            gray, PATTERN,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
        if found and scale < 1.0:
            corners = corners / scale   # back to full-res coordinates for drawing
    frame_i += 1

    # FPS counter (smoothed)
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - t0, 1e-6))
    t0 = now

    view = frame.copy()
    if found:
        cv2.drawChessboardCorners(view, PATTERN, corners, found)
    cv2.putText(view, f"saved: {count}  corners: {'YES' if found else 'no'}  fps: {fps:.1f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0) if found else (0, 0, 255), 2)
    cv2.imshow("capture", view)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" ") and found:
        # Re-check at full resolution so the saved image is guaranteed usable by calibrate.py
        full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ok_full, _ = cv2.findChessboardCorners(
            full_gray, PATTERN,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok_full:
            cv2.imwrite(os.path.join(OUT_DIR, f"img_{count:03d}.jpg"), frame)  # save the clean frame
            count += 1
            print(f"saved {count}")
        else:
            print("Full-res check failed, not saved. Hold the board steadier or move closer.")

cap.release()
cv2.destroyAllWindows()
