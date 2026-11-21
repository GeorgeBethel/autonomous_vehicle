import json
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- Settings ----------------
MODEL_PATH = "/home/jetson/selfdrivingcar_ws/src/autonomous_vehicle/imageprocessing/yoloroadseg_weights_20_12_11.engine"   # or the .pt file
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"   # MP4 path
CALIB_FILE = "/home/jetson/selfdrivingcar_ws/src/autonomous_vehicle/utils/calibration.npz"   # from calibrate.py
POINTS_FILE = "/home/jetson/selfdrivingcar_ws/src/autonomous_vehicle/utils/bev_points.json"  # saved setup, reused next run (delete it to redo setup)
CONF = 0.4
IMGSZ = 640
DRIVABLE_KEYS = ("drivable",)   # substrings matched against class names
LANE_KEYS = ("lane",)
DEBUG = True                    # draw the clicked rectangle + horizon on the original panel

# ---- Settings that bev_points.json does not contain ----
NEAR_M = 0.28                    # ground distance from below the camera to the sheet's near edge (m); estimated, measure to confirm
SWAP_WIDTH_LENGTH = True         # your points fit a sheet 0.297 m across x 0.21 m deep; the file lists them the other way round
CLICKS_ON_UNDISTORTED = True     # True if the points were clicked on an undistorted image
PITCH_DELTA_DEG = 0.0            # camera pitch now minus pitch when the points were clicked (+ = tilted further down)

# ---- Bird's-eye view ----
BEV_W, BEV_H = 320, 480       # BEV_H should equal CENTER_H
PX_PER_M = 200                # 320 px = 1.6 m wide, 480 px = 2.4 m deep
Y_FAR_M = 2.5                 # top edge of the BEV; bottom edge = 2.5 - 2.4 = 0.1 m

# ---- Layout ----
CENTER_W, CENTER_H = 640, 480   # original video panel
SIDE_W, SIDE_H = 213, 160       # three left panels stacked = 480 tall

if not os.path.isfile(SOURCE):
    raise FileNotFoundError(f"Video file not found: {SOURCE}")


def load_calibration(path):
    """Load the camera matrix, distortion coefficients and calibration image size."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Calibration file not found: {path}")
    data = np.load(path, allow_pickle=True)
    keys = list(data.keys())
    print("Calibration file keys:", keys)

    def pick(names):
        for n in names:
            if n in data:
                return np.array(data[n])
        return None

    K = pick(("K", "mtx", "camera_matrix", "cameraMatrix", "intrinsics"))
    D = pick(("dist", "D", "dist_coeffs", "distCoeffs", "distortion"))
    if K is None or D is None:
        raise KeyError(f"Could not find camera matrix / distortion in {path}. "
                       f"Keys present: {keys}. Add your key names to pick(...).")
    size = pick(("img_size", "image_size", "size", "resolution", "frame_size"))
    if size is not None and size.size >= 2:
        size = size.flatten()
        cw, ch = int(size[0]), int(size[1])
    else:
        cw, ch = None, None
    return K.astype(np.float64).reshape(3, 3), D.astype(np.float64).flatten(), cw, ch


K_CAL, DIST, CALIB_W, CALIB_H = load_calibration(CALIB_FILE)
print("K =\n", K_CAL)
print("dist =", DIST)

model = YOLO(MODEL_PATH, task="segment")
print("Model classes:", model.names)   # check these match the keys above

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {SOURCE}")

ok, first = cap.read()
if not ok:
    raise RuntimeError("Could not read the first frame of the video.")
H_IMG, W_IMG = first.shape[:2]
print(f"Frame size: {W_IMG}x{H_IMG}")
if CALIB_W is not None and (CALIB_W, CALIB_H) != (W_IMG, H_IMG):
    print(f"WARNING: calibration size {CALIB_W}x{CALIB_H} differs from video {W_IMG}x{H_IMG}")


def undistort(img):
    return cv2.undistort(img, K_CAL, DIST) if np.any(DIST) else img


def label(img, text):
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ---------------- Bird's-eye setup (read from your existing bev_points.json) ----------------
if not os.path.isfile(POINTS_FILE):
    raise FileNotFoundError(f"{POINTS_FILE} not found in the current folder. "
                            f"Run from the folder that holds it, or set a full path.")
with open(POINTS_FILE) as f:
    setup = json.load(f)

src = np.array(setup["points"], dtype=np.float32)      # BL, BR, TR, TL
if src.shape != (4, 2):
    raise SystemExit(f"Expected 4 points in {POINTS_FILE}, got shape {src.shape}")
width_m = float(setup["width_m"])
length_m = float(setup["length_m"])
if SWAP_WIDTH_LENGTH:
    width_m, length_m = length_m, width_m
print(f"BEV rectangle: {width_m} m wide x {length_m} m long, near edge at {NEAR_M} m")

half_w = width_m / 2
near, far = NEAR_M, NEAR_M + length_m


def ground_to_bev(x_m, y_m):
    return [BEV_W / 2 + x_m * PX_PER_M, (Y_FAR_M - y_m) * PX_PER_M]


dst = np.array([ground_to_bev(-half_w, near), ground_to_bev(half_w, near),
                ground_to_bev(half_w, far), ground_to_bev(-half_w, far)], dtype=np.float32)
bev_M = cv2.getPerspectiveTransform(src, dst)

# Correct for a pitch change since the points were clicked (pure camera rotation about x)
if PITCH_DELTA_DEG != 0.0:
    d = np.radians(PITCH_DELTA_DEG)
    R = np.array([[1, 0, 0],
                  [0, np.cos(d), np.sin(d)],
                  [0, -np.sin(d), np.cos(d)]], dtype=np.float64)
    bev_M = bev_M @ (K_CAL @ R @ np.linalg.inv(K_CAL))
    print(f"Applied pitch correction of {PITCH_DELTA_DEG} deg")


def horizon_y(x):
    """Image row of the ground-plane horizon at column x (where the homography's denominator is 0)."""
    m = bev_M[2]
    if abs(m[1]) < 1e-9:
        return None
    return -(m[0] * x + m[2]) / m[1]


def draw_bev_grid(img):
    cv2.line(img, (BEV_W // 2, 0), (BEV_W // 2, BEV_H), (90, 90, 90), 1)
    y_near = Y_FAR_M - BEV_H / PX_PER_M
    for y_m in range(int(np.ceil(y_near)), int(Y_FAR_M) + 1):
        row = int(round((Y_FAR_M - y_m) * PX_PER_M))
        if 0 <= row < BEV_H:
            cv2.line(img, (0, row), (BEV_W, row), (90, 90, 90), 1)
            cv2.putText(img, f"{y_m} m", (4, row - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return img


cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
frame_idx = 0

while True:
    ok, frame = cap.read()
    if not ok:
        print("End of video.")
        break
    h, w = frame.shape[:2]

    result = model.predict(frame, conf=CONF, imgsz=IMGSZ, device=0, verbose=False)[0]

    drivable = np.zeros((h, w, 3), np.uint8)
    drivable_bin = np.zeros((h, w), np.uint8)
    lanes = np.zeros((h, w, 3), np.uint8)

    if result.masks is not None:
        classes = result.boxes.cls.int().tolist()
        for poly, c in zip(result.masks.xy, classes):
            if len(poly) < 3:
                continue
            name = result.names[c].lower()
            pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)

            if any(k in name for k in DRIVABLE_KEYS):
                cv2.fillPoly(drivable, [pts], (0, 200, 0))
                cv2.fillPoly(drivable_bin, [pts], 255)
            elif any(k in name for k in LANE_KEYS):
                cx = poly[:, 0].mean()
                color = (255, 128, 0) if cx < w / 2 else (0, 128, 255)  # left / right lane
                cv2.fillPoly(lanes, [pts], color)

    # Bird's-eye view: the mask must be in the same image space the points were clicked in
    if CLICKS_ON_UNDISTORTED:
        mask_u = undistort(drivable_bin)
        mask_u = ((mask_u > 127) * 255).astype(np.uint8)
    else:
        mask_u = drivable_bin
    bev = cv2.warpPerspective(mask_u, bev_M, (BEV_W, BEV_H), flags=cv2.INTER_NEAREST)
    if frame_idx % 30 == 0:
        print(f"frame {frame_idx}: mask pixels {np.count_nonzero(drivable_bin)}, "
              f"BEV pixels {np.count_nonzero(bev)}")
    frame_idx += 1
    bev_bgr = draw_bev_grid(cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR))

    # Resize each view to its panel
    orig = frame
    if DEBUG:
        orig = (undistort(frame) if CLICKS_ON_UNDISTORTED else frame).copy()
        cv2.polylines(orig, [src.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 2)
        y0, y1 = horizon_y(0), horizon_y(w)
        if y0 is not None and abs(y0) < 1e5 and abs(y1) < 1e5:
            cv2.line(orig, (0, int(round(y0))), (w, int(round(y1))), (0, 0, 255), 2)
    center = label(cv2.resize(orig, (CENTER_W, CENTER_H)), "Original")
    p_drivable = label(cv2.resize(drivable, (SIDE_W, SIDE_H), interpolation=cv2.INTER_NEAREST),
                       "Drivable area")
    p_binary = label(cv2.cvtColor(cv2.resize(drivable_bin, (SIDE_W, SIDE_H),
                                             interpolation=cv2.INTER_NEAREST),
                                  cv2.COLOR_GRAY2BGR), "Drivable mask")
    p_lanes = label(cv2.resize(lanes, (SIDE_W, SIDE_H), interpolation=cv2.INTER_NEAREST),
                    "Lanes")
    p_bev = label(bev_bgr, "Bird's-eye view")

    # Parent window: left column (3 panels) + center video + right BEV
    left_col = np.vstack([p_drivable, p_binary, p_lanes])
    canvas = np.hstack([left_col, center, p_bev])

    cv2.imshow("Road segmentation", canvas)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
