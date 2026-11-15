import json
import os
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

# ---- Settings ----
CALIB_FILE = "calibration.npz"   # from calibrate.py
IMAGE_PATH = "preview.webp"                # e.g. "road_images/road_000.jpg"; None = use the ROS2 camera topic
TOPIC = "/camera/color/image_raw"  # check with: ros2 topic list
POINTS_FILE = "bev_points.json"  # saved setup, reused next run (delete it to redo setup)

# --- Automatic setup using the checkerboard lying flat on the mat ---
AUTO_CHECKERBOARD = True
PATTERN = (8, 5)                 # inner corners (cols, rows), same as calibration
SQUARE_SIZE = 0.031              # meters

# --- Manual fallback: size of the ground rectangle you click (meters) ---
RECT_WIDTH_M = 0.210
RECT_LENGTH_M = 0.297

# Output scale and extra ground shown around the rectangle (meters).
PX_PER_M = 600       # 1 px = 1.67 mm. The 217 x 124 mm board area becomes 130 x 74 px
SIDE_M = 0.10        # extra ground to the left and right
FAR_M = 0.15         # extra ground beyond the far edge
NEAR_M = 0.05        # extra ground before the near edge

# ---- Load calibration ----
if not os.path.exists(CALIB_FILE):
    raise SystemExit(f"{CALIB_FILE} not found. Run calibrate.py first.")
data = np.load(CALIB_FILE)
K, dist = data["K"], data["dist"]
cal_w, cal_h = [int(v) for v in data["img_size"]]
print(f"Calibration loaded for {cal_w}x{cal_h}")

newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (cal_w, cal_h), alpha=0, newImgSize=(cal_w, cal_h))
map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, newK, (cal_w, cal_h), cv2.CV_16SC2)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def undistort(img):
    return cv2.remap(img, map1, map2, cv2.INTER_LINEAR)


def msg_to_bgr(msg):
    """Convert a sensor_msgs/Image to a BGR numpy array (no cv_bridge needed)."""
    h, w, step = msg.height, msg.width, msg.step
    buf = np.frombuffer(msg.data, np.uint8)
    enc = msg.encoding
    if enc in ("bgr8", "rgb8"):
        img = buf.reshape(h, step)[:, :w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()
    if enc == "mono8":
        return cv2.cvtColor(buf.reshape(h, step)[:, :w], cv2.COLOR_GRAY2BGR)
    if enc in ("yuv422_yuy2", "yuyv"):
        img = buf.reshape(h, step)[:, :w * 2].reshape(h, w, 2)
        return cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUY2)
    raise RuntimeError(f"Unsupported image encoding: {enc}")


class Grabber(Node):
    def __init__(self):
        super().__init__("bev_grabber")
        self.frame = None
        self.new = False
        self.create_subscription(Image, TOPIC, self.on_image, qos_profile_sensor_data)

    def on_image(self, msg):
        self.frame = msg_to_bgr(msg)
        self.new = True


def wait_for_frame(node, timeout=10.0):
    t0 = time.time()
    while node.frame is None:
        rclpy.spin_once(node, timeout_sec=0.05)
        if time.time() - t0 > timeout:
            raise SystemExit(f"No images received on {TOPIC} within {timeout:.0f} s. "
                             "Is the camera driver running? Check the topic name.")
    h, w = node.frame.shape[:2]
    if (w, h) != (cal_w, cal_h):
        raise SystemExit(f"Camera topic gives {w}x{h} but calibration is {cal_w}x{cal_h}.")


def find_board(und):
    """Detect the checkerboard in an undistorted image. Returns (corners Nx2, ok)."""
    gray = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(
        gray, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None, False
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 2), True


def board_rectangle(corners):
    """From the 4 outer inner-corners of the board, return (points BL,BR,TR,TL, width_m, length_m)."""
    cols, rows = PATTERN
    ids = [0, cols - 1, cols * rows - 1, (rows - 1) * cols]   # ring order around the board
    pts = corners[ids]
    long_m = (cols - 1) * SQUARE_SIZE      # 7 * 0.031 = 0.217 m
    short_m = (rows - 1) * SQUARE_SIZE     # 4 * 0.031 = 0.124 m

    # Sort the 4 corners by where they appear in the image
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    k_tl, k_br = int(np.argmin(s)), int(np.argmax(s))
    k_tr, k_bl = int(np.argmin(d)), int(np.argmax(d))
    if len({k_tl, k_br, k_tr, k_bl}) != 4:
        return None
    ordered = [pts[k_bl], pts[k_br], pts[k_tr], pts[k_tl]]

    # Is the bottom edge (BL -> BR) a long side or a short side of the board?
    bottom_is_long = {k_bl, k_br} in ({0, 1}, {2, 3})
    width_m = long_m if bottom_is_long else short_m
    length_m = short_m if bottom_is_long else long_m
    return [[float(p[0]), float(p[1])] for p in ordered], width_m, length_m


def grab_frame(node):
    print("Live view: press SPACE to freeze a frame, q to quit")
    if AUTO_CHECKERBOARD:
        print("Lay the checkerboard flat on the mat, fully visible, then press SPACE")
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.01)
        frame = node.frame
        und = undistort(frame)
        cv2.imshow("grab", und)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if AUTO_CHECKERBOARD:
                _, found = find_board(und)
                if not found:
                    print("Checkerboard not found in that frame, try again")
                    continue
            cv2.destroyWindow("grab")
            return frame
        if key == ord("q"):
            raise SystemExit
    raise SystemExit


def pick_points(img):
    """Manual fallback: click 4 ground points: bottom-left, bottom-right, top-right, top-left."""
    pts = []
    labels = ["1 bottom-left", "2 bottom-right", "3 top-right", "4 top-left"]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow("pick points")
    cv2.setMouseCallback("pick points", on_mouse)
    print("Click 4 corners of a known ground rectangle, in this order:")
    print("  bottom-left, bottom-right, top-right, top-left. 'z' = undo, ENTER = done, q = quit")
    while True:
        view = img.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, p, 5, (0, 255, 0), -1)
            cv2.putText(view, labels[i], (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if len(pts) == 4:
            cv2.polylines(view, [np.array(pts, np.int32)], True, (0, 200, 255), 2)
        cv2.imshow("pick points", view)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("z") and pts:
            pts.pop()
        elif key in (13, 10) and len(pts) == 4:
            break
        elif key == ord("q"):
            raise SystemExit
    cv2.destroyWindow("pick points")
    return [list(p) for p in pts]


def build_homography(src_pts, width_m, length_m):
    w_px = width_m * PX_PER_M
    l_px = length_m * PX_PER_M
    x0 = SIDE_M * PX_PER_M              # left edge of rectangle in the output
    y_far = FAR_M * PX_PER_M            # far (top) edge of rectangle in the output
    out_w = int(round((width_m + 2 * SIDE_M) * PX_PER_M))
    out_h = int(round((length_m + FAR_M + NEAR_M) * PX_PER_M))
    dst = np.float32([
        [x0,        y_far + l_px],      # bottom-left
        [x0 + w_px, y_far + l_px],      # bottom-right
        [x0 + w_px, y_far],             # top-right
        [x0,        y_far],             # top-left
    ])
    H = cv2.getPerspectiveTransform(np.float32(src_pts), dst)
    return H, (out_w, out_h)


# ---- Get the first frame ----
node = None
if IMAGE_PATH:
    raw = cv2.imread(IMAGE_PATH)
    if raw is None:
        raise SystemExit(f"Could not read {IMAGE_PATH}")
    if (raw.shape[1], raw.shape[0]) != (cal_w, cal_h):
        raise SystemExit(f"{IMAGE_PATH} is {raw.shape[1]}x{raw.shape[0]} but calibration is "
                         f"{cal_w}x{cal_h}. Use an image taken at the calibrated resolution.")
else:
    rclpy.init()
    node = Grabber()
    wait_for_frame(node)
    raw = grab_frame(node) if not os.path.exists(POINTS_FILE) else node.frame

und = undistort(raw)

# ---- Setup: load saved, else auto-detect the board, else click ----
if os.path.exists(POINTS_FILE):
    with open(POINTS_FILE) as f:
        saved = json.load(f)
    src_pts, width_m, length_m = saved["points"], saved["width_m"], saved["length_m"]
    print(f"Loaded setup from {POINTS_FILE} (delete the file to redo it)")
else:
    result = None
    if AUTO_CHECKERBOARD:
        corners, found = find_board(und)
        if found:
            result = board_rectangle(corners)
        if result is None:
            print("Checkerboard not found, falling back to manual clicking")
    if result is not None:
        src_pts, width_m, length_m = result
        print(f"Board found: rectangle {width_m * 1000:.0f} x {length_m * 1000:.0f} mm")
    else:
        src_pts = pick_points(und)
        width_m, length_m = RECT_WIDTH_M, RECT_LENGTH_M
    with open(POINTS_FILE, "w") as f:
        json.dump({"points": src_pts, "width_m": width_m, "length_m": length_m}, f)
    print(f"Saved setup to {POINTS_FILE}. You can remove the board now; keep the camera fixed.")

H, out_size = build_homography(src_pts, width_m, length_m)
print("Homography H:\n", H)
print(f"Output {out_size[0]}x{out_size[1]} px at {PX_PER_M} px/m")

# ---- Show result ----
poly = np.array(src_pts, np.int32)

if node is None:
    bev = cv2.warpPerspective(und, H, out_size)
    preview = und.copy()
    cv2.polylines(preview, [poly], True, (0, 200, 255), 2)
    cv2.imshow("undistorted", preview)
    cv2.imshow("bird's eye", bev)
    cv2.imwrite("birdseye.jpg", bev)
    print("Saved birdseye.jpg. Press any key in a window to exit.")
    cv2.waitKey(0)
else:
    print("Live bird's-eye view from ROS2. q = quit, s = save snapshot")
    n = 0
    bev = None
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.01)
        if node.new:
            node.new = False
            und = undistort(node.frame)
            bev = cv2.warpPerspective(und, H, out_size)
            view = und.copy()
            cv2.polylines(view, [poly], True, (0, 200, 255), 2)
            cv2.imshow("undistorted", view)
            cv2.imshow("bird's eye", bev)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and bev is not None:
            cv2.imwrite(f"birdseye_{n:03d}.jpg", bev)
            print(f"saved birdseye_{n:03d}.jpg")
            n += 1
    node.destroy_node()
    rclpy.shutdown()

cv2.destroyAllWindows()
