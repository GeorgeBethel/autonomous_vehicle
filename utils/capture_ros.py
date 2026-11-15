import os
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

# ---- Settings ----
TOPIC = "/camera/color/image_raw"   # check with: ros2 topic list
PATTERN = (8, 5)                    # INNER corners (cols, rows): 9x6 squares -> 8x5 corners
OUT_DIR = "calib_images"            # calibration images (need the checkerboard visible)
RAW_DIR = "road_images"             # plain frames saved with 'r' (any scene)
DETECT_EVERY = 3                    # run corner detection on every Nth new frame only


def msg_to_bgr(msg):
    """Convert a sensor_msgs/Image to a BGR numpy array (no cv_bridge needed)."""
    h, w, step = msg.height, msg.width, msg.step
    data = np.frombuffer(msg.data, np.uint8)
    enc = msg.encoding
    if enc in ("bgr8", "rgb8"):
        img = data.reshape(h, step)[:, :w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()
    if enc == "mono8":
        img = data.reshape(h, step)[:, :w]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if enc in ("yuv422_yuy2", "yuyv"):
        img = data.reshape(h, step)[:, :w * 2].reshape(h, w, 2)
        return cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUY2)
    raise RuntimeError(f"Unsupported image encoding: {enc}")


class Grabber(Node):
    def __init__(self):
        super().__init__("calib_grabber")
        self.frame = None
        self.new = False
        self.create_subscription(Image, TOPIC, self.on_image, qos_profile_sensor_data)

    def on_image(self, msg):
        self.frame = msg_to_bgr(msg)
        self.new = True


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    rclpy.init()
    node = Grabber()

    count = len(os.listdir(OUT_DIR))
    raw_count = len(os.listdir(RAW_DIR))
    print(f"Waiting for images on {TOPIC} ...")
    print("SPACE = save calibration frame (only if corners found), r = save plain frame, q = quit")

    announced = False
    n_frames = 0
    found, corners = False, None

    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.01)
        if node.frame is None:
            cv2.waitKey(1)
            continue
        frame = node.frame
        if not announced:
            print(f"Receiving {frame.shape[1]}x{frame.shape[0]}. Calibrate at exactly this size.")
            announced = True

        if node.new:
            node.new = False
            if n_frames % DETECT_EVERY == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, corners = cv2.findChessboardCorners(
                    gray, PATTERN,
                    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
            n_frames += 1

        view = frame.copy()
        if found:
            cv2.drawChessboardCorners(view, PATTERN, corners, found)
        cv2.putText(view, f"saved: {count}  corners: {'YES' if found else 'no'}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("capture (ROS)", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and found:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ok_full, _ = cv2.findChessboardCorners(
                gray, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ok_full:
                cv2.imwrite(os.path.join(OUT_DIR, f"img_{count:03d}.jpg"), frame)  # clean frame
                count += 1
                print(f"saved calibration frame {count}")
            else:
                print("Full check failed, not saved. Hold the board steadier.")
        if key == ord("r"):
            cv2.imwrite(os.path.join(RAW_DIR, f"road_{raw_count:03d}.jpg"), frame)
            raw_count += 1
            print(f"saved plain frame {raw_count} in {RAW_DIR}/")

    node.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
