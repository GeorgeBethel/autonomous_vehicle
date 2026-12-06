import re
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from ultralytics import YOLO

# ---------------- Settings ----------------
WS = "/home/jetson/selfdrivingcar_ws/src/autonomous_vehicle/imageprocessing"
MODEL_PATH = f"{WS}/selfdriving.engine"   # one model for everything (or the .pt file)
OBJECT_MODEL_PATH = None   # optional second model for the non-road classes; None = MODEL_PATH does it all
TOPIC = sys.argv[1] if len(sys.argv) > 1 else "/camera/color/image_raw"   # ROS 2 image topic
IMGSZ = 640
DRIVABLE_KEYS = ("drivable",)   # substrings matched against class names
LANE_KEYS = ("lane",)

# Confidence per class (by name, lower case). Classes not listed use CONF_DEFAULT.
CONF_DEFAULT = 0.4
CLASS_CONF = {
    "drivable area": 0.70,
    "left lane": 0.70,
    "right lane": 0.70,
    "crosswalk": 0.70,
    "green traffic light": 0.5,
    "red traffic light": 0.1,
    "yellow traffic light": 0.5,
}

MERGE_CROSSWALK_INTO_ROAD = True   # the crosswalk is drivable: add it to the drivable mask

# Keep the last mask this many frames when a class briefly disappears (0 or not listed = no hold).
# "left lane" / "right lane" refer to the left/right lane topics.
HOLD_FRAMES = {
    "drivable area": 5,
    "left lane": 3,
    "right lane": 3,
    "red traffic light": 3,
}


def is_drivable(name):
    return any(k in name.lower() for k in DRIVABLE_KEYS)


def is_lane(name):
    return any(k in name.lower() for k in LANE_KEYS)


def conf_for(name):
    return CLASS_CONF.get(name.lower(), CONF_DEFAULT)


road_model = YOLO(MODEL_PATH, task="segment")
ROAD_NAMES = {int(k): v for k, v in road_model.names.items()}
print("Model classes:", ROAD_NAMES)

object_model, OBJ_NAMES = None, {}
if OBJECT_MODEL_PATH:
    object_model = YOLO(OBJECT_MODEL_PATH, task="segment")
    OBJ_NAMES = {int(k): v for k, v in object_model.names.items()}
    print("Object model classes:", OBJ_NAMES)

# Which classes each model is used for:
#   road model   -> drivable area + lanes (and everything else too if there is no object model)
#   object model -> everything that is not road/lane
ROAD_USE = {c for c, n in ROAD_NAMES.items()
            if is_drivable(n) or is_lane(n) or object_model is None}
OBJ_USE = {c for c, n in OBJ_NAMES.items() if not (is_drivable(n) or is_lane(n))}

# Topics for the non-road classes, keyed by lower-case class name
OTHER_CLASSES = sorted({n.lower() for c, n in ROAD_NAMES.items() if c in ROAD_USE
                        and not (is_drivable(n) or is_lane(n))}
                       | {OBJ_NAMES[c].lower() for c in OBJ_USE})

ROAD_MIN_CONF = min([conf_for(ROAD_NAMES[c]) for c in ROAD_USE] or [CONF_DEFAULT])
OBJ_MIN_CONF = min([conf_for(OBJ_NAMES[c]) for c in OBJ_USE] or [CONF_DEFAULT])


def to_topic_name(class_name):
    """'red traffic light' -> 'red_traffic_light' (valid ROS 2 topic name)."""
    slug = re.sub(r"[^a-z0-9]+", "_", class_name.lower()).strip("_")
    return slug if slug and not slug[0].isdigit() else f"class_{slug}"


class Holder:
    """Reuses the last non-empty mask for up to N frames when a detection drops out."""

    def __init__(self):
        self.last = {}     # key -> last non-empty mask
        self.missed = {}   # key -> frames since that mask

    def apply(self, key, mask, n_hold):
        if mask.any():
            self.last[key] = mask
            self.missed[key] = 0
            return mask
        if n_hold <= 0 or key not in self.last:
            return mask
        self.missed[key] += 1
        if self.missed[key] <= n_hold and self.last[key].shape == mask.shape:
            return self.last[key]          # brief dropout: publish the previous mask
        return mask


def image_to_bgr(msg):
    """Convert a sensor_msgs/Image to a BGR uint8 array (no cv_bridge needed)."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}
    enc = msg.encoding.lower()
    if enc not in channels:
        raise ValueError(f"Unsupported image encoding '{msg.encoding}'. "
                         f"Supported: {list(channels)}")
    c = channels[enc]
    buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = buf[:, :msg.width * c].reshape(msg.height, msg.width, c)   # drops row padding
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == "mono8":
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return img.copy()   # bgr8


def mask_to_msg(mask, header):
    """Build a mono8 sensor_msgs/Image from a (H, W) uint8 mask, keeping the camera header."""
    msg = Image()
    msg.header = header
    msg.height, msg.width = mask.shape
    msg.encoding = "mono8"
    msg.is_bigendian = 0
    msg.step = msg.width
    msg.data = mask.tobytes()
    return msg


def detections(model, names, use, min_conf, frame):
    """Yield (polygon, class name) for the classes this model is used for, above their threshold."""
    if not use:
        return
    result = model.predict(frame, conf=min_conf, imgsz=IMGSZ, device=0, verbose=False)[0]  # where prediction happens
    if result.masks is None:
        return
    classes = result.boxes.cls.int().tolist()
    confs = result.boxes.conf.tolist()
    for poly, c, cf in zip(result.masks.xy, classes, confs):
        if c not in use or len(poly) < 3 or cf < conf_for(names[c]):
            continue
        yield poly, names[c].lower()


class CameraSub(Node):
    """Keeps only the newest frame, so a slow model never builds up a backlog."""

    def __init__(self, topic):
        super().__init__("road_segmentation")
        self.frame = None
        self.header = None
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)

        self.pub_drivable = self.create_publisher(Image, "/road_seg/drivable_mask", 10)
        self.pub_left = self.create_publisher(Image, "/road_seg/left_lane_mask", 10)
        self.pub_right = self.create_publisher(Image, "/road_seg/right_lane_mask", 10)

        # One topic for every other class: /road_seg/<class>_mask
        self.other_pubs = {}
        for name in OTHER_CLASSES:
            t = f"/road_seg/{to_topic_name(name)}_mask"
            self.other_pubs[name] = self.create_publisher(Image, t, 10)
            self.get_logger().info(f"  '{name}' (conf {conf_for(name)}) -> {t}")
        self.get_logger().info(f"Subscribed to {topic}; publishing /road_seg/*_mask")

    def on_image(self, msg):
        try:
            self.frame = image_to_bgr(msg)
            self.header = msg.header
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)


rclpy.init()
node = CameraSub(TOPIC)
holder = Holder()

try:
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.01)
        frame, header = node.frame, node.header
        node.frame = None                         # take the newest frame, if any
        if frame is None:
            continue
        h, w = frame.shape[:2]

        drivable_bin = np.zeros((h, w), np.uint8)
        left_bin = np.zeros((h, w), np.uint8)
        right_bin = np.zeros((h, w), np.uint8)
        other_bins = {name: np.zeros((h, w), np.uint8) for name in node.other_pubs}

        found = list(detections(road_model, ROAD_NAMES, ROAD_USE, ROAD_MIN_CONF, frame))
        if object_model is not None:
            found += list(detections(object_model, OBJ_NAMES, OBJ_USE, OBJ_MIN_CONF, frame))

        for poly, name in found:
            pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
            if is_drivable(name):
                cv2.fillPoly(drivable_bin, [pts], 255)
            elif is_lane(name):
                cx = poly[:, 0].mean()
                if cx < w / 2:                                   # left lane
                    cv2.fillPoly(left_bin, [pts], 255)
                else:                                            # right lane
                    cv2.fillPoly(right_bin, [pts], 255)
            elif name in other_bins:
                cv2.fillPoly(other_bins[name], [pts], 255)
                if MERGE_CROSSWALK_INTO_ROAD and "crosswalk" in name:
                    cv2.fillPoly(drivable_bin, [pts], 255)

        # Bridge short dropouts
        drivable_bin = holder.apply("drivable area", drivable_bin, HOLD_FRAMES.get("drivable area", 0))
        left_bin = holder.apply("left lane", left_bin, HOLD_FRAMES.get("left lane", 0))
        right_bin = holder.apply("right lane", right_bin, HOLD_FRAMES.get("right lane", 0))
        for name in other_bins:
            other_bins[name] = holder.apply(name, other_bins[name], HOLD_FRAMES.get(name, 0))

        # Publish the masks with the camera frame's timestamp
        node.pub_drivable.publish(mask_to_msg(drivable_bin, header))
        node.pub_left.publish(mask_to_msg(left_bin, header))
        node.pub_right.publish(mask_to_msg(right_bin, header))
        for name, pub in node.other_pubs.items():
            pub.publish(mask_to_msg(other_bins[name], header))
except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()