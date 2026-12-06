#!/usr/bin/env python3
"""
Drive a Yahboom ROSMASTER R2 from the trained steering/velocity model.

Subscribes to /road/center_points (std_msgs/Float32MultiArray), predicts steering and
forward speed with the trained network, and sends them to the board with
set_car_motion(vx, 0, vz) - the same call the gamepad script uses.

Run it on the robot (the machine the Rosmaster board is plugged into).
DRY_RUN = True only prints what would be commanded.

Traffic decisions: TrafficDecisionSM reads the segmentation node's masks (stop sign,
crosswalk, traffic lights, person, drivable area) and decides STOP or GO:
  - crosswalk + (red light or person on it) -> keep driving until the near edge of the crosswalk
                                             reaches the bottom of the image, then wait until the
                                             red light is off and the person has left
  - red traffic light, no crosswalk       -> stop
  - crosswalk, no person, no red light    -> keep driving
  - stop sign + pedestrian                -> keep driving until the sign is no longer detected,
                                             then wait until the pedestrian has finished crossing
  - stop sign, no pedestrian              -> keep driving until the sign is no longer detected,
                                             stop for STOP_SIGN_WAIT_S (2 s), then continue
The neural network only steers; this state machine decides whether the car may move.
"""

import json
import math
import time

import cv2
import numpy as np
import rclpy
import torch
import torch.nn as nn
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

# ---------------- Settings ----------------
MODEL_PATH = "steering_velocity_model.pt"
META_PATH = "steering_velocity_meta.json"
POINTS_TOPIC = "/road/center_points"      # std_msgs/Float32MultiArray

DRY_RUN = False             # True = only print what WOULD be commanded; the robot is not touched.
                          # Set to False only after the dry run looks right and the wheels are off the ground.

# ---- Message layout ----
# 8 values:  "interleaved" = [x1, y1, x2, y2, x3, y3, x4, y4]   (same order as the CSV columns)
#            "x_then_y"    = [x1, x2, x3, x4, y1, y2, y3, y4]
# 4 values:  [x1, x2, x3, x4]  (detected automatically)
LAYOUT = "interleaved"

# ---- Robot (same values as the gamepad script) ----
BOARD_PORT = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"  # or "/dev/myserial"
CAR_TYPE = 5              # 5 = R2

# ---- Control ----
RATE_HZ = 20.0
STALE_AFTER_S = 0.5       # no new points for this long -> stop the car
MAX_MISSING = 4           # more undetected points than this -> stop the car. 4 = never stop for this;
                          # the model decides (it was trained on frames where the road is lost)

# The gamepad script sends vz in [-MAX_TURN, MAX_TURN] as the "steering command", positive = left
# (its INVERT_STEER makes stick-right give a negative vz). The model's steering is positive when
# the road bends left, so the sign is +1. Flip it if the car steers the wrong way.
STEERING_SIGN = 1.0
STEER_GAIN = 1.0          # vz = STEERING_SIGN * STEER_GAIN * model steering (rad). Tune against the gamepad script.
MAX_TURN = 1.0            # clamp for vz, same as the gamepad script
STEER_SMOOTH_ALPHA = 0.5  # 0 = no smoothing; closer to 1 = smoother but slower to react
MAX_SPEED = 0.3           # m/s, same as the gamepad script
FIXED_SPEED = None        # e.g. 0.15 to ignore the predicted velocity and drive at a constant speed

# ---- Traffic decisions (TrafficDecisionSM) ----
TRAFFIC_DECISIONS = True                      # False = ignore signs, lights and people
MASK_TOPICS = {                               # mono8 masks from the segmentation node
    "stop_sign": "/road_seg/stop_sign_mask",
    "crosswalk": "/road_seg/crosswalk_mask",
    "red_light": "/road_seg/red_traffic_light_mask",
    "yellow_light": "/road_seg/yellow_traffic_light_mask",
    "green_light": "/road_seg/green_traffic_light_mask",
    "person": "/road_seg/person_mask",
    "drivable": "/road_seg/drivable_mask",
}
REQUIRED_MASKS = ("person", "crosswalk")      # stop if these stop arriving (others missing = not detected)
MASK_STALE_S = 0.5        # masks older than this are treated as missing
STOP_IF_NO_MASKS = True   # True = stop when a required mask stops arriving (safe)

# Minimum mask size (pixels) for a detection to count - ignores specks / far-away objects
MIN_PX = {"stop_sign": 150, "crosswalk": 500, "red_light": 30, "yellow_light": 30,
          "green_light": 30, "person": 200}

# Debounce: a signal turns ON after being seen for ON_S, OFF after being gone for OFF_S
DEBOUNCE = {              # name: (ON_S, OFF_S)
    "stop_sign": (0.15, 0.5),            # OFF_S = how long the sign must be gone before "passed it"
    "crosswalk": (0.15, 0.5),
    "red_light": (0.2, 0.5),
    "yellow_light": (0.2, 0.5),
    "person_on_crosswalk": (0.1, 1.0),   # OFF_S = wait after the person has left the crosswalk
    "person_on_road": (0.1, 1.0),        # OFF_S = wait after the pedestrian is gone (stop sign)
}

STOP_SIGN_WAIT_S = 2.0        # full stop at a stop sign
STOP_SIGN_COOLDOWN_S = 5.0    # after leaving a stop sign, ignore stop signs this long (same sign)
YELLOW_LIGHT_STOPS = False    # True = treat yellow like red

# Person position checks: the bottom part of each person ("feet") must touch the zone
ZONE_MARGIN_PX = 20       # grow the crosswalk / road mask by this many pixels
FEET_FRACTION = 0.25      # bottom part of each person (fraction of their height) = their feet
MIN_OVERLAP_PX = 30       # feet pixels that must touch the zone
CROSSWALK_PERSON_RULE = "on_crosswalk"   # "on_crosswalk" or "anywhere" (any person while a crosswalk is seen)

# Crosswalk with a red light or a person: drive up to the crosswalk edge, then wait
CROSSWALK_STOP_AT = 0.95     # stop when the near (lowest) edge of the crosswalk is this far down the image
                             # (0 = top, 1 = bottom). Lower it to stop further back.
CROSSWALK_LOST_NEAR = 0.75   # if the crosswalk disappears after being seen this low, assume we reached it
CROSSWALK_MEMORY_S = 1.0     # how long a crosswalk that drops out of detection is still remembered

torch.set_num_threads(1)  # keep the GPU and most CPU free for the segmentation node


# ---------------- Model (same architecture as the training notebook) ----------------
class Net(nn.Module):
    def __init__(self, n_in, n_out, hidden, p):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


with open(META_PATH) as f:
    meta = json.load(f)
FEATURE_NAMES = meta["feature_names"]
TARGETS = meta["targets"]
if "x_fill_value" in meta:      # new models: a missing x value (road lost) is set to this value (0)
    FILL = {f"p{i}_x": float(meta["x_fill_value"]) for i in range(1, 5)}
else:                           # models trained earlier with a median fill
    FILL = meta["x_fill_median"]
MU_X, SD_X = meta["feature_mean"], meta["feature_std"]
MU_Y = np.array(meta["target_mean"], dtype=np.float32)
SD_Y = np.array(meta["target_std"], dtype=np.float32)
i_steer = TARGETS.index("steering_angle_rad")
i_vel = TARGETS.index("velocity_mps")

model = Net(len(FEATURE_NAMES), len(TARGETS), meta["hidden"], meta["dropout"])
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()


def parse_points(data):
    """Return the 4 x-coordinates from a Float32MultiArray's data."""
    n = len(data)
    if n == 8:
        return list(data[0::2]) if LAYOUT == "interleaved" else list(data[0:4])
    if n == 4:
        return list(data)
    raise ValueError(f"Expected 4 or 8 values in the message, got {n}")


def predict(xs):
    """xs = 4 x-coordinates (nan or negative = point not detected). Returns (steering_rad, velocity_mps, n_missing)."""
    row, n_missing = {}, 0
    for i, v in enumerate(xs, start=1):
        missing = (not math.isfinite(v)) or v < 0
        n_missing += int(missing)
        row[f"p{i}_x"] = FILL[f"p{i}_x"] if missing else float(v)
        row[f"p{i}_missing"] = 1.0 if missing else 0.0
    vec = np.array([(row[c] - MU_X[c]) / SD_X[c] for c in FEATURE_NAMES], dtype=np.float32)[None, :]
    with torch.no_grad():
        out = model(torch.from_numpy(vec)).numpy()[0] * SD_Y + MU_Y
    return float(out[i_steer]), float(out[i_vel]), n_missing


def mask_from_msg(msg):
    """sensor_msgs/Image (mono8) -> (H, W) bool array."""
    buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    return buf[:, :msg.width] > 0


_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ZONE_MARGIN_PX + 1,) * 2) \
    if ZONE_MARGIN_PX > 0 else None


def person_in_zone(person, zone):
    """True if the feet (bottom part) of any person overlap the zone mask."""
    if person is None or zone is None or not person.any() or not zone.any():
        return False
    if person.shape != zone.shape:
        return False
    z = zone.astype(np.uint8)
    if _KERNEL is not None:
        z = cv2.dilate(z, _KERNEL)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(person.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < MIN_PX["person"]:
            continue
        feet_top = y + int(h * (1.0 - FEET_FRACTION))
        feet = labels[feet_top:y + h, x:x + w] == k
        if np.count_nonzero(feet & (z[feet_top:y + h, x:x + w] > 0)) >= MIN_OVERLAP_PX:
            return True
    return False


class Debounce:
    """Turns ON after the raw signal has been True for on_s, OFF after False for off_s."""

    def __init__(self, on_s, off_s):
        self.on_s, self.off_s = on_s, off_s
        self.state = False
        self.since = None

    def update(self, raw, now):
        if raw == self.state:
            self.since = None
        else:
            if self.since is None:
                self.since = now
            if now - self.since >= (self.on_s if raw else self.off_s):
                self.state = raw
                self.since = None
        return self.state


class TrafficDecisionSM:
    """All stop/go decisions for road signs, traffic lights and pedestrians.

    Inputs (booleans, from the masks): stop_sign, crosswalk, red_light, yellow_light,
    person_on_crosswalk, person_on_road.
    update() returns (must_stop, reason).

    Stop-sign states:
      DRIVING                -> stop sign seen                         -> APPROACHING_STOP_SIGN
      APPROACHING_STOP_SIGN  -> sign no longer detected (reached it):
                                  pedestrian on the road               -> WAITING_FOR_PEDESTRIAN
                                  no pedestrian                        -> STOPPED_AT_STOP_SIGN
                             (keeps driving while approaching, even if a pedestrian is crossing)
      STOPPED_AT_STOP_SIGN   -> pedestrian on the road                 -> WAITING_FOR_PEDESTRIAN
                             -> stopped STOP_SIGN_WAIT_S               -> STOP_SIGN_COOLDOWN
      WAITING_FOR_PEDESTRIAN -> pedestrian gone (+ OFF_S wait)         -> STOP_SIGN_COOLDOWN
      STOP_SIGN_COOLDOWN     -> STOP_SIGN_COOLDOWN_S passed            -> DRIVING

    Crosswalk states (red light or person on the crosswalk = "hazard"):
      CW_CLEAR               -> hazard while a crosswalk is seen       -> CW_APPROACHING (keep driving)
      CW_APPROACHING         -> crosswalk edge at bottom of image      -> CW_STOPPED
                             -> hazard gone before we got there        -> CW_CLEAR
      CW_STOPPED             -> red light off AND person gone          -> CW_CLEAR
    A red light with no crosswalk in view stops the car straight away.
    """

    DRIVING = "DRIVING"
    APPROACHING = "APPROACHING_STOP_SIGN"
    STOPPED = "STOPPED_AT_STOP_SIGN"
    WAIT_PED = "WAITING_FOR_PEDESTRIAN"
    COOLDOWN = "STOP_SIGN_COOLDOWN"

    def __init__(self, logger):
        self.log = logger
        self.state = self.DRIVING
        self.t_state = 0.0
        self.deb = {k: Debounce(on, off) for k, (on, off) in DEBOUNCE.items()}
        self.signals = {k: False for k in DEBOUNCE}
        self.cw_state = self.CW_CLEAR
        self.cw_last_bottom = None         # lowest crosswalk row (0..1) when last seen
        self.t_cw_seen = -1e9

    CW_CLEAR = "CW_CLEAR"
    CW_APPROACHING = "CW_APPROACHING"
    CW_STOPPED = "CW_STOPPED"

    def _cw_goto(self, new, why):
        if new != self.cw_state:
            self.log.info(f"[traffic] {self.cw_state} -> {new}  ({why})")
            self.cw_state = new

    @staticmethod
    def _hazard_text(d):
        return " + ".join(t for t, on in (("red light", d["red_light"]),
                                          ("person on crosswalk", d["person_on_crosswalk"])) if on)

    def _crosswalk_update(self, d, bottom, now):
        """bottom = lowest crosswalk pixel row / image height (None if not detected this frame)."""
        if bottom is not None:
            self.cw_last_bottom, self.t_cw_seen = bottom, now
        recent = now - self.t_cw_seen <= CROSSWALK_MEMORY_S
        hazard = d["red_light"] or d["person_on_crosswalk"]
        s = self.cw_state
        if s == self.CW_CLEAR:
            if hazard and recent:
                self._cw_goto(self.CW_APPROACHING, f"{self._hazard_text(d)} - driving up to the crosswalk")
        elif s == self.CW_APPROACHING:
            if not hazard:
                self._cw_goto(self.CW_CLEAR, "cleared before we reached the crosswalk")
            elif bottom is not None and bottom >= CROSSWALK_STOP_AT:
                self._cw_goto(self.CW_STOPPED, f"crosswalk edge at {bottom:.2f} of image height")
            elif bottom is None and self.cw_last_bottom is not None \
                    and self.cw_last_bottom >= CROSSWALK_LOST_NEAR:
                self._cw_goto(self.CW_STOPPED, "crosswalk left the view while close - reached it")
            elif not recent:
                self._cw_goto(self.CW_CLEAR, "crosswalk no longer seen")
        elif s == self.CW_STOPPED:
            if not hazard:
                self._cw_goto(self.CW_CLEAR, "red light off and crosswalk clear")

    def _goto(self, new, now, why):
        if new != self.state:
            self.log.info(f"[traffic] {self.state} -> {new}  ({why})")
            self.state, self.t_state = new, now

    def update(self, raw, now):
        d = {k: self.deb[k].update(bool(raw.get(k, False)), now) for k in self.deb}
        self.signals = d
        self._crosswalk_update(d, raw.get("crosswalk_bottom"), now)

        # ---- Stop-sign state machine ----
        s = self.state
        if s == self.DRIVING:
            if d["stop_sign"]:
                self._goto(self.APPROACHING, now, "stop sign detected")
        elif s == self.APPROACHING:
            # Keep driving towards the sign (even with a pedestrian) until the sign is no longer seen
            if not d["stop_sign"]:
                if d["person_on_road"]:
                    self._goto(self.WAIT_PED, now, "reached stop sign - pedestrian crossing")
                else:
                    self._goto(self.STOPPED, now, "stop sign no longer detected - reached it")
        elif s == self.STOPPED:
            if d["person_on_road"]:
                self._goto(self.WAIT_PED, now, "pedestrian during stop")
            elif now - self.t_state >= STOP_SIGN_WAIT_S:
                self._goto(self.COOLDOWN, now, f"stopped {STOP_SIGN_WAIT_S:.0f}s")
        elif s == self.WAIT_PED:
            if not d["person_on_road"]:
                self._goto(self.COOLDOWN, now, "pedestrian gone")
        elif s == self.COOLDOWN:
            if now - self.t_state >= STOP_SIGN_COOLDOWN_S:
                self._goto(self.DRIVING, now, "cooldown over")

        # ---- Decision (most important rule first) ----
        if self.cw_state == self.CW_STOPPED:
            return True, f"at crosswalk, waiting: {self._hazard_text(d)}"
        if d["red_light"] and self.cw_state == self.CW_CLEAR:
            return True, "red traffic light"
        if YELLOW_LIGHT_STOPS and d["yellow_light"]:
            return True, "yellow traffic light"
        if self.state == self.WAIT_PED:
            return True, "stop sign: waiting for pedestrian"
        if self.state == self.STOPPED:
            left = max(0.0, STOP_SIGN_WAIT_S - (now - self.t_state))
            return True, f"stop sign: stopped, {left:.1f}s left"
        if self.cw_state == self.CW_APPROACHING:
            return False, f"approaching crosswalk ({self._hazard_text(d)})"
        if self.state == self.APPROACHING:
            return False, "approaching stop sign"
        if d["crosswalk"]:
            return False, "crosswalk clear"
        return False, self.state.lower().replace("_", " ")


class Controller(Node):
    def __init__(self):
        super().__init__("steering_velocity_controller")
        self.xs = None
        self.t_last = 0.0
        self.layout_logged = False
        self.vz_smooth = 0.0
        self.bot = None

        # Traffic decisions
        self.masks = {}                    # name -> (bool mask, time received)
        self.traffic = TrafficDecisionSM(self.get_logger())
        self.cw_cache = None               # (crosswalk mask, time) last time it was detected

        if not DRY_RUN:
            from Rosmaster_Lib import Rosmaster
            self.bot = Rosmaster(com=BOARD_PORT)
            self.bot.create_receive_threading()
            time.sleep(0.5)
            self.bot.set_car_type(CAR_TYPE)
            self.bot.set_beep(100)
            self.get_logger().warn("LIVE MODE: commanding the robot")
        else:
            self.get_logger().warn("DRY RUN: nothing is sent to the robot")

        s, v, _ = predict([319.5, 319.5, 319.5, 320.0])
        self.get_logger().info(f"Sanity check, straight road -> steering {s:+.3f} rad, velocity {v:+.3f} m/s")

        self.create_subscription(Float32MultiArray, POINTS_TOPIC, self.on_points, qos_profile_sensor_data)
        if TRAFFIC_DECISIONS:
            for name, topic in MASK_TOPICS.items():
                self.create_subscription(Image, topic, self.make_mask_cb(name), 10)
            self.get_logger().info(f"Traffic decisions ON: {list(MASK_TOPICS.values())}")
        self.create_timer(1.0 / RATE_HZ, self.on_timer)
        self.get_logger().info(f"Listening on {POINTS_TOPIC}")

    def make_mask_cb(self, name):
        def cb(msg):
            self.masks[name] = (mask_from_msg(msg), time.monotonic())
        return cb

    def fresh_mask(self, name, now):
        m = self.masks.get(name)
        return m[0] if m is not None and now - m[1] <= MASK_STALE_S else None

    def traffic_check(self):
        """Run TrafficDecisionSM. Returns a stop reason (str), or None if it is OK to drive."""
        now = time.monotonic()
        masks = {name: self.fresh_mask(name, now) for name in MASK_TOPICS}
        missing = [n for n in REQUIRED_MASKS if masks[n] is None]
        if missing and STOP_IF_NO_MASKS:
            return f"STOP: no recent masks for {missing}"

        def seen(name):
            m = masks.get(name)
            return m is not None and np.count_nonzero(m) >= MIN_PX.get(name, 1)

        crosswalk, person, drivable = masks["crosswalk"], masks["person"], masks["drivable"]

        # Crosswalk position: lowest crosswalk row as a fraction of the image height
        crosswalk_bottom = None
        if seen("crosswalk"):
            rows = np.nonzero(crosswalk.any(axis=1))[0]
            crosswalk_bottom = float(rows[-1] + 1) / crosswalk.shape[0]
            self.cw_cache = (crosswalk, now)
        elif self.cw_cache is not None:
            # Crosswalk not detected right now (too close / dropout): keep using the last one
            # while we are stopped there, or for a short time otherwise
            age = now - self.cw_cache[1]
            if self.traffic.cw_state == TrafficDecisionSM.CW_STOPPED or age <= CROSSWALK_MEMORY_S:
                crosswalk = self.cw_cache[0]
        road = crosswalk if drivable is None else (drivable if crosswalk is None else (drivable | crosswalk))
        if CROSSWALK_PERSON_RULE == "anywhere":
            on_cw = seen("person")
        else:
            on_cw = person_in_zone(person, crosswalk)
        raw = {
            "stop_sign": seen("stop_sign"),
            "crosswalk": seen("crosswalk"),
            "red_light": seen("red_light"),
            "yellow_light": seen("yellow_light"),
            "person_on_crosswalk": on_cw,
            "person_on_road": person_in_zone(person, road),
            "crosswalk_bottom": crosswalk_bottom,
        }
        must_stop, reason = self.traffic.update(raw, now)
        return f"STOP: {reason}" if must_stop else None

    def on_points(self, msg):
        try:
            self.xs = parse_points(list(msg.data))
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=2.0)
            return
        self.t_last = time.monotonic()
        if not self.layout_logged:
            self.get_logger().info(f"First message: {[round(float(x), 1) for x in msg.data]} -> x values {self.xs}. "
                                   f"Check this matches your layout setting ('{LAYOUT}').")
            self.layout_logged = True

    def command(self, vx, vz, note=""):
        if self.bot is not None:
            self.bot.set_car_motion(float(vx), 0.0, float(vz))
        self.get_logger().info(f"{'[dry] ' if DRY_RUN else ''}vx={vx:.2f} m/s  vz={vz:+.2f}  {note}",
                               throttle_duration_sec=0.5)

    def stop(self, note):
        self.vz_smooth = 0.0
        self.command(0.0, 0.0, note)

    def on_timer(self):
        if self.xs is None or time.monotonic() - self.t_last > STALE_AFTER_S:
            self.stop("STOP: no recent points")
            return
        if TRAFFIC_DECISIONS:
            reason = self.traffic_check()
            if reason:
                self.stop(reason)
                return
        steer_rad, vel, n_missing = predict(self.xs)
        if n_missing > MAX_MISSING:
            self.stop(f"STOP: {n_missing} points missing")
            return

        vz = STEERING_SIGN * STEER_GAIN * steer_rad
        vz = max(-MAX_TURN, min(MAX_TURN, vz))
        self.vz_smooth = STEER_SMOOTH_ALPHA * self.vz_smooth + (1.0 - STEER_SMOOTH_ALPHA) * vz

        vx = FIXED_SPEED if FIXED_SPEED is not None else vel
        vx = max(0.0, min(MAX_SPEED, vx))
        self.command(vx, self.vz_smooth, f"(model: steer {steer_rad:+.3f} rad, vel {vel:+.3f} m/s)")


def main():
    rclpy.init()
    node = Controller()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop("shutting down")
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()