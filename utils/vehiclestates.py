#!/usr/bin/env python3
"""
Drive a Yahboom ROSMASTER R2 with a gamepad AND publish its velocity to ROS 2.

  Left stick up/down     -> forward / backward speed
  Right stick left/right -> steering
  Ctrl+C                 -> stop and quit

Publishes:
  /car/v       std_msgs/Float32      measured forward velocity from the board (m/s)
  /car/theta   std_msgs/Float32      steering angle (rad, or deg if PUBLISH_DEGREES)

Only one program can use the board's serial port, so this replaces both the old
gamepad script and the separate state publisher.

  python3 drive.py           drive + publish
  python3 drive.py --debug   print raw gamepad axis/button numbers (no ROS, no driving)
"""
import math
import os
import select
import struct
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
from Rosmaster_Lib import Rosmaster

# ---------------- Board ----------------
SERIAL_PORT = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"  # or "/dev/myserial"
CAR_TYPE = 5                     # 5 = R2

# ---------------- Gamepad ----------------
JOY_DEVICE = "/dev/input/js0"
AXIS_THROTTLE = 1                # left stick vertical
AXIS_STEER = 3                   # right stick horizontal (axis 2 is the left trigger)
INVERT_THROTTLE = True           # pushing the stick up usually gives a negative value
INVERT_STEER = True              # so that pushing right turns right
MAX_SPEED = 0.3                  # m/s (R2 can do ~1.8 m/s; keep it low indoors)
MAX_TURN = 1.0                   # rad/s steering command
DEADZONE = 0.08                  # ignore small stick drift

# ---------------- Publishing ----------------
VELOCITY_TOPIC = "/car/v"        # std_msgs/Float32, measured forward velocity in m/s
STEERING_TOPIC = "/car/theta"    # std_msgs/Float32, steering angle (see PUBLISH_DEGREES)
RATE_HZ = 20.0                   # gamepad read + drive + publish rate

STEERING_SOURCE = "auto"         # "auto", "library" or "kinematic"
WHEELBASE_M = 0.20               # front-to-rear axle distance (m); only used for "kinematic"
MIN_SPEED_FOR_KINEMATIC = 0.05   # below this speed (m/s) the kinematic angle is reported as 0
LIB_STEERING_IS_DEGREES = True   # assumed unit of the library's steering reading; verify on your car
PUBLISH_DEGREES = False          # False = publish radians, True = publish degrees
# --------------------------------------------

JS_EVENT = struct.Struct("IhBB")  # time(ms), value, type, number
JS_BUTTON, JS_AXIS, JS_INIT = 0x01, 0x02, 0x80


def scale(raw, invert):
    v = raw / 32767.0
    if abs(v) < DEADZONE:
        return 0.0
    return -v if invert else v


def debug_gamepad():
    js = os.open(JOY_DEVICE, os.O_RDONLY)
    print("Debug mode: move sticks / press buttons. Ctrl+C to quit.")
    try:
        while True:
            select.select([js], [], [])
            _, value, etype, number = JS_EVENT.unpack(os.read(js, JS_EVENT.size))
            kind = "AXIS" if etype & JS_AXIS else "BUTTON"
            print(f"{kind:6} {number:2}  value {value:6}")
    except KeyboardInterrupt:
        pass
    finally:
        os.close(js)


class JoyDrive(Node):
    def __init__(self):
        super().__init__("joy_drive")

        try:
            self.js = os.open(JOY_DEVICE, os.O_RDONLY | os.O_NONBLOCK)
        except OSError as e:
            raise RuntimeError(f"Cannot open {JOY_DEVICE}: {e}. "
                               "Is the gamepad receiver plugged in and the gamepad on?")
        self.axes = {}
        self.joy_ok = True

        self.bot = Rosmaster(com=SERIAL_PORT)
        self.bot.create_receive_threading()   # starts the thread that reads the board's data
        time.sleep(0.5)                       # let the first data packets arrive
        self.bot.set_car_type(CAR_TYPE)
        self.bot.set_beep(100)

        lib_fn = getattr(self.bot, "get_akm_steering_angle", None)
        if STEERING_SOURCE == "library" and lib_fn is None:
            raise RuntimeError("Rosmaster_Lib has no get_akm_steering_angle(); "
                               "set STEERING_SOURCE to 'kinematic' or 'auto'.")
        self.use_library = lib_fn is not None and STEERING_SOURCE in ("auto", "library")
        self.get_logger().info("Steering source: "
                               + ("Rosmaster_Lib get_akm_steering_angle()" if self.use_library
                                  else f"kinematic model (wheelbase {WHEELBASE_M} m)"))

        self.pub_vel = self.create_publisher(Float32, VELOCITY_TOPIC, 10)
        self.pub_steer = self.create_publisher(Float32, STEERING_TOPIC, 10)
        self.create_timer(1.0 / RATE_HZ, self.on_timer)
        self.get_logger().info(
            f"Ready. Left stick = throttle, right stick = steering. Publishing "
            f"{VELOCITY_TOPIC} (m/s) and {STEERING_TOPIC} "
            f"({'deg' if PUBLISH_DEGREES else 'rad'}) at {RATE_HZ} Hz")

    def read_gamepad(self):
        """Drain all pending joystick events. Returns False if the gamepad is gone."""
        while True:
            try:
                data = os.read(self.js, JS_EVENT.size)
            except BlockingIOError:
                return True
            except OSError:
                return False
            _, value, etype, number = JS_EVENT.unpack(data)
            if etype & JS_AXIS:
                self.axes[number] = value

    def steering_rad(self, vx, wz):
        if self.use_library:
            angle = float(self.bot.get_akm_steering_angle())
            return math.radians(angle) if LIB_STEERING_IS_DEGREES else angle
        if abs(vx) < MIN_SPEED_FOR_KINEMATIC:
            return 0.0
        return math.atan(WHEELBASE_M * wz / vx)

    def on_timer(self):
        # 1. gamepad -> command
        if self.joy_ok and not self.read_gamepad():
            self.joy_ok = False
            self.get_logger().error("Gamepad disconnected: stopping the robot.")
        if self.joy_ok:
            cmd_vx = scale(self.axes.get(AXIS_THROTTLE, 0), INVERT_THROTTLE) * MAX_SPEED
            cmd_wz = scale(self.axes.get(AXIS_STEER, 0), INVERT_STEER) * MAX_TURN
        else:
            cmd_vx = cmd_wz = 0.0

        # 2. drive the robot
        self.bot.set_car_motion(cmd_vx, 0, cmd_wz)

        # 3. publish what the board measured
        try:
            vx, vy, wz = self.bot.get_motion_data()   # m/s, m/s, rad/s
            steer = self.steering_rad(vx, wz)
        except Exception as e:
            self.get_logger().error(f"Read failed: {e}", throttle_duration_sec=5.0)
            return
        self.pub_vel.publish(Float32(data=float(vx)))
        self.pub_steer.publish(Float32(data=float(math.degrees(steer) if PUBLISH_DEGREES else steer)))

    def stop(self):
        self.bot.set_car_motion(0, 0, 0)
        os.close(self.js)


def main():
    if "--debug" in sys.argv:
        debug_gamepad()
        return

    rclpy.init()
    try:
        node = JoyDrive()
    except RuntimeError as e:
        print(e)
        rclpy.shutdown()
        sys.exit(1)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("Stopped.")


if __name__ == "__main__":
    main()