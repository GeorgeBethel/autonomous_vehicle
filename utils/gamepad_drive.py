#!/usr/bin/env python3
"""
Drive a Yahboom ROSMASTER R2 with a USB / 2.4 GHz gamepad.

  Left stick up/down    -> forward / backward speed
  Right stick left/right -> steering
  Ctrl+C                 -> stop and quit

Run with --debug to print raw axis/button numbers so you can fix the mapping
below if your gamepad reports different numbers.

No extra Python packages needed: reads the Linux joystick device directly.
"""

import os
import select
import struct
import sys
import time

from Rosmaster_Lib import Rosmaster

# ---------------- settings ----------------
BOARD_PORT = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"  # or "/dev/myserial"
JOY_DEVICE = "/dev/input/js0"
CAR_TYPE = 5            # 5 = R2

AXIS_THROTTLE = 1       # left stick vertical
AXIS_STEER = 3          # right stick horizontal (often 2 or 3 — check with --debug)
INVERT_THROTTLE = True  # pushing the stick up usually gives a negative value
INVERT_STEER = True     # so that pushing right turns right

MAX_SPEED = 0.3         # m/s   (R2 can do ~1.8 m/s — keep it low indoors)
MAX_TURN = 1.0          # rad/s steering command
DEADZONE = 0.08         # ignore small stick drift
SEND_HZ = 20            # how often commands are sent to the board
# ------------------------------------------

JS_EVENT = struct.Struct("IhBB")  # time(ms), value, type, number
JS_BUTTON, JS_AXIS, JS_INIT = 0x01, 0x02, 0x80


def scale(raw, invert):
    v = raw / 32767.0
    if abs(v) < DEADZONE:
        return 0.0
    return -v if invert else v


def main():
    debug = "--debug" in sys.argv

    try:
        js = os.open(JOY_DEVICE, os.O_RDONLY | os.O_NONBLOCK)
    except OSError as e:
        sys.exit(f"Cannot open {JOY_DEVICE}: {e}\n"
                 "Is the gamepad receiver plugged in and the gamepad switched on?")

    if debug:
        print("Debug mode: move sticks / press buttons. Ctrl+C to quit.")
        try:
            while True:
                select.select([js], [], [])
                data = os.read(js, JS_EVENT.size)
                _, value, etype, number = JS_EVENT.unpack(data)
                kind = "AXIS" if etype & JS_AXIS else "BUTTON"
                print(f"{kind:6} {number:2}  value {value:6}")
        except KeyboardInterrupt:
            return

    bot = Rosmaster(com=BOARD_PORT)
    bot.create_receive_threading()
    time.sleep(0.5)
    bot.set_car_type(CAR_TYPE)
    bot.set_beep(100)
    print("Ready. Left stick = throttle, right stick = steering. Ctrl+C to stop.")

    axes = {}
    period = 1.0 / SEND_HZ
    try:
        while True:
            # read every pending gamepad event
            while True:
                try:
                    data = os.read(js, JS_EVENT.size)
                except BlockingIOError:
                    break
                except OSError:
                    raise RuntimeError("Gamepad disconnected")
                _, value, etype, number = JS_EVENT.unpack(data)
                if etype & JS_AXIS:
                    axes[number] = value

            vx = scale(axes.get(AXIS_THROTTLE, 0), INVERT_THROTTLE) * MAX_SPEED
            vz = scale(axes.get(AXIS_STEER, 0), INVERT_STEER) * MAX_TURN
            bot.set_car_motion(vx, 0, vz)
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        print(e)
    finally:
        bot.set_car_motion(0, 0, 0)
        os.close(js)
        print("Stopped.")


if __name__ == "__main__":
    main()
