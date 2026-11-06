#!/usr/bin/env python3
"""
ROS 2 video recorder with live preview.

Subscribes to an RGB image topic, shows the stream in a window, and writes
frames to a video file.

Controls (type in the terminal running the node, then press Enter):
    s    stop recording and SAVE the file
    !s   stop recording and quit WITHOUT saving (file is deleted)

Parameters:
    image_topic  (str)    default '/camera/color/image_raw'
    output_file  (str)    default '' -> video_YYYYmmdd_HHMMSS.mp4 in the current dir
    fps          (float)  default 30.0
    fourcc       (str)    default 'mp4v'  (use 'MJPG' with an .avi file if needed)
    show_window  (bool)   default True    (needs a display; auto-disabled if none)

Example:
    ros2 run imageprocessing video_recorder --ros-args \
        -p image_topic:=/camera/image_raw -p output_file:=/home/user/test.mp4
"""

import os
import threading
from datetime import datetime

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def image_msg_to_bgr(msg: Image) -> np.ndarray:
    """Convert a sensor_msgs/Image to a BGR numpy array (no cv_bridge needed)."""
    enc = msg.encoding.lower()
    channels = {
        'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1, '8uc1': 1,
        '8uc3': 3, '8uc4': 4,
    }.get(enc)
    if channels is None:
        raise ValueError(f'Unsupported image encoding: {msg.encoding}')

    # Respect row stride (step) in case rows are padded.
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    buf = buf.reshape(msg.height, msg.step)[:, : msg.width * channels]
    img = buf.reshape(msg.height, msg.width, channels)

    if enc == 'rgb8':
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == 'rgba8':
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == 'bgra8' or enc == '8uc4':
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if channels == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()  # bgr8 / 8uc3


class VideoRecorder(Node):
    WINDOW_NAME = 'Recording (type s + Enter to save, !s + Enter to discard)'

    def __init__(self):
        super().__init__('video_recorder')

        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('output_file', '')
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('fourcc', 'mp4v')
        self.declare_parameter('show_window', True)

        topic = self.get_parameter('image_topic').value
        out = self.get_parameter('output_file').value
        self.fps = float(self.get_parameter('fps').value)
        self.fourcc = str(self.get_parameter('fourcc').value)
        self.show_window = bool(self.get_parameter('show_window').value)

        if self.show_window and not os.environ.get('DISPLAY') \
                and not os.environ.get('WAYLAND_DISPLAY'):
            self.get_logger().warn(
                'No display found (DISPLAY is not set); preview window disabled. '
                'Use ssh -X, a NoMachine/desktop session, or set show_window:=false.')
            self.show_window = False

        if not out:
            out = datetime.now().strftime('video_%Y%m%d_%H%M%S.mp4')
        self.output_file = os.path.abspath(out)
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)

        self.writer = None
        self.frame_size = None  # (width, height)
        self.frame_count = 0
        self.latest_frame = None  # most recent frame, shown by the main thread
        self.lock = threading.Lock()
        self.done = threading.Event()

        self.sub = self.create_subscription(
            Image, topic, self.image_callback, qos_profile_sensor_data)

        self.get_logger().info(f'Subscribed to: {topic}')
        self.get_logger().info(f'Output file:   {self.output_file}')
        self.get_logger().info(
            "Recording starts when the first frame arrives.  "
            "Type 's' + Enter to stop and SAVE, or '!s' + Enter to quit WITHOUT saving.")

        self.input_thread = threading.Thread(target=self.input_loop, daemon=True)
        self.input_thread.start()

    # ------------------------------------------------------------------ frames
    def image_callback(self, msg: Image):
        if self.done.is_set():
            return
        try:
            frame = image_msg_to_bgr(msg)
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'Frame conversion failed: {e}',
                                    throttle_duration_sec=5.0)
            return

        with self.lock:
            if self.done.is_set():
                return

            if self.writer is None:
                h, w = frame.shape[:2]
                self.frame_size = (w, h)
                self.writer = cv2.VideoWriter(
                    self.output_file,
                    cv2.VideoWriter_fourcc(*self.fourcc),
                    self.fps,
                    self.frame_size,
                )
                if not self.writer.isOpened():
                    self.get_logger().error(
                        f'Could not open VideoWriter (fourcc={self.fourcc}). '
                        "Try fourcc:=MJPG with an .avi output_file.")
                    self.writer = None
                    self.done.set()
                    return
                self.get_logger().info(f'Recording started ({w}x{h} @ {self.fps} fps)')

            # Keep size consistent if the stream resolution ever changes.
            if (frame.shape[1], frame.shape[0]) != self.frame_size:
                frame = cv2.resize(frame, self.frame_size)

            self.writer.write(frame)
            self.frame_count += 1
            self.latest_frame = frame

        if self.frame_count % 100 == 0:
            self.get_logger().info(f'{self.frame_count} frames recorded')

    # ----------------------------------------------------------------- preview
    def show_preview(self):
        """Called from the main thread (OpenCV GUI calls must not run in the input thread)."""
        if not self.show_window or self.done.is_set():
            return

        with self.lock:
            frame = self.latest_frame
            self.latest_frame = None
            count = self.frame_count

        if frame is not None:
            # Draw the overlay on a copy so it never ends up in the recorded video.
            disp = frame.copy()
            cv2.circle(disp, (20, 20), 8, (0, 0, 255), -1)
            cv2.putText(disp, f'REC  {count}', (36, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow(self.WINDOW_NAME, disp)

        cv2.waitKey(1)  # lets the window process events, even when no new frame arrived

    # ---------------------------------------------------------------- keyboard
    def input_loop(self):
        while not self.done.is_set():
            try:
                cmd = input().strip().lower()
            except EOFError:
                return  # stdin closed; keep recording until Ctrl+C
            if cmd == 's':
                self.finish(save=True)
            elif cmd == '!s':
                self.finish(save=False)
            elif cmd:
                print("Unknown command. Type 's' to save or '!s' to quit without saving.")

    # ------------------------------------------------------------------ finish
    def finish(self, save: bool):
        with self.lock:
            if self.done.is_set():
                return

            if save and self.writer is None:
                print('No frames received yet, nothing to save. '
                      "Keep waiting, or type '!s' to quit.")
                return

            self.done.set()
            if self.writer is not None:
                self.writer.release()
                self.writer = None

            if save:
                self.get_logger().info(
                    f'Saved {self.frame_count} frames to {self.output_file}')
            else:
                if os.path.exists(self.output_file):
                    os.remove(self.output_file)
                self.get_logger().info('Quit without saving; recording discarded.')


def main(args=None):
    rclpy.init(args=args)
    node = VideoRecorder()
    try:
        while rclpy.ok() and not node.done.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)
            node.show_preview()
    except KeyboardInterrupt:
        # Ctrl+C: close the file cleanly and keep whatever was recorded.
        node.finish(save=True)
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()