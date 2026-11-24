"""Road center points from a drivable-area mask, logged to CSV with velocity and steering.

Mask: white (any nonzero value) = drivable road, black = everything else.

In each sample row, the point is placed in the middle of the widest stretch of
road. Where the road runs off the side of the image, the image side is used as
the road's edge. A point is NaN only if that row has no road at all.
"""

import csv
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Float32MultiArray

DRAW_DEBUG = False          # False skips drawing and publishing the debug image


class RoadCenterlineNode(Node):
    def __init__(self):
        super().__init__('road_centerline')
        self.declare_parameter('mask_topic', '/road_seg/drivable_mask')
        self.declare_parameter('velocity_topic', '/car/v')
        self.declare_parameter('steering_topic', '/car/theta')
        self.declare_parameter('points_topic', '/road/center_points')
        self.declare_parameter('debug_topic', '/road/debug_image')
        self.declare_parameter('csv_dir', '~/road_logs')
        self.declare_parameter('num_points', 4)
        self.declare_parameter('near_y_fraction', 0.85)      # P1 row, as a fraction of image height
        self.declare_parameter('point_spacing_px', 50)
        self.declare_parameter('max_telemetry_age_sec', 1.0)  # older readings are logged as NaN
        p = lambda name: self.get_parameter(name).value

        self.num_points = int(p('num_points'))
        self.near_y_fraction = float(p('near_y_fraction'))
        self.spacing = int(p('point_spacing_px'))
        self.max_age = float(p('max_telemetry_age_sec'))

        self.bridge = CvBridge()
        self.velocity = (math.nan, None)   # (value, time received)
        self.steering = (math.nan, None)
        self.last_frame_info = {}          # extra values that are not written to the CSV

        # A new CSV file for every run.
        csv_dir = Path(p('csv_dir')).expanduser()
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / f'road_centerline_{datetime.now():%Y%m%d_%H%M%S}.csv'
        self.csv_file = csv_path.open('w', newline='', buffering=1)
        self.writer = csv.writer(self.csv_file)
        header = ['timestamp_sec', 'velocity_mps', 'steering_angle_rad']
        for i in range(1, self.num_points + 1):
            header += [f'p{i}_x', f'p{i}_y']
        self.writer.writerow(header)
        self.get_logger().info(f'CSV logging to {csv_path}')

        self.point_pub = self.create_publisher(Float32MultiArray, p('points_topic'), 10)
        if DRAW_DEBUG:
            self.debug_pub = self.create_publisher(Image, p('debug_topic'), 5)
        self.create_subscription(Float32, p('velocity_topic'), self.on_velocity, 10)
        self.create_subscription(Float32, p('steering_topic'), self.on_steering, 10)
        newest_only = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, p('mask_topic'), self.on_mask, newest_only)

    # ------------------------------------------------------------ telemetry
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_velocity(self, msg):
        self.velocity = (msg.data, self.now())

    def on_steering(self, msg):
        self.steering = (msg.data, self.now())

    def fresh_value(self, reading, frame_time):
        """Return (value, age). The value is NaN if missing or too old."""
        value, received = reading
        if received is None:
            return math.nan, math.nan
        age = frame_time - received
        if age > self.max_age:
            return math.nan, age
        return value, age

    # ---------------------------------------------------------------- points
    def find_points(self, mask):
        """List of (x, y, left_x, right_x). x is NaN where the row has no road."""
        road = mask > 0
        y_near = int((mask.shape[0] - 1) * self.near_y_fraction)
        points = []
        for i in range(self.num_points):
            y = y_near - i * self.spacing
            xs = np.flatnonzero(road[y]) if y >= 0 else []
            if len(xs) == 0:
                points.append((math.nan, y, math.nan, math.nan))
                continue
            # Split the row into separate stretches of road and keep the widest.
            stretches = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
            widest = max(stretches, key=len)
            xl, xr = float(widest[0]), float(widest[-1])
            points.append(((xl + xr) / 2, y, xl, xr))
        return points

    # ----------------------------------------------------------------- debug
    @staticmethod
    def draw_debug(mask, points):
        debug = cv2.cvtColor(np.where(mask > 0, 115, 0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        previous = None
        for i, (x, y, xl, xr) in enumerate(points):
            cv2.line(debug, (0, y), (debug.shape[1] - 1, y), (60, 220, 220), 1)
            for edge in (xl, xr):
                if math.isfinite(edge):
                    cv2.circle(debug, (int(edge), y), 4, (255, 255, 255), -1)
            if not math.isfinite(x):
                continue
            point = (int(x), y)
            cv2.circle(debug, point, 7, (0, 255, 255), -1)
            cv2.putText(debug, f'P{i + 1}', (point[0] + 9, y - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            if previous:
                cv2.line(debug, previous, point, (0, 255, 255), 2)
            previous = point
        return debug

    # -------------------------------------------------------------- callback
    def on_mask(self, msg):
        received = self.now()
        velocity_reading, steering_reading = self.velocity, self.steering  # snapshot for this frame
        try:
            mask = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            points = self.find_points(mask)

            out = Float32MultiArray()
            out.data = [float(v) for x, y, _, _ in points for v in (x, y)]
            self.point_pub.publish(out)

            if DRAW_DEBUG:
                debug_msg = self.bridge.cv2_to_imgmsg(self.draw_debug(mask, points), 'bgr8')
                debug_msg.header = msg.header
                self.debug_pub.publish(debug_msg)

            frame_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if frame_time == 0.0:
                frame_time = received
            velocity, velocity_age = self.fresh_value(velocity_reading, frame_time)
            steering, steering_age = self.fresh_value(steering_reading, frame_time)

            row = [frame_time, velocity, steering]
            for x, y, _, _ in points:
                row += [x, y]
            self.writer.writerow(row)

            self.last_frame_info = {
                'timestamp_sec': frame_time,
                'received_sec': received,
                'velocity_age_sec': velocity_age,
                'steering_age_sec': steering_age,
                'points': points,   # (x, y, left_x, right_x) for each point
            }
        except Exception as exc:
            self.get_logger().error(f'Mask processing failed: {exc}')

    def destroy_node(self):
        self.csv_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RoadCenterlineNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
