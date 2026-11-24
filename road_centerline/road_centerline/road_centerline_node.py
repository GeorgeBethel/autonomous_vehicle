"""Lane-line points from two lane masks, logged to CSV with velocity and steering.

Masks: one for the left lane line and one for the right lane line
(white or any nonzero value = line, black = everything else).

At each sample row, a line's point is placed in the middle of the line's
pixels in that row. If the line is not in that row, its x is 0.
"""

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Float32MultiArray

DRAW_DEBUG = False          # False skips drawing and publishing the debug image
MAX_PAIR_GAP_SEC = 0.05    # left and right masks this close in time are treated as one frame


class RoadCenterlineNode(Node):
    def __init__(self):
        super().__init__('road_centerline')
        self.declare_parameter('left_mask_topic', '/road_seg/left_lane_mask')
        self.declare_parameter('right_mask_topic', '/road_seg/right_lane_mask')
        self.declare_parameter('velocity_topic', '/car/v')
        self.declare_parameter('steering_topic', '/car/theta')
        self.declare_parameter('points_topic', '/road/lane_points')
        self.declare_parameter('debug_topic', '/road/debug_image')
        self.declare_parameter('csv_dir', '~/road_logs')
        self.declare_parameter('num_points', 4)
        self.declare_parameter('near_y_fraction', 0.6)       # P1 row, as a fraction of image height
        self.declare_parameter('point_spacing_px', 25)
        self.declare_parameter('max_telemetry_age_sec', 1.0)  # older readings are logged as 0
        p = lambda name: self.get_parameter(name).value

        self.num_points = int(p('num_points'))
        self.near_y_fraction = float(p('near_y_fraction'))
        self.spacing = int(p('point_spacing_px'))
        self.max_age = float(p('max_telemetry_age_sec'))

        self.bridge = CvBridge()
        self.velocity = (0.0, None)        # (value, time received)
        self.steering = (0.0, None)
        self.last_frame_info = {}          # extra values that are not written to the CSV

        # A new CSV file for every run.
        csv_dir = Path(p('csv_dir')).expanduser()
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / f'road_lanes_{datetime.now():%Y%m%d_%H%M%S}.csv'
        self.csv_file = csv_path.open('w', newline='', buffering=1)
        self.writer = csv.writer(self.csv_file)
        header = ['timestamp_sec', 'velocity_mps', 'steering_angle_rad']
        for side in ('left', 'right'):
            for i in range(1, self.num_points + 1):
                header += [f'{side}_p{i}_x', f'{side}_p{i}_y']
        self.writer.writerow(header)
        self.get_logger().info(f'CSV logging to {csv_path}')

        self.point_pub = self.create_publisher(Float32MultiArray, p('points_topic'), 10)
        if DRAW_DEBUG:
            self.debug_pub = self.create_publisher(Image, p('debug_topic'), 5)
        self.create_subscription(Float32, p('velocity_topic'), self.on_velocity, 10)
        self.create_subscription(Float32, p('steering_topic'), self.on_steering, 10)

        # Pair up left and right masks taken at (nearly) the same time.
        left_sub = Subscriber(self, Image, p('left_mask_topic'), qos_profile=qos_profile_sensor_data)
        right_sub = Subscriber(self, Image, p('right_mask_topic'), qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer(
            [left_sub, right_sub], queue_size=5, slop=MAX_PAIR_GAP_SEC)
        self.sync.registerCallback(self.on_masks)

    # ------------------------------------------------------------ telemetry
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_velocity(self, msg):
        self.velocity = (msg.data, self.now())

    def on_steering(self, msg):
        self.steering = (msg.data, self.now())

    def fresh_value(self, reading, frame_time):
        """Return (value, age). The value is 0 if missing or too old."""
        value, received = reading
        if received is None:
            return 0.0, 0.0
        age = frame_time - received
        if age > self.max_age:
            return 0.0, age
        return value, age

    # ---------------------------------------------------------------- points
    def sample_rows(self, height):
        """Rows to sample, P1 (nearest the car) first."""
        y_near = int((height - 1) * self.near_y_fraction)
        return [y_near - i * self.spacing for i in range(self.num_points)]

    @staticmethod
    def find_line_points(mask, rows):
        """List of (x, y) on the line, one per row. x is 0 where the line isn't in that row."""
        points = []
        for y in rows:
            xs = np.flatnonzero(mask[y] > 0) if 0 <= y < mask.shape[0] else []
            x = float(np.mean(xs)) if len(xs) else 0.0
            points.append((x, y))
        return points

    # ----------------------------------------------------------------- debug
    @staticmethod
    def draw_debug(left_mask, right_mask, left_points, right_points):
        lines = np.where((left_mask > 0) | (right_mask > 0), 115, 0).astype(np.uint8)
        debug = cv2.cvtColor(lines, cv2.COLOR_GRAY2BGR)
        for _, y in left_points:
            cv2.line(debug, (0, y), (debug.shape[1] - 1, y), (60, 220, 220), 1)
        for points, color, tag in ((left_points, (80, 80, 255), 'L'),
                                    (right_points, (255, 160, 80), 'R')):
            previous = None
            for i, (x, y) in enumerate(points):
                if x == 0:           # line not found in this row
                    continue
                point = (int(x), y)
                cv2.circle(debug, point, 6, color, -1)
                cv2.putText(debug, f'{tag}{i + 1}', (point[0] + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                if previous:
                    cv2.line(debug, previous, point, color, 2)
                previous = point
        return debug

    # -------------------------------------------------------------- callback
    def on_masks(self, left_msg, right_msg):
        received = self.now()
        velocity_reading, steering_reading = self.velocity, self.steering  # snapshot for this frame
        try:
            left_mask = self.bridge.imgmsg_to_cv2(left_msg, desired_encoding='mono8')
            right_mask = self.bridge.imgmsg_to_cv2(right_msg, desired_encoding='mono8')
            rows = self.sample_rows(left_mask.shape[0])
            left_points = self.find_line_points(left_mask, rows)
            right_points = self.find_line_points(right_mask, rows)

            # [left x1, y1, ..., left x4, y4, right x1, y1, ..., right x4, y4]
            out = Float32MultiArray()
            out.data = [float(v) for x, y in left_points + right_points for v in (x, y)]
            self.point_pub.publish(out)

            if DRAW_DEBUG:
                debug = self.draw_debug(left_mask, right_mask, left_points, right_points)
                debug_msg = self.bridge.cv2_to_imgmsg(debug, 'bgr8')
                debug_msg.header = left_msg.header
                self.debug_pub.publish(debug_msg)

            frame_time = left_msg.header.stamp.sec + left_msg.header.stamp.nanosec * 1e-9
            if frame_time == 0.0:
                frame_time = received
            velocity, velocity_age = self.fresh_value(velocity_reading, frame_time)
            steering, steering_age = self.fresh_value(steering_reading, frame_time)

            row = [frame_time, velocity, steering]
            for x, y in left_points + right_points:
                row += [x, y]
            self.writer.writerow(row)

            self.last_frame_info = {
                'timestamp_sec': frame_time,
                'received_sec': received,
                'velocity_age_sec': velocity_age,
                'steering_age_sec': steering_age,
                'left_points': left_points,     # (x, y) for each point
                'right_points': right_points,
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
