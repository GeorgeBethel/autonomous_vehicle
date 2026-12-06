"""Road center points from a drivable-area mask, logged to CSV with velocity and steering.

Mask: white = drivable road, black = everything else.

Each point is halfway between the left and right edges of the road. Near the
car the road is usually wider than the image, so an edge touching the side of
the image is not a real edge. There, the edge is extended in a straight line
from the nearest rows where it is visible. If only one edge is visible, the
other is placed one road width away, using the width measured on earlier frames.

Where no center can be found, the point's x is published and logged as 0
(it is NaN only inside the calculation).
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

MIN_EDGE_ROWS = 10         # an edge must be visible in at least this many rows
EXTEND_FIT_ROWS = 40       # rows at the end of an edge used to extend it
BORDER_MARGIN = 30          # an edge this close to the image side is the frame, not the road
DRAW_DEBUG = False          # False skips drawing and publishing the debug image


def nan_to_zero(value):
    """0.0 for NaN (or infinity), otherwise the value as a float."""
    return float(value) if math.isfinite(value) else 0.0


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
        self.declare_parameter('max_extension_px', 160)      # how far an edge may be extended
        self.declare_parameter('max_telemetry_age_sec', 1.0)  # older readings are logged as NaN
        p = lambda name: self.get_parameter(name).value

        self.num_points = int(p('num_points'))
        self.near_y_fraction = float(p('near_y_fraction'))
        self.spacing = int(p('point_spacing_px'))
        self.max_extension = float(p('max_extension_px'))
        self.max_age = float(p('max_telemetry_age_sec'))

        self.bridge = CvBridge()
        self.velocity = (math.nan, None)   # (value, time received)
        self.steering = (math.nan, None)
        self.road_width = None             # (slope, offset): width in px = slope * y + offset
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

    # ------------------------------------------------------------ road edges
    @staticmethod
    def find_edges(mask):
        """Left and right road edges, each as (rows, xs), or None if not visible.

        Uses the widest white stretch in each row. Edges touching the side of
        the image are skipped, because there the road continues out of view."""
        width = mask.shape[1]
        left_rows, left_xs, right_rows, right_xs = [], [], [], []
        for y, row in enumerate(mask > 127):
            xs = np.flatnonzero(row)
            if xs.size == 0:
                continue
            stretches = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
            road = max(stretches, key=len)
            if road[0] > BORDER_MARGIN:
                left_rows.append(y)
                left_xs.append(road[0])
            if road[-1] < width - 1 - BORDER_MARGIN:
                right_rows.append(y)
                right_xs.append(road[-1])

        def edge(rows, xs):
            if len(rows) < MIN_EDGE_ROWS:
                return None
            return np.array(rows), np.array(xs, dtype=float)

        return edge(left_rows, left_xs), edge(right_rows, right_xs)

    def edge_x(self, edge, y):
        """x of the edge at row y, extending it straight past its ends if needed."""
        if edge is None:
            return math.nan
        rows, xs = edge
        if rows[0] <= y <= rows[-1]:
            return float(np.interp(y, rows, xs))
        if y < rows[0]:
            distance = rows[0] - y
            fit_rows, fit_xs = rows[:EXTEND_FIT_ROWS], xs[:EXTEND_FIT_ROWS]
        else:
            distance = y - rows[-1]
            fit_rows, fit_xs = rows[-EXTEND_FIT_ROWS:], xs[-EXTEND_FIT_ROWS:]
        if distance > self.max_extension:
            return math.nan
        slope, offset = np.polyfit(fit_rows, fit_xs, 1)
        return float(slope * y + offset)

    def measure_road_width(self, left, right):
        """Fit road width against row, using rows where both edges are visible."""
        if left is None or right is None:
            return
        rows, i_left, i_right = np.intersect1d(left[0], right[0], return_indices=True)
        widths = right[1][i_right] - left[1][i_left]
        good = widths > 0
        if np.count_nonzero(good) >= MIN_EDGE_ROWS:
            self.road_width = np.polyfit(rows[good], widths[good], 1)

    def road_width_at(self, y):
        if self.road_width is None:
            return math.nan
        slope, offset = self.road_width
        width = slope * y + offset
        return width if width > 0 else math.nan

    def find_points(self, mask):
        """List of (x, y, left_x, right_x). x is NaN where no center can be found."""
        left, right = self.find_edges(mask)
        self.measure_road_width(left, right)

        y_near = int((mask.shape[0] - 1) * self.near_y_fraction)
        points = []
        for i in range(self.num_points):
            y = y_near - i * self.spacing
            xl, xr = self.edge_x(left, y), self.edge_x(right, y)
            width = self.road_width_at(y)
            if math.isnan(xl):
                xl = xr - width          # stays NaN if xr or width is NaN
            if math.isnan(xr):
                xr = xl + width
            x = (xl + xr) / 2 if xr > xl else math.nan
            points.append((x, y, xl, xr))
        return points

    # ----------------------------------------------------------------- debug
    @staticmethod
    def draw_debug(mask, points):
        debug = cv2.cvtColor((mask * 0.45).astype(np.uint8), cv2.COLOR_GRAY2BGR)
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
            out.data = [nan_to_zero(v) for x, y, _, _ in points for v in (x, y)]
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
                row += [nan_to_zero(x), nan_to_zero(y)]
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