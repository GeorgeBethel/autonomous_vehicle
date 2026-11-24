# road_centerline

ROS 2 Humble node that finds points on the left and right lane lines from two
lane masks (white = line, black = everything else) and logs them to CSV with
the car's velocity and steering angle.

At each sample row, a line's point is the middle of that line's pixels in the
row. If the line is not in that row, the point's x is 0. The left and right
masks are paired by timestamp (within 0.05 s).

## Run

```bash
ros2 launch road_centerline road_centerline.launch.py
```

Settings are in `config/params.yaml` (rebuild after editing it, or use
`colcon build --symlink-install`). To turn the debug image off, set
`DRAW_DEBUG = False` at the top of `road_centerline/road_centerline_node.py`.

Sample rows: P1 is at `near_y_fraction` of the image height (default 0.6, row
287 of 480), then every `point_spacing_px` (default 25) further up the image.

## Topics

| Topic | Type | Input/Output |
|---|---|---|
| `/road_seg/left_lane_mask` | sensor_msgs/Image (mono8; white = line) | in |
| `/road_seg/right_lane_mask` | sensor_msgs/Image (mono8; white = line) | in |
| `/car/v` | std_msgs/Float32 (m/s) | in |
| `/car/theta` | std_msgs/Float32 (rad) | in |
| `/road/lane_points` | std_msgs/Float32MultiArray `[L1x, L1y, ..., L4x, L4y, R1x, R1y, ..., R4x, R4y]` | out |
| `/road/debug_image` | sensor_msgs/Image (bgr8) | out |

Points are in pixels, P1 nearest the car. A point's x is 0 where its line is
not in that row. Velocity and steering are 0 when missing or older than
`max_telemetry_age_sec`.

## CSV

A new file per run in `~/road_logs`:
`timestamp_sec, velocity_mps, steering_angle_rad, left_p1_x, left_p1_y, ..., left_p4_y, right_p1_x, right_p1_y, ..., right_p4_y`
