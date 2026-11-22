# road_centerline

ROS 2 Humble node that finds road center points from a color lane mask
(green = drivable, red = left line, blue = right line) and logs them to CSV
with the car's velocity and steering angle.

## Run

```bash
ros2 launch road_centerline road_centerline.launch.py
```

or without the parameter file:

```bash
ros2 run road_centerline road_centerline_node
```

Settings are in `config/params.yaml` (rebuild after editing it, or use
`colcon build --symlink-install`). To turn the debug image off, set
`DRAW_DEBUG = False` at the top of `road_centerline/road_centerline_node.py`.

## Topics

| Topic | Type | Input/Output |
|---|---|---|
| `/yolo_mask` | sensor_msgs/Image (colour mask) | in |
| `/car/v` | std_msgs/Float32 (m/s) | in |
| `/car/theta` | std_msgs/Float32 (rad) | in |
| `/road/center_points` | std_msgs/Float32MultiArray `[p1x, p1y, ..., pNx, pNy]` | out |
| `/road/debug_image` | sensor_msgs/Image (bgr8) | out |

Points are in pixels, P1 nearest the car. A point is NaN where no center was found.

## CSV

A new file per run in `~/road_logs`:
`timestamp_sec, velocity_mps, steering_angle_rad, p1_x, p1_y, ..., pN_x, pN_y`
