<!--
Before committing, check the three image paths below against `ls images/` (names are case-sensitive on GitHub):
  images/road_drive.gif          driving demo
  images/architecture.png        system architecture      <-- rename to your file
  images/full_perception.gif     full perception demo     <-- rename to your file
-->

# From Perception to Control: a modular vision-based driving system on a small-scale robot car

ROS 2 packages and scripts for a Yahboom ROSMASTER R2 (Ackermann) robot car that drives along a lane using a camera only.
A YOLO segmentation model finds the drivable area, lane lines and other road objects. The lane lines are reduced to a few
points, and a small neural network turns those points into a steering command. Everything runs on a Jetson with ROS 2.
The written report is in the repository: [project report (PDF)](From_Perception_to_Control__A_Modular_Vision_Based_Autonomous_Driving_System_Using_YOLO_Segmentation_and_Deep_Learning_on_a_small_scale_robot_car.pdf).

---

## System architecture

<p align="center">
  <img src="images/architecture.png" width="800" alt="System architecture">
</p>

The pipeline has four stages. Each stage is a separate process that talks to the next one over a ROS 2 topic, so any stage can be
tested, replaced or recorded on its own.

1. **Camera.** The Orbbec Astra Pro publishes RGB frames on `/camera/color/image_raw`.
2. **Segmentation.** A YOLO segmentation model (TensorRT engine, FP16) finds the classes `drivable area`, `left lane`, `right lane`,
   `crosswalk`, `red traffic light` and `person`, and publishes one binary mask per class.
3. **Lane points.** The lane masks are reduced to 4 points per lane, published on `/road/lane_points`. Points that are not detected are sent as 0.
4. **Control.** A small PyTorch network (an MLP) predicts `steering_angle_rad` and `velocity_mps` from the lane points. `drive.py` sends the
   result to the robot with `Rosmaster_Lib`.

### ROS 2 topics

| Topic | Type | Published by | What it holds |
|---|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | Astra camera driver | RGB camera stream |
| `/road_seg/drivable_mask` | `sensor_msgs/Image` (`mono8`) | segmentation node | 255 where the drivable area is, 0 elsewhere |
| `/road_seg/left_lane_mask`, `/road_seg/right_lane_mask` | `sensor_msgs/Image` (`mono8`) | segmentation node | lane masks |
| `/road_seg/crosswalk_mask`, `/road_seg/red_traffic_light_mask`, `/road_seg/person_mask` | `sensor_msgs/Image` (`mono8`) | segmentation node | published only on frames where the class is detected |
| `/road/lane_points` | `std_msgs/Float32MultiArray` | lane-point node | 16 values: `x, y` of left points 1 to 4, then right points 1 to 4. `0` = not detected |
| `/car/v`, `/car/theta` | `std_msgs/Float32` | state publisher | forward velocity (m/s) and steering angle (rad) read from the control board, used to label training data |

Every mask carries the timestamp of the camera frame it came from.

---

## Hardware and software

| | |
|---|---|
| Robot | Yahboom ROSMASTER R2 (Ackermann steering), driven with `Rosmaster_Lib` (`CAR_TYPE = 5`) |
| Camera | Orbbec Astra Pro (color stream) |
| Computer | NVIDIA Jetson (Orin Nano) with JetPack 6.x: CUDA 12.6, TensorRT 10.3, Python 3.10 |
| OS and middleware | Ubuntu 22.04, ROS 2 |
| Learning | Ultralytics YOLO (segmentation), PyTorch (control network, trained in Google Colab) |

## Repository layout

| Folder or file | What it is |
|---|---|
| `imageprocessing/` | ROS 2 package. Contains the `video_recorder` node (records the camera stream to a video file, with a live preview) and the YOLO model files used on the robot. |
| `yolo/` | YOLO training and export material. |
| `road_centerline/` | Lane / centerline extraction code. |
| `utils/` | Standalone Python scripts: the autonomous driving script `drive.py`, the game pad script `gamepad_drive.py`, camera calibration and bird's-eye-view tools. |
| `images/` | Pictures and GIFs used in this README. |
| `ros2_astra_camera/` | Driver for the Orbbec Astra Pro camera (git submodule; includes the `astra_msgs` package and the udev rules file). |
| `sllidar_ros2/` | Driver for the SLAMTEC RPLIDAR (git submodule). |
| `From_Perception_to_Control__...pdf` | The project report. |

Keep large video files out of the repository (add `*.mp4` to `.gitignore`).

This README assumes the repo is cloned into the `src` folder of a workspace called `~/selfdrivingcar_ws`, so the full path is
`~/selfdrivingcar_ws/src/autonomous_vehicle`.

---

## 1. Prerequisites

- ROS 2 installed, and sourced in every terminal you use:
  ```bash
  source /opt/ros/$ROS_DISTRO/setup.bash
  ```
- `git`, `colcon`, and `rosdep` installed.
- Python 3 with OpenCV and numpy (installed by rosdep in section 3).

---

## 2. Clone the repository (recursively)

Use `--recursive` so the camera and lidar submodules are pulled in too.

```bash
mkdir -p ~/selfdrivingcar_ws/src
cd ~/selfdrivingcar_ws/src
git clone --recursive https://github.com/GeorgeBethel/autonomous_vehicle.git autonomous_vehicle
```

If you already cloned without `--recursive`, fetch the submodules from inside the repo:

```bash
cd ~/selfdrivingcar_ws/src/autonomous_vehicle
git submodule update --init --recursive
```

---

## 3. Install dependencies

### 3.1 Camera dependencies and libuvc

```bash
sudo apt update
sudo apt install -y ros-$ROS_DISTRO-image-pipeline libuvc-dev libusb-1.0-0-dev
```

If the build later fails with `Could not find a package configuration file provided by "libuvc"`, build libuvc from source:

```bash
sudo apt install -y build-essential cmake git
cd ~
git clone https://github.com/libuvc/libuvc.git
cd libuvc
mkdir build && cd build
cmake ..
make -j$(nproc)
sudo make install
sudo ldconfig
```

### 3.2 Camera udev rules (one time per machine)

This lets you access the Astra camera without `sudo`.

```bash
cd ~/selfdrivingcar_ws/src/autonomous_vehicle/ros2_astra_camera
sudo cp ./56-orbbec-usb.rules /etc/udev/rules.d/
sudo systemctl reload systemd-udevd
sudo systemctl restart systemd-udevd
```

Unplug and replug the camera afterwards.

### 3.3 rosdep

Run these from the workspace root. `sudo rosdep init` is only needed the first time rosdep is ever used on the machine (it errors harmlessly if it was already done).

```bash
cd ~/selfdrivingcar_ws
sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src -r -y
```

### 3.4 Python environment on the Jetson (YOLO and PyTorch with CUDA)

A plain `pip install torch` on the Jetson gives a CPU-only build. Use the Jetson wheels. The virtual environment is created with
`--system-site-packages` so it can see the TensorRT Python bindings that come with JetPack.

```bash
sudo apt install -y python3-venv python3-pip
python3 -m venv --system-site-packages ~/yolo-venv
source ~/yolo-venv/bin/activate
pip install --upgrade pip

# CUDA build of PyTorch for JetPack 6 (use --index-url, not --extra-index-url, so pip cannot fall back to a CPU wheel)
pip install torch torchvision --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
```

The Jetson wheels need the cuDSS library, which JetPack does not ship. Install it from NVIDIA's CUDA repository and register its folder:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y libcudss0-cuda-12
echo "/usr/lib/aarch64-linux-gnu/libcudss/12" | sudo tee /etc/ld.so.conf.d/cudss.conf
sudo ldconfig
```

Check that PyTorch sees the GPU, then install Ultralytics without letting it replace PyTorch:

```bash
python3 -c "import torch, torchvision; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"   # want: CUDA 12.6 and True
pip freeze | grep -E "^(torch|torchvision)==" > ~/constraints.txt
pip install ultralytics onnx onnxslim -c ~/constraints.txt --index-url https://pypi.org/simple
```

Package indexes move from time to time. If the Jetson index is down, see NVIDIA's Jetson AI Lab and the Ultralytics Jetson guide for the current wheel location.

### 3.5 Robot library

`drive.py` and `gamepad_drive.py` use Yahboom's `Rosmaster_Lib`. It is installed on the robot's factory image (in `~/Software/py_install`). On a fresh
system, install it from Yahboom's `py_install` package (`sudo python3 setup.py install`). These scripts must run on the computer the robot's control
board is plugged into.

---

## 4. Build

Always build from the workspace root, not from inside `src`.

```bash
cd ~/selfdrivingcar_ws
colcon build --symlink-install
source install/setup.bash
```

To rebuild only the image processing package:

```bash
colcon build --packages-select imageprocessing
source install/setup.bash
```

Remember to run `source ~/selfdrivingcar_ws/install/setup.bash` in **every new terminal**.

---

## 5. Start the Astra Pro camera

In terminal 1:

```bash
source ~/selfdrivingcar_ws/install/setup.bash
ros2 launch ros2_astra_camera astra_pro_launch.py
```

In a second terminal, confirm the camera is publishing:

```bash
ros2 topic list
ros2 topic hz /camera/color/image_raw
```

Leave the camera launch running for everything below.

---

## 6. Record video

In terminal 2:

```bash
source ~/selfdrivingcar_ws/install/setup.bash
ros2 run imageprocessing video_recorder --ros-args \
  -p image_topic:=/camera/color/image_raw \
  -p output_file:=./videos/my_video.mp4
```

- A preview window opens showing the live stream with a red **REC** dot and frame counter (the overlay is not saved in the video).
- Recording starts as soon as the first frame arrives.
- `./videos/...` is relative to the folder you run the command from. The node prints the full output path at startup. Use an absolute path (for example `/home/<you>/videos/my_video.mp4`) if you want the file somewhere specific.
- The node creates the output folder if it does not exist.

### Parameters

| Parameter | Default | Notes |
|---|---|---|
| `image_topic` | `/camera/color/image_raw` | RGB image topic to record. |
| `output_file` | `video_<timestamp>.mp4` in the current folder | Where to save the video. |
| `fps` | `30.0` | Playback rate written into the file. Set it to your camera's real rate. |
| `fourcc` | `mp4v` | Use `MJPG` with an `.avi` output file if the writer fails to open. |
| `show_window` | `true` | Needs a display. Set to `false` over plain SSH. |

### Stop and save

Type this in the terminal running the recorder, then press Enter:

```
s
```

The file is closed and saved, and the node exits.

### Stop and do NOT save

Type this, then press Enter:

```
!s
```

The recording is discarded (the partial file is deleted) and the node exits.

### Other notes

- Pressing `Ctrl+C` closes the file cleanly and keeps whatever was recorded.
- If you type `s` before any frame has arrived, the node tells you there is nothing to save and keeps waiting.

---

## 7. Train and export the YOLO segmentation model

Annotate the classes `drivable area`, `left lane`, `right lane`, `crosswalk`, `red traffic light` and `person`, and train a YOLO segmentation model
(the training material is in `yolo/`). Then export it to a TensorRT engine **on the Jetson**, because an engine only works on the device and TensorRT version
that built it:

```bash
source ~/yolo-venv/bin/activate
sudo nvpmodel -q          # shows the current power mode; a higher mode makes the build faster
yolo export model=<your_weights>.pt format=engine half=True imgsz=640 device=0
```

- `imgsz` must match the size you trained at.
- The build can take several minutes and may look stuck. That is normal.
- An engine only knows the classes it was exported from. When the segmentation node starts it prints `Model classes: {...}`. Check that all six classes are listed.
- Run `yolo ...` from the folder that holds the `.pt` file, or give a full path.

---

## 8. Camera calibration and bird's-eye view

The lane points come from a bird's-eye view of the road, so the camera must be calibrated once.

1. **Intrinsics.** Run the calibration script in `utils/` (`calibrate.py`). It writes `calibration.npz` (camera matrix `K`, distortion `dist`, image size).
2. **Ground reference.** Run the bird's-eye-view tool in `utils/` (`birdeye_view.py`) on a frame that shows a flat rectangle of known size on the floor. Click its four
   corners in the order bottom-left, bottom-right, top-right, top-left. The tool saves them to `bev_points.json`:
   ```json
   {"points": [[x, y], [x, y], [x, y], [x, y]], "width_m": 0.21, "length_m": 0.297}
   ```
3. Keep the camera mounting (height and tilt) the same afterwards. If the camera moves, redo step 2, preferably with a larger rectangle: points taken from a small
   sheet close to the camera are extrapolated over a much larger area, so small click errors grow with distance.

---

## 9. Run the perception pipeline

With the camera running (section 5), in a new terminal:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
source ~/selfdrivingcar_ws/install/setup.bash
source ~/yolo-venv/bin/activate
python3 yolo/yoloseg_test_headless.py
```

The node publishes one mask per class (see the topic table) and logs the classes it sees, for example `Detected: crosswalk x1, person x2`.
The detection threshold is `CONF` at the top of the script (default `0.4`): detections below it are dropped.

Then start the lane-point node, which turns the lane masks into the 16 values on `/road/lane_points`:

```bash
python3 utils/<lane_points_node>.py
ros2 topic echo /road/lane_points --once
```

To check the result from another computer on the same ROS 2 network, the viewer script `road_seg_viewer.py` shows the camera image next to the drivable-area and lane masks.

---

## 10. Collect training data

Drive the robot with the game pad (sections 12 and 13) while the perception pipeline and the state publisher run. A logger records a CSV with one row per time step:
the time stamp, the 8 lane points (x and y), and the labels `steering_angle_rad` and `velocity_mps` taken from `/car/theta` and `/car/v`.

Tips for data that trains a controller that can recover:

- Record several sessions and laps, at different speeds, and keep at least one whole lap for testing.
- Record recoveries on purpose: start slightly off the center line, and drive back to it, including from places where the lane is partly or completely out of view.
- The recorded labels are only as good as the state publisher. Before a long recording, check that `/car/v` and `/car/theta` change when the robot moves.
  A CSV whose labels are all zero (the logger did not receive the topics, or the robot did not move) cannot be used to train.

---

## 11. Train the control network

Open `train_steering_velocity.ipynb` in Google Colab, upload your CSV when asked, and run all cells. The notebook:

- uses the 8 lane x-coordinates as inputs, plus one 0/1 "was missing" flag per point (a point that was not detected is recorded as `0`);
- keeps the frames where the road is lost as training examples;
- splits the recording **in time order** (first 70% train, next 15% validation, last 15% test), because neighbouring frames are almost identical;
- trains a small PyTorch MLP (two hidden layers of 64 units) that outputs `steering_angle_rad` and `velocity_mps`, and compares it with a mean predictor and a ridge regression;
- saves `steering_velocity_model.pt` and `steering_velocity_meta.json`.

Copy **both files together** to the Jetson, into the folder you start `drive.py` from. They must come from the same training run: `drive.py` reads the input names from
the JSON and refuses to run if the message length does not match.

```bash
scp steering_velocity_model.pt steering_velocity_meta.json jetson@<jetson-ip>:~/selfdrivingcar_ws/src/autonomous_vehicle/utils/
```

---

## 12. Drive autonomously

`drive.py` subscribes to `/road/lane_points`, predicts steering and speed with the trained network, and commands the robot with `set_car_motion(vx, 0, vz)`, the same call
the game pad script uses.

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
source ~/selfdrivingcar_ws/install/setup.bash
source ~/yolo-venv/bin/activate
cd ~/selfdrivingcar_ws/src/autonomous_vehicle/utils
python3 drive.py
```

At start-up it prints the full path of the model files it loaded and `Model inputs (8 x-values): [...]`. Check that the list starts with `left_p1_x`.

Settings at the top of `drive.py`:

| Setting | Default | Meaning |
|---|---|---|
| `DRY_RUN` | see file | `True` only prints the commands and does not touch the robot. **Use `True` for the first run of any new model.** |
| `POINTS_TOPIC` | `/road/lane_points` | Input topic. |
| `LAYOUT` | `interleaved` | Message layout: `[x1, y1, x2, y2, ...]`. Use `x_then_y` for `[x1 ... x8, y1 ... y8]`. |
| `ZERO_MEANS_MISSING` | `True` | A value of 0 counts as "point not detected". Must match the rule used when training. |
| `STEERING_SIGN` | `1.0` | Flip to `-1.0` if the robot steers the wrong way. |
| `STEER_GAIN`, `MAX_TURN` | `1.0`, `1.0` | Scale and limit of the steering command. |
| `FIXED_SPEED` | `None` | Set (for example `0.15`) to ignore the predicted speed and drive at a constant speed. Recommended, see the notes below. |
| `MAX_SPEED` | `0.3` m/s | Upper limit for the speed. The speed is never negative. |
| `MAX_MISSING` | `None` | Stop when more than this many points are missing. `None` lets the model decide. |
| `STALE_AFTER_S` | `0.5` | Stop when no new points arrive for this long. |

### First run checklist

1. Put the robot on blocks with the wheels off the ground and set `DRY_RUN = False` only after a dry run shows sensible commands.
2. Turn the lane left and right in front of the camera and check the sign of the steering command, then confirm on the wheels.
3. Keep a hand on the power switch. Use `FIXED_SPEED` and a low `MAX_SPEED` for the first floor test.
4. Only one program can use the control board's serial port at a time. Stop the state publisher and the game pad script before running `drive.py`.

### Notes and limitations

- Offline tests on the recorded lane data are encouraging for steering but weak for speed. On the held-out last 15% of one recording, even a linear baseline reached an R2 of about 0.65 for steering,
  while neither a linear model nor a small scikit-learn network predicted speed better than a constant. Offline scores do not guarantee good closed-loop driving, so test on the track.
- The training data comes from a single recording session, so the network can learn the track. Evaluate on a different lap, and record more data before relying on it.
- When the lanes disappear, the network does what it learned from the recorded frames. If those were all left turns, it will turn left whatever the situation.
- The robot has no safety layer beyond the stop-on-stale-input and speed limits in `drive.py`.

---

## 13. Connect the game pad

Do this **before** running `gamepad_drive.py`.

1. Hold down the **Start** and **Mode** buttons on the game pad at the same time.
2. Keep holding until the **red and green lights blink**.
3. Press **Mode** to turn on the **green light**.
4. You should hear a **beep on the robot**. This means the game pad is connected and can control the robot.

If you do not hear the beep, repeat the steps above.

### Drive the robot with the game pad

After the game pad is connected:

```bash
cd ~/selfdrivingcar_ws/src/autonomous_vehicle/utils
python3 gamepad_drive.py
```

Keep the robot in a clear area the first time you run it. Run `python3 gamepad_drive.py --debug` to print raw axis and button numbers if your game pad reports different numbers.

---

## 14. Typical sessions

**Recording data:**

1. Connect the game pad (section 13).
2. Terminal 1: launch the camera (section 5).
3. Terminal 2: run the segmentation node and the lane-point node (section 9).
4. Terminal 3: run the logger and the state publisher, and start the video recorder if you want a video of the run (section 6).
5. Terminal 4: run `python3 gamepad_drive.py` and drive.
6. When finished, stop the logger. In the recorder terminal type `s` + Enter to save the video, or `!s` + Enter to discard it.

**Autonomous driving:**

1. Terminal 1: launch the camera (section 5).
2. Terminal 2: run the segmentation node and the lane-point node (section 9).
3. Terminal 3: run `drive.py` (section 12), first with `DRY_RUN = True`.

---

## Troubleshooting

- **Recorder says it is waiting for the first frame and nothing happens:** the topic name is wrong or the camera is not publishing. Check `ros2 topic list` and `ros2 topic hz /camera/color/image_raw`.
- **`DeviceOpen using default: no devices found` from the camera launch:** the OpenNI2 library path may need to be set. On an ARM board such as a Jetson:
  ```bash
  export LD_LIBRARY_PATH=~/selfdrivingcar_ws/src/autonomous_vehicle/ros2_astra_camera/ros2_astra_camera/lib/openni2_redist/arm64:$LD_LIBRARY_PATH
  ```
  Also confirm the udev rules were installed (section 3.2) and that the camera was replugged.
- **No preview window over SSH:** use `ssh -X`, a desktop session such as NoMachine, or add `-p show_window:=false`.
- **Video plays back too fast or too slow:** set `-p fps:=<camera rate>`.
- **Output file is empty or the writer fails to open:** try `-p fourcc:=MJPG -p output_file:=./videos/my_video.avi`.
- **`libuvc` not found at build time:** build libuvc from source (section 3.1).
- **`yolo: command not found`:** the virtual environment is not active. Run `source ~/yolo-venv/bin/activate`.
- **`torch.cuda.is_available()` is `False`:** a CPU-only PyTorch was installed. Reinstall with the Jetson `--index-url` command in section 3.4.
- **`ImportError: libcudss.so.0`:** install `libcudss0-cuda-12` and register `/usr/lib/aarch64-linux-gnu/libcudss/12` (section 3.4).
- **`ModuleNotFoundError: No module named 'Rosmaster_Lib'`:** you are not on the robot, or the library is not installed for the Python you are using (section 3.5).
- **`drive.py`: "Message has N values, but the loaded model uses K x-values":** the model files on the robot are not the ones you just trained. `drive.py` prints the full path and save time of the files it loads. Copy both the `.pt` and the `.json` from the same training run.
- **The segmentation node lists only some of your classes:** the engine was exported from older weights. Export it again from the latest `.pt` (section 7).
- **`git push` is rejected for large files:** GitHub refuses files over 100 MB. Keep videos out of git (`*.mp4` in `.gitignore`); if one was already committed, remove it from the unpushed commits before pushing.

---

## Videos from testing
<p align="center">
  <img src="images/road_driving.gif" height="360" alt="The robot driving along the road">
  <br><em>The robot driving along the road.</em>
</p>

<p align="center">
  <img src="images/Full_perception_plus_driving.gif" height="360" alt="Full perception output: segmentation masks, lane points and bird's-eye view">
  <br><em>Full perception output on the live camera stream.</em>
</p>

## Related work

- Müller et al., [Driving Policy Transfer via Modularity and Abstraction](https://arxiv.org/abs/1804.09364), CoRL 2018.
- Bansal et al., [ChauffeurNet](https://arxiv.org/pdf/1812.03079), RSS 2019.
- Chen et al., [DeepDriving: Learning Affordance for Direct Perception in Autonomous Driving](https://arxiv.org/abs/1505.00256), ICCV 2015.
- Karabulut, [Mini Autonomous Car Architecture for Urban Driving Scenarios](https://etd.lib.metu.edu.tr/upload/12624334/index.pdf), METU, 2019.