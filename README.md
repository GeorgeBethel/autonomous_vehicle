# autonomous_vehicle

ROS 2 packages for the autonomous vehicle project....

| Folder | What it is |
|---|---|
| `imageprocessing/` | Our package. Contains the `video_recorder` node (records the camera stream to a video file, with a live preview). |
| `ros2_astra_camera/` | Driver for the Orbbec Astra Pro camera (includes the `astra_msgs` package and the udev rules file). |
| `sllidar_ros2/` | Driver for the SLAMTEC RPLIDAR. |
| `gamepad_drive.py` | Standalone Python script that drives the robot with the game pad. |

> Update the location of `gamepad_drive.py` in the table above and in section 8 if it lives somewhere other than the repo root.

This README assumes the repo is cloned into the `src` folder of a workspace called `~/selfdrivingcar_ws`, so the full path is `~/selfdrivingcar_ws/src/autonomous_vehicle`.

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

Use `--recursive` so any submodules are pulled in too.

```bash
mkdir -p ~/selfdrivingcar_ws/src
cd ~/selfdrivingcar_ws/src
git clone --recursive <REPO_URL> autonomous_vehicle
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

---

## 4. Build

Always build from the workspace root, not from inside `src`.

```bash
cd ~/selfdrivingcar_ws
colcon build --symlink-install
source install/setup.bash
```

To rebuild only the recording package:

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

Leave the camera launch running while you record.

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

## 7. Connect the game pad

Do this **before** running `gamepad_drive.py`.

1. Hold down the **Start** and **Mode** buttons on the game pad at the same time.
2. Keep holding until the **red and green lights blink**.
3. Press **Mode** to turn on the **green light**.
4. You should hear a **beep on the robot**. This means the game pad is connected and can control the robot.

If you do not hear the beep, repeat the steps above.

---

## 8. Drive the robot with the game pad

After the game pad is connected (section 7):

```bash
cd ~/selfdrivingcar_ws/src/autonomous_vehicle
python3 gamepad_drive.py
```

Keep the robot in a clear area the first time you run it.

---

## 9. Typical full session

1. Connect the game pad (section 7).
2. Terminal 1: launch the camera (section 5).
3. Terminal 2: start the recorder (section 6).
4. Terminal 3: run `python3 gamepad_drive.py` (section 8) and drive.
5. When finished, go to terminal 2 and type `s` + Enter to save the video, or `!s` + Enter to discard it.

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