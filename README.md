# NXP Cup Autonomous Mobile Robot (B3RB)

[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Supported-blue.svg)](https://docs.ros.org/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-brightgreen.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-orange.svg)](https://opencv.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-YOLOv11n%20TorchScript-red.svg)](https://pytorch.org/)
[![Platform](https://img.shields.io/badge/Hardware-NXP%20B3RB%20%7C%20Cerebri-black.svg)](https://nxp.com)

<p align="center">
  <img src="assets/track_simulation.jpg" alt="NXP Cup Track Simulation" width="850"/>
  <br>
  <em>NXP Cup Simulation Raceway: NXP B3RB Buggy navigating track boundaries, intersections, obstacle blocks, and mission zones.</em>
</p>

Autonomous navigation, computer vision, and mission control pipeline developed for the **NXP Cup Competition**. The software stack enables an autonomous **NXP B3RB (Buggy 3 Rover/Robotics Buggy)** to navigate complex roadway environments, track lanes using Inverse Perspective Mapping (IPM), classify multi-target traffic signage with YOLOv11, scan destination QR codes, dynamically dodge obstacles with 2D LiDAR, interface with a mission coordination server, and perform autonomous docking/parking.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Running the Nodes](#running-the-nodes)
- [Demonstration Videos](#demonstration-videos)
- [License](#license)

---

## Overview

The vehicle operates on an indoor track modeled around a smart-city / hospital-dispatch scenario:
1. **Lane Tracking:** The rover follows road lines, dynamically adapting to curves, straights, and intersections.
2. **Signboard Interpretation:** Traffic signs convey junction directions (e.g., `A=Left; B=Right; C=Straight; ...`). The robot reads and parses signs to determine correct turns at intersections.
3. **Dispatch & QR Verification:** The rover receives pickup and drop-off assignments (`PATIENT_1..3` / `HOSPITAL_1..3`) from a server, scans building QR codes to confirm locations, stops safely, and exchanges acknowledgment handshakes.
4. **Obstacle Avoidance:** 2D LiDAR scanning continuously watches for static and dynamic obstacles, swerving around them within lane limits or executing emergency reverse recovery maneuvers.
5. **Autonomous Parking:** Once all hospital dispatch tasks are complete, the buggy initiates an autonomous 90-degree pivot and docks inside a designated parking bay confirmed by 4-quadrant LiDAR enclosure.

---

## Repository Structure

```text
.
├── assets/
│   └── track_simulation.jpg # Raceway simulation environment overview
├── Implementation Video - Only line following/
│   ├── raceway_2.mp4       # Video recording of autonomous lane following
│   └── raceway_3.mp4       # Extended track traversal and turn execution
├── scripts/
│   ├── best.torchscript    # Trained YOLOv11n TorchScript model (512x512)
│   ├── edge_vectors.py     # IPM lane extraction & adaptive image processing
│   ├── line_follower.py    # Main controller, obstacle avoidance & state machine
│   ├── object_detection.py # YOLOv11n traffic sign detection & letter matching
│   └── qr_detection.py     # Multi-pass robust QR code detection pipeline
└── README.md
```

---

## Getting Started

### Prerequisites

- **ROS 2:** Humble, Iron, or compatible distribution
- **Python:** 3.8+
- **Hardware / Simulator:** NXP B3RB Buggy platform with Cerebri flight controller, forward monocular camera, and 2D planar LiDAR
- **Synapse ROS 2 Packages:** `synapse_msgs`

### Installation

1. **Clone the repository into your ROS 2 workspace:**
   ```bash
   mkdir -p ~/nxp_ws/src
   cd ~/nxp_ws/src
   git clone https://github.com/AdhithyanJayaraman/NXP-CUP-COMPETITION.git
   ```

2. **Install Python dependencies:**
   ```bash
   pip install opencv-python numpy torch torchvision
   ```

3. **Ensure `synapse_msgs` is built in your workspace:**
   ```bash
   cd ~/nxp_ws
   colcon build --symlink-install
   source install/setup.bash
   ```

4. **Verify TorchScript Model:**
   The trained YOLOv11n sign detection model is located at `scripts/best.torchscript` (trained on `dataset/nxp/data.yaml` at $512 \times 512$ resolution, classifying `A`, `B`, `C`, `Left`, `Right`, `Straight`, `X`, `Y`, `Z`). The node automatically resolves the model from `scripts/` or workspace root.

### Running the Nodes

Open separate terminals (or configure a ROS 2 launch file) and run:

```bash
# Terminal 1: Lane perception
python3 scripts/edge_vectors.py

# Terminal 2: Traffic sign recognition
python3 scripts/object_detection.py

# Terminal 3: QR code detector
python3 scripts/qr_detection.py

# Terminal 4: Core controller & motion executive
python3 scripts/line_follower.py
```

---

## Demonstration Videos

Sample execution recordings are available in the [`Implementation Video - Only line following/`](./Implementation%20Video%20-%20Only%20line%20following/) directory:
- **`raceway_2.mp4`**: Demonstration of IPM-based lane boundary detection and proportional Ackermann steering.
- **`raceway_3.mp4`**: Full raceway navigation displaying high-speed centering and smooth trajectory correction.

---

## License

This project is licensed under the Apache License 2.0. Portions of code are based on standard NXP Cup and Open Source Robotics Foundation (OSRF) robotics templates.
