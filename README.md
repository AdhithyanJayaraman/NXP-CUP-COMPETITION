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
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Node Breakdown & Algorithms](#node-breakdown--algorithms)
  - [1. Lane Perception (`edge_vectors.py`)](#1-lane-perception-edge_vectorspy)
  - [2. Motion Control & Mission Coordination (`line_follower.py`)](#2-motion-control--mission-coordination-line_followerpy)
  - [3. Traffic Sign Recognition (`object_detection.py`)](#3-traffic-sign-recognition-object_detectionpy)
  - [4. Robust QR Code Detection (`qr_detection.py`)](#4-robust-qr-code-detection-qr_detectionpy)
- [ROS 2 Interface & Topics](#ros-2-interface--topics)
- [Control Logic & State Machines](#control-logic--state-machines)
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

## Key Features

- **Inverse Perspective Mapping (IPM) & Obstacle Eraser:** Projects forward-facing monocular camera frames into a top-down Bird's-Eye View (BEV). Includes an HSV color-masking filter and adaptive Otsu threshold caps to eliminate false detections from colored obstacles and harsh shadows.
- **YOLOv11n Sign Detection with Centroid Matching:** Runs an optimized TorchScript model on the upper field-of-view, pairing letter detections (`A`, `B`, `C`, `X`, `Y`, `Z`) with their nearest directional arrow (`Left`, `Right`, `Straight`) and enforcing a 5-frame temporal consistency filter.
- **5-Stage Layered QR Fallback Pipeline:** Uses OpenCV's native detector with automatic fallback across CLAHE enhancement, adaptive thresholding, Laplacian sharpening, bicubic upscaling, and curved QR detection to withstand motion blur, glare, and angled perspectives without third-party binary dependencies.
- **Ray-Based Spotlight LiDAR Obstacle Avoidance:** Employs an expanding trapezoid safety corridor (0.18 m bumper expanding to 0.60 m at 1.20 m lookahead) with automated swerve calculation (`CLEAR` $\to$ `SWERVING` $\to$ `PASSING` $\to$ `RECOVERY`).
- **Closed-Loop Odometry Heading Feedback:** Tracks real-time quaternion yaw changes to verify that 50-degree junction turns or 90-degree parking maneuvers are fully executed before restoring standard line-following states.
- **Dynamic Real-Time Factor (RTF) Speed Scaling:** Automatically scales base drive speed in response to simulation or hardware execution performance.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Sensors & Inputs
        CAM["Monocular Camera<br/><code>/camera/image_raw/compressed</code>"]
        LIDAR["2D LiDAR<br/><code>/scan</code>"]
        ODOM["Cerebri Odometry<br/><code>/cerebri/out/odometry</code>"]
        SRV_IN["Server Communication<br/><code>/ServerCommunication</code>"]
    end

    subgraph Perception Nodes
        EV["<b>edge_vectors.py</b><br/>IPM Bird's-Eye View<br/>Obstacle Masking<br/>Line Fitting"]
        OD["<b>object_detection.py</b><br/>YOLOv11n TorchScript<br/>Signboard Parser"]
        QR["<b>qr_detection.py</b><br/>5-Pass OpenCV Decoder<br/>Building QR Codes"]
    end

    subgraph Control Node
        LF["<b>line_follower.py</b><br/>• Proportional Steering<br/>• LiDAR Trapezoid Avoidance<br/>• Junction State Machine<br/>• Mission & Server Dispatch<br/>• Autonomous Parking"]
    end

    subgraph Actuation & Outputs
        CEREBRI["Cerebri Flight Controller<br/><code>/cerebri/in/joy</code>"]
        SRV_OUT["Server Acknowledgment<br/><code>/ServerCommunication</code>"]
        DEBUG["Debug Visualization Images<br/><code>/debug_images/*</code>"]
    end

    CAM --> EV
    CAM --> OD
    CAM --> QR

    EV -->|<code>/edge_vectors</code><br/><code>/hospital_var</code>| LF
    OD -->|<code>/sign_board_detection</code>| LF
    QR -->|<code>/qr_detection</code>| LF
    LIDAR --> LF
    LIDAR --> EV
    ODOM --> LF
    SRV_IN --> LF

    LF --> CEREBRI
    LF --> SRV_OUT
    LF --> DEBUG
    EV --> DEBUG
```

---

## Node Breakdown & Algorithms

### 1. Lane Perception (`edge_vectors.py`)
- **Homography Transform:** Warps the lower road region to a top-down IPM space via `cv2.getPerspectiveTransform` and `cv2.warpPerspective`.
- **Colored Obstacle Eraser:** Converts frames to HSV and identifies saturated colored blocks ($S > 30$), painting them pure white in grayscale to prevent the lane threshold from mistaking obstacles for black road lines.
- **Shadow Adaptation:** Dynamically detects shadow conditions based on average pixel intensity ($\mu < 180$) and applies strict Otsu threshold cutoffs (capped at 95) to prevent threshold hallucination when lines are partially occluded.
- **Independent Half-Mask Vectorization:** Splits the top-down road into left and right halves. Runs contour detection and `cv2.fitLine` to isolate left and right boundary vectors without cross-lane interference.
- **Conflict Filtering:** Identifies and rejects near-perpendicular or overlapping candidate lines to eliminate spurious crossroad artifacts.

### 2. Motion Control & Mission Coordination (`line_follower.py`)
- **Proportional Controller:** Computes horizontal deviation between the rover bumper midpoint and target lane center in IPM space, calculating smooth Ackermann steering angle outputs.
- **Multi-Mode Navigation:**
  - `Mode 1`: Left Turn — Hugs left boundary during intersection navigation.
  - `Mode 2`: Right Turn — Hugs right boundary during intersection navigation.
  - `Mode 3`: Straight — Traverses intersection forward until the next confirmation signboard is crossed.
  - `Mode 4`: Default Line Following — Balances equidistant centering between detected lane boundaries.
  - `Straddle Recovery`: Detects when a line falls directly under the wheel base and immediately nudges the vehicle back inside the track boundaries.
- **LiDAR Spotlight Obstacle Avoidance:**
  - Evaluates forward LiDAR rays inside an expanding trapezoidal spotlight corridor.
  - Counts blocked rays on the left vs. right to select optimal evasive swerve direction.
  - Transitions through `CLEAR` $\to$ `SWERVING` $\to$ `PASSING` states; triggers reverse `RECOVERY` with steering compensation if clearance drops under $0.25\text{ m}$.
- **Autonomous Precision Docking:**
  - When the final hospital mission completes, odometry yaw is logged and a 90-degree pivot is executed.
  - Verifies entry into the parking enclosure by segmenting the 360-degree LiDAR scan into 4 quadrants (front, right, rear, left) and confirming all quadrants are boxed in within $0.60\text{ m}$.

### 3. Traffic Sign Recognition (`object_detection.py`)
- **YOLOv11n Detection:** Loads an exported `best.torchscript` model to detect letter designations (`A`, `B`, `C`, `X`, `Y`, `Z`) and directional arrows (`Left`, `Right`, `Straight`).
- **ROI Crop:** Keeps only the top $\frac{2}{5}$ of the frame to isolate overhead gantry signs and eliminate track surface noise.
- **Centroid Pairing:** Matches each letter to its closest horizontal arrow centroid (`x_center`), formatting results into an associative mapping string (e.g., `A=Left;B=Right;...`).
- **Temporal Consistency:** Enforces a 5-frame consecutive stability check so transient misclassifications never trigger unwanted turns.

### 4. Robust QR Code Detection (`qr_detection.py`)
- Implements a 5-tier fallback decoding pipeline without third-party library requirements:
  1. **Pass 1 (Plain):** CLAHE-enhanced grayscale (optimized for rapid execution).
  2. **Pass 2 (Adaptive Threshold):** Mitigates harsh sunlight glare or heavy building shadows.
  3. **Pass 3 (Sharpening):** Applies a Laplacian kernel to recover edges blurred by vehicle motion.
  4. **Pass 4 (Bicubic Upscale):** Resizes the image $2\times$ to resolve small or distant QR tags.
  5. **Pass 5 (Curved Decoding):** Evaluates non-planar / angled tags using `detectAndDecodeCurved`.

---

## ROS 2 Interface & Topics

| Topic | Message Type | Direction | Description |
|---|---|---|---|
| `/camera/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | Subscribed | Raw camera feed from the buggy's forward camera |
| `/scan` | `sensor_msgs/msg/LaserScan` | Subscribed | 360-degree LiDAR scan for obstacle avoidance and parking |
| `/cerebri/out/odometry` | `nav_msgs/msg/Odometry` | Subscribed | Wheel/IMU odometry providing real-time vehicle orientation (yaw) |
| `/ServerCommunication` | `synapse_msgs/msg/ServerCommunication` | Sub / Pub | Bidirectional mission assignment, arrival notices, and ACKs |
| `/edge_vectors` | `synapse_msgs/msg/EdgeVectors` | Published | Extracted lane boundary vectors from IPM perspective |
| `/hospital_var` | `std_msgs/msg/Bool` | Published | Flag signaling active hospital zone detection |
| `/pixel_val` | `std_msgs/msg/Float32` | Published | Average track image brightness metric for lighting estimation |
| `/sign_board_detection` | `std_msgs/msg/String` | Published | Decoded signboard mappings (`A=Left;B=Right;...`) |
| `/qr_detection` | `std_msgs/msg/String` | Published | Decoded QR code strings (e.g., `{LOC: PATIENT_1}`) |
| `/cerebri/in/joy` | `sensor_msgs/msg/Joy` | Published | Actuation control commands (speed and steering) to Cerebri controller |
| `/debug_images/*` | `sensor_msgs/msg/CompressedImage` | Published | Debug streams for thresholded view, vectors, and target center line |

---

## Control Logic & State Machines

### 1. Junction & Signboard Resolution
```mermaid
stateDiagram-v2
    [*] --> TrackingLane: Mode a=4 (Centering)
    TrackingLane --> SignboardRead: Camera detects valid signboard
    SignboardRead --> TargetResolved: Look up current destination (e.g. "A")
    TargetResolved --> PendingTurnStored: Set pending turn (Left/Right/Straight)
    PendingTurnStored --> ExecuteTurn: Junction entered (0 vectors visible)
    ExecuteTurn --> Turning: Apply Mode a=1 (Left) / a=2 (Right) / a=3 (Straight)
    Turning --> TrackingLane: Yaw change >= 50° AND next signboard passed -> Reset a=4
```

### 2. LiDAR Obstacle Avoidance Cycle
```mermaid
stateDiagram-v2
    [*] --> CLEAR: Path ahead clear
    CLEAR --> SWERVING: Obstacle detected in trapezoid (< 1.20m)
    SWERVING --> PASSING: Obstacle clearing side sector
    PASSING --> CLEAR: Forward path clear for consecutive frames
    SWERVING --> RECOVERY: Distance < 0.25m (Emergency stop)
    RECOVERY --> PASSING: Reverse maneuver completed (> 2.0m clearance)
```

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
