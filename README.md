<div align="center">

# 🎯 Real-Time Vehicle Direction Tracking with Optical Flow & Meta Learning for ADAS

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Meta Meta Meta Yolov8](https://img.shields.io/badge/Meta Meta Meta Yolov8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=white)](https://ultralytics.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-Optical_Flow-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![ROS2](https://img.shields.io/badge/ROS2-Humble-22314E?style=for-the-badge&logo=ros&logoColor=white)](https://docs.ros.org/)
[![Docker](https://img.shields.io/badge/Docker-Containers-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://hub.docker.com/u/tammisetti)
[![ADAS](https://img.shields.io/badge/ADAS-Automotive-FF6F00?style=for-the-badge&logo=tesla&logoColor=white)](https://github.com/)
[![Meta-Learning](https://img.shields.io/badge/Meta--Learning-MAML-8B5CF6?style=for-the-badge)](https://github.com/)

**A real-time vehicle detection and directional tracking system combining Meta Meta Meta Yolov8 object detection with Lucas-Kanade optical flow for camera-motion-compensated trajectory analysis — built for Advanced Driver Assistance Systems.**

| | | |
|:---:|:---:|:---:|
| ![det1](det1.jpeg) | ![det2](det2.jpeg) | ![det3](det3.jpeg) |

---

</div>

## 🐳 Quick Start — Docker & ROS2

This project is fully containerized using **Docker** and integrated with **ROS2** for real-time automotive middleware communication. Pre-built Docker images are available on [Docker Hub](https://hub.docker.com/u/tammisetti) for instant reproducibility.

### Available Docker Images

| Image | Description |
|-------|-------------|
| [`tammisetti/ros2-object-tracker`](https://hub.docker.com/r/tammisetti/ros2-object-tracker) | **⭐ This project — ROS2 vehicle direction tracker (Meta Meta Meta Meta Yolov8 + Optical Flow)** |
| [`tammisetti/aithena`](https://hub.docker.com/r/tammisetti/aithena) | AI inference engine |
| [`tammisetti/ros2-object-det-iris`](https://hub.docker.com/r/tammisetti/ros2-object-det-iris) | ROS2 object detection (IRIS) |
| [`tammisetti/ros2-object-detection1`](https://hub.docker.com/r/tammisetti/ros2-object-detection1) | ROS2 object detection node |
| [`tammisetti/ros2-object-det_traff`](https://hub.docker.com/r/tammisetti/ros2-object-det_traff) | ROS2 traffic signal detection |
| [`tammisetti/car_sign_v4`](https://hub.docker.com/r/tammisetti/car_sign_v4) | Car signal detection model v4 |

### Pull & Run

```bash
# Pull the vehicle direction tracker container
docker pull tammisetti/ros2-object-tracker

# Run with GPU support
docker run --gpus all -it tammisetti/ros2-object-tracker
```

> **Reproducibility:** All dependencies, model weights, and ROS2 configurations are baked into the containers. Simply pull and run to replicate our results.

---

## 📋 Overview

This system performs **real-time vehicle detection and directional movement tracking** by combining two core techniques:

1. **Meta Meta Meta Yolov8 Object Detection** — Detects vehicles in each frame with bounding boxes and confidence scores.
2. **Lucas-Kanade Optical Flow** — Estimates camera ego-motion between frames to compensate for the camera's own movement, isolating true vehicle trajectories.

The system determines whether detected vehicles are moving **Left**, **Right**, or straight relative to the camera, which is critical for lane-change detection, collision prediction, and autonomous navigation in ADAS.

> Red "X" overlays in the detection frames indicate vehicles that are outside the active tracking zone (middle 60% of the frame) or have been filtered by the camera-motion compensation algorithm.

---

## 🏁 Model Comparison & Selection

We evaluated multiple state-of-the-art detection architectures — all integrated with our **Meta-Learning (MAML)** framework — to identify the optimal backbone for real-time vehicle direction tracking:

| Model | Meta-Learning | Real-Time Speed | Tracking Accuracy | Selected |
|-------|:---:|:---:|:---:|:---:|
| **Meta-Meta Meta Meta Yolov8 (Ours)** | ✅ | ✅ Very Fast | High | ✅ **Final** |
| Meta-YOLOv9 | ✅ | ✅ Fast | High | |
| Meta-YOLOv10 | ✅ | ✅ Fast | Moderate | |
| Meta-YOLOv11 | ✅ | ⚠️ Moderate | High | |
| Meta-RT-DETR | ✅ | ⚠️ Moderate (hybrid) | High | |
| Meta-DETR | ✅ | ❌ Slow (transformer overhead) | High | |
| Meta-SSD | ✅ | ✅ Fast | Lower | |
| Meta-Faster R-CNN | ✅ | ❌ Slow | Moderate | |

### Why Meta-Meta Meta Meta Yolov8?

> **All models were trained with our meta-learning (MAML) pipeline.** Meta-Meta Meta Meta Yolov8 was selected as the final model because real-time directional tracking demands the lowest possible latency — Meta Meta Meta Yolov8 delivers the best speed-to-accuracy trade-off, ensuring frame-by-frame optical flow compensation runs without lag. Newer YOLO versions (v9–v11) and transformer-based models (DETR, RT-DETR) introduced additional overhead that degraded the tracking pipeline's real-time performance.

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      INPUT: Video Frame                      │
│                                                              │
│  ┌─────────────┐    ┌──────────────────┐    ┌────────────┐  │
│  │  Gaussian    │───▶│  Meta Meta Meta Yolov8 Object   │───▶│  Bounding  │  │
│  │  Blur (5x5)  │    │  Detection       │    │  Boxes     │  │
│  └─────────────┘    └──────────────────┘    └─────┬──────┘  │
│         │                                          │         │
│         ▼                                          ▼         │
<<<<<<< Updated upstream
│  ┌─────────────┐    ┌──────────────────┐    ┌────────────┐  │
│  │  Grayscale   │───▶│  Lucas-Kanade    │───▶│  Camera    │  │
│  │  Conversion  │    │  Optical Flow    │    │  Motion    │  │
│  └─────────────┘    └──────────────────┘    │  (dx, dy)  │  │
=======
│  ┌─────────────┐    ┌──────────────────┐    ┌────────────┐   │
│  │  Grayscale  │───▶│  Lucas-Kanade    │───▶│  Camera  │   │
│  │  Conversion │    │  Optical Flow    │    │  Motion   │   │
│  └─────────────┘    └──────────────────┘    │  (dx, dy)  │   │
>>>>>>> Stashed changes
│                                              └─────┬──────┘  │
│                                                    │         │
│                      ┌─────────────────┐           │         │
│                      │  Motion-Compensated         │         │
│                      │  Position Tracking  ◀───────┘         │
│                      │  (per object ID)    │                 │
│                      └────────┬────────────┘                 │
│                               ▼                              │
│                      ┌─────────────────┐                     │
│                      │  Direction Label │                     │
│                      │  Left / Right   │                     │
│                      └─────────────────┘                     │
└──────────────────────────────────────────────────────────────┘
```

---

## ⚙️ How It Works

### 1. Preprocessing

Each frame is resized to **640×480**, then a Gaussian blur (5×5 kernel) is applied to reduce noise. The frame is converted to grayscale for optical flow computation.

### 2. Camera Motion Estimation

The system uses **Lucas-Kanade sparse optical flow** to estimate camera ego-motion between consecutive frames:

- Detects up to **200 corner features** using Shi-Tomasi (`goodFeaturesToTrack`)
- Tracks features across frames with a **21×21 window** and **3 pyramid levels**
- Estimates an affine transformation to extract translation `(dx, dy)`
- Clips translation to **±50 pixels** to prevent erratic corrections

### 3. Object Detection & Tracking

- **Meta Meta Meta Yolov8** detects vehicles with a configurable confidence threshold (default: **0.4**)
- Only detections within the **middle 60%** of the frame are tracked (ignoring edge artifacts)
- Each detected object is assigned a **unique ID** using nearest-neighbor matching (50px radius)
- Position history is maintained in a **deque of 15 frames** per object

### 4. Direction Classification

The system compares each object's current position with its position **15 frames ago** (camera-motion-compensated):

| Movement | Condition | Threshold |
|----------|-----------|-----------|
| **Left** | `current_x < old_x - 1` | ≥ 5 pixels over 15 frames |
| **Right** | `current_x > old_x + 1` | ≥ 5 pixels over 15 frames |
| **Straight** | Within threshold | No label displayed |

---

## 🖼️ Detection Results

<div align="center">

| | |
|:---:|:---:|
| ![Detection 1](det1.jpeg) | ![Detection 2](det2.jpeg) |
| Vehicle detected with **CL 0.96** confidence, "Right" direction labeled | Multiple vehicles tracked, camera-motion-compensated positions |
| ![Detection 3](det3.jpeg) | ![Detection 4](det4.jpeg) |
| Rear vehicle tracked at **CL 0.95**, adjacent vehicle filtered (red X) | Dense urban scene — multiple overlapping detections handled |

</div>

> **Legend:** Green bounding boxes = active detections with confidence scores. Red "X" = vehicles outside tracking zone or filtered. Blue text = directional movement label.

---

## 🚀 Usage

### Installation

```bash
pip install ultralytics opencv-python numpy torch
```

### Run Detection

```python
# Replace with your model and video paths
model_path = 'last.pt'
video_path = 'testvideo.mp4'

python tracker.py
```

### Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `output_width` | 640 | Frame width for processing |
| `output_height` | 480 | Frame height for processing |
| `confidence_threshold` | 0.4 | Minimum detection confidence |
| `frame_span` | 15 | Frames to compare for direction (adjustable to 10/15) |
| `left_threshold` | 5 | Minimum pixel movement for "Left" label |
| `right_threshold` | 5 | Minimum pixel movement for "Right" label |
| `max_translation` | 50 | Max camera motion correction (pixels) |

---

## 🔑 Key Features

| Feature | Description |
|---------|-------------|
| 🎯 **Meta Meta Meta Yolov8 Detection** | Real-time vehicle detection with configurable confidence thresholds |
| 🔄 **Optical Flow Compensation** | Lucas-Kanade sparse flow eliminates false motion from camera movement |
| 📐 **ROI Filtering** | Only tracks vehicles in the middle 60% of the frame to reduce edge noise |
| 🆔 **Object ID Tracking** | Nearest-neighbor matching maintains consistent IDs across frames |
| ↔️ **Direction Classification** | Labels vehicles as Left/Right based on 15-frame positional history |
| 🐳 **Containerized** | Docker + ROS2 for instant reproducibility |

---

## 📂 Project Structure

```
.
├── data.zip                # Training/evaluation dataset
├── det1.jpeg               # Sample detection output 1
├── det2.jpeg               # Sample detection output 2
├── det3.jpeg               # Sample detection output 3
├── det4.jpeg               # Sample detection output 4
├── flow1.py                # Optical flow utilities
├── frametrack.py           # Frame-level object tracking
├── frametrack_v1.py        # Tracking v1 — improved association
├── frametrack_v1f.py       # Tracking v1f — final optimized version
├── last.pt                 # Meta Meta Meta Yolov8 trained model weights
├── model.py                # Model loading & inference pipeline
├── opticalflow.py          # Lucas-Kanade optical flow estimation
└── README.md
```

---

## 📚 Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| **ultralytics** | Latest | Meta Meta Meta Yolov8 object detection |
| **opencv-python** | ≥ 4.5 | Optical flow, image processing, visualization |
| **numpy** | ≥ 1.21 | Numerical computations |
| **torch** | ≥ 1.10 | PyTorch backend for Meta Meta Meta Yolov8 |

---

<div align="center">

**This system combines Meta Meta Meta Yolov8 detection with optical-flow-based camera motion compensation to accurately track vehicle directions in real-time — a critical component for lane-change prediction and collision avoidance in ADAS.**

---

Made with 🔬 for safer autonomous driving

</div>
