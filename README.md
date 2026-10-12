# CribSafe-AI: Real-Time Edge Multi-Modal Infant Safety Pipeline

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/YOLO11s-Ultralytics-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CUDA-EE4C2C.svg)](https://pytorch.org/)
[![Toolchain](https://img.shields.io/badge/Package%20Manager-uv-purple.svg)](https://github.com/astral-sh/uv)
[![Inference](https://img.shields.io/badge/Throughput-100%2B%20FPS-green.svg)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**CribSafe-AI** is an edge-native, multi-modal computer vision and acoustic telemetry pipeline engineered to monitor infant safety in real time. Running locally on an NVIDIA RTX GPU, the system combines dual deep learning models (YOLO11s pose estimation + custom-trained unified hazard perception), one-shot metric facial recognition, kinematic trajectory analysis, and signal-processed acoustic frequency monitoring into an asynchronous, sub-second alerting pipeline.

---

## System Architecture

```
                ┌─────────────────────────┐
                │   Camera & Microphone   │
                └────────────┬────────────┘
                             │
             ┌───────────────┴───────────────┐
             ▼                               ▼
   [ Threaded Video Grabber ]     [ Audio Stream Worker ]
     (Non-blocking OpenCV)          (16kHz Rolling Buffer)
             │                               │
             ├───────────────────────────────┤
             ▼                               ▼
┌───────────────────────────┐   ┌───────────────────────────┐
│   Perception Subsystems   │   │     Acoustic Subsystem    │
│  • YOLO11s-Pose (17 kpts) │   │  • Spectral FFT Analysis  │
│  • Unified YOLO11s (17 cls│   │  • Adaptive Noise Floor   │
│  • FaceEngine (ResNet512) │   │  • Rhythmic Cadence Burst │
└─────────────┬─────────────┘   └─────────────┬─────────────┘
              │                               │
              └───────────────┬───────────────┘
                              ▼
               ┌─────────────────────────────┐
               │   Kinematics & Spatial ROI  │
               │  • Point-in-Polygon Geofence│
               │  • Rail Impact Deceleration │
               │  • Suffocation Occlusion    │
               │  • Scale-Adaptive Proximity │
               └──────────────┬──────────────┘
                              ▼
               ┌─────────────────────────────┐
               │   Hierarchical State Tree   │
               │  • Multi-Frame Debouncing   │
               │  • Contextual Disambiguation│
               └──────────────┬──────────────┘
                              ▼
               ┌─────────────────────────────┐
               │  Asynchronous Alert Daemon  │
               │  • WebSockets / HUD Overlay │
               │  • Telegram API Snapshots   │
               └─────────────────────────────┘
```               
---

## Key Capabilities

1. **Unified Hazard Perception:** A single-pass, custom-trained YOLO11s neural network detecting 17 domestic and fire hazards simultaneously (knives, scissors, lighters, candles, open flames, smoke, and tools).
2. **Infant vs. Adult Disambiguation:** Spatial anchoring and biometric exclusion ensure parents or adults entering the room are treated as attending caregivers without overriding infant telemetry.
3. **Multi-Angle Caregiver Verification:** Metric learning face embeddings (`Inception-ResNet-V1`) with multi-angle reference pooling (`known_faces/`) to verify parents and flag unrecognized strangers.
4. **Suffocation & SIDS Monitoring:** Face keypoint confidence tracking relative to torso posture; alerts if an infant's face is obstructed by a blanket or turned prone into the mattress for $\ge 3.5\text{s}$.
5. **Crib Rail Impact & Hitting:** Kinematic velocity vectoring ($\vec{v} = \frac{\Delta \vec{x}}{\Delta t}$) monitoring rapid head/limb acceleration toward perimeter rails followed by sudden impact deceleration.
6. **Acoustic Infant Cry Detection:** Evaluates fundamental infant vocal frequencies ($320\text{--}680\text{ Hz}$) and harmonic resonance with an exponential moving average (EMA) noise floor to reject background speech.
7. **Instant Snapshot Alerts:** Asynchronous background worker pushes real-time alerts with annotated video frames to Telegram in $< 1.2\text{s}$.

---

## Model Benchmarks & Metrics

The unified hazard detector was trained on **26,467 multi-source indoor images** across **17 unified classes** for 50 epochs on dual NVIDIA Tesla T4 GPUs with Automatic Mixed Precision (AMP).

### Overall Performance

| Metric | Score | Note |
| :--- | :--- | :--- |
| **mAP@50** | **86.61%** | Comprehensive multi-class detection |
| **mAP@50-95** | **64.70%** | Strict IoU spatial boundary accuracy |
| **Mean Precision (P)** | **86.21%** | Low false positive rate |
| **Mean Recall (R)** | **82.36%** | High sensitivity for safety compliance |
| **Frame Latency** | **9.91 ms** | **100.9 FPS** throughput on Tesla T4 |

### Class-by-Class Benchmark Highlights

| Category | Class | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cutting Hazards** | `knife` | 313 | 95.4% | 93.0% | **95.9%** | 76.5% |
| | `scissors` | 927 | 89.7% | 88.7% | **93.1%** | 74.4% |
| **Fire & Flame** | `candle` | 41 | 85.7% | 95.1% | **90.7%** | 59.5% |
| | `lighter` | 111 | 92.6% | 91.0% | **96.3%** | 57.7% |
| | `small-fire` | 450 | 90.4% | 84.9% | **90.6%** | 40.2% |
| | `big-fire` | 185 | 83.7% | 89.0% | **89.0%** | 46.8% |
| **Smoldering** | `smoke` | 1,068 | 91.6% | 82.7% | **91.9%** | 57.0% |
| **False-Alarm Rejection** | `fake-fire` | 140 | 76.2% | 77.8% | **77.5%** | 39.0% |
| **Heavy Tools** | `hammer` | 497 | 84.8% | 79.6% | **88.7%** | 75.6% |
| | `gasoline-can` | 51 | 91.2% | 92.2% | **96.3%** | 88.6% |

### Evaluation Artifacts

<p align="center">
  <img src="assets/confusion_matrix.png" width="48%" alt="Confusion Matrix" />
  <img src="assets/results.png" width="48%" alt="Training Metrics Curves" />
</p>

---

## Directory Layout

```text

CribSafe-AI/
├── assets/                            # Benchmark plots, evaluation charts & architecture diagrams
├── configs/
│   └── config.yaml                    # Central runtime hyperparameters, model paths & spatial ROI coordinates
│
├── known-faces/                       # Enrolled caregiver portraits for biometric facial recognition (ignored by git)
├── notebooks/                         # Colab/Kaggle training workflows, dataset mergers & fine-tuning pipelines
├── test-videos/                       # Pre-recorded video footage for local scenario testing (ignored by git)
├── models/                            # Deep learning checkpoints (excluded from git, downloaded separately)
│   ├── yolo11s-pose.pt                # 17-keypoint infant pose estimation backbone
│   └── yolo11s_unified_hazards_v2.pt  # Fine-tuned 17-class unified hazard perception model
│
├── src/                               # Modular application source code
│   ├── __init__.py                    # Python package initializer
│   ├── audio_monitor.py               # Non-blocking FFT spectral analysis & cadence-based infant cry detector
│   ├── camera.py                      # Non-blocking threaded OpenCV video capture engine
│   ├── config.py                      # Strict Pydantic/dataclass configuration loader with .env support
│   ├── detector.py                    # Dual-engine YOLO11s inference wrapper (Pose + Unified Hazards)
│   ├── face_engine.py                 # Asynchronous Inception-ResNet facial embedding & caregiver verification
│   ├── impact_detector.py             # Kinematic velocity vectoring & cradle rail impact collision engine
│   ├── notifier.py                    # Asynchronous multipart HTTP alert dispatcher with photo snapshots
│   ├── state_machine.py               # Hierarchical priority state machine with temporal debouncing
│   ├── suffocation_detector.py        # Facial occlusion, blanket coverage & prone sleep monitor
│   └── tracker_zones.py               # 2D Point-in-Polygon geofencing & scale-adaptive hazard proximity
│
├── calibrate_crib.py                  # 4-click interactive GUI tool to define crib safe boundary polygon
├── main.py                            # Primary execution pipeline orchestrator & real-time telemetry HUD
├── pyproject.toml                     # Native uv package manifest, build system & CUDA index definitions
├── .env.example                       # Secret configuration template for Telegram Bot API credentials
└── .gitignore                         # Git tracking exclusion rules (weights, caches, secrets, media)

```
---

## Getting Started

### 1. Prerequisites

Python 3.11+
NVIDIA GPU (RTX 3050 or higher recommended)
uv package manager installed

### 2. Installation

```text
# Clone the repository
git clone https://github.com/YOUR_USERNAME/CribSafe-AI.git
cd CribSafe-AI

# Synchronize virtual environment with CUDA acceleration
uv sync
```

### 3. Configuration & Secrets

Copy the environment template and insert your Telegram Bot credentials:

```text
cp .env.example .env
```
Edit .env:

```text
TELEGRAM_BOT_TOKEN="your_bot_token_from_botfather"
TELEGRAM_CHAT_ID="your_user_id"
TELEGRAM_ENABLED=true
```

### 4. Enroll Caregivers

Drop 2–4 clear photos of attending parents taken from different angles into known_faces/:
known_faces/parent_front.jpg
known_faces/parent_angle.jpg

### 5. Calibrate Crib Safe Zone

Run the 4-click interactive calibrator to define the cradle boundary:

```text
uv run python calibrate_crib.py
```
* Left-click the 4 corners of the crib (Top-Left →→ Top-Right →→ Bottom-Right →→ Bottom-Left).
* Press s to save directly to configs/config.yaml.

### 6. Run the Pipeline

```text
uv run python main.py
```
* Press q to terminate the pipeline safely.

---
## 📜 License
Distributed under the MIT License. See _[LICENSE](https://github.com/rahul-venu/CribSafe-AI/blob/main/LICENSE)_ for details.
