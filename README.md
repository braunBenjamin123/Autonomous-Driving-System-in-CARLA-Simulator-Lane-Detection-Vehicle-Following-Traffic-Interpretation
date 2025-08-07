# 🧠 Autonomous Driving System with CARLA Simulator

This project showcases an autonomous driving system developed using the [CARLA simulator](https://carla.org/). The goal is to simulate a self-driving vehicle that can follow a lead vehicle while detecting lane markings, traffic signs, and traffic lights in real time. The system also provides visual feedback in a custom UI window.

---

## 🚘 Project Goals

The main objective of this project is to build a system that is capable of:

- Following a leading vehicle autonomously in a virtual urban environment
- Recognizing and interpreting traffic signs and traffic lights
- Detecting lane markings using a deep learning model
- Simulating realistic vehicle behavior and movement
- Displaying detected objects and vehicle actions in a separate visualization window

---

## 🧩 Features

- ✅ **Scenario Setup** with autonomous and NPC vehicles in `Town01`
- ✅ **Vehicle Following** using a waypoint-based controller
- ✅ **Natural Vehicle Motion** using CARLA physics and smooth pathing
- ✅ **Traffic Sign Recognition** (Stop, Speed Limit, etc.)
- ✅ **Traffic Light Detection** and interpretation of signal states
- ✅ **Lane Marking Detection** using a pre-trained CNN (PyTorch / OpenVINO)
- ✅ **Custom Visualization** with overlays using Pygame and OpenCV

---

## 🛠 Technologies Used

| Technology | Purpose |
|------------|---------|
| **Python** | Main programming language |
| **CARLA** | Simulation environment |
| **PyTorch** / **OpenVINO** | Deep learning inference |
| **OpenCV** | Image processing |
| **Pygame** | Real-time display and UI |
| **NumPy** | Matrix operations and data handling |

---

## 📂 Project Structure


carla-autonomous-driving/
│
├── models/                  # Pre-trained models for lane detection
├── utils/                   # Helper functions and processing scripts
├── main.py                  # Main script with custom game loop
├── requirements.txt         # Required Python packages
├── README.md                # Project documentation
└── …                      # Additional modules and configs


---

## 🔍 How It Works

1. The CARLA server runs in synchronous mode.
2. An ego vehicle is spawned along with a lead vehicle in `Town01`.
3. RGB camera sensors capture front-view images.
4. A neural network processes the camera images for lane detection.
5. Traffic signs and lights are detected via rule-based logic or classifiers.
6. Vehicle movement is controlled based on the route and environmental feedback.
7. The full driving perception is visualized in a Pygame window.

---

## 🧠 Skills Demonstrated

- Autonomous vehicle behavior modeling
- Real-time deep learning inference
- Computer vision and sensor data processing
- Simulation and testing in virtual environments
- Visual debugging and UI implementation

---

## ▶️ Getting Started

### Prerequisites

- Python 3.8+
- [CARLA Simulator](https://carla.org/)
- NVIDIA GPU (for PyTorch models, optional)
- pip packages: see `requirements.txt`

### Installation

```bash
git clone https://github.com/braunBenjamin123/Autonomous-Driving-System-in-CARLA-Simulator-Lane-Detection-Vehicle-Following-Traffic-Interpretation.git
cd carla-autonomous-driving
pip install -r requirements.txt


This project is for educational and demonstration purposes.
Feel free to fork and expand on it!


Benjamin Braun
Wirtschaftsinformatik B.Sc. – Technische Hochschule Nürnberg

