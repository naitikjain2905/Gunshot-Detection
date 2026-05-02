# 🎯 Gunshot Detection & Direction-of-Arrival System

> **Microphone Array Based Direction of Arrival for Gunshot Detection**  
> Minor Project — BTCS607N | Group C-G7 | B.Tech (AI-IBM, IT-C)  
> Shri Vaishnav Institute of Information Technology, SVVV Indore

---

## 📌 Overview

A real-time desktop application that **simulates** a 6-microphone circular array, detects gunshot events using acoustic signal processing, and estimates the **Direction of Arrival (DOA)** of the sound source using the **GCC-PHAT** (Generalised Cross-Correlation with Phase Transform) algorithm.

The system runs fully **offline** — no internet, no server, no database required. Everything runs in a single Python process.

---

## 🗂️ Project Structure

```
Gunshot_Detection/
│
├── main.py          # Entry point — CLI / GUI launcher
├── gui.py           # CustomTkinter dashboard UI (dark theme)
├── simulator.py     # Synthetic gunshot signal generator (6-mic circular array)
├── processor.py     # Bandpass filter + Short-Time Energy gunshot detector
├── doa.py           # GCC-PHAT TDOA estimator + SRP-style DOA estimator
│
├── requirements.txt # Python dependencies
└── README.md        # This file
```

---

## 🧠 How It Works

```
Simulated Gunshot Signal
        │
        ▼
CircularMicArray  ──►  6 per-mic signals with propagation delays + AWGN
        │
        ▼
BandpassFilter    ──►  Isolates gunshot frequency band (2–8 kHz, 6th-order Butterworth)
        │
        ▼
GunShotDetector   ──►  Short-Time Energy (STE) threshold check → detected / not detected
        │
        ▼
GCCPhat           ──►  Estimates TDOA for all 15 unique mic pairs
        │
        ▼
DOAEstimator      ──►  SRP scoring over 360 candidate angles → best angle + sector label
        │
        ▼
Dashboard         ──►  Live polar compass, waveforms, TDOA bar chart, SRP spectrum
```

### Key Algorithms

| Algorithm | Location | Purpose |
|-----------|----------|---------|
| Circular Mic Array geometry | `simulator.py` | Computes propagation delays for 6 mics on a 15 cm radius circle |
| Synthetic gunshot generation | `simulator.py` | Exponential-decay envelope + tonal harmonics (2.5 / 3.5 / 5 kHz) + AWGN |
| Butterworth Bandpass Filter | `processor.py` | Zero-phase 6th-order BPF: 2,000–8,000 Hz |
| Short-Time Energy Detector | `processor.py` | Sliding-window energy — triggers at 25% of peak energy |
| GCC-PHAT | `doa.py` | PHAT-weighted cross-spectrum, IFFT, peak detection per mic pair |
| SRP-PHAT Scoring | `doa.py` | Gaussian-scored 360-candidate angle grid using all 15 mic pairs |

---

## 🖥️ System Requirements

| Requirement | Version |
|-------------|---------|
| Python | 3.10 or higher |
| Operating System | Windows 10/11 or Ubuntu 22.04 LTS |
| Display | 1280 × 800 minimum (GUI is fixed layout) |
| Network | None (fully offline) |

---

## 📦 Installation

### 1. Clone the repository

```bash
git clone https://github.com/naitikjain2905/Gunshot-Detection.git
cd Gunshot_Detection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### Launch the GUI dashboard

```bash
python main.py
```

### Launch GUI with a preset source angle

```bash
python main.py --angle 90
```

### Run CLI batch tests (no GUI required)

```bash
python main.py --cli
```

The CLI mode tests **16 angles × 2 SNR levels** and prints a table of true angle, estimated angle, angular error, sector label, and detection status.

---

## 🎛️ GUI Features

| Feature | Description |
|---------|-------------|
| **Angle Slider** | Set source direction from 0° to 359° |
| **SNR Slider** | Set Signal-to-Noise Ratio from 5 dB to 40 dB |
| **RUN Button** | Triggers full simulation → processing → DOA pipeline in background thread |
| **Polar Compass** | Live animated compass showing estimated DOA bearing |
| **Waveform Plots** | All 6 microphone signals displayed with mic-specific colours |
| **SRP Spectrum** | Score vs angle plot — shows DOA estimation confidence landscape |
| **TDOA Bar Chart** | Measured vs expected TDOA for all 15 mic pairs |
| **Stat Cards** | Estimated angle, sector label, error, confidence, detection status |
| **Batch CLI Button** | Runs all test angles from within the GUI |
| **STOP / EXIT** | Clean shutdown of background thread and application |

---

## 🔬 Technical Specifications

### Microphone Array

| Parameter | Value |
|-----------|-------|
| Array topology | Circular (6 mics, uniform angular spacing 60°) |
| Array radius | 15 cm |
| Mic positions | `(R·cos(60°·k), R·sin(60°·k))` for k = 0..5 |
| DOA range | 0° – 360° (full azimuth) |
| Speed of sound | 343 m/s |
| Max TDOA | ≈ 0.875 ms |

### Signal Parameters

| Parameter | Value |
|-----------|-------|
| Sample rate | 44,100 Hz |
| Simulation window | 50 ms (2,205 samples) |
| Gunshot attack time | 1 ms |
| Gunshot decay time | 15 ms |
| Tonal harmonics | 2,500 Hz + 3,500 Hz + 5,000 Hz |
| Default SNR | 25 dB |

### Filter & Detection

| Parameter | Value |
|-----------|-------|
| Filter type | Butterworth bandpass (zero-phase) |
| Filter order | 6th order |
| Passband | 2,000 – 8,000 Hz |
| STE window | 2 ms |
| Detection threshold | 25% of normalised peak energy |

### DOA Estimation

| Parameter | Value |
|-----------|-------|
| Method | GCC-PHAT + SRP candidate scoring |
| Mic pairs used | All 15 unique pairs from 6 mics |
| Candidate resolution | 1° step (360 candidates) |
| Scoring function | Gaussian penalty on TDOA mismatch |

---

## 📊 Accuracy

Based on batch CLI tests across 16 angles and 2 SNR levels (20 dB and 30 dB):

| Metric | Value |
|--------|-------|
| Mean absolute error | ~2–5° (varies by SNR) |
| Detection rate | ~100% for SNR ≥ 20 dB |
| Typical sector accuracy | Correct sector in >95% of runs |

---

## 📋 Dependencies

```
numpy
scipy
matplotlib
customtkinter
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 🗺️ Module Descriptions

### `simulator.py`
Generates a synthetic gunshot signal and creates per-microphone recordings with propagation delays and Additive White Gaussian Noise (AWGN). The `CircularMicArray` class computes exact time delays from the far-field source model for each microphone position.

### `processor.py`
Contains `BandpassFilter` (6th-order Butterworth, zero-phase via `sosfiltfilt`) and `GunShotDetector` (Short-Time Energy spike detection). `SignalProcessor` is the high-level wrapper that processes all 6 channels at once.

### `doa.py`
Contains `GCCPhat` (TDOA estimator for a mic pair) and `DOAEstimator` (SRP-style scoring over all 15 pairs and 360 candidate angles). Returns estimated angle, sector label, TDOA measurements, SRP score array, and expected TDOAs at the best angle.

### `gui.py`
Premium CustomTkinter dashboard with dark navy theme, Matplotlib-embedded plots, animated polar compass, and live stat cards. Runs the simulation pipeline in a background `threading.Thread` to keep the UI responsive.

### `main.py`
Argument parser entry point. Supports `--cli` (batch tests), `--angle` (preset angle), `--snr` (preset SNR). Falls back to CLI batch test if GUI cannot be launched.

---

## 🔮 Future Improvements

- [ ] Real microphone input via PyAudio (replace simulator with live audio capture)
- [ ] 3D DOA estimation (elevation + azimuth) using a planar array
- [ ] Machine learning classifier to reduce false positives (Random Forest / CNN)
- [ ] Sub-sample TDOA interpolation (parabolic peak fitting on GCC output)
- [ ] Export DOA results and waveforms to CSV / WAV files
- [ ] Web-based dashboard alternative (Plotly Dash / Streamlit)
- [ ] Multi-source detection (when two simultaneous shots occur)

---

## 👥 Team

| Name | Enrollment No. |
|------|---------------|
| Naitik Jain | 23100BTCSAII14299 |
| Vinay Rane | 23100BTCSAII14336 |
| Sanskar Rai | 23100BTCSAII14320 |
| Vedant Jain | 23100BTCSAII14334 |

**Guide:** Prof. Jayshree Pargee  
**Department:** Information Technology  
**Institution:** Shri Vaishnav Institute of Information Technology, SVVV Indore  
**Session:** Jan–June 2026

---

## 📄 License

This project is developed for academic purposes under the Minor Project (BTCS607N) curriculum at SVVV Indore. All rights reserved by the project team and institution.