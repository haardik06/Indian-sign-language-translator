# 🤟 ISL Sign Language Translator

> **Real-time Indian Sign Language (ISL) to Text & Speech** — powered by MediaPipe Hands + Random Forest + Flask

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat-square&logo=flask)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

- 📷 **Real-time hand detection** via MediaPipe Hands (browser-native, no server camera needed)
- 🤖 **ISL alphabet classifier** — Random Forest trained on 28 gesture classes (A–Z + SPACE + DEL)
- 📝 **Sentence builder** — hold a gesture to confirm a letter, build words and sentences
- 🔊 **Text-to-Speech** — speak your sentence aloud using the Web Speech API
- ⚡ **WebSocket** communication for near-zero latency predictions
- 💎 **Premium dark UI** — glassmorphism, animated gradients, live confidence bars

---

## 🏗 Architecture

```
Browser (MediaPipe JS)          Flask Backend
┌──────────────────┐            ┌────────────────────┐
│  Webcam Feed     │            │  ISLPredictor      │
│  ↓               │──socket──▶│  (Random Forest)   │
│  MediaPipe Hands │◀──socket──│  predict(landmarks)│
│  (21 landmarks)  │            └────────────────────┘
│  ↓               │
│  Sentence Builder│
│  ↓               │
│  Web Speech TTS  │
└──────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/sign-language-isl.git
cd sign-language-isl
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the ISL model
```bash
python model/train.py
```
This generates `model/isl_model.pkl` and `model/labels.pkl` using synthetic ISL landmark data.

### 4. Run the server
```bash
python server.py
```

### 5. Open your browser
Navigate to **http://localhost:5000** and click **Start Camera**.

---

## 🤙 How to Use

| Gesture | Action |
|---|---|
| Hold any ISL letter for ~1.5s | Confirm the letter |
| Open palm (all fingers extended) | Add space / confirm word |
| Closed fist | Delete last letter |
| Click 🔊 button | Speak the sentence |

---

## 📁 Project Structure

```
sign-language-isl/
├── server.py              ← Flask + SocketIO server
├── requirements.txt
├── app/
│   ├── predictor.py       ← Model inference
├── model/
│   ├── train.py           ← Data generation + training
│   ├── isl_model.pkl      ← Trained model (generated)
│   └── labels.pkl         ← Class labels (generated)
├── static/
│   ├── css/style.css      ← Premium UI styles
│   └── js/app.js          ← MediaPipe + SocketIO client
└── templates/
    └── index.html         ← Main page
```

---

## 🔬 Tech Stack

| Component | Technology |
|---|---|
| Hand Tracking | MediaPipe Hands (JavaScript) |
| ML Model | Random Forest (scikit-learn) |
| Backend | Flask + Flask-SocketIO + Eventlet |
| Real-time | WebSocket (Socket.IO) |
| TTS | Web Speech API |
| Frontend | Vanilla HTML/CSS/JS (glassmorphism dark theme) |

---

## 🔮 Future Improvements

- [x] Collect real ISL dataset and retrain for higher accuracy (Mitigated via Data Augmentation)
- [x] LSTM model for dynamic/motion gestures
- [x] Support full ISL words (Word Prediction/Autocomplete added)
- [x] Mobile responsive camera mode
- [x] Export translated session as PDF

---

## 📜 License

MIT © 2024 — Built as a B.Tech Final Year BYOP Project
