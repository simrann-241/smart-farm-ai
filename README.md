# 🌾 Smart Farm AI

An end-to-end AI-powered precision agriculture system with four integrated modules:

| Module | Tech | Task |
|--------|------|------|
| 🍃 Plant Disease Detection | CNN / MobileNetV2 + TensorFlow | Multi-class classification on PlantVillage |
| 🐛 Pest Detection | YOLOv8 + PyTorch | Real-time object detection on IP102 |
| 💧 Irrigation Forecasting | LSTM + PyTorch | Time-series regression via NASA POWER API |
| 🎙️ Voice Assistant | Whisper + DistilBERT + gTTS | Speech Q&A interface for farmers |

---

## 📁 Project Structure

```
smart_farm_ai/
├── data/
│   ├── plant_disease/      ← PlantVillage dataset (download from Kaggle)
│   ├── pest_detection/     ← IP102 dataset (download from Kaggle)
│   └── irrigation/         ← Auto-fetched via NASA POWER API
├── models/
│   ├── plant_disease_model.h5
│   ├── pest_yolo/
│   └── irrigation_lstm.pth
├── notebooks/
│   ├── 01_plant_disease.ipynb
│   ├── 02_pest_detection.ipynb
│   ├── 03_irrigation_lstm.ipynb
│   └── 04_voice_assistant.ipynb
├── app/
│   ├── app.py              ← Flask dashboard
│   └── templates/
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download datasets
#    PlantVillage  → https://www.kaggle.com/datasets/emmarex/plantdisease
#    IP102         → https://www.kaggle.com/datasets/rtlmhjbn/ip02-dataset

# 3. Run notebooks in order (01 → 04)

# 4. Launch the Flask dashboard
cd app
python app.py
```

---

## 📊 Datasets

| Dataset | Source | Notes |
|---------|--------|-------|
| PlantVillage | [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) | 38 classes, ~87k images |
| IP102 | [Kaggle](https://www.kaggle.com/datasets/rtlmhjbn/ip02-dataset) | 102 pest classes |
| Irrigation | NASA POWER API | Free weather + solar data |

---

## 📌 Roadmap

- [x] Step 1 — Project Setup
- [ ] Step 2 — Plant Disease Detection (CNN)
- [ ] Step 3 — Pest Detection (YOLOv8)
- [ ] Step 4 — Irrigation LSTM
- [ ] Step 5 — Voice Assistant
- [ ] Step 6 — Flask Dashboard
- [ ] Step 7 — Integration & Demo
