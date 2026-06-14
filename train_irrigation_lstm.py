"""
train_irrigation_lstm.py
════════════════════════
1. Fetches real weather data from NASA POWER API.
2. Trains a PyTorch LSTM model.
3. Saves model & data scaler for the Dashboard.
"""

import os, requests, json
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ── CONFIG ─────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
DATA_DIR    = BASE_DIR / 'data' / 'irrigation'
MODEL_PATH  = BASE_DIR / 'models' / 'irrigation_lstm.pth'
SCALER_PATH = BASE_DIR / 'models' / 'irrigation_scaler.pth'
DATA_DIR.mkdir(parents=True, exist_ok=True)
BASE_DIR.joinpath('models').mkdir(exist_ok=True)

LAT, LON    = 28.6139, 77.2090  # Default: New Delhi (Change as needed)
START_DATE  = '20190101'
END_DATE    = '20231231'
SEQ_LEN     = 30  # Look back 30 days
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── 1. GET DATA ────────────────────────────────────────────────
def fetch_weather_data():
    cache_file = DATA_DIR / 'weather_data.csv'
    if cache_file.exists():
        print("📊 Loading weather data from cache...")
        return pd.read_csv(cache_file)
    
    print("🛰️ Fetching 5 years of weather data from NASA POWER API...")
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        'parameters': 'T2M,RH2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN',
        'community': 'AG', 'longitude': LON, 'latitude': LAT,
        'start': START_DATE, 'end': END_DATE, 'format': 'JSON'
    }
    r = requests.get(url, params=params)
    data = r.json()['properties']['parameter']
    
    df = pd.DataFrame(data)
    df.columns = ['Temp', 'Humidity', 'Rain', 'Sunlight']
    
    # Calculate a mock 'Irrigation Need' target (ET0 proxy)
    # Target = (Temp * 0.5 + Sunlight * 0.2) - Rain
    df['WaterNeed'] = (df['Temp'] * 0.15 + df['Sunlight'] * 0.05 - df['Rain']).clip(lower=0)
    
    df.to_csv(cache_file, index=False)
    return df

# ── 2. PREPROCESS ──────────────────────────────────────────────
class IrrigationDataset(Dataset):
    def __init__(self, data, seq_len):
        self.X, self.y = [], []
        for i in range(len(data) - seq_len):
            self.X.append(data[i:i+seq_len, :-1])
            self.y.append(data[i+seq_len, -1])
        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.y = torch.tensor(np.array(self.y), dtype=torch.float32).view(-1, 1)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

# ── 3. LSTM MODEL ──────────────────────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, input_sz, hidden_sz=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_sz, hidden_sz, layers, batch_first=True, dropout=0.2)
        self.fc   = nn.Linear(hidden_sz, 1)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ── 4. MAIN TRAINING ───────────────────────────────────────────
def train():
    df = fetch_weather_data()
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df)
    
    # Save the scaler (Very important for use in the website)
    import joblib
    joblib.dump(scaler, SCALER_PATH)

    dataset = IrrigationDataset(scaled_data, SEQ_LEN)
    loader  = DataLoader(dataset, batch_size=32, shuffle=True)

    model = LSTMModel(input_sz=4).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"🚀 Training LSTM on {DEVICE}...")
    for epoch in range(50):
        total_loss = 0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/50 | Loss: {total_loss/len(loader):.6f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"✅ Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
