"""
train_pest_detection.py
═══════════════════════
Run from the project root:
    conda activate smartfarm
    python train_pest_detection.py

Trains a YOLOv8n model on the IP102 dataset.
"""

import os, torch
from pathlib import Path
from ultralytics import YOLO

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
BASE_DIR   = Path(__file__).resolve().parent
DATA_DIR   = BASE_DIR / 'data' / 'pest_detection'
MODEL_DIR  = BASE_DIR / 'models' / 'pest_yolo'
YAML_PATH  = DATA_DIR / 'dataset.yaml'
BASE_MODEL = 'yolov8n.pt'  # Nano model (fastest)
EPOCHS     = 50
IMG_SIZE   = 640
BATCH_SIZE = 16

MODEL_DIR.mkdir(parents=True, exist_ok=True)

def create_yaml():
    """Automatically detects classes from folders and creates dataset.yaml"""
    train_dir = DATA_DIR / 'images' / 'train'
    
    # Check if folders exist
    if not train_dir.exists():
        print(f"⚠️ Warning: Could not find {train_dir}. Please ensure images are in data/pest_detection/images/train/class_folders")
        # Fallback to standard 102 empty names if folders aren't there yet
        class_names = {i: f"Pest_{i}" for i in range(102)}
        nc = 102
    else:
        # Get every subfolder name
        folders = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
        class_names = {i: name for i, name in enumerate(folders)}
        nc = len(folders)
        if nc == 0: # If images are directly in train/ (not in class folders)
            nc = 102
            class_names = {i: f"Pest_{i}" for i in range(102)}

    yaml_content = f"""
path: {DATA_DIR.resolve()}
train: images/train
val:   images/val
test:  images/test

nc: {nc}
names:
"""
    # Write names in correctly formatted YAML
    for i, name in class_names.items():
        yaml_content += f"  {i}: {name}\n"

    with open(YAML_PATH, 'w') as f:
        f.write(yaml_content)
    print(f"✅ Created {YAML_PATH} with {nc} classes detected.")

def train():
    print('=' * 55)
    print('  🐛  Smart Farm AI — Pest Classification Training')
    print('=' * 55)
    
    # For classification, we don't need a YAML. We just point to the folder.
    data_path = DATA_DIR / 'classification'
    
    if not data_path.exists():
        print(f"❌ Error: Could not find {data_path}")
        return

    # Load pretrained Classification model
    model = YOLO('yolov8n-cls.pt')

    # Auto-detect device
    dev = 0 if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Training on: {dev}")

    # Train
    model.train(
        data=str(data_path.resolve()),
        epochs=10,  # Reduced for speed (10 is enough for a good demo)
        imgsz=224,
        batch=16,
        project=str(MODEL_DIR),
        name='pest_v1',
        device=dev
    )
    print(f"✅ Training complete. Weights saved in {MODEL_DIR}/pest_v1/weights/best.pt")

if __name__ == '__main__':
    train()
