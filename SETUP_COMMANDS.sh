## ══════════════════════════════════════════════════════════════
## AFTER installing Miniconda, run these commands ONE BY ONE
## in a NEW PowerShell / Anaconda Prompt window
## ══════════════════════════════════════════════════════════════

## 1. Create a conda environment with Python 3.11
conda create -n smartfarm python=3.11 -y

## 2. Activate it
conda activate smartfarm

## 3. Install PyTorch (with CUDA if you have a GPU, else cpu-only)
##    CPU only (works on any machine):
pip install torch torchvision torchaudio

##    OR with CUDA 12.1 (if you have an NVIDIA GPU):
## pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

## 4. Install TensorFlow
pip install tensorflow

## 5. Install the rest
pip install ultralytics transformers openai-whisper flask opencv-python matplotlib seaborn scikit-learn pandas numpy gTTS requests tqdm Pillow

## 6. Install Jupyter
pip install jupyter notebook ipykernel
python -m ipykernel install --user --name smartfarm --display-name "SmartFarm (Python 3.11)"

## 7. Verify everything
python -c "import tensorflow as tf; import torch; print('TF:', tf.__version__, '| PyTorch:', torch.__version__)"

## ══════════════════════════════════════════════════════════════
## To open the notebooks:
## ══════════════════════════════════════════════════════════════
cd C:\Users\simra\OneDrive\Desktop\DL\smart_farm_ai\notebooks
jupyter notebook

## ══════════════════════════════════════════════════════════════
## To train from terminal:
## ══════════════════════════════════════════════════════════════
cd C:\Users\simra\OneDrive\Desktop\DL\smart_farm_ai
python train_plant_disease.py

## ══════════════════════════════════════════════════════════════
## EVERY TIME you open a new terminal, activate the env first:
## ══════════════════════════════════════════════════════════════
conda activate smartfarm
