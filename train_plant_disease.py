"""
train_plant_disease.py
══════════════════════
Run from the project root:
    python train_plant_disease.py

Trains a MobileNetV2 classifier on the PlantVillage dataset
and saves the model to models/plant_disease_model.h5
"""

import os, random, json, warnings, shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from sklearn.metrics import classification_report

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════
# CONFIG (Auto-detect paths)
# ═══════════════════════════════════════════════════════════════
SEED         = 42
BASE_DIR     = Path(__file__).resolve().parent
DATA_DIR     = BASE_DIR / 'data' / 'plant_disease' / 'PlantVillage'
if not DATA_DIR.exists():
    DATA_DIR = BASE_DIR / 'data' / 'plant_disease'

SPLIT_DIR    = BASE_DIR / 'data' / 'plant_disease_split'
MODEL_PATH   = BASE_DIR / 'models' / 'plant_disease_model.h5'
CLASS_PATH   = BASE_DIR / 'models' / 'plant_disease_classes.json'
HISTORY_PATH = BASE_DIR / 'models' / 'plant_disease_history.json'

IMG_SIZE    = (128, 128) # Turbo Resolution (3x Faster)
BATCH_SIZE  = 64          # Higher Parallelism
EPOCHS_HEAD = 5           # Faster Phase 1
EPOCHS_FINE = 10          # Faster Phase 2
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.10

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
Path('models').mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════
def split_dataset():
    """Create stratified train/val/test folder structure."""
    classes = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
    print(f'[Split]  {len(classes)} classes found.')

    if SPLIT_DIR.exists():
        print('[Split]  Already exists — skipping.')
        return classes

    for split in ['train', 'val', 'test']:
        for cls in classes:
            (SPLIT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in classes:
        imgs = list((DATA_DIR / cls).glob('*.*'))
        random.shuffle(imgs)
        n = len(imgs)
        n_test = int(n * TEST_SPLIT)
        n_val  = int(n * VAL_SPLIT)
        for i, img in enumerate(imgs):
            if   i < n_test          : dest = SPLIT_DIR / 'test'  / cls
            elif i < n_test + n_val  : dest = SPLIT_DIR / 'val'   / cls
            else                     : dest = SPLIT_DIR / 'train' / cls
            shutil.copy(img, dest / img.name)

    print('[Split]  Done.')
    return classes


def build_generators():
    """Build train / val / test ImageDataGenerators."""
    aug = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.25,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )
    plain = ImageDataGenerator(rescale=1./255)

    kw = dict(target_size=IMG_SIZE, batch_size=BATCH_SIZE,
              class_mode='categorical')

    train = aug.flow_from_directory(SPLIT_DIR/'train', seed=SEED, **kw)
    val   = plain.flow_from_directory(SPLIT_DIR/'val', shuffle=False, **kw)
    test  = plain.flow_from_directory(SPLIT_DIR/'test', shuffle=False, **kw)

    num_classes  = len(train.class_indices)
    class_names = {str(v): k for k, v in train.class_indices.items()}
    with open(CLASS_PATH, 'w') as f:
        json.dump(class_names, f, indent=2)

    print(f'[Data]   {num_classes} classes | '
          f'train={train.samples:,}  val={val.samples:,}  test={test.samples:,}')
    return train, val, test, num_classes


def build_model(num_classes):
    """MobileNetV2 + custom head."""
    base = MobileNetV2(input_shape=(*IMG_SIZE, 3),
                       include_top=False, weights='imagenet')
    base.trainable = False

    inp = keras.Input(shape=(*IMG_SIZE, 3))
    x   = base(inp, training=False)
    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.4)(x)
    x   = layers.Dense(512, activation='relu',
                       kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(256, activation='relu',
                       kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x   = layers.Dropout(0.2)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inp, out), base


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    print('=' * 55)
    print('  🍃  Smart Farm AI — Plant Disease Training')
    print(f'  GPU: {tf.config.list_physical_devices("GPU")}')
    print('=' * 55)

    split_dataset()
    train_gen, val_gen, test_gen, num_classes = build_generators()
    model, base_model = build_model(num_classes)

    cb_common = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.4,
                          patience=3, min_lr=1e-7, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=6,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(MODEL_PATH), save_best_only=True,
                        monitor='val_accuracy', verbose=1),
    ]

    # ── Phase 1: frozen base ────────────────────────────────
    print('\n[Phase 1]  Training classification head…')
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    h1 = model.fit(train_gen, validation_data=val_gen,
                   epochs=EPOCHS_HEAD, callbacks=cb_common)

    # ── Phase 2: fine-tune top 40 layers ───────────────────
    print('\n[Phase 2]  Fine-tuning top 40 layers…')
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(5e-6),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    h2 = model.fit(train_gen, validation_data=val_gen,
                   epochs=EPOCHS_FINE, callbacks=cb_common)

    # ── Save history ────────────────────────────────────────
    history = {}
    for k in h1.history:
        history[k] = h1.history[k] + h2.history[k]
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history, f)

    # ── Test evaluation ─────────────────────────────────────
    model = keras.models.load_model(str(MODEL_PATH))
    print('\n[Eval]  Test set:')
    model.evaluate(test_gen, verbose=1)

    test_gen.reset()
    preds  = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    names  = [v for _, v in
              sorted(train_gen.class_indices.items(), key=lambda x: x[1])]
    print(classification_report(test_gen.classes, y_pred,
                                 target_names=names, digits=3))
    print(f'\n✅ Model saved → {MODEL_PATH}')


if __name__ == '__main__':
    main()
