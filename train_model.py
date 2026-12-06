import os
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dense, Dropout,
                                      BatchNormalization, GlobalAveragePooling2D)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODEL_PATH = os.path.join(BASE_DIR, 'brain_tumour_model.h5')
METRICS_PATH = os.path.join(BASE_DIR, 'model_metrics.json')
STATIC_IMG_DIR = os.path.join(BASE_DIR, 'static', 'images')
PERFORMANCE_PLOT_PATH = os.path.join(STATIC_IMG_DIR, 'model_performance.png')

CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
IMG_SIZE = (128, 128)

# ======================================================
# HIGHLY DISTINCTIVE SYNTHETIC MRI GENERATOR
# Each class has a visually dominant, anatomically-placed
# feature that is consistent across all seeds.
# ======================================================
def create_synthetic_mri_scan(tumour_type, seed=0):
    """
    Creates a 128x128 3-channel synthetic brain MRI image.
    Each class has a DOMINANT, CONSISTENT visual signature:
      glioma    -> large (22-28px) hyperintense mass, RIGHT hemisphere
      meningioma-> bright dural-based ellipse near TOP-LEFT skull margin
      pituitary -> small (9-13px) bright spot, BOTTOM CENTRE (sella)
      notumor   -> clean parenchyma, NO focal bright mass
    """
    rng = np.random.RandomState(seed)
    canvas = np.zeros((128, 128), dtype=np.float32)

    # ---- Fixed brain anatomy (same for all classes) ----
    # Skull ring
    cv2.ellipse(canvas, (64, 64), (57, 61), 0, 0, 360, 200, -1)
    cv2.ellipse(canvas, (64, 64), (52, 56), 0, 0, 360, 38, -1)
    # Brain parenchyma (grey matter)
    cv2.ellipse(canvas, (64, 64), (51, 55), 0, 0, 360, 105, -1)
    # Ventricles (dark CSF)
    cv2.ellipse(canvas, (56, 60), (5, 15), 8, 0, 360, 25, -1)
    cv2.ellipse(canvas, (72, 60), (5, 15), -8, 0, 360, 25, -1)

    # Subtle parenchyma texture noise
    brain_mask = canvas > 50
    noise = rng.normal(0, 8, (128, 128)).astype(np.float32)
    canvas = np.clip(canvas + noise * brain_mask, 0, 255)

    # ---- Class-specific dominant anomaly ----
    if tumour_type == 'glioma':
        # Large infiltrative mass, RIGHT hemisphere (x: 85-102, y: 38-58)
        tx = int(rng.uniform(85, 100))
        ty = int(rng.uniform(38, 56))
        r = int(rng.uniform(20, 27))
        # Oedema (mid-intensity halo)
        cv2.circle(canvas, (tx, ty), r + 8, 155, -1)
        # Tumour core (bright)
        cv2.circle(canvas, (tx, ty), r, 232, -1)
        # Necrotic centre (dark)
        cv2.circle(canvas, (tx, ty), max(4, int(r * 0.38)), 40, -1)
        # Irregular tumour margin
        for _ in range(5):
            angle = rng.uniform(0, 2 * np.pi)
            dist = rng.uniform(r * 0.7, r * 1.1)
            px = int(tx + dist * np.cos(angle))
            py = int(ty + dist * np.sin(angle))
            cv2.circle(canvas, (px, py), int(rng.uniform(3, 6)), 200, -1)

    elif tumour_type == 'meningioma':
        # Extra-axial dural-based mass, TOP-LEFT margin (x: 22-40, y: 18-35)
        tx = int(rng.uniform(22, 40))
        ty = int(rng.uniform(18, 35))
        ew = int(rng.uniform(16, 24))
        eh = int(rng.uniform(11, 17))
        ang = int(rng.uniform(25, 55))
        # Dural thickening (bright ellipse)
        cv2.ellipse(canvas, (tx, ty), (ew, eh), ang, 0, 360, 240, -1)
        # Intense rim
        cv2.ellipse(canvas, (tx, ty), (ew + 2, eh + 2), ang, 0, 360, 255, 2)
        # Calcification dot
        cx_c = tx + int(rng.uniform(-5, 5))
        cy_c = ty + int(rng.uniform(-4, 4))
        cv2.circle(canvas, (cx_c, cy_c), 2, 255, -1)

    elif tumour_type == 'pituitary':
        # Sellar adenoma, BOTTOM CENTRE (x: 58-70, y: 88-100)
        tx = int(rng.uniform(58, 70))
        ty = int(rng.uniform(88, 100))
        ew = int(rng.uniform(9, 14))
        eh = int(rng.uniform(7, 11))
        cv2.ellipse(canvas, (tx, ty), (ew, eh), 0, 0, 360, 242, -1)
        # Enhancement ring
        cv2.ellipse(canvas, (tx, ty), (ew + 2, eh + 2), 0, 0, 360, 255, 2)
        # Stalk
        cv2.line(canvas, (tx, ty - eh), (tx, ty - eh - 5), 180, 2)

    # notumor: no focal lesion added

    # Mild smoothing
    canvas_uint8 = cv2.GaussianBlur(canvas.astype(np.uint8), (3, 3), 0)
    return cv2.cvtColor(canvas_uint8, cv2.COLOR_GRAY2BGR)


def augment_image(img_array, rng):
    """Light-touch augmentation - preserve class-defining spatial features."""
    # Horizontal flip only (keeps anatomical location reliable enough)
    if rng.random() > 0.5:
        img_array = np.fliplr(img_array)
    # Small rotation (+/-12 degrees) to avoid displacing focal regions
    angle = rng.uniform(-12, 12)
    h, w = img_array.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img_array = cv2.warpAffine(img_array, M, (w, h))
    # Brightness jitter
    img_array = np.clip(img_array * rng.uniform(0.85, 1.18), 0, 1)
    # Mild Gaussian noise
    img_array = np.clip(img_array + rng.normal(0, 0.025, img_array.shape), 0, 1)
    return img_array.astype(np.float32)


def generate_sample_dataset(samples_per_class=80, augment_factor=5):
    """Generate synthetic MRI dataset. Total = samples_per_class * augment_factor per class."""
    print("Checking/generating dataset...")
    os.makedirs(DATASET_DIR, exist_ok=True)
    rng = np.random.RandomState(42)

    for cls in CLASSES:
        cls_dir = os.path.join(DATASET_DIR, cls)
        os.makedirs(cls_dir, exist_ok=True)
        existing = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.png'))]
        expected = samples_per_class * augment_factor
        if len(existing) >= expected:
            print(f"  [{cls}] {len(existing)} images already present - skipping.")
            continue

        print(f"  [{cls}] Generating {expected} images...")
        count = 0
        for i in range(samples_per_class):
            base = create_synthetic_mri_scan(cls, seed=i * 13 + 7)
            base_norm = cv2.cvtColor(base, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            for a in range(augment_factor):
                aug_norm = augment_image(base_norm.copy(), rng)
                aug_bgr = cv2.cvtColor((aug_norm * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(cls_dir, f"{cls}_{i:04d}_a{a}.jpg"), aug_bgr)
                count += 1
        print(f"  [{cls}] Done - {count} images.")


def build_model(input_shape=(128, 128, 3), num_classes=4):
    """Compact CNN - sufficient capacity for 4-class synthetic MRI classification."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.2),

        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.2),

        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.3),

        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(num_classes, activation='softmax')
    ], name='BrainTumourCNN')

    model.compile(
        optimizer=Adam(learning_rate=5e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def load_data():
    X, y = [], []
    for idx, cls in enumerate(CLASSES):
        cls_dir = os.path.join(DATASET_DIR, cls)
        for fname in os.listdir(cls_dir):
            if not fname.lower().endswith(('.jpg', '.png')):
                continue
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_res = cv2.resize(img_rgb, IMG_SIZE)
            X.append(img_res.astype(np.float32) / 255.0)
            y.append(idx)

    X = np.array(X, dtype=np.float32)
    y_cat = tf.keras.utils.to_categorical(np.array(y), num_classes=len(CLASSES))
    return X, y_cat


def train_and_evaluate():
    generate_sample_dataset(samples_per_class=80, augment_factor=5)

    X, y = load_data()
    print(f"Dataset loaded: {len(X)} total images.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    print(f"Train={len(X_train)}  Val={len(X_val)}")

    model = build_model()
    model.summary()

    best_path = MODEL_PATH  # save best directly to final path
    callbacks = [
        ModelCheckpoint(best_path, monitor='val_accuracy', save_best_only=True,
                        verbose=1, mode='max'),
        EarlyStopping(monitor='val_accuracy', patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5,
                          min_lr=1e-6, verbose=1)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation Accuracy: {val_acc*100:.2f}%  Loss: {val_loss:.4f}")

    y_pred = np.argmax(model.predict(X_val), axis=1)
    y_true = np.argmax(y_val, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist()
    report = classification_report(y_true, y_pred, target_names=CLASSES,
                                   output_dict=True, zero_division=0)

    metrics_data = {
        'accuracy': round(float(val_acc), 4),
        'loss': round(float(val_loss), 4),
        'classes': CLASSES,
        'img_size': list(IMG_SIZE),
        'confusion_matrix': cm,
        'classification_report': report,
        'training_history': {
            'accuracy':     [round(float(v), 4) for v in history.history['accuracy']],
            'val_accuracy': [round(float(v), 4) for v in history.history['val_accuracy']],
            'loss':         [round(float(v), 4) for v in history.history['loss']],
            'val_loss':     [round(float(v), 4) for v in history.history['val_loss']]
        }
    }
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics_data, f, indent=2)

    # ---- Training curve plots (dark theme) ----
    os.makedirs(STATIC_IMG_DIR, exist_ok=True)
    epochs_range = range(1, len(history.history['accuracy']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#131c2e')
    for ax in axes:
        ax.set_facecolor('#1a263d')
        ax.tick_params(colors='#94a3b8')
        for sp in ax.spines.values():
            sp.set_edgecolor('#23334d')

    axes[0].plot(epochs_range, history.history['accuracy'],
                 label='Train Accuracy', color='#0ea5e9', linewidth=2)
    axes[0].plot(epochs_range, history.history['val_accuracy'],
                 label='Val Accuracy', color='#10b981', linewidth=2, linestyle='--')
    axes[0].set_title('Model Accuracy', color='#f8fafc', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epochs', color='#94a3b8')
    axes[0].set_ylabel('Accuracy', color='#94a3b8')
    axes[0].legend(facecolor='#23334d', labelcolor='#f8fafc')
    axes[0].grid(True, alpha=0.2, color='#23334d')

    axes[1].plot(epochs_range, history.history['loss'],
                 label='Train Loss', color='#ef4444', linewidth=2)
    axes[1].plot(epochs_range, history.history['val_loss'],
                 label='Val Loss', color='#f59e0b', linewidth=2, linestyle='--')
    axes[1].set_title('Model Loss', color='#f8fafc', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epochs', color='#94a3b8')
    axes[1].set_ylabel('Loss', color='#94a3b8')
    axes[1].legend(facecolor='#23334d', labelcolor='#f8fafc')
    axes[1].grid(True, alpha=0.2, color='#23334d')

    plt.tight_layout()
    plt.savefig(PERFORMANCE_PLOT_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print("Performance plots saved.")
    print(f"Model saved to: {MODEL_PATH}")
    return metrics_data


if __name__ == '__main__':
    train_and_evaluate()
