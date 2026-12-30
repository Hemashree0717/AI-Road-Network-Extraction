from pathlib import Path
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# DATASET PATHS
SAT_DIR = Path(r"D:\dataset\dataset\images")
NON_SAT_DIR = Path(r"D:\dataset\non_satellite")

# MODEL SAVE PATH
BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "satellite_classifier.keras"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

# FIND IMAGES
extensions = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}

def find_images(folder):
    return [
        str(p) for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

sat_images = find_images(SAT_DIR)
non_sat_images = find_images(NON_SAT_DIR)

print("Satellite images:", len(sat_images))
print("Non-satellite images:", len(non_sat_images))

if not sat_images or not non_sat_images:
    raise RuntimeError("Images not found. Check dataset paths.")

# BALANCE BOTH CLASSES
random.seed(42)

count = min(len(sat_images), len(non_sat_images))

sat_images = random.sample(sat_images, count)
non_sat_images = random.sample(non_sat_images, count)

# 0 = NON-SATELLITE
# 1 = SATELLITE

data = (
    [(p, 1.0) for p in sat_images] +
    [(p, 0.0) for p in non_sat_images]
)

random.shuffle(data)

paths = [p for p, label in data]
labels = [label for p, label in data]

# SPLIT DATA
split = int(len(paths) * 0.8)

train_paths = paths[:split]
train_labels = labels[:split]

val_paths = paths[split:]
val_labels = labels[split:]

# READ IMAGE
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)
    return image, label

def make_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        ds = ds.shuffle(256)

    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(
    train_paths, train_labels, True
)

val_ds = make_dataset(
    val_paths, val_labels
)

# BUILD CLASSIFIER
model = tf.keras.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Rescaling(1.0 / 255),

    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.25),

    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),

    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# TRAIN
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# SAVE MODEL
model.save(MODEL_PATH)

print("================================")
print("Classifier saved successfully!")
print("Saved at:", MODEL_PATH)
print("================================")