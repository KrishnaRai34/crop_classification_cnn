# ======================================================
# Crop Classification using ResNet50 (2-stage training)
# Author: Krishna Nand Rai
# ======================================================
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import os
import numpy as np
import tensorflow as tf
import datetime, json
from PIL import Image
from tensorflow.keras import optimizers, callbacks
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tqdm import tqdm
import uuid
# ======================================================
# CONFIGURATION
# ======================================================
CONFIG = {
    "IMG_SIZE": (224, 224),
    "BATCH_SIZE": 32,
    "EPOCHS_STAGE1": 20,
    "EPOCHS_STAGE2": 40,
    "LEARNING_RATE_STAGE1": 1e-4,
    "LEARNING_RATE_STAGE2": 1e-5,
    "MODEL_NAME": "resnet50_13_crop_classifier_weight_balance_27_jan",
    "TRAIN_DIR": r"D:\crop_claasification_cnn\Resnet50_crop_classification\Dataset\train",
    "TEST_DIR":  r"D:\crop_claasification_cnn\Resnet50_crop_classification\Dataset\test",
    "OUTPUT_DIR": r"D:\crop_claasification_cnn\Resnet50_crop_classification\13_crop_model"
}


os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)

TARGET_IMAGES = 5000   # required images per class
IMG_SIZE = (224, 224)

AUG = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest"
)

TRAIN_DIR = r"D:\crop_claasification_cnn\Resnet50_crop_classification\Dataset\train"


def balance_dataset_with_augmentation():
    classes = os.listdir(TRAIN_DIR)

    for cls in classes:
        class_path = os.path.join(TRAIN_DIR, cls)
        images = os.listdir(class_path)
        img_count = len(images)

        if cls.lower() == "unknown":
            TARGET_IMAGES = 2000
        else:
            TARGET_IMAGES = 5000

        print(f"\nClass: {cls} | Current: {img_count} images")

        if img_count >= TARGET_IMAGES:
            print("✔ Already balanced")
            continue

        needed = TARGET_IMAGES - img_count
        print(f"→ Augmenting {needed} images...")

        for i in tqdm(range(needed)):
            img_name = np.random.choice(images)
            img_path = os.path.join(class_path, img_name)

            img = load_img(img_path, target_size=IMG_SIZE)
            x = img_to_array(img)
            x = np.expand_dims(x, axis=0)

            aug_iter = AUG.flow(x, batch_size=1)
            aug_img = next(aug_iter)[0].astype("uint8")

            save_path = os.path.join(class_path, f"aug_{uuid.uuid4().hex}.jpg")
            img_pil = Image.fromarray(aug_img.astype("uint8"))
            Image.fromarray(aug_img).save(save_path)

        print(f"✔ Final count: {TARGET_IMAGES} images")

# ======================================================
# DATA GENERATORS
# ======================================================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.1,
    horizontal_flip=True,
    vertical_flip=False,
    validation_split=0.2        # 20% of training data as val data
)

test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = train_datagen.flow_from_directory(
    CONFIG["TRAIN_DIR"],
    target_size=CONFIG["IMG_SIZE"],
    batch_size=CONFIG["BATCH_SIZE"],
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_gen = train_datagen.flow_from_directory(
    CONFIG["TRAIN_DIR"],
    target_size=CONFIG["IMG_SIZE"],
    batch_size=CONFIG["BATCH_SIZE"],
    class_mode="categorical",
    subset="validation",
    shuffle=True
)

test_gen = test_datagen.flow_from_directory(
    CONFIG["TEST_DIR"],
    target_size=CONFIG["IMG_SIZE"],
    batch_size=CONFIG["BATCH_SIZE"],
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = len(train_gen.class_indices)

# Save class indices for inference
with open(os.path.join(CONFIG["OUTPUT_DIR"], "class_indices.json"), "w") as f:
    json.dump(train_gen.class_indices, f)

# ======================================================
# CLASS WEIGHTS
# ======================================================
labels = train_gen.classes
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weights = {i: float(w) for i, w in enumerate(class_weights)}

# ======================================================
# MODEL ARCHITECTURE
# ======================================================
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=CONFIG["IMG_SIZE"] + (3,)
)
base_model.trainable = False  # Stage 1: freeze

x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
x = tf.keras.layers.Dropout(0.4)(x)
x = tf.keras.layers.Dense(256, activation="relu")(x)
x = tf.keras.layers.Dropout(0.3)(x)
output = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs=base_model.input, outputs=output)

# ======================================================
# CALLBACKS
# ======================================================
checkpoint_path = os.path.join(CONFIG["OUTPUT_DIR"], CONFIG["MODEL_NAME"] + ".h5")
log_dir = os.path.join(CONFIG["OUTPUT_DIR"], "logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))

callbacks_list = [
    callbacks.ModelCheckpoint(checkpoint_path, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1),
    callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7, verbose=1)
]

# ======================================================
# STAGE 1: Train classifier head
# ======================================================

model.compile(
    optimizer=optimizers.Adam(learning_rate=CONFIG["LEARNING_RATE_STAGE1"]),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"]
)

print("\n🚀 Stage 1: Training classifier head...")
history_stage1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=CONFIG["EPOCHS_STAGE1"],
    class_weight=class_weights,
    callbacks=callbacks_list
)

# ======================================================
# STAGE 2: Fine-tuning (unfreeze last 50 layers)
# ======================================================
for layer in base_model.layers[-50:]:
    layer.trainable = True

model.compile(
    optimizer=optimizers.Adam(learning_rate=CONFIG["LEARNING_RATE_STAGE2"]),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=["accuracy"]
)

print("\n🔧 Stage 2: Fine-tuning last 50 layers...")
history_stage2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=CONFIG["EPOCHS_STAGE2"],
    class_weight=class_weights,
    callbacks=callbacks_list
)

# ======================================================
# SAVE FINAL MODEL
# ======================================================
model.save(checkpoint_path)
print(f" Training complete. Best model saved at: {checkpoint_path}")

# ======================================================
# FINAL TEST EVALUATION
# ======================================================
test_loss, test_acc = model.evaluate(test_gen)
print(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")
