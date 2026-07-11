"""
Sign Language (ASL Alphabet) Recognition — Training Script
------------------------------------------------------------
Trains a CNN to classify static ASL hand-sign images.

Expected folder structure (matches the uploaded dataset):

    dataset/
        A-samples/
            0.jpg
            1.jpg
            ...
        B-samples/
            ...
        ...

Each "<Letter>-samples" folder = one class.
Images are 224x224 RGB in the sample dataset, but the script
will resize anything to IMG_SIZE automatically.

Usage:
    python train.py --data_dir dataset --epochs 25
"""

import os
import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

IMG_SIZE = 128       # resize target (smaller = faster training)
BATCH_SIZE = 32
SEED = 42


def load_dataset(data_dir):
    """Walk the dataset dir, build (filepaths, labels, class_names)."""
    class_dirs = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )
    # "A-samples" -> "A"
    class_names = [d.replace("-samples", "") for d in class_dirs]

    filepaths, labels = [], []
    for idx, d in enumerate(class_dirs):
        folder = os.path.join(data_dir, d)
        for fname in os.listdir(folder):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                filepaths.append(os.path.join(folder, fname))
                labels.append(idx)

    print(f"Found {len(filepaths)} images across {len(class_names)} classes.")
    return filepaths, labels, class_names


def decode_img(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = img / 255.0
    return img, label


def make_dataset(filepaths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    ds = ds.map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(1000, seed=SEED)
        # light augmentation helps a lot with small per-class sample counts
        aug = tf.keras.Sequential([
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomBrightness(0.15),
            layers.RandomContrast(0.15),
        ])
        ds = ds.map(lambda x, y: (aug(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(num_classes):
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(256, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out_model", type=str, default="sign_model.keras")
    parser.add_argument("--out_labels", type=str, default="class_names.json")
    args = parser.parse_args()

    filepaths, labels, class_names = load_dataset(args.data_dir)

    # stratified split: 70% train, 15% val, 15% test
    train_fp, temp_fp, train_lb, temp_lb = train_test_split(
        filepaths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    val_fp, test_fp, val_lb, test_lb = train_test_split(
        temp_fp, temp_lb, test_size=0.50, stratify=temp_lb, random_state=SEED
    )

    print(f"Train: {len(train_fp)}  Val: {len(val_fp)}  Test: {len(test_fp)}")

    train_ds = make_dataset(train_fp, train_lb, training=True)
    val_ds = make_dataset(val_fp, val_lb, training=False)
    test_ds = make_dataset(test_fp, test_lb, training=False)

    model = build_model(num_classes=len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
        tf.keras.callbacks.ModelCheckpoint(
            args.out_model, save_best_only=True, monitor="val_accuracy"
        ),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    test_loss, test_acc = model.evaluate(test_ds)
    print(f"\nTest accuracy: {test_acc:.4f}")

    # Save class name mapping alongside the model
    with open(args.out_labels, "w") as f:
        json.dump(class_names, f)

    print(f"\nSaved model -> {args.out_model}")
    print(f"Saved labels -> {args.out_labels}")


if __name__ == "__main__":
    main()