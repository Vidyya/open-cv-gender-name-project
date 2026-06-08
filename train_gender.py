"""train_gender.py - DEPRECATED

This script is no longer used in the optimized project.

The project has been optimized for low-end laptops by removing gender analysis entirely.
Gender classification requires downloading heavy DeepFace models, which:
- Takes significant bandwidth and time
- Uses extra CPU/RAM resources
- Is not needed for face name recognition

The current workflow uses ONLY:
- DeepFace.find() for face embeddings and name matching
- No DeepFace.analyze() (no gender, age, emotion models)

If you need gender prediction later, you can restore this script from version control.
"""

# Previous implementation kept below for reference if needed in the future:
#
# import sys
# import os
# import argparse
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import (
#     Conv2D,
#     MaxPooling2D,
#     GlobalAveragePooling2D,
#     Dense,
#     Dropout,
#     BatchNormalization,
# )
# ... rest of old code ...

import os
import sys
import argparse
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    BatchNormalization,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build_model(input_shape):
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation="relu", input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(64, (3, 3), activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(128, (3, 3), activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))

    model.add(GlobalAveragePooling2D())
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train gender classifier")
    parser.add_argument(
        "--data", default="dataset/train", help="Path to training data with subfolders male/ female"
    )
    parser.add_argument("--output", default="models/gender_model.h5", help="Output model path")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = args.data
    if not os.path.isdir(data_dir):
        print(f"ERROR: Training data folder not found: {data_dir}")
        sys.exit(1)

    # Data generators
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.15,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(64, 64),
        batch_size=args.batch,
        class_mode="binary",
        subset="training",
    )
    val_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(64, 64),
        batch_size=args.batch,
        class_mode="binary",
        subset="validation",
    )

    model = build_model((64, 64, 3))
    callbacks = [
        ModelCheckpoint(args.output, save_best_only=True),
        EarlyStopping(patience=5, restore_best_weights=True),
    ]

    model.fit(train_gen, validation_data=val_gen, epochs=args.epochs, callbacks=callbacks)
    print(f"Model training finished. Best model saved to {args.output}")


if __name__ == "__main__":
    main()
