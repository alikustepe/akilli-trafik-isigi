import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from config import DATASET_DIR, IMAGE_SIZE, SEQUENCE_LENGTH, EPOCHS_SEQUENCE, CLASS_NAMES

def load_image_paths_by_class():
    from pathlib import Path

    data = []
    dataset_path = Path(DATASET_DIR)

    for class_index, class_name in enumerate(CLASS_NAMES):
        class_dir = dataset_path / class_name
        if not class_dir.exists():
            continue

        images = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            images.extend(list(class_dir.glob(ext)))

        images = sorted(images)

        for i in range(0, len(images) - SEQUENCE_LENGTH + 1, SEQUENCE_LENGTH):
            seq = images[i:i + SEQUENCE_LENGTH]
            data.append((seq, class_index))

    return data


def preprocess_image(path):
    img = tf.keras.utils.load_img(path, target_size=IMAGE_SIZE)
    arr = tf.keras.utils.img_to_array(img)
    arr = arr / 255.0
    return arr


def create_sequence_dataset():
    sequence_items = load_image_paths_by_class()

    X = []
    y = []

    for seq_paths, label in sequence_items:
        sequence = [preprocess_image(str(p)) for p in seq_paths]
        X.append(sequence)
        y.append(label)

    X = np.array(X, dtype="float32")
    y = np.array(y, dtype="int32")

    return X, y


def build_sequence_model(model_type="gru"):
    model = models.Sequential()

    model.add(layers.Input(shape=(SEQUENCE_LENGTH, IMAGE_SIZE[0], IMAGE_SIZE[1], 3)))

    model.add(layers.TimeDistributed(layers.Conv2D(32, (3, 3), activation="relu")))
    model.add(layers.TimeDistributed(layers.MaxPooling2D((2, 2))))

    model.add(layers.TimeDistributed(layers.Conv2D(64, (3, 3), activation="relu")))
    model.add(layers.TimeDistributed(layers.MaxPooling2D((2, 2))))

    model.add(layers.TimeDistributed(layers.Conv2D(128, (3, 3), activation="relu")))
    model.add(layers.TimeDistributed(layers.MaxPooling2D((2, 2))))

    model.add(layers.TimeDistributed(layers.Flatten()))

    if model_type.lower() == "lstm":
        model.add(layers.LSTM(64))
    else:
        model.add(layers.GRU(64))

    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(len(CLASS_NAMES), activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gru", "lstm"], default="gru")
    args = parser.parse_args()

    X, y = create_sequence_dataset()

    if len(X) == 0:
        print("Yeterli veri bulunamadı. Dataset klasörünü kontrol et.")
        return

    indices = np.arange(len(X))
    np.random.seed(42)
    np.random.shuffle(indices)

    X = X[indices]
    y = y[indices]

    split = int(len(X) * 0.8)

    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = build_sequence_model(args.model)

    save_name = f"cnn_{args.model}_traffic_density.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            save_name,
            save_best_only=True,
            monitor="val_accuracy",
            mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        )
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS_SEQUENCE,
        batch_size=8,
        callbacks=callbacks
    )

    model.save(f"cnn_{args.model}_traffic_density_final.keras")
    print(f"Model kaydedildi: cnn_{args.model}_traffic_density_final.keras")


if __name__ == "__main__":
    main()
