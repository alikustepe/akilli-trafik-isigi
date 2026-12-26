import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight

from config import TRAIN_DIR, VALIDATION_DIR, TEST_DIR, IMAGE_SIZE, BATCH_SIZE, EPOCHS_CNN


def build_cnn_model(num_classes: int):
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])

    model = models.Sequential([
        layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),

        data_augmentation,

        layers.Rescaling(1./255),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(256, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.GlobalAveragePooling2D(),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def count_images_per_class(directory):
    print("\nSınıf görüntü sayıları:")
    for class_name in sorted(os.listdir(directory)):
        class_path = os.path.join(directory, class_name)
        if os.path.isdir(class_path):
            count = len([
                f for f in os.listdir(class_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            print(f"{class_name}: {count}")


def main():
    count_images_per_class(TRAIN_DIR)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VALIDATION_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\nModelin okuduğu sınıf sırası:")
    print(train_ds.class_names)

    class_names = train_ds.class_names
    num_classes = len(class_names)

    y_train = []

    for images, labels in train_ds:
        y_train.extend(labels.numpy())

    y_train = np.array(y_train)

    class_weights_values = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )

    class_weights = {
        i: class_weights_values[i]
        for i in range(len(class_weights_values))
    }

    print("\nClass weight değerleri:")
    print(class_weights)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    model = build_cnn_model(num_classes=num_classes)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "cnn_traffic_density.keras",
            save_best_only=True,
            monitor="val_accuracy",
            mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=0.00001
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_CNN,
        callbacks=callbacks,
        class_weight=class_weights
    )

    print("\nTest verisi üzerinde değerlendirme yapılıyor...")
    test_loss, test_acc = model.evaluate(test_ds)

    print(f"Test Accuracy: %{test_acc * 100:.2f}")
    print(f"Test Loss: {test_loss:.4f}")

    model.save("cnn_traffic_density_final.keras")
    print("\nCNN modeli kaydedildi: cnn_traffic_density_final.keras")


if __name__ == "__main__":
    main()