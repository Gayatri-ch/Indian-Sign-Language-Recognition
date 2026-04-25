import os
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import argparse

import config

def build_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=config.DATA_DIR, help='Path to dataset directory')
    args = parser.parse_args()

    dataset_path = args.dataset
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset path {dataset_path} does not exist.")
        return

    # Assuming the dataset has folders A-Z
    # We will use image_dataset_from_directory config.IMAGE_SIZE + (1,) for grayscale
    # Let's use rgb for simplicity as image_dataset_from_directory defaults to 'rgb'
    
    # We will use grayscale actually, to match standard gesture pipelines
    classes_to_load = [chr(i) for i in range(ord('A'), ord('Z')+1)]
    train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        color_mode="grayscale",
        class_names=classes_to_load
    )

    val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        color_mode="grayscale",
        class_names=classes_to_load
    )

    class_names = train_dataset.class_names
    print(f"Detected classes: {class_names}")

    # Normalization layer
    normalization_layer = layers.Rescaling(1./255)
    train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
    val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))

    input_shape = config.IMAGE_SIZE + (1,)
    model = build_model(input_shape, len(class_names))
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    print("Starting training...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=config.EPOCHS
    )

    # Evaluate the model
    val_loss, val_accuracy = model.evaluate(val_dataset)
    print(f"\nValidation accuracy: {val_accuracy * 100:.2f}%")
    print(f"Letter-level accuracy (on validation set): {val_accuracy * 100:.2f}%")

    model.save(config.MODEL_PATH)
    print(f"Model saved to {config.MODEL_PATH}")

    # Optionally save the class names
    class_names_path = os.path.join(os.path.dirname(config.MODEL_PATH), "classes.txt")
    with open(class_names_path, 'w') as f:
        f.write('\n'.join(class_names))

if __name__ == '__main__':
    main()
