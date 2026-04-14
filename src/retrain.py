import tensorflow as tf
from tensorflow.keras import layers, models
import os
import sys
import shutil
from PIL import Image
import numpy as np

def create_simple_model():
    """Create a simple CNN model."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def prepare_dataset():
    """Prepare dataset combining original, uploaded, and confirmed images."""
    print("Preparing dataset for retraining...")
    
    # Create combined dataset directory
    combined_dir = "data/combined"
    os.makedirs(f"{combined_dir}/real", exist_ok=True)
    os.makedirs(f"{combined_dir}/fake", exist_ok=True)
    
    # Copy original dataset
    if os.path.exists("data/real"):
        for file in os.listdir("data/real"):
            if file.endswith('.jpg'):
                shutil.copy(f"data/real/{file}", f"{combined_dir}/real/{file}")
    
    if os.path.exists("data/fake"):
        for file in os.listdir("data/fake"):
            if file.endswith('.jpg'):
                shutil.copy(f"data/fake/{file}", f"{combined_dir}/fake/{file}")
    
    # Add uploaded images (temporarily as unlabeled for now)
    if os.path.exists("data/uploaded"):
        for file in os.listdir("data/uploaded"):
            if file.endswith('.jpg'):
                # Copy uploaded images to both folders temporarily
                # In a real system, these would be labeled by humans
                shutil.copy(f"data/uploaded/{file}", f"{combined_dir}/real/uploaded_{file}")
                shutil.copy(f"data/uploaded/{file}", f"{combined_dir}/fake/uploaded_{file}")
    
    # Add confirmed images
    if os.path.exists("data/confirmed/real"):
        for file in os.listdir("data/confirmed/real"):
            if file.endswith('.jpg'):
                shutil.copy(f"data/confirmed/real/{file}", f"{combined_dir}/real/confirmed_{file}")
    
    if os.path.exists("data/confirmed/fake"):
        for file in os.listdir("data/confirmed/fake"):
            if file.endswith('.jpg'):
                shutil.copy(f"data/confirmed/fake/{file}", f"{combined_dir}/fake/confirmed_{file}")
    
    # Count images
    real_count = len([f for f in os.listdir(f"{combined_dir}/real") if f.endswith('.jpg')])
    fake_count = len([f for f in os.listdir(f"{combined_dir}/fake") if f.endswith('.jpg')])
    
    print(f"Dataset prepared: {real_count} real images, {fake_count} fake images")
    
    return combined_dir

def load_and_preprocess_dataset(data_dir):
    """Load and preprocess the dataset."""
    print(f"Loading dataset from {data_dir}...")
    
    # Use TensorFlow's image dataset loader
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='binary',
        validation_split=0.2,
        subset='training',
        seed=123,
        image_size=(224, 224),
        batch_size=32
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='binary',
        validation_split=0.2,
        subset='validation',
        seed=123,
        image_size=(224, 224),
        batch_size=32
    )
    
    # Normalize pixel values
    normalization_layer = layers.Rescaling(1./255)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
    
    # Performance optimization
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return train_ds, val_ds

def retrain_model():
    """Retrain the model with confirmed images."""
    print("Starting model retraining...")
    
    # Prepare dataset
    data_dir = prepare_dataset()
    
    # Load datasets
    train_ds, val_ds = load_and_preprocess_dataset(data_dir)
    
    # Create model
    model = create_simple_model()
    print("Model created:")
    model.summary()
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        train_ds,
        epochs=10,
        validation_data=val_ds,
        verbose=1
    )
    
    # Save model
    os.makedirs('model', exist_ok=True)
    model.save('model/deepfake_model.h5')
    print("\nModel saved successfully!")
    
    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_acc = model.evaluate(val_ds, verbose=2)
    print(f"Validation accuracy: {test_acc:.4f}")
    
    return history

if __name__ == "__main__":
    try:
        history = retrain_model()
        print("\nRetraining completed successfully!")
    except Exception as e:
        print(f"Error during retraining: {e}")
        import traceback
        traceback.print_exc()
