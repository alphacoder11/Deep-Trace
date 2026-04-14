import tensorflow as tf
from tensorflow.keras import layers, models
import os
import sys

# Add src to path
sys.path.append('src')
from preprocess import load_datasets

# Simple model without complex callbacks
def create_simple_model():
    """Create a simple CNN model without transfer learning."""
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

def main():
    print("Starting simple training...")
    
    # Load data - prioritize confirmed images, fallback to original data
    try:
        # Check if we have confirmed images from user feedback
        confirmed_real = len([f for f in os.listdir('data/real') if f.endswith('.jpg')]) if os.path.exists('data/real') else 0
        confirmed_fake = len([f for f in os.listdir('data/fake') if f.endswith('.jpg')]) if os.path.exists('data/fake') else 0
        
        if confirmed_real > 0 and confirmed_fake > 0:
            print(f"Using confirmed images from user feedback:")
            print(f"Real images: {confirmed_real}, Fake images: {confirmed_fake}")
            train_ds, test_ds, class_names = load_datasets('data')
        else:
            print("No confirmed images found, using original dataset structure")
            train_ds, test_ds, class_names = load_datasets('data')
            
        print(f"Classes: {class_names}")
        print(f"Training samples: {len(train_ds)}")
        print(f"Test samples: {len(test_ds)}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Create model
    model = create_simple_model()
    model.summary()
    
    # Train
    print("\nTraining model...")
    try:
        history = model.fit(
            train_ds,
            epochs=5,
            validation_data=test_ds,
            verbose=1
        )
        
        # Save model
        os.makedirs('model', exist_ok=True)
        model.save('model/simple_model.h5')
        print("\nModel saved successfully!")
        
        # Evaluate
        print("\nEvaluating model...")
        test_loss, test_acc = model.evaluate(test_ds, verbose=2)
        print(f"Test accuracy: {test_acc:.4f}")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
