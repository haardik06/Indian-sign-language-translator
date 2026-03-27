import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def train_dynamic_model():
    dataset_dir = os.path.join(os.path.dirname(__file__), 'dataset')
    
    if not os.path.exists(dataset_dir) or len(os.listdir(dataset_dir)) == 0:
        print("❌ No dynamic dataset found. Use the UI to record sequences first.")
        return
        
    X, y = [], []
    labels = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    
    if not labels:
        print("❌ No label directories found in model/dataset/")
        return
        
    label_map = {label: i for i, label in enumerate(labels)}
    
    print(f"📦 Loading sequence data for classes: {labels}")
    for label in labels:
        class_dir = os.path.join(dataset_dir, label)
        files = [f for f in os.listdir(class_dir) if f.endswith('.npy')]
        for f in files:
            seq = np.load(os.path.join(class_dir, f))
            # Pad or truncate to 60 frames
            if seq.shape[0] < 60:
                pad = np.zeros((60 - seq.shape[0], 126))
                seq = np.vstack([seq, pad])
            else:
                seq = seq[:60]
            X.append(seq)
            y.append(label_map[label])
            
    X = np.array(X)
    y = tf.keras.utils.to_categorical(y, num_classes=len(labels))
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("🌲 Building LSTM Neural Network...")
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(60, 126)),
        Dropout(0.2),
        LSTM(128, return_sequences=False),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dense(len(labels), activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("🚀 Training Model...")
    model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test), batch_size=8)
    
    loss, acc = model.evaluate(X_test, y_test)
    print(f"✅ Validation Accuracy: {acc:.2%}")
    
    model_path = os.path.join(os.path.dirname(__file__), 'lstm_model.h5')
    model.save(model_path)
    print(f"💾 Model saved → {model_path}")

if __name__ == '__main__':
    train_dynamic_model()
