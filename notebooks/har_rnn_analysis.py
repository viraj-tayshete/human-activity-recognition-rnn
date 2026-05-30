import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, SimpleRNN
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Configuration
DATA_DIR = '../data/UCI HAR Dataset'
PLOTS_DIR = '../plots'
MODELS_DIR = '../models'

ACTIVITIES = {
    0: 'WALKING',
    1: 'WALKING_UPSTAIRS',
    2: 'WALKING_DOWNSTAIRS',
    3: 'SITTING',
    4: 'STANDING',
    5: 'LAYING',
}

def load_file(filepath):
    """Loads a single file as a numpy array."""
    df = pd.read_csv(filepath, header=None, sep=r'\s+')
    return df.values

def load_group(filenames, prefix=''):
    """Loads a group of files into a 3D numpy array."""
    loaded = list()
    for name in filenames:
        data = load_file(os.path.join(prefix, name))
        loaded.append(data)
    # Stack along third dimension to get (samples, time_steps, channels)
    loaded = np.dstack(loaded)
    return loaded

def load_dataset_group(group):
    """Loads training or testing dataset."""
    filepath = os.path.join(DATA_DIR, group, 'Inertial Signals/')
    # Load all 6 required channels (body acceleration and gyroscope)
    filenames = [
        f'body_acc_x_{group}.txt', f'body_acc_y_{group}.txt', f'body_acc_z_{group}.txt',
        f'body_gyro_x_{group}.txt', f'body_gyro_y_{group}.txt', f'body_gyro_z_{group}.txt'
    ]
    X = load_group(filenames, filepath)
    y = load_file(os.path.join(DATA_DIR, group, f'y_{group}.txt'))
    return X, y

print("Loading data...")
X_train, y_train = load_dataset_group('train')
X_test, y_test = load_dataset_group('test')

# Zero-index the labels (they are 1-6, we want 0-5)
y_train = y_train - 1
y_test = y_test - 1

print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

# Normalize Data
# Flatten X for StandardScaler, then reshape back
scaler = StandardScaler()
X_train_flat = X_train.reshape((X_train.shape[0] * X_train.shape[1], X_train.shape[2]))
X_test_flat = X_test.reshape((X_test.shape[0] * X_test.shape[1], X_test.shape[2]))

X_train_scaled = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
X_test_scaled = scaler.transform(X_test_flat).reshape(X_test.shape)

# One-hot encode labels
y_train_cat = to_categorical(y_train)
y_test_cat = to_categorical(y_test)

# --- Phase II: EDA (Exploratory Data Analysis) ---

print("Generating EDA plots...")
def plot_raw_signals():
    fig, axes = plt.subplots(6, 1, figsize=(12, 12), sharex=True)
    fig.suptitle('Raw Body Acceleration (X-axis) across Activities', fontsize=16)
    
    for idx, (label, activity) in enumerate(ACTIVITIES.items()):
        # Find first instance of this activity in train set
        sample_idx = np.where(y_train == idx)[0][0]
        # Channel 0 is body_acc_x
        signal = X_train[sample_idx, :, 0] 
        
        axes[idx].plot(signal, label=activity, color=f'C{idx}')
        axes[idx].set_ylabel(activity)
        axes[idx].grid(True)
        
    axes[-1].set_xlabel('Time Step (50Hz = 2.56 seconds total)')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'raw_signals.png'))
    plt.close()

plot_raw_signals()
print("Saved raw_signals.png")

# --- Phase III: Model Building ---

def create_lstm_model(input_shape, num_classes):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

print("Building and Training LSTM Model...")
input_shape = (X_train_scaled.shape[1], X_train_scaled.shape[2]) # (128, 6)
model = create_lstm_model(input_shape, 6)
model.summary()

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
]

# Training
history = model.fit(
    X_train_scaled, y_train_cat,
    epochs=50,
    batch_size=64,
    validation_data=(X_test_scaled, y_test_cat),
    callbacks=callbacks,
    verbose=1
)

model.save(os.path.join(MODELS_DIR, 'best_lstm_model.keras'))
print("Model saved to best_lstm_model.keras")

# --- Phase IV: Evaluation & Metrics ---

print("Generating Evaluation Plots...")
# 1. Training History Plot
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Training History')
plt.ylabel('Value')
plt.xlabel('Epoch')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(PLOTS_DIR, 'training_history.png'))
plt.close()

# 2. Confusion Matrix
y_pred = np.argmax(model.predict(X_test_scaled), axis=1)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=ACTIVITIES.values(), 
            yticklabels=ACTIVITIES.values())
plt.title('Confusion Matrix on Test Data')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'confusion_matrix.png'))
plt.close()

# 3. Classification Report
print("\n--- Classification Report ---")
report = classification_report(y_test, y_pred, target_names=list(ACTIVITIES.values()))
print(report)

# Save report to text file
with open(os.path.join(PLOTS_DIR, 'classification_report.txt'), 'w') as f:
    f.write(report)

print("Pipeline Complete! Check the 'plots' folder for visual results.")
