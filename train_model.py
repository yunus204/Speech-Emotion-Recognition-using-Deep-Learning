import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    Bidirectional,
    BatchNormalization
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# ===============================
# Create folders
# ===============================

Path("models").mkdir(parents=True, exist_ok=True)
Path("outputs").mkdir(parents=True, exist_ok=True)

# ===============================
# Load Dataset
# ===============================

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

X = np.load("datasets/X.npy")
y = np.load("datasets/y.npy")

print("X Shape :", X.shape)
print("y Shape :", y.shape)

# ===============================
# Encode Labels
# ===============================

encoder = LabelEncoder()
y = encoder.fit_transform(y)

joblib.dump(
    encoder,
    "models/label_encoder.pkl"
)

print("\nEmotion Classes")
print(encoder.classes_)

# ===============================
# Train Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", X_train.shape[0])
print("Testing Samples :", X_test.shape[0])
# ===============================
# Build Bidirectional LSTM Model
# ===============================

print("\n" + "=" * 60)
print("Building Model...")
print("=" * 60)

model = Sequential([
    Bidirectional(LSTM(128, return_sequences=True),
                  input_shape=(174, 40)),
    Dropout(0.3),

    Bidirectional(LSTM(64)),
    Dropout(0.3),

    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(len(encoder.classes_), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
# ===============================
# Callbacks
# ===============================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5
    ),

    ModelCheckpoint(
        "models/emotion_model.keras",
        monitor="val_accuracy",
        save_best_only=True
    )
]
# ===============================
# Train Model
# ===============================

print("\nStarting Training...\n")

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_test, y_test),

    epochs=50,

    batch_size=32,

    callbacks=callbacks,

    verbose=1
)
model.save("models/emotion_model_final.keras")

print("\nModel Saved Successfully!")
# Accuracy Plot
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("outputs/accuracy.png")
plt.close()

# Loss Plot
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("outputs/loss.png")
plt.close()
loss, accuracy = model.evaluate(X_test, y_test)

print("=" * 60)
print("Test Accuracy:", accuracy)
print("Test Loss:", loss)
y_pred = model.predict(X_test)
y_pred = np.argmax(y_pred, axis=1)

print(classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_
))
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8,6))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks(
    np.arange(len(encoder.classes_)),
    encoder.classes_,
    rotation=45
)

plt.yticks(
    np.arange(len(encoder.classes_)),
    encoder.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")
plt.close()
with open("outputs/results.txt","w") as f:
    f.write(f"Accuracy : {accuracy:.4f}\n")
    