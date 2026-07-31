import numpy as np
import librosa
import tensorflow as tf
import joblib

# ==========================================
# Load Model & Label Encoder
# ==========================================

MODEL_PATH = "models/emotion_model.keras"
ENCODER_PATH = "models/label_encoder.pkl"

model = tf.keras.models.load_model(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)


# ==========================================
# Feature Extraction
# ==========================================

def extract_features(audio_path):
    signal, sr = librosa.load(
        audio_path,
        sr=22050,
        duration=3,
        offset=0.5
    )

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=40
    )

    # Ensure fixed length (174 frames)
    if mfcc.shape[1] < 174:
        pad = 174 - mfcc.shape[1]
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, pad)),
            mode="constant"
        )
    else:
        mfcc = mfcc[:, :174]

    # Shape -> (174,40)
    mfcc = mfcc.T

    # Shape -> (1,174,40)
    mfcc = np.expand_dims(mfcc, axis=0)

    return mfcc


# ==========================================
# Prediction Function
# ==========================================

def predict_emotion(audio_path):

    features = extract_features(audio_path)

    predictions = model.predict(features, verbose=0)[0]

    predicted_index = np.argmax(predictions)

    emotion = encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(
        predictions[predicted_index] * 100
    )

    probabilities = {}

    for i, label in enumerate(encoder.classes_):
        probabilities[label] = float(predictions[i] * 100)

    return emotion, confidence, probabilities


# ==========================================
# Test Prediction
# ==========================================

if __name__ == "__main__":

    audio = input("Enter audio path: ")

    emotion, confidence, probs = predict_emotion(audio)

    print("\nPredicted Emotion :", emotion)
    print("Confidence : {:.2f}%".format(confidence))

    print("\nAll Probabilities")

    for emotion, value in probs.items():
        print(f"{emotion:12} : {value:.2f}%")