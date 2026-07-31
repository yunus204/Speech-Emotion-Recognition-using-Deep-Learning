import os
import librosa
import numpy as np

DATASET_PATH = "datasets"

emotion_dict = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

X = []
y = []

print("=" * 60)
print("Extracting MFCC Sequences...")
print("=" * 60)

for actor in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor)

    if not actor.startswith("Actor"):
        continue

    print(f"Processing {actor}")

    for file in os.listdir(actor_path):

        if not file.endswith(".wav"):
            continue

        path = os.path.join(actor_path, file)

        signal, sr = librosa.load(
            path,
            sr=22050,
            duration=3,
            offset=0.5
        )

        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=sr,
            n_mfcc=40
        )

        # Keep a fixed length (174 frames)
        if mfcc.shape[1] < 174:
            pad = 174 - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad)))

        else:
            mfcc = mfcc[:, :174]

        mfcc = mfcc.T

        emotion = file.split("-")[2]

        X.append(mfcc)
        y.append(emotion_dict[emotion])

X = np.array(X)
y = np.array(y)

print("\nFeature Shape :", X.shape)
print("Label Shape   :", y.shape)

np.save("datasets/X.npy", X)
np.save("datasets/y.npy", y)

print("\nSaved:")
print("datasets/X.npy")
print("datasets/y.npy")