import numpy as np
import librosa

def extract_features(signal, sr):

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=40
    )

    chroma = librosa.feature.chroma_stft(
        y=signal,
        sr=sr
    )

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_mels=128
    )

    zcr = librosa.feature.zero_crossing_rate(signal)

    rms = librosa.feature.rms(y=signal)

    features = np.concatenate([

        np.mean(mfcc.T, axis=0),

        np.mean(chroma.T, axis=0),

        np.mean(mel.T, axis=0),

        np.mean(zcr.T, axis=0),

        np.mean(rms.T, axis=0)

    ])

    return features