import numpy as np
import librosa

def add_noise(data, noise_factor=0.005):
    noise = np.random.randn(len(data))
    return data + noise_factor * noise

def pitch_shift(data, sr, steps=2):
    return librosa.effects.pitch_shift(data, sr=sr, n_steps=steps)

def time_stretch(data, rate=0.9):
    return librosa.effects.time_stretch(data, rate=rate)