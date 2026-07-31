import streamlit as st
import tempfile
from predict import predict_emotion
import librosa
import librosa.display
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import os


# ===========================================
# Page Configuration
# ===========================================

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎤",
    layout="wide"
)
# Sidebar
st.sidebar.title("🎤 Speech Emotion Recognition")
col1, col2, col3 = st.columns(3)

col1.metric("Dataset", "RAVDESS")
col2.metric("Classes", "8")
col3.metric("Model", "CNN + LSTM")

st.sidebar.markdown("""
### About

This application predicts human emotions from speech using Deep Learning.

**Dataset**
- RAVDESS

**Model**
- CNN + LSTM

**Features**
- 40 MFCC

**Classes**
- Angry
- Calm
- Disgust
- Fearful
- Happy
- Neutral
- Sad
- Surprised

Developed by: Mohammad Yunus 
""")
def plot_waveform(audio_path):
    signal, sr = librosa.load(audio_path, sr=22050)

    time = np.linspace(0, len(signal) / sr, len(signal))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time,
            y=signal,
            mode="lines",
            name="Waveform"
        )
    )

    fig.update_layout(
        title="Audio Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        height=350
    )

    return fig
def plot_mel_spectrogram(audio_path):

    signal, sr = librosa.load(audio_path, sr=22050)

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_mels=128
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(10, 4))

    img = librosa.display.specshow(
        mel_db,
        sr=sr,
        x_axis='time',
        y_axis='mel',
        cmap='viridis',
        ax=ax
    )

    ax.set_title("Mel Spectrogram")

    fig.colorbar(img, ax=ax, format='%+2.0f dB')

    return fig
def plot_mfcc(audio_path):

    signal, sr = librosa.load(audio_path, sr=22050)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=40
    )

    fig, ax = plt.subplots(figsize=(10,4))

    img = librosa.display.specshow(
        mfcc,
        x_axis="time",
        cmap="coolwarm",
        ax=ax
    )

    ax.set_title("MFCC Heatmap")

    fig.colorbar(img)

    return fig
def get_audio_info(audio_path):

    signal, sr = librosa.load(audio_path, sr=None)

    duration = librosa.get_duration(y=signal, sr=sr)

    size = os.path.getsize(audio_path) / 1024

    return duration, sr, size
def plot_probabilities(probabilities):

    emotions = list(probabilities.keys())
    values = list(probabilities.values())

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=emotions,
            y=values,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside"
        )
    )

    fig.update_layout(
        title="Emotion Probability Distribution",
        xaxis_title="Emotion",
        yaxis_title="Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=400,
        template="plotly_dark"
    )

    return fig
# ===========================================
# Title
# ===========================================

st.title("🎤 Speech Emotion Recognition using Deep Learning")
st.write("Upload a **.wav** audio file and the AI model will predict the speaker's emotion.")

st.divider()

# ===========================================
# Upload Audio
# ===========================================

uploaded_file = st.file_uploader(
    "Upload Audio (.wav)",
    type=["wav"]
)

if uploaded_file is not None:

    # Save uploaded file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    # ===========================================
# Dashboard Layout
# ===========================================
    left, right = st.columns([2, 1])

    with left:

        st.subheader("🎵 Uploaded Audio")

        st.audio(temp_path)

        st.subheader("📈 Audio Waveform")

        st.plotly_chart(
        plot_waveform(temp_path),
        use_container_width=True,
        key="waveform_chart"
    )
        st.subheader("🌈 Mel Spectrogram")

        fig = plot_mel_spectrogram(temp_path)

        st.pyplot(fig)
        st.subheader("🔥 MFCC Heatmap")

        mfcc_fig = plot_mfcc(temp_path)

        st.pyplot(mfcc_fig)
        

    with right:

        # Prediction
        emotion, confidence, probabilities = predict_emotion(temp_path)

        # Sort probabilities
        sorted_probs = sorted(
            probabilities.items(),
            key=lambda x: x[1],
            reverse=True
        )

        st.subheader("🤖 AI Prediction")

        st.metric(
            "Emotion",
            emotion.upper()
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

        # Top 3
        st.subheader("🏆 Top 3 Predictions")

        for emo, prob in sorted_probs[:3]:
            st.write(f"**{emo.capitalize()}** — {prob:.2f}%")

        # Audio Information
        duration, sr, size = get_audio_info(temp_path)

        st.subheader("📁 Audio Information")

        st.metric("Duration", f"{duration:.2f} sec")
        st.metric("Sample Rate", f"{sr} Hz")
        st.metric("File Size", f"{size:.1f} KB")

        # Confidence Status
        if confidence >= 80:
            st.success("High Confidence Prediction")
        elif confidence >= 60:
            st.warning("Moderate Confidence")
        else:
            st.error("Low Confidence")

        st.divider()

        st.subheader("📊 Emotion Probability Distribution")

        st.plotly_chart(
            plot_probabilities(probabilities),
            use_container_width=True,
            key="probability_chart"
        )
    st.divider()

st.markdown(
    """
---
Developed using ❤️ with Streamlit & TensorFlow

Speech Emotion Recognition using Deep Learning
"""
)
