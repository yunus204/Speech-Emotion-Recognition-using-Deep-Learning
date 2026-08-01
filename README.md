# 🎤 Speech Emotion Recognition using Deep Learning

![Python](https://img.shields.io/badge/Python-3.13-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![License](https://img.shields.io/badge/License-MIT-green)

A Deep Learning-based Speech Emotion Recognition system that predicts human emotions from speech audio using a CNN + LSTM model. The application is built with TensorFlow/Keras and deployed through a Streamlit web interface.

---

## 📌 Project Overview

Speech Emotion Recognition (SER) is a machine learning task that identifies human emotions from speech signals. This project extracts MFCC (Mel-Frequency Cepstral Coefficients) features from audio and trains a CNN + LSTM network to classify emotions.

The application allows users to upload a `.wav` file and instantly predicts the speaker's emotion along with confidence scores and visualizations.

---

## ✨ Features

- 🎤 Upload WAV audio files
- 🤖 CNN + LSTM Deep Learning model
- 🎯 Predict 8 different emotions
- 📈 Confidence score
- 📊 Emotion probability distribution
- 🌊 Audio waveform visualization
- 🎼 Mel Spectrogram visualization
- 🔥 MFCC Heatmap
- 📉 Training Accuracy & Loss Graphs
- 🌐 Interactive Streamlit Web App

---

## 🧠 Model Architecture

Input Audio (.wav)

↓

MFCC Feature Extraction (40 MFCC)

↓

CNN Layers

↓

LSTM Layers

↓

Dense Layers

↓

Softmax Output (8 Emotions)

---

## 😊 Supported Emotions

- Angry
- Calm
- Disgust
- Fearful
- Happy
- Neutral
- Sad
- Surprised

---

## 🛠 Tech Stack

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Plotly
- Streamlit

---

## 📂 Dataset

Dataset Used:

**RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)**

The dataset contains emotional speech recordings from 24 professional actors.

---

## 📁 Project Structure

```
Speech-Emotion-Recognition-using-Deep-Learning/

│── app.py
│── predict.py
│── train_model.py
│── feature_extraction.py
│── requirements.txt
│── README.md

├── datasets/
├── models/
├── outputs/
├── screenshots/
└── utils/
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yunus204/Speech-Emotion-Recognition-using-Deep-Learning.git
```

Go to the project folder

```bash
cd Speech-Emotion-Recognition-using-Deep-Learning
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## 📈 Results

- Deep Learning Model
- CNN + LSTM Architecture
- Multi-class Emotion Classification
- Interactive Visualizations
- Streamlit Deployment Ready

---

## 📸 Screenshots

Add screenshots inside the **screenshots/** folder.

Example:

- Home Page
- Audio Upload
- Prediction Result
- Probability Chart
- Waveform
- Spectrogram
- MFCC Heatmap

---

## 🔮 Future Improvements

- Real-time microphone prediction
- Transformer-based models
- Noise reduction
- Support for multiple languages
- Mobile deployment
- API integration

---

## 👨‍💻 Author

**Mohammed Yunus Mulla**

- GitHub: https://github.com/yunus204

---

## ⭐ If you like this project, don't forget to Star the repository.
