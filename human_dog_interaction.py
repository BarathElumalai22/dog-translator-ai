!pip install librosa resampy soundfile audioread numba scikit-learn

import librosa
import numpy as np

audio, sr = librosa.load("dog_bark.wav")
print("Audio loaded:", len(audio))

def extract_features(file):
    audio, sr = librosa.load(file, res_type='kaiser_fast')
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)
    return mfcc_scaled

files = [
    ("happy_dog_bark.wav", "happy"),
    ("sad_dog.wav", "sad"),
    ("alert_dog.wav", "alert"),
    ("dog_bark.wav", "normal")
]

X = []
y = []

for file, label in files:
    features = extract_features(file)
    X.append(features)
    y.append(label)

print("Features extracted:", len(X))

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model trained successfully")

test = extract_features("dog_bark.wav")

prediction = model.predict([test])

print("Dog Emotion:", prediction[0])