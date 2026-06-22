import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = "data"

X = []
y = []

for label in os.listdir(DATA_DIR):
    folder = os.path.join(DATA_DIR, label)

    if not os.path.isdir(folder):
        continue

    for file in os.listdir(folder):
        if file.endswith(".npy"):
            landmarks = np.load(os.path.join(folder, file))
            X.append(landmarks)
            y.append(label)

X = np.array(X)
y = np.array(y)

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

os.makedirs("models", exist_ok=True)

with open("models/gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained successfully!")