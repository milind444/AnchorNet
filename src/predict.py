import joblib
import numpy as np

model = joblib.load("attention_model.pkl")

# Example real-time feature input
# Replace this with live extracted features later
sample = np.array([[0.22, 0.06, 105, 45.0, 1850]])

prediction = model.predict(sample)[0]
confidence = model.predict_proba(sample).max()

print(f"Predicted State: {prediction}")
print(f"Confidence: {confidence:.2f}")
