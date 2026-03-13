import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="AnchorNet", layout="centered")

model = joblib.load("attention_model.pkl")

st.title("🧠 AnchorNet – Attention Stability Monitor")

st.subheader("Simulated Live Input")

mean_key_interval = st.slider("Mean Key Interval", 0.1, 1.0, 0.25)
std_key_interval = st.slider("Key Interval Std", 0.01, 0.5, 0.08)
burst_typing = st.slider("Burst Typing", 0, 150, 90)
mouse_entropy = st.slider("Mouse Entropy", 5.0, 120.0, 50.0)
mouse_activity = st.slider("Mouse Activity", 100, 4500, 2000)

features = np.array([[mean_key_interval,
                      std_key_interval,
                      burst_typing,
                      mouse_entropy,
                      mouse_activity]])

prediction = model.predict(features)[0]
confidence = model.predict_proba(features).max()

st.metric("Current Attention State", prediction)
st.progress(int(confidence * 100))
st.caption(f"Model confidence: {confidence:.2f}")
