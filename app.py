import streamlit as st
import cv2
import joblib
import numpy as np
import pandas as pd

# Load model and advisory
model = joblib.load('model.pkl')
with open('classes.pkl', 'rb') as f:
    class_indices = pickle.load(f)
advisory = pd.read_csv('advisory.csv')

def preprocess_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    return np.expand_dims(img, axis=0)

def get_advisory(breed):
    record = advisory[advisory['breed'] == breed].iloc[0]
    return record['feed_recommendation'], record['climate'], record['care_tip']

st.title("Bovine Breed Recognition & Advisory")
uploaded_file = st.file_uploader("Upload an image of cattle/buffalo")
if uploaded_file:
    img = preprocess_image(uploaded_file)
    preds = model.predict(img)
    breed = list(class_indices.keys())[np.argmax(preds)]
    st.write(f"Predicted breed: {breed}")
    feed, climate, care = get_advisory(breed)
    st.write(f"Recommended Feed: {feed}")
    st.write(f"Climate: {climate}")
    st.write(f"Care Tip: {care}")
