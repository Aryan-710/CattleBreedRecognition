import streamlit as st
import joblib
import os
import gdown
import pickle
import numpy as np
import cv2
import pandas as pd

# Google Drive file ID from your link
file_id = '1_d1QdSbZD7iD3-RTcXjVl4tUt5Em9pyU'
model_path = 'model.pkl'

# Download model from Google Drive if not already present
if not os.path.exists(model_path):
    download_url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(download_url, model_path, quiet=False)

# Load the model
model = joblib.load(model_path)

# Load class indices mapping
with open('classes.pkl', 'rb') as f:
    class_indices = pickle.load(f)

# Load advisory dataset
advisory = pd.read_csv('advisory.csv')

def preprocess_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    return np.expand_dims(img, axis=0)

def get_advisory(breed):
    record = advisory[advisory['breed'] == breed].iloc[0]
    return record['feed_recommendation'], record['climate'], record['care_tip']

st.title("Bovine Breed Recognition & Advisory")
uploaded_file = st.file_uploader("Upload an image of cattle or buffalo")

if uploaded_file:
    img = preprocess_image(uploaded_file)
    preds = model.predict(img)
    breed = list(class_indices.keys())[np.argmax(preds)]
    st.write(f"Predicted breed: {breed}")
    feed, climate, care = get_advisory(breed)
    st.write(f"Recommended Feed: {feed}")
    st.write(f"Suitable Climate: {climate}")
    st.write(f"Care Tips: {care}")
