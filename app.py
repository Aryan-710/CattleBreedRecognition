import streamlit as st
import os
import pickle
import numpy as np
from PIL import Image
import pandas as pd
from tensorflow import keras

model_path = 'model.h5'

if not os.path.exists(model_path):
    st.error("Model file not found!")
    st.stop()

try:
    # Load model structure only (no weights)
    model = keras.models.load_model(model_path, compile=False)
    # Load weights, skip shape mismatches
    model.load_weights(model_path, by_name=True, skip_mismatch=True)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

with open('classes.pkl', 'rb') as f:
    class_indices = pickle.load(f)

advisory = pd.read_csv('advisory.csv')

def preprocess_image(uploaded_file):
    # Convert to RGB because weights expect 3 channels
    img = Image.open(uploaded_file).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.asarray(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def get_advisory(breed):
    record = advisory[advisory['breed'] == breed].iloc[0]
    return record['feed_recommendation'], record['climate'], record['care_tip']

st.title("Bovine Breed Recognition & Advisory")

uploaded_file = st.file_uploader("Upload an image of cattle or buffalo")

if uploaded_file:
    img = preprocess_image(uploaded_file)
    preds = model.predict(img)
    breed = list(class_indices.keys())[np.argmax(preds)]
    st.subheader(f"Predicted Breed: {breed}")
    feed, climate, care = get_advisory(breed)
    st.markdown(f"**Recommended Feed:** {feed}")
    st.markdown(f"**Suitable Climate:** {climate}")
    st.markdown(f"**Care Tips:** {care}")
