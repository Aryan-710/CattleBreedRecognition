import streamlit as st
import os
import gdown
import mimetypes
import pickle
import numpy as np
from PIL import Image
import pandas as pd
from tensorflow import keras

# Google Drive file ID for your model.h5
file_id = '1X2FpcJN_u3-uG7ZjCExUp6cWLWVdYKFJ'
model_path = 'model.h5'

# Download model from Drive if not exists
if not os.path.exists(model_path):
    download_url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(download_url, model_path, quiet=False)

# Check if the downloaded model file is valid binary HDF5 file, not HTML
def is_valid_hdf5(filepath):
    mimetype = mimetypes.guess_type(filepath)[0]
    if mimetype != 'application/x-hdf':
        with open(filepath, errors='ignore') as f:
            start = f.read(512)
            if '<html' in start.lower():
                return False
    return True

if not is_valid_hdf5(model_path):
    st.error("Downloaded model file is not valid. It looks like an HTML file, likely due to Google Drive download restrictions or link problems.")
    st.stop()

# Load model with error handling
try:
    model = keras.models.load_model(model_path)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Load class indices dict and advisory csv
with open('classes.pkl', 'rb') as f:
    class_indices = pickle.load(f)
advisory = pd.read_csv('advisory.csv')

def preprocess_image(uploaded_file):
    img = Image.open(uploaded_file).convert("L")  # Convert to grayscale (one channel)
    img = img.resize((224, 224))
    img_array = np.asarray(img) / 255.0
    img_array = np.expand_dims(img_array, axis=-1)  # add channel dimension
    img_array = np.expand_dims(img_array, axis=0)   # add batch dimension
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
