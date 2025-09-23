import streamlit as st
import os
import pickle
import numpy as np
from PIL import Image
import pandas as pd
from tensorflow import keras
import os
st.write("Files in current directory:", os.listdir())
import os
import requests

model_url = "https://www.dropbox.com/scl/fi/iyozxpj7wtjhzi3fh5pxl/model.h5?rlkey=ryk3vu3jpuufysrpp6gfpjwwd&st=qfx5rtwu&dl=1"
model_path = "model.h5"

if not os.path.exists(model_path):
    response = requests.get(model_url, stream=True)
    if response.status_code == 200:
        with open(model_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    else:
        st.error(f"Failed to download model from Dropbox. Status code: {response.status_code}")

try:
    model = keras.models.load_model(model_path)
    st.write(f"Loaded model input shape: {model.input_shape}")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

with open('classes.pkl', 'rb') as f:
    class_indices = pickle.load(f)

advisory = pd.read_csv('advisory.csv')

def preprocess_image(uploaded_file):
    img = Image.open(uploaded_file).convert("RGB")  # convert to RGB for 3-channel input
    img = img.resize((224, 224))
    img_array = np.asarray(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # batch dimension
    return img_array

def get_advisory(breed):
    row = advisory[advisory['breed'] == breed].iloc[0]
    return row['feed_recommendation'], row['climate'], row['care_tip']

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

