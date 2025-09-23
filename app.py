import streamlit as st
import os
import gdown
import pickle
import numpy as np
from PIL import Image
import pandas as pd
from tensorflow import keras

file_id = '1_d1QdSbZD7iD3-RTcXjVl4tUt5Em9pyU'  # For model.h5, replace if you upload again
model_path = 'model.h5'

if not os.path.exists(model_path):
    download_url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(download_url, model_path, quiet=False)

model = keras.models.load_model(model_path)

with open('classes.pkl', 'rb') as f:
    class_indices = pickle.load(f)

advisory = pd.read_csv('advisory.csv')

def preprocess_image(uploaded_file):
    img = Image.open(uploaded_file).convert('RGB')
    img = img.resize((224, 224))
    img = np.asarray(img) / 255.0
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
