import streamlit as st
from tensorflow import keras
import pickle
import numpy as np
from PIL import Image
import pandas as pd
import os

model_path = 'model.h5'

# Confirm file exists in deployment file system
if not os.path.exists(model_path):
    st.error("Model file missing, please upload model.h5 via Streamlit Cloud Files panel!")
    st.stop()

try:
    model = keras.models.load_model(model_path)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

with open('classes.pkl', 'rb') as f:
    class_indices = pickle.load(f)

advisory = pd.read_csv('advisory.csv')

def preprocess_image(uploaded_file):
    img = Image.open(uploaded_file).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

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
