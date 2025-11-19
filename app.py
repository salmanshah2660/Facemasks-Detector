import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# Load your trained model
model = load_model("mask_detector_model.h5")   # <- your model file

st.title("😷 Mask Detection App (CNN Model)")
st.write("Upload an image and the model will predict whether the person is wearing a mask.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', width=300)

    # Convert to OpenCV format
    image = np.array(image)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Preprocess image
    image_resized = cv2.resize(image, (128, 128))
    image_scaled = image_resized / 255.0
    image_reshaped = np.reshape(image_scaled, [1, 128, 128, 3])

    # Prediction
    prediction = model.predict(image_reshaped)
    pred_label = np.argmax(prediction)

    # Show prediction
    st.write("### Prediction Output:", prediction)

    if pred_label == 1:
        st.success("✔ The person is **wearing a mask**!")
    else:
        st.error("✘ The person is **not wearing a mask**.")
