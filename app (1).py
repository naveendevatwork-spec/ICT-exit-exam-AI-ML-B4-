import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = "/content/waste_cnn.keras"
LABELS_PATH = "/content/class_names.json"

st.set_page_config(page_title="Waste Classifier", page_icon="♻️")

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH) as f:
        metadata = json.load(f)
    return model, metadata["class_names"], tuple(metadata["image_size"])

model, class_names, image_size = load_assets()

page = st.sidebar.radio("Navigate", ["Home", "Predict", "About"])

if page == "Home":
    st.title("♻️ Waste Material Classifier")
    st.write(
        "Upload an image of a waste item to see which category the "
        "custom CNN predicts."
    )
    st.write("The model classifies images as cardboard, glass, metal, paper, plastic, or trash.")
    st.info("The model achieved 61.8% accuracy on the held-out test set.")

elif page == "Predict":
    st.title("Classify a waste image")
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        # Match the model's training preprocessing: resize and scale pixels to 0–1.
        pixels = np.asarray(image)
        pixels = tf.image.resize(pixels, image_size)
        pixels = tf.cast(pixels, tf.float32) / 255.0
        batch = tf.expand_dims(pixels, axis=0)

        probabilities = model.predict(batch, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))

        st.subheader(f"Prediction: {class_names[predicted_index]}")
        st.metric(
            "Confidence in predicted category",
            f"{probabilities[predicted_index] * 100:.1f}%"
        )

        probability_table = pd.DataFrame({
            "Category": class_names,
            "Probability": probabilities * 100,
        }).sort_values("Probability", ascending=False)

        st.subheader("Probability for each category")
        st.bar_chart(probability_table.set_index("Category"))
        st.dataframe(
            probability_table.assign(
                Probability=probability_table["Probability"].map(
                    lambda value: f"{value:.1f}%"
                )
            ),
            hide_index=True,
            use_container_width=True,
        )

elif page == "About":
    st.title("About the dataset and model")
    st.write("""
    **Dataset:** 2,527 images across six waste categories:
    cardboard, glass, metal, paper, plastic, and trash.

    **Data split:** 70% training, 15% validation, and 15% testing,
    using stratified splits.

    **Model:** A custom convolutional neural network (CNN), trained with
    resized 160 × 160 RGB images. Pixel values are normalized to 0–1.
    Learning rate and dropout were tuned; the selected settings were
    learning rate 0.001 and dropout 0.5.

    **Test accuracy:** 61.8%. Results vary by category; trash recognition
    was particularly weak, so predictions should be treated as estimates.
    """)
