import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import os
from PIL import Image

# Set page layout and aesthetics
st.set_page_config(page_title="COVID-19 Diagnostic Assistant", page_icon="🩺", layout="centered")

st.title("🩺 COVID-19 & Pulmonary Disease Diagnostic Tool")
st.markdown("""
Upload a chest X-ray image (JPG, JPEG, or PNG) to get immediate visual diagnostic analysis
from our optimized **VGG16 Transfer Learning model**.
""")

# Define the resource paths based on saved streamlit assets
MODEL_PATH = 'streamlit_assets/best_vgg_model.keras'
METADATA_PATH = 'streamlit_assets/vgg_metadata.pkl'

# Load resources securely using Streamlit's caching
@st.cache_resource
def load_model_and_metadata():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METADATA_PATH):
        return None, None

    # Load the Keras sequential model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load configuration dictionary
    with open(METADATA_PATH, 'rb') as f:
        metadata = pickle.load(f)

    return model, metadata

try:
    model, metadata = load_model_and_metadata()
except Exception as e:
    st.error(f"Failed to load assets: {e}")
    model, metadata = None, None

if model is None or metadata is None:
    st.error("🚨 Required diagnostic assets are missing! Please check that `streamlit_assets/` exists and contains your trained model and metadata.")
else:
    st.success(f"🎯 Loaded Model: {metadata['model_architecture']} successfully!")

    # Handle user image uploading
    uploaded_file = st.file_uploader("Upload Chest X-ray Image", type=['png', 'jpg', 'jpeg'])

    if uploaded_file is not None:
        # Open image
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Radiograph', use_container_width=True)

        # Preprocess using parameters stored in pickle metadata
        with st.spinner('Preparing image and extracting diagnostic parameters...'):
            target_size = tuple(metadata['target_image_size'])
            image_resized = image.resize(target_size)
            img_array = np.array(image_resized, dtype=np.float32)

            # Apply normalization scaling factor safely
            img_array *= metadata['normalization_scale']
            img_batch = np.expand_dims(img_array, axis=0)

        # Run Model Inference
        if st.button('Generate Diagnostic Report', type='primary'):
            with st.spinner('Analyzing patterns with convolutional filters...'):
                predictions = model.predict(img_batch)[0]
                predicted_idx = np.argmax(predictions)
                predicted_class = metadata['class_labels'][predicted_idx]
                confidence = predictions[predicted_idx] * 100

                # Render diagnostic output dynamically
                st.markdown("--- ")
                st.subheader("📊 Model Analysis Outcome")

                if predicted_class == 'Covid':
                    st.error(f"⚠️ Classification Alert: **{predicted_class}** detected with {confidence:.2f}% confidence.")
                elif predicted_class == 'Viral Pneumonia':
                    st.warning(f"⚠️ Classification Alert: **{predicted_class}** detected with {confidence:.2f}% confidence.")
                else:
                    st.success(f"✅ Classification Result: **{predicted_class}** lung structures observed with {confidence:.2f}% confidence.")

                # Progress bars displaying class-by-class probabilistic breakdown
                st.write("**Diagnostic Probabilities:**")
                for label, prob in zip(metadata['class_labels'], predictions):
                    st.write(f"{label}: {prob * 100:.2f}%")
                    st.progress(float(prob))
