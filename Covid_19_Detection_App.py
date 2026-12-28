import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
from PIL import Image

st.set_page_config(page_title="Chest X-Ray Classifier", layout="centered")

st.title("⚕️ Chest X-Ray Classification")
st.write("Upload a chest X-ray image to get a prediction from the trained VGG model.")

@st.cache_resource
def load_resources():
    try:
        model = tf.keras.models.load_model('best_vgg_model.keras', compile=False)
        with open('vgg_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        return model, metadata
    except Exception as e:
        st.error(f"Error loading model or metadata: {e}")
        return None, None

model, metadata = load_resources()

if model is not None:
    uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        # --- Image Validation for Chest X-Ray (Grayscale detection) ---
        img_np = np.array(image)
        is_valid_xray = True
        
        # Check if the image is grayscale or close to grayscale
        if len(img_np.shape) == 3 and img_np.shape[2] >= 3:
            r, g, b = img_np[:,:,0], img_np[:,:,1], img_np[:,:,2]
            channel_diff = np.mean(np.abs(r - g)) + np.mean(np.abs(g - b)) + np.mean(np.abs(r - b))
            # Check if color variation is high
            if channel_diff > 20:
                is_valid_xray = False

        if not is_valid_xray:
            st.warning("⚠️ The uploaded image appears to be a color photo. Please upload a valid grayscale Chest X-ray image.")
            st.image(
                image,
                caption='Uploaded Image (Warning: Might not be a valid X-ray)',
                alt='Uploaded image that may not be a chest X-ray',
                width="stretch",
            )
        else:
            st.image(
                image,
                caption='Uploaded Chest X-Ray',
                alt='Uploaded chest X-ray',
                width="stretch",
            )
            st.write("Classifying...")
            
            # Preprocess the image
            img = image.resize((224, 224))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Prediction
            predictions = model.predict(img_array)
            
            # Handle metadata mapping if classes exist
            classes = (
                metadata.get('class_labels', metadata.get('classes'))
                if metadata
                else None
            )
            
            if classes:
                class_idx = np.argmax(predictions[0])
                confidence = predictions[0][class_idx] * 100
                predicted_class = classes[class_idx]
                st.success(f"**Prediction:** {predicted_class} ({confidence:.2f}% confidence)")
            else:
                # Fallback for binary or simple outputs
                prob = predictions[0][0]
                if prob > 0.5:
                    st.success(f"**Result:** Positive ({prob*100:.2f}% probability)")
                else:
                    st.success(f"**Result:** Negative ({(1-prob)*100:.2f}% probability)")