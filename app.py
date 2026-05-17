import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input

# Load trained model
model = load_model("deepfake_detector.h5")

# App title
st.title("AI Generated Image Detector")

st.write("Upload an image to check whether it is Real or AI-Generated.")

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file).convert("RGB")

    # Display image
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Resize image
    image = image.resize((128, 128))

    # Convert image to array
    img_array = img_to_array(image)

    # Add extra dimension
    img_array = np.expand_dims(img_array, axis=0)

    # EfficientNet preprocessing
    img_array = preprocess_input(img_array)

    # Prediction
    prediction = model.predict(img_array)[0][0]

    # Confidence score
    confidence = prediction * 100

    # Result
#     if prediction > 0.8:
#     REAL

# elif prediction < 0.2:
#     AI-GENERATED

# else:
#     UNCERTAIN / POSSIBLY AI
    if prediction > 0.7:
        st.success(f"REAL IMAGE ({confidence:.2f}% confidence)")
    elif prediction < 0.4:
        st.error(f"AI-GENERATED IMAGE ({100-confidence:.2f}% confidence)")
    else:
        st.error(f"UNCERTAIN/ POSSIBLY AI ({100-confidence:.2f}% confidence)")