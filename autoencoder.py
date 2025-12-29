import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# Load the pre-trained autoencoder model
autoencoder = load_model("autoencoder_model.keras")

# Preprocess the image to match model input shape
def preprocess_image(image):
    # Convert image to grayscale
    grayscale_image = image.convert("L")
    # Resize the image to 128x128
    resized_image = grayscale_image.resize((128, 128))
    # Convert image to numpy array and normalize
    image_array = np.array(resized_image).astype("float32") / 255.0
    # Add channel and batch dimensions
    image_array = np.expand_dims(image_array, axis=(0, -1))  # Shape: (1, 128, 128, 1)
    return image_array

# Display the compressed image
def display_compressed_image(image_array):
    # Remove batch and channel dimensions
    compressed_image = np.squeeze(image_array, axis=(0, -1))
    # Rescale pixel values to 0-255
    compressed_image = (compressed_image * 255).astype("uint8")
    return Image.fromarray(compressed_image)

# Streamlit app
def main():
    st.title("Image Compression with Autoencoder")
    st.write("Upload an image to compress it using the autoencoder model.")

    # File uploader
    uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        # Display the original image
        original_image = Image.open(uploaded_file)
        st.image(original_image, caption="Original Image", use_container_width=True)

        # Preprocess the image
        input_image = preprocess_image(original_image)

        # Generate compressed image
        compressed_image_array = autoencoder.predict(input_image)

        # Convert the compressed image to displayable format
        compressed_image = display_compressed_image(compressed_image_array)

        # Display the compressed image
        st.image(compressed_image, caption="Compressed Image", use_container_width=True)

if __name__ == "__main__":
    main()
