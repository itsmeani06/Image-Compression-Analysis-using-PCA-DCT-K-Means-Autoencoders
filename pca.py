import streamlit as st
from PIL import Image
from sklearn.decomposition import PCA
import numpy as np
import os
import tempfile

# Function to load and display image information
def load_image(img_file, display=True):
    # Open image and calculate file size from the uploaded file
    image = Image.open(img_file)
    img_file.seek(0, os.SEEK_END)  # Move to the end of the file to get its size
    image_size_kb = img_file.tell() / 1024  # File size in KB
    img_file.seek(0)  # Reset the pointer to the beginning of the file
    image_array = np.array(image)
    image_dimensions = image_array.shape

    # Display the image if required
    if display:
        st.image(image, caption="Original Image", use_container_width=True)

    # Display metadata
    st.write(f"**Image File Size**: {image_size_kb:.2f} KB")
    st.write(f"**Image Dimensions**: {image_dimensions}")
    return image, image_array, image_size_kb

# Function to perform PCA compression
def perform_pca(image_array, n_components):
    compressed_channels = []
    for channel in range(image_array.shape[-1]):  # Process each RGB channel separately
        channel_data = image_array[:, :, channel]
        pca = PCA(n_components=n_components, random_state=42)
        transformed = pca.fit_transform(channel_data)
        reconstructed = pca.inverse_transform(transformed)
        compressed_channels.append(reconstructed)
    compressed_image = np.stack(compressed_channels, axis=-1)
    return compressed_image.astype(np.uint8)

# Define a main() function for Streamlit
def main():
    st.title("PCA-Based Image Compression")
    st.write("Upload an image and adjust the PCA parameters to compress the image.")

    # File uploader for the image
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        # Load the image directly from the uploaded file
        st.write("### Original Image")
        original_image, image_array, original_size_kb = load_image(uploaded_file)

        # Get PCA parameters from the user
        n_components = st.slider(
            "Number of Principal Components (per channel)", min_value=1, max_value=100, value=1
        )

        # Perform PCA compression
        st.write("### Compressing the Image...")
        compressed_image = perform_pca(image_array, n_components)

        # Save the compressed image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmpfile:
            compressed_image_path = tmpfile.name
            compressed_image_pil = Image.fromarray(compressed_image)
            compressed_image_pil.save(compressed_image_path, format="JPEG", quality=85)

        # Calculate compressed image size
        compressed_size_kb = os.stat(compressed_image_path).st_size / 1024

        # Display compressed image and size
        st.write("### Compressed Image")
        st.image(compressed_image, caption="Compressed Image", use_container_width=True)
        st.write(f"**Compressed Image Dimensions**: {compressed_image.shape}")
        st.write(f"**Compressed Image File Size**: {compressed_size_kb:.2f} KB")

        # Side-by-side comparison
        st.write("### Original vs. Compressed Comparison")
        col1, col2 = st.columns(2)
        with col1:
            st.image(original_image, caption=f"Original Image\nSize: {original_size_kb:.2f} KB", use_container_width=True)
        with col2:
            st.image(compressed_image, caption=f"Compressed Image\nSize: {compressed_size_kb:.2f} KB", use_container_width=True)

        # Clean up temporary files
        os.remove(compressed_image_path)
    else:
        st.write("Please upload an image to proceed.")
