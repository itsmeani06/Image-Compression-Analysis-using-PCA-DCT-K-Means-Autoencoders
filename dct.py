import streamlit as st
import numpy as np
from scipy.fftpack import dct, idct
from PIL import Image
import os
import tempfile

def apply_dct_compression(image_array, compression_ratio=0.5):
    """
    Apply DCT compression to an image array.

    Parameters:
        image_array (numpy.ndarray): Input image array.
        compression_ratio (float): Ratio to determine the cutoff for compression.

    Returns:
        numpy.ndarray: Compressed image array.
    """
    # Convert to float for DCT computation
    image_float = image_array.astype(float)

    # Apply DCT to each channel (R, G, B)
    dct_transformed = np.zeros_like(image_float)
    for i in range(3):  # Assuming RGB channels
        dct_transformed[:, :, i] = dct(dct(image_float[:, :, i], axis=0, norm='ortho'), axis=1, norm='ortho')

    # Zero out small coefficients for compression
    cutoff = int(dct_transformed.shape[0] * compression_ratio)
    dct_transformed[cutoff:, cutoff:, :] = 0

    # Apply inverse DCT to reconstruct the image
    idct_reconstructed = np.zeros_like(dct_transformed)
    for i in range(3):
        idct_reconstructed[:, :, i] = idct(idct(dct_transformed[:, :, i], axis=0, norm='ortho'), axis=1, norm='ortho')

    # Clip values to the valid range (0-255) and convert back to uint8
    compressed_image_array = np.clip(idct_reconstructed, 0, 255).astype(np.uint8)

    return compressed_image_array

def main():
    st.title("DCT-Based Image Compression")
    st.write("Upload an image and adjust the compression ratio to compress the image using Discrete Cosine Transform (DCT).")

    # File uploader for the image
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        # Calculate the size of the uploaded file directly
        uploaded_file.seek(0, os.SEEK_END)  # Move to the end of the file
        original_size_kb = uploaded_file.tell() / 1024  # Get file size in KB
        uploaded_file.seek(0)  # Reset the pointer to the beginning of the file

        # Load the uploaded image
        original_image = Image.open(uploaded_file).convert("RGB")  # Ensure the image is RGB
        original_image_array = np.array(original_image)

        st.write("### Original Image")
        st.image(original_image, caption="Original Image", use_container_width=True)
        st.write(f"**Original Image Size**: {original_size_kb:.2f} KB")
        st.write(f"**Original Image Dimensions**: {original_image_array.shape}")

        # Slider for compression ratio
        compression_ratio = st.slider(
            "Compression Ratio (Lower value means higher compression)", min_value=0.1, max_value=1.0, value=0.5, step=0.1
        )

        # Apply DCT compression
        st.write("### Compressing the Image...")
        compressed_image_array = apply_dct_compression(original_image_array, compression_ratio=compression_ratio)
        compressed_image = Image.fromarray(compressed_image_array)

        # Save the compressed image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmpfile:
            compressed_image_path = tmpfile.name
            compressed_image.save(compressed_image_path, format="JPEG", quality=85)

        # Calculate compressed image size correctly
        compressed_size_kb = os.path.getsize(compressed_image_path) / 1024

        # Display the compressed image and its size
        st.write("### Compressed Image")
        st.image(compressed_image, caption="Compressed Image", use_container_width=True)
        st.write(f"**Compressed Image Size**: {compressed_size_kb:.2f} KB")
        st.write(f"**Compressed Image Dimensions**: {compressed_image_array.shape}")

        # Side-by-side comparison
        st.write("### Original vs. Compressed Comparison")
        col1, col2 = st.columns(2)
        with col1:
            st.image(original_image, caption=f"Original Image\nSize: {original_size_kb:.2f} KB", use_container_width=True)
        with col2:
            st.image(compressed_image, caption=f"Compressed Image\nSize: {compressed_size_kb:.2f} KB", use_container_width=True)

        # Clean up temporary file
        os.remove(compressed_image_path)
    else:
        st.write("Please upload an image to proceed.")
