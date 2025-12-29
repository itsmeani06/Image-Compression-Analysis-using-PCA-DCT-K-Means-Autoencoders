import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct
from PIL import Image
import os
import streamlit as st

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

def dct_compress_and_display(image_path, compression_ratio=0.1):
    """
    Compress an image using DCT and display the results.

    Parameters:
        image_path (str): Path to the input image.
        compression_ratio (float): Ratio to determine the cutoff for compression.
    """
    # Load the image
    image = Image.open(image_path)

    # Convert the image to a numpy array
    image_array = np.array(image)

    # Display the original image details
    st.write("### Original Image")
    st.image(image_array, caption=f"Original Image ({image_array.shape[1]}x{image_array.shape[0]})", use_column_width=True)
    original_size = os.path.getsize(image_path) / 1024  # Size in KB
    st.write(f"Original Image Size: {original_size:.2f} KB")

    # Apply DCT compression
    compressed_image_array = apply_dct_compression(image_array, compression_ratio=compression_ratio)

    # Save and display the compressed image
    compressed_image = Image.fromarray(compressed_image_array)
    compressed_image_path = "compressed_image.jpg"
    compressed_image.save(compressed_image_path)
    compressed_size = os.path.getsize(compressed_image_path) / 1024  # Size in KB

    st.write("### Compressed Image")
    st.image(compressed_image_array, caption=f"Compressed Image ({compressed_image_array.shape[1]}x{compressed_image_array.shape[0]})", use_column_width=True)
    st.write(f"Compressed Image Size: {compressed_size:.2f} KB")

    # Display size comparison
    st.write("### Size Comparison")
    st.write(f"Original Size: {original_size:.2f} KB")
    st.write(f"Compressed Size: {compressed_size:.2f} KB")
    st.write(f"Compression Ratio: {(compressed_size / original_size) * 100:.2f}%")

# Example usage in Streamlit
if __name__ == "__main__":
    st.title("DCT Image Compression")
    st.write("Upload an image to compress it using the Discrete Cosine Transform (DCT).")

    uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Save the uploaded file temporarily
        input_image_path = "uploaded_image.jpg"
        with open(input_image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Select compression ratio
        compression_ratio = st.slider("Select Compression Ratio", min_value=0.01, max_value=1.0, value=0.1, step=0.01)

        # Compress and display the image
        dct_compress_and_display(input_image_path, compression_ratio=compression_ratio)