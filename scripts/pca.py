#!/usr/bin/env python
# coding: utf-8

from PIL import Image
from sklearn.decomposition import PCA
import numpy as np
import os
import matplotlib.pyplot as plt

# Function to load and display image information
def load_image(img_path, display=True):
    image = Image.open(img_path)
    image_size_kb = os.stat(img_path).st_size / 1024
    image_array = np.array(image)
    image_dimensions = image_array.shape

    if display:
        plt.imshow(image)
        plt.axis('off')
        plt.title("Original Image")
        plt.show()

    print(f"Image Size: {image_size_kb:.2f} KB")
    print(f"Image Dimensions: {image_dimensions}")
    return image_array, image_size_kb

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

# Function to compare original and compressed images
def compare_images(original_image, compressed_image, original_size_kb, compressed_path="compressed_img.jpg"):
    # Save and calculate compressed image size
    compressed_image_pil = Image.fromarray(compressed_image)
    compressed_image_pil.save(compressed_path, format="JPEG", quality=85)
    compressed_size_kb = os.stat(compressed_path).st_size / 1024

    # Display side-by-side comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Original image
    axes[0].imshow(original_image)
    axes[0].axis('off')
    axes[0].set_title(f"Original Image\nSize: {original_size_kb:.2f} KB")

    # Compressed image
    axes[1].imshow(compressed_image)
    axes[1].axis('off')
    axes[1].set_title(f"Compressed Image\nSize: {compressed_size_kb:.2f} KB")

    plt.tight_layout()
    plt.show()

    # Print compressed image size
    print(f"Compressed Image Dimensions: {compressed_image.shape}")
    print(f"Compressed Image Size: {compressed_size_kb:.2f} KB")

# Main workflow
image_path = "img.jpg"
image_array, original_size_kb = load_image(image_path)

# Perform PCA compression with 1 principal component per channel
compressed_image = perform_pca(image_array, n_components=1)

# Compare original and compressed images
compare_images(image_array, compressed_image, original_size_kb)
