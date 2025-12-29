#!/usr/bin/env python
# coding: utf-8

import streamlit as st
from skimage import io
import numpy as np
from PIL import Image
import os
import tempfile
import random

# Functions for K-Means clustering
def init_centroids(X, K):
    centroids = random.sample(list(X), K)
    return np.array(centroids)

def closest_centroids(X, centroids):
    K = centroids.shape[0]
    distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    idx = np.argmin(distances, axis=1)
    return idx

def compute_centroids(X, idx, K):
    centroids = np.array([X[idx == i].mean(axis=0) for i in range(K)])
    return centroids

def run_kMeans(X, initial_centroids, max_iters):
    centroids = initial_centroids
    for _ in range(max_iters):
        idx = closest_centroids(X, centroids)
        centroids = compute_centroids(X, idx, len(centroids))
    return centroids, idx

def main():
    # Streamlit app starts here
    st.title("K-Means Image Compression")
    st.write("Upload an image and adjust the parameters to see K-Means compression in action.")

    # File uploader for the image
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        # Load the image
        image = io.imread(uploaded_file)
        rows, cols = image.shape[0], image.shape[1]

        # Display the original image and its size
        st.image(image, caption="Original Image", use_container_width=True)
        st.write(f"Original Image Dimensions: {image.shape}")
        st.write(f"Original Image Size: {uploaded_file.size / 1024:.2f} KB")

        # K-Means parameters
        K = st.slider("Number of Clusters (K)", min_value=2, max_value=100, value=30)
        max_iters = st.slider("Maximum Iterations", min_value=10, max_value=100, value=50)

        # Normalize and reshape the image
        image_normalized = image / 255.0
        X = image_normalized.reshape(rows * cols, 3)

        # Run K-Means
        st.write("Compressing the image...")
        initial_centroids = init_centroids(X, K)
        centroids, idx = run_kMeans(X, initial_centroids, max_iters)

        # Reconstruct the compressed image
        X_recovered = centroids[idx]
        X_recovered = X_recovered.reshape(rows, cols, 3)
        compressed_image = (X_recovered * 255).astype(np.uint8)

        # Save the compressed image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmpfile:
            compressed_image_path = tmpfile.name
            compressed_pil = Image.fromarray(compressed_image)
            compressed_pil.save(compressed_image_path, format="JPEG", quality=85)

        # Display the compressed image and its size
        st.image(compressed_image, caption="Compressed Image", use_container_width=True)
        st.write(f"Compressed Image Dimensions: {X_recovered.shape}")
        st.write(f"Compressed Image Size: {os.path.getsize(compressed_image_path) / 1024:.2f} KB")

        # Side-by-side comparison
        st.write("### Original vs. Compressed")
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original Image", use_container_width=True)
        with col2:
            st.image(compressed_image, caption="Compressed Image", use_container_width=True)

        # Remove the temporary file
        os.remove(compressed_image_path)
