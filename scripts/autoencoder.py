import tensorflow as tf
import numpy as np
from PIL import Image

# Load the pre-trained autoencoder model
MODEL_PATH = "models/autoencoder_model.keras"
autoencoder = tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(image_path):
    """
    Preprocess the image for the autoencoder.
    - Resizes to 128x128 (or the required input size of your model).
    - Normalizes pixel values between 0 and 1.
    """
    image = Image.open(image_path).convert("RGB")
    image = image.resize((128, 128))  # Change (128, 128) to your model's input size if different
    image_array = np.array(image) / 255.0
    return np.expand_dims(image_array, axis=0)  # Add batch dimension

def postprocess_image(image_array):
    """
    Postprocess the image output from the autoencoder.
    - Removes batch dimension.
    - Converts pixel values back to 0-255.
    - Converts array back to PIL Image.
    """
    image_array = np.squeeze(image_array)  # Remove batch dimension
    image_array = (image_array * 255).astype(np.uint8)
    return Image.fromarray(image_array)

def compress(image_path):
    """
    Compress the image using the autoencoder.
    - Preprocess the input image.
    - Pass through the autoencoder model.
    - Postprocess and return the compressed image.
    """
    # Preprocess the image
    input_image = preprocess_image(image_path)

    # Pass through the autoencoder
    compressed_image = autoencoder.predict(input_image)

    # Postprocess the output
    output_image = postprocess_image(compressed_image)
    return output_image
