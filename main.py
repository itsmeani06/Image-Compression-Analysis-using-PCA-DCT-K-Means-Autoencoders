import streamlit as st

# App Title
st.title("Image Compression Interface")
st.write("""
Select an image compression method to proceed. Each method provides its own interface for uploading images, 
performing compression, and displaying results.
""")

# Session State Initialization
if "current_screen" not in st.session_state:
    st.session_state.current_screen = "method_selection"  # Default screen

# Function to go back to method selection
def go_back():
    st.session_state.current_screen = "method_selection"

# Method Selection Screen
if st.session_state.current_screen == "method_selection":
    st.subheader("Choose a Compression Method")

    # Method Options
    methods = ["PCA", "DCT", "KMeans", "Autoencoder"]
    selected_method = st.selectbox("Select a method", methods)

    # Proceed Button
    if st.button("Proceed"):
        st.session_state.current_screen = selected_method.lower()  # Change screen based on the selection

# PCA Screen
elif st.session_state.current_screen == "pca":
    import pca
    st.button("Back to Method Selection", on_click=go_back)
    pca.main()  # Call the main function in pca.py

# DCT Screen
elif st.session_state.current_screen == "dct":
    import dct
    st.button("Back to Method Selection", on_click=go_back)
    dct.main()  # Call the main function in dct.py

# KMeans Screen
elif st.session_state.current_screen == "kmeans":
    import kmeans
    st.button("Back to Method Selection", on_click=go_back)
    kmeans.main()  # Call the main function in kmeans.py

# Autoencoder Screen
elif st.session_state.current_screen == "autoencoder":
    import autoencoder
    st.button("Back to Method Selection", on_click=go_back)
    autoencoder.main()  # Call the main function in autoencoder.py
