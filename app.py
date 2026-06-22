import streamlit as st

st.set_page_config(page_title="Gesture Recognition System")

st.title("🖐 Gesture Recognition System")

st.write("""
This project recognizes hand gestures using:

- MediaPipe
- OpenCV
- Machine Learning
- Streamlit
""")

st.success("Model trained successfully!")

st.info("""
Run prediction locally using:

python predict.py
""")