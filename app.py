import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# ===============================
# CONFIG PAGE
# ===============================
st.set_page_config(
    page_title="Helmet Detection System",
    layout="centered"
)

st.title("🪖 Helmet Detection System")
st.write(
    "Aplikasi deteksi penggunaan helm menggunakan model YOLOv8."
)

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    return YOLO("model/best.pt")

model = load_model()

# ===============================
# IMAGE UPLOAD
# ===============================
uploaded_file = st.file_uploader(
    "Upload gambar pengendara motor",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar Asli", use_column_width=True)

    if st.button("🔍 Deteksi Helm"):
        with st.spinner("Sedang melakukan deteksi..."):
            # Convert PIL → OpenCV
            img = np.array(image)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            # Inference
            results = model.predict(
                source=img,
                conf=0.5,
                save=False
            )

            # Visualisasi hasil
            for r in results:
                result_img = r.plot()
                result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

            st.image(
                result_img,
                caption="Hasil Deteksi",
                use_column_width=True
            )

            st.success("Deteksi selesai!")
