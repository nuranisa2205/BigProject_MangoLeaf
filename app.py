import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Diagnosis Penyakit Daun Mangga", page_icon="🥭", layout="wide")

CFG = core.load_config()
CLASSES = CFG['classes']
INFO = {
    'Anthracnose': ('Antraknosa', 'Bercak cokelat hingga hitam pada daun.'),
    'Gall Midge': ('Gall Midge (puru daun)', 'Bintil atau benjolan kecil pada daun.'),
    'Healthy': ('Daun sehat', 'Tidak tampak gejala penyakit pada daun.'),
    'Powdery Mildew': ('Embun tepung', 'Lapisan putih seperti tepung pada permukaan daun.'),
    'Sooty Mould': ('Jamur jelaga', 'Lapisan gelap kehitaman yang menutupi permukaan daun.'),
}


@st.cache_resource(show_spinner="Memuat model...")
def get_models():
    return core.load_models(CFG)


model, grad_model = get_models()

st.title("Diagnosis Penyakit Daun Mangga")
st.caption(f"Model {CFG['arch']} · skenario preprocessing {CFG['scenario']} · visualisasi Grad-CAM")

with st.sidebar:
    st.header("Pengaturan")
    threshold = st.slider("Ambang keyakinan minimum", 0.30, 0.95, 0.70, 0.05,
                          help="Di bawah nilai ini, hasil ditandai sebagai kurang yakin.")
    st.header("Tips foto")
    st.markdown("- Foto **satu daun** saja\n- Latar polos dan terang\n- Cahaya cukup, tidak buram\n"
                "- Daun memenuhi sebagian besar bingkai")
    st.info("Model dilatih dengan dataset MangoLeafBD (kebun di Bangladesh, daun tunggal di latar polos). "
            "Hasil adalah diagnosis awal, bukan pengganti ahli pertanian.")

source = st.radio("Sumber gambar", ["Kamera", "Unggah foto"], horizontal=True)
if source == "Kamera":
    file = st.camera_input("Arahkan kamera ke satu daun mangga lalu ambil foto")
