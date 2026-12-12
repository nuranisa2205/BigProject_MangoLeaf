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
if source.startswith("kamera"):
    file = st.camera_input("Arahkan kamera ke satu daun mangga lalu ambil foto")
    st.caption("Di HP, kamera di tab ini sering memakai kamera depan. Untuk kamera belakang, "
               "pilih \"Unggah foto\" lalu \"Ambil foto\".")
else:
    file = st.file_uploader("Pilih foto daun (JPG/PNG)", type=["jpg", "jpeg", "png"])

if file is None:
    st.stop()

try:
    rgb = core.read_image(file)
except Exception:
    st.error("File tidak bisa dibaca sebagai gambar. Coba foto lain.")
    st.stop()

x = core.prepare(rgb, CFG['scenario'])
probs, idx, heat = core.diagnose(grad_model, CFG['arch'], x)
label = CLASSES[idx]
conf = float(probs[idx])
name, desc = INFO.get(label, (label, ''))

tab_res, tab_pcd = st.tabs(["Hasil diagnosis", "Tahapan pengolahan citra"])

with tab_res:
    if not core.leaf_found(rgb):
        st.warning("Daun tidak terdeteksi dengan jelas pada foto. Hasil di bawah mungkin tidak akurat.")
    if conf < threshold:
        st.warning(f"Keyakinan model rendah ({conf:.0%}). Ulangi foto dengan tips di sidebar.")
    else:
        st.success(f"Prediksi: **{name}** (keyakinan {conf:.1%})")
    st.write(desc)

    c1, c2 = st.columns(2)
    c1.image(x.astype(np.uint8), caption="Citra masukan model (224×224)", width='stretch')
    c2.image(core.overlay(x.astype(np.uint8), heat), caption="Grad-CAM: area yang memengaruhi keputusan",
             width='stretch')

    order = np.argsort(probs)[::-1]
    table = pd.DataFrame({
        "Kelas": [INFO.get(CLASSES[i], (CLASSES[i],))[0] for i in order],
        "Probabilitas": [float(probs[i]) for i in order],
    })
    st.subheader("Probabilitas tiap kelas")
    st.bar_chart(table.set_index("Kelas"))
    st.caption("Peta panas merah/kuning menandai area yang paling berpengaruh. "
               "Jika hanya menyorot latar belakang, hasil perlu diragukan.")

with tab_pcd:
    st.caption("Ilustrasi tahapan pengolahan citra digital. Segmentasi dipakai model hanya jika skenario = C.")
    s = core.pipeline_steps(rgb)
    a, b, c = st.columns(3)
    a.image(s['resized'], caption="1. Resize 224×224", width='stretch')
    b.image(s['mask'], caption="2. Mask daun (HSV + threshold + morfologi)", width='stretch')
    c.image(s['segmented'], caption="3. Hasil segmentasi background", width='stretch')
    h, sa, v = st.columns(3)
    h.image(s['H'], caption="Kanal H (hue)", width='stretch', clamp=True)
    sa.image(s['S'], caption="Kanal S (saturation)", width='stretch', clamp=True)
    v.image(s['V'], caption="Kanal V (value)", width='stretch', clamp=True)
    st.subheader("Histogram RGB")
    st.line_chart(pd.DataFrame(s['hist']))
