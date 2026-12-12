# Diagnosis Penyakit Daun Mangga
Aplikasi Streamlit: klasifikasi penyakit daun mangga (MobileNetV2, skenario A) dengan Grad-CAM.
Input: kamera langsung atau unggah foto.

## Jalankan lokal (Python 3.13)
    pip install -r requirements.txt
    streamlit run app.py

## Deploy ke Streamlit Community Cloud
1. Upload semua file di folder ini ke repo GitHub (public), dengan app.py di root repo.
2. Buka share.streamlit.io, login dengan GitHub, klik Create app, pilih repo, branch, dan file app.py.
3. Buka Advanced settings, pilih Python 3.13 (sama dengan Colab tempat model dibuat), lalu Deploy.
4. Tunggu build selesai (beberapa menit karena TensorFlow). Salin link .streamlit.app untuk dosen.
