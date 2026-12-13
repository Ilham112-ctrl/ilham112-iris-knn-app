from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Klasifikasi Iris dengan KNN", page_icon="🌸")

@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / "model_iris_knn.joblib")
    
paket = muat_model()
model, fitur, batas = paket["model"], paket["fitur"], paket["batas"]

st.title("🌸 Klasifikasi Bunga Iris dengan KNN")
st.write(
    "Masukkan ukuran bunga (dalam cm), lalu klik **Prediksi** untuk mengetahui "
    "jenisnya. Model: K-Nearest Neighbors "
    f"(K = {paket['k']}), akurasi data uji {paket['akurasi']:.2f}%."
)

label = {
    "sepal length": "Panjang sepal (cm)",
    "sepal width": "Lebar sepal (cm)",
    "petal length": "Panjang petal (cm)",
    "petal width": "Lebar petal (cm)",
}

with st.form("form_prediksi"):
    nilai = {}
    kol = st.columns(2)
    for i, f in enumerate(fitur):
        lo, hi = batas[f]
        with kol[i % 2]:
            nilai[f] = st.number_input(
                label.get(f, f),
                min_value=0.0,
                max_value=round(hi * 2, 1),
                value=round((lo + hi) / 2, 1),
                step=0.1,
                format="%.1f",
            )
    kirim = st.form_submit_button("Prediksi")

if kirim:
    data = pd.DataFrame([nilai], columns=fitur)
    hasil = model.predict(data)[0]
    st.success(f"Prediksi: **{hasil}**")

    proba = pd.DataFrame(
        {"Kelas": model.classes_, "Probabilitas (%)": model.predict_proba(data)[0] * 100}
    )
    st.dataframe(proba, hide_index=True, width="stretch")

    # Peringatan jika input di luar rentang data latih
    luar = [label.get(f, f) for f in fitur if not batas[f][0] <= nilai[f] <= batas[f][1]]
    if luar:
        st.warning("Nilai di luar rentang data latih untuk: " + ", ".join(luar))

with st.expander("Tentang model"):
    st.write(
        "Fitur distandarisasi dengan StandardScaler, lalu diklasifikasi oleh KNN. "
        "Data: Iris (UCI Machine Learning Repository), pembagian 80:20."
    )
