from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Klasifikasi Iris dengan KNN", page_icon="🌸", layout="wide")

SKENARIO = {"80:20": 0.20, "70:30": 0.30, "60:40": 0.40}
K_RANGE = range(1, 21)
LABEL = {
    "sepal length": "Panjang sepal (cm)",
    "sepal width": "Lebar sepal (cm)",
    "petal length": "Panjang petal (cm)",
    "petal width": "Lebar petal (cm)",
}


@st.cache_data
def muat_data():
    df = pd.read_csv(Path(__file__).parent / "iris.csv")
    return df.drop(columns="class"), df["class"]


X, y = muat_data()
FITUR = list(X.columns)


def buat_model(k):
    return Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))])


@st.cache_data
def bagi(skenario):
    return train_test_split(X, y, test_size=SKENARIO[skenario], random_state=42, stratify=y)


@st.cache_data
def eksperimen():
    baris = []
    for nama in SKENARIO:
        X_tr, X_te, y_tr, y_te = bagi(nama)
        for k in K_RANGE:
            m = buat_model(k).fit(X_tr, y_tr)
            baris.append({"Skenario": nama, "K": k, "Akurasi": accuracy_score(y_te, m.predict(X_te)) * 100})
    return pd.DataFrame(baris)


@st.cache_resource
def latih(skenario, k):
    X_tr, X_te, y_tr, y_te = bagi(skenario)
    return buat_model(k).fit(X_tr, y_tr)


hasil = eksperimen()
terbaik = (
    hasil.sort_values(["Akurasi", "K"], ascending=[False, True])
    .groupby("Skenario", sort=False)
    .head(1)
    .set_index("Skenario")
)

st.title("🌸 Klasifikasi Bunga Iris dengan KNN")
st.caption("K-Nearest Neighbors dengan StandardScaler · Dataset Iris (UCI) · 150 data, 3 kelas")

tab_prediksi, tab_eksperimen = st.tabs(["🔮 Prediksi", "📊 Hasil Eksperimen"])

# ---------------------------------------------------------------- PREDIKSI
with tab_prediksi:
    kiri, kanan = st.columns([3, 2])

    with kanan:
        st.subheader("Pengaturan model")
        skenario = st.selectbox("Skenario split (Train : Test)", list(SKENARIO), key="skenario_pred")
        k_terbaik = int(terbaik.loc[skenario, "K"])
        k = st.slider("Nilai K", 1, 20, k_terbaik, key="k_pred")
        model = latih(skenario, k)
        _, X_te, _, y_te = bagi(skenario)
        acc = accuracy_score(y_te, model.predict(X_te)) * 100
        st.metric("Akurasi pada data uji", f"{acc:.2f}%")
        st.caption(f"K terbaik skenario {skenario} adalah {k_terbaik} "
                   f"(akurasi {terbaik.loc[skenario, 'Akurasi']:.2f}%).")

    with kiri:
        st.subheader("Input data bunga")
        with st.form("form_prediksi"):
            nilai = {}
            kol = st.columns(2)
            for i, f in enumerate(FITUR):
                lo, hi = float(X[f].min()), float(X[f].max())
                with kol[i % 2]:
                    nilai[f] = st.number_input(
                        LABEL.get(f, f),
                        min_value=0.0,
                        max_value=round(hi * 2, 1),
                        value=round((lo + hi) / 2, 1),
                        step=0.1,
                        format="%.1f",
                    )
            kirim = st.form_submit_button("Prediksi")

        if kirim:
            data = pd.DataFrame([nilai], columns=FITUR)
            st.success(f"Prediksi: **{model.predict(data)[0]}**")
            proba = pd.DataFrame(
                {"Kelas": model.classes_, "Probabilitas (%)": model.predict_proba(data)[0] * 100}
            )
            st.dataframe(proba, hide_index=True, width="stretch")
            luar = [LABEL.get(f, f) for f in FITUR if not X[f].min() <= nilai[f] <= X[f].max()]
            if luar:
                st.warning("Nilai di luar rentang data latih untuk: " + ", ".join(luar))

# -------------------------------------------------------------- EKSPERIMEN
with tab_eksperimen:
    st.subheader("Akurasi KNN untuk K = 1 sampai 20")
    pivot = hasil.pivot(index="K", columns="Skenario", values="Akurasi")[list(SKENARIO)]
    st.line_chart(pivot, x_label="Nilai K", y_label="Akurasi (%)")

    st.subheader("K terbaik tiap skenario")
    tabel = terbaik.reset_index()[["Skenario", "K", "Akurasi"]]
    tabel.columns = ["Skenario", "K Terbaik", "Akurasi Terbaik (%)"]
    tabel["Akurasi Terbaik (%)"] = tabel["Akurasi Terbaik (%)"].round(2)
    st.dataframe(tabel, hide_index=True, width="stretch")
    st.caption("Jika beberapa nilai K sama baiknya, dipilih K terkecil.")

    st.subheader("Evaluasi detail")
    c1, c2 = st.columns(2)
    sk = c1.selectbox("Skenario", list(SKENARIO), key="skenario_eval")
    ke = c2.slider("Nilai K", 1, 20, int(terbaik.loc[sk, "K"]), key="k_eval")

    m = latih(sk, ke)
    _, X_te, _, y_te = bagi(sk)
    y_pred = m.predict(X_te)
    st.write(f"Data latih: **{len(X) - len(X_te)}** · Data uji: **{len(X_te)}** · "
             f"Akurasi: **{accuracy_score(y_te, y_pred) * 100:.2f}%**")

    kolom_a, kolom_b = st.columns(2)
    with kolom_a:
        st.markdown("**Classification report**")
        rep = pd.DataFrame(classification_report(y_te, y_pred, output_dict=True)).T.round(3)
        st.dataframe(rep, width="stretch")
    with kolom_b:
        st.markdown("**Confusion matrix**")
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        ConfusionMatrixDisplay(
            confusion_matrix(y_te, y_pred, labels=m.classes_), display_labels=m.classes_
        ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with st.expander("Tentang model"):
    st.write(
        "Fitur distandarisasi dengan StandardScaler, lalu diklasifikasi oleh KNN. "
        "Pembagian data memakai `random_state=42` dan `stratify`, sama seperti notebook."
    )
