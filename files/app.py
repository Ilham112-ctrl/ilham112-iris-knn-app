from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Demo Machine Learning", layout="wide")

BASE = Path(__file__).parent

DATASETS = {
    "Iris": {
        "file": "iris.csv",
        "info": "Klasifikasi jenis bunga iris dari ukuran sepal dan petal.",
        "label": {
            "sepal length": "Panjang sepal (cm)",
            "sepal width": "Lebar sepal (cm)",
            "petal length": "Panjang petal (cm)",
            "petal width": "Lebar petal (cm)",
        },
        "kelas": {},
    },
    "Balance Scale": {
        "file": "balance_scale.csv",
        "info": "Klasifikasi posisi timbangan dari berat dan jarak beban di kiri dan kanan (nilai 1-5).",
        "label": {
            "left-weight": "Berat kiri (1-5)",
            "left-distance": "Jarak kiri (1-5)",
            "right-weight": "Berat kanan (1-5)",
            "right-distance": "Jarak kanan (1-5)",
        },
        "kelas": {"L": "L (kiri lebih berat)", "B": "B (seimbang)", "R": "R (kanan lebih berat)"},
    },
}

ALGORITMA = {
    "K-Nearest Neighbors (KNN)": {"param": "K", "rentang": range(1, 21)},
    "Decision Tree": {"param": "Max depth", "rentang": range(1, 21)},
    "Naive Bayes (Gaussian)": {"param": None, "rentang": [0]},
}

SKENARIO = {"80:20": 0.20, "70:30": 0.30, "60:40": 0.40}


# ------------------------------------------------------------------ fungsi
@st.cache_data
def muat_data(ds):
    df = pd.read_csv(BASE / DATASETS[ds]["file"])
    return df.drop(columns="class"), df["class"].astype(str)


def buat_model(algo, p):
    if algo.startswith("K-Nearest"):
        return Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=p))])
    if algo == "Decision Tree":
        return DecisionTreeClassifier(max_depth=p, random_state=42)
    return GaussianNB()


@st.cache_data
def bagi(ds, skenario):
    X, y = muat_data(ds)
    return train_test_split(X, y, test_size=SKENARIO[skenario], random_state=42, stratify=y)


@st.cache_data
def eksperimen(ds, algo):
    baris = []
    for sk in SKENARIO:
        X_tr, X_te, y_tr, y_te = bagi(ds, sk)
        for p in ALGORITMA[algo]["rentang"]:
            m = buat_model(algo, p).fit(X_tr, y_tr)
            baris.append({"Skenario": sk, "Param": p, "Akurasi": accuracy_score(y_te, m.predict(X_te)) * 100})
    return pd.DataFrame(baris)


@st.cache_resource
def latih(ds, algo, skenario, p):
    X_tr, _, y_tr, _ = bagi(ds, skenario)
    return buat_model(algo, p).fit(X_tr, y_tr)


def cari_terbaik(hasil):
    """Akurasi tertinggi per skenario; bila sama, parameter terkecil."""
    return (
        hasil.sort_values(["Akurasi", "Param"], ascending=[False, True])
        .groupby("Skenario", sort=False)
        .head(1)
        .set_index("Skenario")
    )


def teks_param(algo, p):
    nama = ALGORITMA[algo]["param"]
    return f"{nama} = {int(p)}" if nama else "-"


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    ds = st.selectbox("Dataset", list(DATASETS))
    algo = st.selectbox("Algoritma", list(ALGORITMA))
    X, y = muat_data(ds)
    st.caption(DATASETS[ds]["info"])
    st.write(f"**{len(X)}** data · **{X.shape[1]}** fitur · **{y.nunique()}** kelas")
    st.dataframe(y.value_counts().rename("Jumlah"), width="stretch")

cfg = ALGORITMA[algo]
FITUR = list(X.columns)
LABEL = DATASETS[ds]["label"]
NAMA_KELAS = DATASETS[ds]["kelas"]
hasil = eksperimen(ds, algo)
terbaik = cari_terbaik(hasil)

st.title("📊 Demo Machine Learning")
st.caption("Kelompok 6 - Teknik Informatika")
st.caption(f"Dataset **{ds}** · Algoritma **{algo}**")

tab_pred, tab_eks, tab_bandingan = st.tabs(["🔮 Prediksi", "📊 Hasil Eksperimen", "⚖️ Perbandingan Algoritma"])

# ---------------------------------------------------------------- PREDIKSI
with tab_pred:
    kiri, kanan = st.columns([3, 2])

    with kanan:
        st.subheader("Pengaturan model")
        sk = st.selectbox("Skenario split (Train : Test)", list(SKENARIO), key=f"sk_pred_{ds}_{algo}")
        if cfg["param"]:
            p = st.slider(cfg["param"], 1, 20, int(terbaik.loc[sk, "Param"]), key=f"p_pred_{ds}_{algo}_{sk}")
        else:
            p = 0
            st.info("Naive Bayes tidak memiliki parameter yang perlu diatur.")
        model = latih(ds, algo, sk, p)
        _, X_te, _, y_te = bagi(ds, sk)
        st.metric("Akurasi pada data uji", f"{accuracy_score(y_te, model.predict(X_te)) * 100:.2f}%")
        st.caption(
            f"Terbaik untuk skenario {sk}: {teks_param(algo, terbaik.loc[sk, 'Param'])} "
            f"(akurasi {terbaik.loc[sk, 'Akurasi']:.2f}%)."
        )

    with kiri:
        st.subheader("Input data")
        with st.form(f"form_{ds}"):
            nilai = {}
            kol = st.columns(2)
            for i, f in enumerate(FITUR):
                lo, hi = X[f].min(), X[f].max()
                with kol[i % 2]:
                    if (X[f] % 1 == 0).all():
                        nilai[f] = st.slider(LABEL.get(f, f), int(lo), int(hi), int((lo + hi) // 2), key=f"in_{ds}_{f}")
                    else:
                        nilai[f] = st.number_input(
                            LABEL.get(f, f), min_value=0.0, max_value=round(float(hi) * 2, 1),
                            value=round(float((lo + hi) / 2), 1), step=0.1, format="%.1f", key=f"in_{ds}_{f}",
                        )
            kirim = st.form_submit_button("Prediksi")

        if kirim:
            data = pd.DataFrame([nilai], columns=FITUR)
            pred = model.predict(data)[0]
            st.success(f"Prediksi: **{NAMA_KELAS.get(pred, pred)}**")
            proba = pd.DataFrame({
                "Kelas": [NAMA_KELAS.get(c, c) for c in model.classes_],
                "Probabilitas (%)": model.predict_proba(data)[0] * 100,
            })
            st.dataframe(proba, hide_index=True, width="stretch")
            luar = [LABEL.get(f, f) for f in FITUR if not X[f].min() <= nilai[f] <= X[f].max()]
            if luar:
                st.warning("Nilai di luar rentang data latih untuk: " + ", ".join(luar))

# -------------------------------------------------------------- EKSPERIMEN
with tab_eks:
    if cfg["param"]:
        st.subheader(f"Akurasi untuk {cfg['param']} = 1 sampai 20")
        pivot = hasil.pivot(index="Param", columns="Skenario", values="Akurasi")[list(SKENARIO)]
        st.line_chart(pivot, x_label=cfg["param"], y_label="Akurasi (%)")
    else:
        st.subheader("Akurasi tiap skenario")
        st.bar_chart(hasil.set_index("Skenario")["Akurasi"], y_label="Akurasi (%)")

    st.subheader("Hasil terbaik tiap skenario")
    tabel = pd.DataFrame({
        "Skenario": terbaik.index,
        "Parameter": [teks_param(algo, v) for v in terbaik["Param"]],
        "Akurasi (%)": terbaik["Akurasi"].round(2).values,
    })
    st.dataframe(tabel, hide_index=True, width="stretch")
    if cfg["param"]:
        st.caption("Jika beberapa nilai sama baiknya, dipilih parameter terkecil.")

    st.subheader("Evaluasi detail")
    c1, c2 = st.columns(2)
    sk_e = c1.selectbox("Skenario", list(SKENARIO), key=f"sk_eval_{ds}_{algo}")
    if cfg["param"]:
        p_e = c2.slider(cfg["param"], 1, 20, int(terbaik.loc[sk_e, "Param"]), key=f"p_eval_{ds}_{algo}_{sk_e}")
    else:
        p_e = 0

    m = latih(ds, algo, sk_e, p_e)
    _, X_te, _, y_te = bagi(ds, sk_e)
    y_pred = m.predict(X_te)
    st.write(f"Data latih: **{len(X) - len(X_te)}** · Data uji: **{len(X_te)}** · "
             f"Akurasi: **{accuracy_score(y_te, y_pred) * 100:.2f}%**")

    a, b = st.columns(2)
    with a:
        st.markdown("**Classification report**")
        rep = pd.DataFrame(classification_report(y_te, y_pred, output_dict=True, zero_division=0)).T.round(3)
        st.dataframe(rep, width="stretch")
    with b:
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

# -------------------------------------------------------------- PERBANDINGAN
with tab_bandingan:
    st.subheader(f"Perbandingan algoritma pada dataset {ds}")
    st.caption("Setiap algoritma memakai parameter terbaiknya pada tiap skenario.")
    baris, ringkas = [], {}
    for a_nama in ALGORITMA:
        tb = cari_terbaik(eksperimen(ds, a_nama))
        ringkas[a_nama] = tb["Akurasi"].reindex(list(SKENARIO))
        for s in SKENARIO:
            baris.append({
                "Algoritma": a_nama,
                "Skenario": s,
                "Parameter terbaik": teks_param(a_nama, tb.loc[s, "Param"]),
                "Akurasi (%)": round(tb.loc[s, "Akurasi"], 2),
            })
    st.bar_chart(pd.DataFrame(ringkas), y_label="Akurasi (%)")
    st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")

with st.expander("Tentang aplikasi"):
    st.write(
        "Pembagian data memakai `random_state=42` dan `stratify`, sama seperti notebook. "
        "KNN memakai StandardScaler; Decision Tree dan Naive Bayes dipakai langsung tanpa scaling."
    )
