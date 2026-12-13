"""Menyimpan dataset ke iris.csv dan balance_scale.csv (dipakai aplikasi web).
Jalankan sekali:  python train_model.py
"""
import itertools
import pandas as pd

FITUR_IRIS = ["sepal length", "sepal width", "petal length", "petal width"]
FITUR_BALANCE = ["left-weight", "left-distance", "right-weight", "right-distance"]


def ambil_uci(id_, fitur):
    from ucimlrepo import fetch_ucirepo
    d = fetch_ucirepo(id=id_)
    df = d.data.features.apply(pd.to_numeric).copy()
    df.columns = fitur
    df["class"] = d.data.targets.iloc[:, 0].values
    return df


# ---- Iris (UCI id=53)
try:
    iris = ambil_uci(53, FITUR_IRIS)
    sumber = "UCI"
except Exception:
    from sklearn.datasets import load_iris
    d = load_iris(as_frame=True)
    iris = d.data.copy()
    iris.columns = FITUR_IRIS
    iris["class"] = d.target.map(dict(enumerate(["Iris-setosa", "Iris-versicolor", "Iris-virginica"])))
    sumber = "scikit-learn (cadangan)"
iris.to_csv("iris.csv", index=False)
print(f"Iris          : {len(iris)} baris | sumber: {sumber}")

# ---- Balance Scale (UCI id=12)
try:
    bal = ambil_uci(12, FITUR_BALANCE)
    sumber = "UCI"
except Exception:
    # Dataset ini deterministik: semua kombinasi 1-5 untuk 4 fitur (625 baris).
    # Kelas ditentukan dengan membandingkan berat x jarak kiri dan kanan.
    baris = []
    for lw, ld, rw, rd in itertools.product(range(1, 6), repeat=4):
        kiri, kanan = lw * ld, rw * rd
        baris.append([lw, ld, rw, rd, "L" if kiri > kanan else "R" if kanan > kiri else "B"])
    bal = pd.DataFrame(baris, columns=FITUR_BALANCE + ["class"])
    sumber = "dibangkitkan dari aturan dataset (cadangan)"
bal.to_csv("balance_scale.csv", index=False)
print(f"Balance Scale : {len(bal)} baris | sumber: {sumber}")
