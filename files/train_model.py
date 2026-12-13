"""Menyimpan dataset Iris ke iris.csv (dipakai aplikasi web).
Jalankan sekali:  python train_model.py
"""
import pandas as pd

try:
    # Sama seperti notebook: dataset UCI id=53
    from ucimlrepo import fetch_ucirepo
    iris = fetch_ucirepo(id=53)
    df = iris.data.features.apply(pd.to_numeric).copy()
    df["class"] = iris.data.targets.iloc[:, 0]
    sumber = "UCI (ucimlrepo)"
except Exception:
    # Cadangan bila tidak ada internet
    from sklearn.datasets import load_iris
    d = load_iris(as_frame=True)
    df = d.data.copy()
    df.columns = ["sepal length", "sepal width", "petal length", "petal width"]
    df["class"] = d.target.map(dict(enumerate(["Iris-setosa", "Iris-versicolor", "Iris-virginica"])))
    sumber = "scikit-learn (cadangan)"

df.to_csv("iris.csv", index=False)
print(f"Sumber data: {sumber} | {df.shape[0]} baris tersimpan ke iris.csv")
