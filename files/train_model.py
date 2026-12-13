"""Latih model KNN Iris (sama seperti notebook) lalu simpan ke model_iris_knn.joblib.
Jalankan sekali:  python train_model.py
"""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

K = 1  # sama dengan model final di notebook (Iris, 80:20, K=1)

try:
    # Sama seperti notebook: dataset UCI id=53
    from ucimlrepo import fetch_ucirepo
    iris = fetch_ucirepo(id=53)
    X = iris.data.features.apply(pd.to_numeric)
    y = iris.data.targets.iloc[:, 0]
    sumber = "UCI (ucimlrepo)"
except Exception:
    # Cadangan bila tidak ada internet
    from sklearn.datasets import load_iris
    d = load_iris(as_frame=True)
    X = d.data
    y = d.target.map(dict(enumerate(["Iris-setosa", "Iris-versicolor", "Iris-virginica"])))
    sumber = "scikit-learn (cadangan)"

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=K)),
])
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test)) * 100
print(f"Sumber data : {sumber}")
print(f"K           : {K}")
print(f"Akurasi uji : {acc:.2f}%")

joblib.dump(
    {"model": model, "akurasi": acc, "k": K, "fitur": list(X.columns),
     "batas": {c: (float(X[c].min()), float(X[c].max())) for c in X.columns}},
    "model_iris_knn.joblib",
)
print("Model tersimpan: model_iris_knn.joblib")
