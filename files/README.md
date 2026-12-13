# Klasifikasi Iris dengan KNN (Streamlit)

## Jalankan lokal
    pip install -r requirements.txt
    python train_model.py        # membuat model_iris_knn.joblib
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Upload semua file di folder ini ke repository GitHub (termasuk model_iris_knn.joblib).
2. Buka https://share.streamlit.io, login dengan GitHub.
3. Klik "Create app", pilih repo, branch, dan isi Main file path: app.py
4. Klik Deploy.
