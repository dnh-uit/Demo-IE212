# Thư mục `data/py312/` — Môi Trường Python 3.12 (Spark & Streamlit)

Thư mục này chứa môi trường Python 3.12 cài sẵn các thư viện đồng bộ giữa lúc huấn luyện và suy luận (`xgboost==3.4.1`, `catboost==1.2.10`, `scikit-learn`, `pandas`, `pyarrow`, `joblib`, `kafka-python`, `streamlit`), được chia sẻ qua volume `/opt/spark/data/py312` cho cả `spark-master`, `spark-worker-1` và `spark-worker-2`.

👉 **Tải tệp `py312_env.tar.gz` tại:** [Link Google Drive Demo IE212](https://drive.google.com/file/d/1Z_RUdycF_eAIsg-MhNxkdqgstJuMXepr/view?usp=drive_link)

## Cách giải nén (Bắt buộc giải nén trong Docker)
> **Lưu ý quan trọng:** Không giải nén tệp `.tar.gz` trực tiếp bằng phần mềm trên Windows (WinRAR/7-Zip) vì sẽ làm hỏng các **Linux symlink**, khiến Spark không thể gọi `/opt/spark/data/py312/bin/python`.

1. Di chuyển tệp `py312_env.tar.gz` vào thư mục `data/`:
   ```powershell
   Move-Item -Force py312_env.tar.gz data/
   ```
2. Khởi động cụm Docker và giải nén bằng `tar` bên trong container `spark-master`:
   ```powershell
   docker compose up -d
   docker compose exec spark-master tar -xzf /opt/spark/data/py312_env.tar.gz -C /opt/spark/data
   ```
3. Kiểm tra môi trường đã sẵn sàng:
   ```powershell
   docker compose exec spark-master /opt/spark/data/py312/bin/python -c "import xgboost, catboost, streamlit; print('OK! XGB:', xgboost.__version__, 'CB:', catboost.__version__)"
   ```
