# Thư mục `data/models/` — Bộ Trọng Số 6 Mô Hình ML

Các tệp trọng số mô hình có dung lượng lớn (vượt giới hạn 100 MB/tệp của GitHub) nên được lưu trên Google Drive.

👉 **Tải tệp `models.zip` tại:** [Link Google Drive Demo IE212](https://drive.google.com/file/d/1Juc9zfRKmkPYSizRPzubQJnidoatBBqY/view?usp=drive_link)

## Cách giải nén
Đặt `models.zip` ở thư mục gốc `Demo-IE212/` và chạy:
```powershell
tar -xf models.zip -C data
```

## Cấu trúc thư mục hợp lệ sau khi giải nén
Đảm bảo bên trong `data/models/` có đủ 6 thư mục con sau (mỗi thư mục bắt buộc có kèm `employer_counts.json`):

```text
data/models/
├── xgb/
│   ├── model.ubj            # (~1.35 GB) Trọng số XGBoost định dạng nhị phân
│   ├── model.json           # (~1.85GB ) Trọng số XGBoost sau khi huấn luyện
│   ├── categories.json 
│   ├── employer_counts.json
│   └── params.json
├── ensemble/
│   ├── model.joblib           # Trọng số tổ hợp (LR + RF + CatBoost)
│   ├── employer_counts.json
│   └── params.json
├── catboost/
│   ├── model.cbm              # (~59.5 MB) Trọng số CatBoost
│   ├── employer_counts.json
│   └── params.json
├── rf/
│   ├── model.joblib           # (~193 MB) Trọng số Random Forest
│   ├── employer_counts.json
│   └── params.json
├── lr/
│   ├── lr.joblib
│   ├── employer_counts.json
│   └── params.json
└── lasso/
    ├── lasso.joblib
    ├── employer_counts.json
    └── params.json
```

## Đẩy lên HDFS để chạy Demo
Sau khi khởi động Docker (`docker compose up -d`), đẩy 6 mô hình lên đường dẫn `/models/<tên>/demo/` trên HDFS:
```powershell
docker compose exec namenode hdfs dfs -mkdir -p /models/lr/demo /models/lasso/demo /models/rf/demo /models/catboost/demo /models/xgb/demo /models/ensemble/demo

docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/lr/* /models/lr/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/lasso/* /models/lasso/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/rf/* /models/rf/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/catboost/* /models/catboost/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/xgb/* /models/xgb/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/ensemble/* /models/ensemble/demo/"
```
