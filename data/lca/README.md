# Thư mục `data/lca/` — Dữ Liệu LCA (Stream FY2026 & Train)

Thư mục này lưu trữ dữ liệu LCA đã tiền xử lý dạng `.parquet` phục vụ chạy demo luồng thời gian thực và huấn luyện mô hình (được lưu trên Google Drive do dung lượng lớn):

* **`stream/`**: Tập dữ liệu kiểm thử luồng gồm **41.525 hồ sơ tuyển dụng ngành AI (FY2026)** dùng để phát vào Kafka qua `producer_demo.py` (demo trực tiếp) và `producer.py` (đo thông lượng).
* **`train/`** *(nếu cần huấn luyện lại)*: Dữ liệu huấn luyện giai đoạn FY2020–2025.

👉 **Tải tệp `datasets.zip` tại:** [Link Google Drive Demo IE212](https://drive.google.com/file/d/1KzDjxVHYZtsS5IdID7FPgdS3hTKsHznB/view?usp=sharing)

## Cách giải nén
Đặt `datasets.zip` ở thư mục gốc `Demo-IE212/` và chạy:
```powershell
tar -xf datasets.zip -C data
```
Sau khi giải nén, cấu trúc sẽ có dạng:
```text
data/lca/
├── stream/
│   └── *.parquet
└── train/
    └── *.parquet
```

## Đẩy dữ liệu luồng lên HDFS
`producer_demo.py` đọc trực tiếp tập dữ liệu từ `/lca/stream` trên HDFS thông qua WebHDFS. Sau khi khởi động cụm Docker (`docker compose up -d`), chạy lệnh sau để đẩy dữ liệu lên HDFS:
```powershell
docker compose exec namenode hdfs dfs -mkdir -p /lca/stream
docker compose exec namenode sh -c "hdfs dfs -put -f /data/lca/stream/*.parquet /lca/stream/"
docker compose exec namenode hdfs dfs -ls /lca/stream
```
*(Nếu các tệp `.parquet` nằm trực tiếp trong `data/lca/` không qua thư mục con `stream/`, đổi `/data/lca/stream/*.parquet` thành `/data/lca/*.parquet`).*
