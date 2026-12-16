# Demo-IE212
# IE212 — Hệ Thống Dự Đoán Lương Thị Trường AI Theo Thời Gian Thực

Đồ án môn **Công nghệ Dữ liệu lớn (IE212)** xây dựng hệ thống xử lý luồng (Real-time Streaming) dự đoán mức lương hàng năm (`ANNUAL_WAGE`) của các hồ sơ tuyển dụng ngành AI từ dữ liệu LCA (FY2026), triển khai hoàn chỉnh trên cụm **Docker (HDFS + Apache Kafka + Apache Spark Structured Streaming + Streamlit Dashboard)**.

---

## 1. Kiến trúc hệ thống & Luồng xử lý

```text
HDFS (/lca/stream)
   │  (WebHDFS)
   ▼
Producer (producer_demo.py)
   │  JSON (~350 bytes/bản ghi)
   ▼
Apache Kafka (topic: lca-stream, 2 partitions, kafka:29092)
   │
   ▼
Spark Structured Streaming (1 Master + 2 Workers, mapInPandas + Apache Arrow)
   ├── Đọc trọng số mô hình từ HDFS (/models/<model>/demo) & cache trên Worker
   └── Ghi kết quả dự đoán (.parquet) lên HDFS (/lca/predictions)
   │
   ▼
Streamlit Dashboard (http://localhost:8501)
```

### Công nghệ & Tối ưu chính
* **Lưu trữ phân tán (HDFS):** Quản lý tập trung dữ liệu luồng đầu vào (`/lca/stream`), phiên bản trọng số 6 mô hình (`/models/<tên_mô_hình>/demo`), checkpoint (`/lca/checkpoints/stream`) và kết quả dự đoán đầu ra (`/lca/predictions`).
* **Hàng đợi thông điệp (Apache Kafka):** Topic `lca-stream` chia 2 partitions để phân tải song song xuống 2 Spark Workers.
* **Xử lý song song (Apache Spark 3.5):** Sử dụng `stream_job_parallel.py` (`mapInPandas()` + Apache Arrow + cache mô hình trên RAM Worker qua `builtins`), giúp các mô hình nặng như XGBoost (`model.ubj`) hay Random Forest (`model.joblib`) chỉ cần nạp 1 lần duy nhất ở batch đầu tiên.
* **Giao diện trực quan (Streamlit):** Chọn và chuyển đổi linh hoạt giữa 6 mô hình ngay trên trình duyệt, tự động dọn dữ liệu mô hình cũ và đặt lại vị trí phát từ đầu khi đổi mô hình, phát nối tiếp trong cùng phiên mô hình và theo dõi trực tiếp KPI, biểu đồ lương thực tế vs dự đoán cùng độ trễ End-to-End.

---

## 2. Cấu trúc thư mục dự án

```text
Demo-IE212/
├── README.md                         # Tài liệu hướng dẫn cài đặt và chạy demo
├── docker-compose.yml                # Cấu hình cụm HDFS, Kafka, Spark (1 Master + 2 Workers), cổng 8501
├── hadoop.env                        # Biến môi trường cấu hình cụm Hadoop/HDFS
└── data/
    ├── src/                          # Toàn bộ mã nguồn hệ thống (mount vào /opt/spark/data/src)
    │   ├── app.py                    # Giao diện Streamlit Dashboard điều khiển luồng demo
    │   ├── producer_demo.py          # Producer đọc /lca/stream từ HDFS qua WebHDFS và phát nối tiếp vào Kafka
    │   ├── stream_job_parallel.py    # Job Spark Structured Streaming xử lý song song cho cả 6 mô hình
    │   ├── features.py               # Hàm tiền xử lý và trích xuất đặc trưng dùng chung
    │   ├── xgb_model.py              # Module nạp model.ubj và suy luận cho XGBoost
    │   ├── producer.py               # Producer phục vụ kịch bản đo thông lượng (benchmark)
    │   ├── calc_all_metrics.py       # Tổng hợp Mean/p95 latency và throughput ra summary_metrics.csv
    │   ├── check_data.py             # Script kiểm tra dữ liệu đầu vào
    │   ├── evaluate.py               # Hàm tính các chỉ số đánh giá mô hình
    │   ├── train_lr.py               # Huấn luyện Linear Regression & Lasso
    │   ├── train_rf.py               # Huấn luyện Random Forest
    │   ├── train_catboost.py         # Huấn luyện CatBoost
    │   └── train_ensemble.py         # Đóng gói mô hình Ensemble (LR + RF + CatBoost)
    ├── models/                       # [Tải từ Drive] Trọng số 6 mô hình (xem data/models/README.md)
    ├── lca/                          # [Tải từ Drive] Dữ liệu LCA (stream/ FY2026 & train/) (xem data/lca/README.md)
    └── py312/                        # [Tải từ Drive] Môi trường Python 3.12 cho Spark & Streamlit (xem data/  py312/README.md)
```

---

## 3. Tài nguyên lưu trữ trên Google Drive

Do các tệp trọng số mô hình (riêng `xgb/model.ubj` ~1.45 GB, `rf/model.joblib` ~193 MB), tập dữ liệu và môi trường Python vượt quá giới hạn 100 MB/tệp của GitHub, phần dữ liệu nặng được lưu tại Google Drive:

👉 **Link tải dữ liệu & mô hình:** [Tải gói tài nguyên Demo IE212 tại đây]([<LINK_GOOGLE_DRIVE_CUA_BAN>](<https://drive.google.com/drive/folders/1r711e2cMxeBWGskzTpRgTmk-SqxX34Iu?usp=sharing>))

Gói tài nguyên gồm 3 tệp nén:
1. `models.zip` $\rightarrow$ giải nén vào `data/models/` (chi tiết tại `data/models/README.md`).
2. `datasets.zip` $\rightarrow$ giải nén vào `data/lca/` gồm `stream/` (41.525 hồ sơ FY2026) và `train/` (chi tiết tại `data/lca/README.md`).
3. `py312_env.tar.gz` $\rightarrow$ giải nén bằng Docker vào `data/py312/` (chi tiết tại `data/py312/README.md`).

---

## 4. Hướng dẫn cài đặt và chạy Demo

### Yêu cầu môi trường
* **Docker Desktop** (đã bật và cấp tối thiểu 6–8 GB RAM để chạy mượt cụm Spark + XGBoost).
* **PowerShell** (Windows) hoặc Terminal (Linux/macOS).

### Bước 1: Clone mã nguồn từ GitHub
```powershell
git clone [https://github.com/dnh-uit/Demo-IE212.git](https://github.com/dnh-uit/Demo-IE212.git)
cd Demo-IE212
```

### Bước 2: Tải và giải nén tài nguyên từ Google Drive vào `data/`
Đặt 3 tệp (`models.zip`, `datasets.zip`, `py312_env.tar.gz`) tải từ Google Drive vào thư mục gốc `Demo-IE212/`, sau đó chạy:
```powershell
tar -xf models.zip -C data
tar -xf datasets.zip -C data
Move-Item -Force py312_env.tar.gz data/
```

### Bước 3: Khởi động cụm Docker và giải nén môi trường Python
```powershell
docker compose up -d
docker compose exec spark-master tar -xzf /opt/spark/data/py312_env.tar.gz -C /opt/spark/data
```
*(Đợi khoảng 15–20 giây để NameNode thoát Safe Mode và 2 Spark Workers kết nối vào Spark Master).*

### Bước 4: Đẩy 6 mô hình và dữ liệu luồng lên HDFS
```powershell
# Tạo cây thư mục trên HDFS
docker compose exec namenode hdfs dfs -mkdir -p /models/lr/demo /models/lasso/demo /models/rf/demo /models/catboost/demo /models/xgb/demo /models/ensemble/demo /lca/stream

# Đẩy trọng số 6 mô hình lên HDFS
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/lr/* /models/lr/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/lasso/* /models/lasso/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/rf/* /models/rf/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/catboost/* /models/catboost/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/xgb/* /models/xgb/demo/"
docker compose exec namenode sh -c "hdfs dfs -put -f /data/models/ensemble/* /models/ensemble/demo/"

# Đẩy dữ liệu luồng FY2026 từ data/lca/stream lên HDFS /lca/stream
docker compose exec namenode sh -c "hdfs dfs -put -f /data/lca/stream/*.parquet /lca/stream/"
```

Kiểm tra nhanh trên HDFS:
```powershell
docker compose exec namenode hdfs dfs -ls /models /lca/stream
```

### Bước 5: Khởi chạy giao diện Streamlit Dashboard
```powershell
docker compose exec -d spark-master /opt/spark/data/py312/bin/streamlit run /opt/spark/data/src/app.py --server.port 8501 --server.address 0.0.0.0
```

Mở trình duyệt và truy cập các giao diện quản trị:
| Dịch vụ | Địa chỉ truy cập | Chức năng |
| :--- | :--- | :--- |
| **Streamlit Dashboard** | `http://localhost:8501` | Giao diện trình diễn, nạp mô hình, phát Kafka và xem biểu đồ trực tiếp |
| **HDFS NameNode UI** | `http://localhost:9870` | Kiểm tra tệp mô hình (`/models`), đầu vào (`/lca/stream`) và đầu ra (`/lca/predictions`) |
| **Spark Master UI** | `http://localhost:8080` | Giám sát 2 Workers và ứng dụng Spark Structured Streaming đang chạy |

---

## 5. Hướng dẫn thao tác trên Dashboard Demo

1. **Chọn & Nạp mô hình:** Ở thanh bên trái, chọn 1 trong 6 mô hình (mặc định **XGBoost**) và bấm **⚡ Nạp & Chạy**. Hệ thống tự động dừng job cũ, xóa sạch dữ liệu dự đoán cũ trên HDFS, đặt lại vị trí phát từ bản ghi đầu tiên và phân phối mô hình mới xuống 2 Workers.
2. **Đợi sẵn sàng:** Chờ 5–15 giây đến khi xuất hiện thông báo màu xanh **"Mô hình đã sẵn sàng trên 2 Workers!"**.
3. **Phát luồng dữ liệu:** Điều chỉnh thanh trượt tốc độ phát và số bản ghi mỗi lượt, rồi bấm **🚀 Phát dữ liệu vào Kafka**. Trong cùng phiên mô hình, các lần bấm tiếp theo sẽ phát nối tiếp các bản ghi kế tiếp từ `/lca/stream`.
4. **Theo dõi kết quả trực tiếp:** Quan sát các thẻ KPI (Tổng bản ghi, Lương thực tế TB, Lương dự đoán TB, MAE, Độ trễ), biểu đồ so sánh *Lương thực tế vs. Lương dự đoán*, bảng toàn bộ hồ sơ dự đoán và biểu đồ độ trễ End-to-End.

---

## 6. Lưu ý vận hành

* Để dừng cụm Docker nhưng **vẫn giữ nguyên dữ liệu đã đẩy lên HDFS**, chỉ dùng lệnh:
  ```powershell
  docker compose stop
  ```
* **Không chạy** `docker compose down -v` nếu không muốn xóa toàn bộ volume HDFS (sẽ phải chạy lại Bước 4).
