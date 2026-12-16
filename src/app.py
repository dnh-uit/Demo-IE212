import glob
import io
import json
import os
import subprocess
import time
import urllib.request
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IE212 - Demo Dự Đoán Lương AI", layout="wide")
st.title("📊 Hệ Thống Dự Đoán Lương Thị Trường AI Theo Thời Gian Thực")

MODELS = {
    "XGBoost (Đề xuất - xgb)": {
        "type": "xgb",
        "name": "xgb",
        "dir": "hdfs://namenode:9000/models/xgb/demo",
        "file": "model.ubj",
        "py_files": "/opt/spark/data/src/features.py,/opt/spark/data/src/xgb_model.py",
    },
    "Ensemble (LR + RF + CatBoost)": {
        "type": "sklearn",
        "name": "ens",
        "dir": "hdfs://namenode:9000/models/ensemble/demo",
        "file": "model.joblib",
        "py_files": "/opt/spark/data/src/features.py",
    },
    "CatBoost (catboost)": {
        "type": "catboost",
        "name": "catboost",
        "dir": "hdfs://namenode:9000/models/catboost/demo",
        "file": "model.cbm",
        "py_files": "/opt/spark/data/src/features.py",
    },
    "Random Forest (rf)": {
        "type": "sklearn",
        "name": "rf",
        "dir": "hdfs://namenode:9000/models/rf/demo",
        "file": "model.joblib",
        "py_files": "/opt/spark/data/src/features.py",
    },
    "Linear Regression (lr)": {
        "type": "sklearn",
        "name": "lr",
        "dir": "hdfs://namenode:9000/models/lr/demo",
        "file": "lr.joblib",
        "py_files": "/opt/spark/data/src/features.py",
    },
    "Lasso (lasso)": {
        "type": "sklearn",
        "name": "lasso",
        "dir": "hdfs://namenode:9000/models/lasso/demo",
        "file": "lasso.joblib",
        "py_files": "/opt/spark/data/src/features.py",
    },
}

SPARK_LOG = "/tmp/spark_stream_ui.log"
PRODUCER_LOG = "/tmp/producer_demo_ui.log"
PRODUCER_OFFSET_FILE = "/tmp/producer_demo_offset.txt"
PROGRESS_FILE = "/tmp/stream_total_records.txt"
KAFKA_BOOTSTRAP = "kafka:29092"
HDFS_STREAM_DIR = "hdfs://namenode:9000/lca/stream"
HDFS_OUT_DIR = "hdfs://namenode:9000/lca/predictions"
HDFS_CKPT_DIR = "hdfs://namenode:9000/lca/checkpoints/stream"
WEBHDFS_BASE = "http://namenode:9870/webhdfs/v1"


def clear_hdfs_dir(hdfs_uri: str):
    """Xóa thư mục cũ trên HDFS qua WebHDFS REST API."""
    path = hdfs_uri.replace("hdfs://namenode:9000", "")
    for user in ("root", "spark", "hdfs"):
        url = f"{WEBHDFS_BASE}{path}?op=DELETE&recursive=true&user.name={user}"
        try:
            req = urllib.request.Request(url, method="DELETE")
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            continue


def get_active_spark_app():
    """Kiểm tra trạng thái ứng dụng đang chạy trên Spark Master REST API."""
    try:
        with urllib.request.urlopen("http://spark-master:8080/json/", timeout=1.5) as resp:
            data = json.loads(resp.read().decode())
            apps = data.get("activeapps", [])
            if apps:
                return f"🟢 Đang chạy: **{apps[0].get('name')}** ({apps[0].get('cores')} cores)"
    except Exception:
        pass
    return "⚪ Chưa có mô hình nào đang chạy"


def get_stream_status():
    """Đọc log khởi chạy để xác định trạng thái nạp mô hình lên 2 Workers."""
    if not os.path.exists(SPARK_LOG):
        return "idle", "Chưa khởi động mô hình."
    try:
        with open(SPARK_LOG, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if "Traceback" in content or "Exception in thread" in content or "FileNotFoundError" in content:
            lines = [l for l in content.splitlines() if l.strip()]
            return "error", "\n".join(lines[-8:])
        if "[READY]" in content:
            return "ready", "Mô hình đã sẵn sàng trên 2 Workers!"
        return "loading", "Đang tải mô hình từ HDFS và phân phối xuống 2 Workers..."
    except Exception as e:
        return "error", str(e)


def get_processed_count() -> int:
    if not os.path.exists(PROGRESS_FILE):
        return 0
    try:
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return int(f.read().strip() or 0)
    except Exception:
        return 0


def start_model_pipeline(label: str, cfg: dict):
    """Dừng job cũ, xóa sạch toàn bộ dữ liệu mô hình cũ, đặt lại offset producer về 0 rồi nộp job Spark mới."""
    st.session_state["loaded_files"] = {}

    subprocess.run(["pkill", "-f", "SparkSubmit"], capture_output=True)
    subprocess.run(["pkill", "-f", "producer_demo.py"], capture_output=True)
    time.sleep(1.5)

    clear_hdfs_dir(HDFS_CKPT_DIR)
    clear_hdfs_dir(HDFS_OUT_DIR)

    for p in (PROGRESS_FILE, SPARK_LOG, PRODUCER_LOG, PRODUCER_OFFSET_FILE):
        if os.path.exists(p):
            os.remove(p)
    for csv_path in glob.glob("/tmp/batch_metrics_*.csv"):
        try:
            os.remove(csv_path)
        except Exception:
            pass

    # Lưu mô hình đang chạy trong session_state -> tự động trống khi F5 tải lại trang
    started_at_ms = int(time.time() * 1000)
    st.session_state["active_model"] = {
        "label": label,
        "name": cfg["name"],
        "type": cfg["type"],
        "started_at_ms": started_at_ms,
    }

    env = os.environ.copy()
    env["HOME"] = "/tmp"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYSPARK_PYTHON"] = "/opt/spark/data/py312/bin/python"
    env["PYSPARK_DRIVER_PYTHON"] = "/opt/spark/data/py312/bin/python"

    cmd = [
        "/opt/spark/bin/spark-submit",
        "--master", "spark://spark-master:7077",
        "--conf", "spark.jars.ivy=/tmp/.ivy2",
        "--conf", "spark.pyspark.python=/opt/spark/data/py312/bin/python",
        "--conf", "spark.pyspark.driver.python=/opt/spark/data/py312/bin/python",
        "--conf", "spark.python.worker.reuse=true",
        "--conf", "spark.python.worker.idleTimeoutSeconds=600",
        "--conf", "spark.network.timeout=600s",
        "--conf", "spark.executor.heartbeatInterval=60s",
        "--driver-memory", "1g",
        "--executor-memory", "512m",
        "--executor-cores", "1",
        "--total-executor-cores", "2",
        "--packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3",
        "--py-files", cfg["py_files"],
        "/opt/spark/data/src/stream_job_parallel.py",
        "--model_type", cfg["type"],
        "--model_name", cfg["name"],
        "--model_dir", cfg["dir"],
        "--model_file", cfg["file"],
        "--output", HDFS_OUT_DIR,
        "--checkpoint", HDFS_CKPT_DIR,
        "--bootstrap", KAFKA_BOOTSTRAP,
        "--min_partitions", "2",
        "--trigger", "1 second",
    ]

    log_f = open(SPARK_LOG, "w", encoding="utf-8")
    subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)


def stop_model_pipeline():
    st.session_state["loaded_files"] = {}
    st.session_state["active_model"] = {}
    subprocess.run(["pkill", "-f", "SparkSubmit"], capture_output=True)
    subprocess.run(["pkill", "-f", "producer_demo.py"], capture_output=True)
    clear_hdfs_dir(HDFS_OUT_DIR)
    for p in (SPARK_LOG, PROGRESS_FILE, PRODUCER_OFFSET_FILE):
        if os.path.exists(p):
            os.remove(p)


def load_predictions(min_ts_ms: int = 0) -> pd.DataFrame:
    """Đọc tệp .parquet từ HDFS qua WebHDFS và chỉ giữ các bản ghi thuộc phiên mô hình hiện tại."""
    if "loaded_files" not in st.session_state:
        st.session_state["loaded_files"] = {}

    list_url = f"{WEBHDFS_BASE}/lca/predictions?op=LISTSTATUS"
    try:
        with urllib.request.urlopen(list_url, timeout=3) as resp:
            statuses = json.loads(resp.read().decode()).get("FileStatuses", {}).get("FileStatus", [])
    except Exception:
        st.session_state["loaded_files"] = {}
        return pd.DataFrame()

    current_files = {
        f["pathSuffix"]
        for f in statuses
        if f.get("type") == "FILE" and f.get("pathSuffix", "").endswith(".parquet") and f.get("length", 0) > 0
    }
    if not current_files:
        st.session_state["loaded_files"] = {}
        return pd.DataFrame()

    cache = st.session_state["loaded_files"]
    for old_f in list(cache.keys()):
        if old_f not in current_files:
            del cache[old_f]

    for fname in current_files - set(cache.keys()):
        open_url = f"{WEBHDFS_BASE}/lca/predictions/{fname}?op=OPEN"
        try:
            with urllib.request.urlopen(open_url, timeout=5) as resp:
                cache[fname] = pd.read_parquet(io.BytesIO(resp.read()))
        except Exception:
            pass

    if not cache:
        return pd.DataFrame()

    df = pd.concat(cache.values(), ignore_index=True)
    if min_ts_ms > 0:
        if "pred_at" in df.columns:
            df = df[df["pred_at"] >= min_ts_ms]
        if "sent_at" in df.columns:
            df = df[df["sent_at"] >= min_ts_ms]

    if "pred_at" in df.columns:
        df = df.sort_values("pred_at", ascending=False)
    return df


# ================= THANH ĐIỀU KHIỂN BÊN TRÁI =================
with st.sidebar:
    st.header("1️⃣ Chọn & Nạp Mô Hình")
    st.markdown(get_active_spark_app())

    selected_label = st.selectbox("Chọn mô hình chạy demo:", list(MODELS.keys()))
    cfg = MODELS[selected_label]

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("⚡ Nạp & Chạy", type="primary", use_container_width=True):
            start_model_pipeline(selected_label, cfg)
            st.toast(f"Đã xóa sạch dữ liệu cũ và đang nạp {selected_label}...")
            st.rerun()
    with col_btn2:
        if st.button("⏹️ Dừng Job", use_container_width=True):
            stop_model_pipeline()
            st.toast("Đã dừng Spark Streaming và xóa sạch kết quả hiển thị.")
            st.rerun()

    active_model = st.session_state.get("active_model", {})
    active_label = active_model.get("label", "")
    started_at_ms = active_model.get("started_at_ms", 0)

    if active_label:
        status_code, status_msg = get_stream_status()
    else:
        status_code, status_msg = "idle", "Chưa khởi động mô hình."

    if status_code == "ready":
        st.success(status_msg)
    elif status_code == "loading":
        st.warning(status_msg)
    elif status_code == "error":
        st.error("Lỗi khởi chạy Spark:")
        st.code(status_msg, language="text")

    st.divider()
    st.header("2️⃣ Phát Luồng Dữ Liệu (Từ HDFS)")
    rate = st.slider(
        "Tốc độ phát Kafka (bản ghi/giây):",
        min_value=1,
        max_value=1000,
        value=500,
        step=10,
    )
    send_all = st.checkbox("Phát toàn bộ bản ghi trong tập stream", value=False)
    limit = (
        0
        if send_all
        else st.number_input(
            "Số bản ghi phát thử:",
            min_value=5,
            max_value=200000,
            value=500,
            step=100,
        )
    )

    is_ready = bool(active_label) and (status_code == "ready")
    if st.button("🚀 Phát dữ liệu vào Kafka", disabled=not is_ready, use_container_width=True):
        subprocess.run(["pkill", "-f", "producer_demo.py"], capture_output=True)
        prod_env = os.environ.copy()
        prod_env["PYTHONUNBUFFERED"] = "1"
        prod_cmd = [
            "/opt/spark/data/py312/bin/python",
            "/opt/spark/data/src/producer_demo.py",
            "--bootstrap", KAFKA_BOOTSTRAP,
            "--data", HDFS_STREAM_DIR,
            "--rate", str(rate),
            "--limit", str(limit),
            "--state_file", PRODUCER_OFFSET_FILE,
        ]
        prod_log = open(PRODUCER_LOG, "w", encoding="utf-8")
        subprocess.Popen(prod_cmd, stdout=prod_log, stderr=subprocess.STDOUT, env=prod_env)
        if limit == 0:
            st.success(f"Đang phát toàn bộ tập stream từ HDFS ({rate} rec/s)...")
        else:
            st.success(f"Đang phát {limit:,} bản ghi từ HDFS ({rate} rec/s)...")

    if not is_ready:
        st.caption("*(Nút phát dữ liệu sẽ tự mở khóa ngay khi mô hình báo Sẵn sàng)*")

    st.divider()
    auto_refresh = st.checkbox("🔄 Tự động cập nhật mỗi 1 giây", value=True)

    with st.expander("📄 Xem Log hệ thống Spark"):
        if os.path.exists(SPARK_LOG):
            with open(SPARK_LOG, "r", encoding="utf-8", errors="ignore") as f:
                st.code("\n".join(f.read().splitlines()[-20:]), language="text")
        else:
            st.write("Chưa có log Spark.")

    with st.expander("📡 Xem Log Producer Demo (HDFS)"):
        if os.path.exists(PRODUCER_LOG):
            with open(PRODUCER_LOG, "r", encoding="utf-8", errors="ignore") as f:
                st.code("\n".join(f.read().splitlines()[-20:]), language="text")
        else:
            st.write("Chưa có log Producer Demo.")


# ================= KHU VỰC HIỂN THỊ KẾT QUẢ =================
if is_ready and started_at_ms > 0:
    df = load_predictions(min_ts_ms=started_at_ms)
    processed_total = get_processed_count()
else:
    st.session_state["loaded_files"] = {}
    df = pd.DataFrame()
    processed_total = 0

# 4 thẻ chỉ số KPI dàn đều trên cùng (bao gồm MAE)
total_rows = len(df)
has_actual = (not df.empty) and ("ANNUAL_WAGE" in df.columns) and df["ANNUAL_WAGE"].notna().any()
has_pred = (not df.empty) and ("PRED_WAGE" in df.columns) and df["PRED_WAGE"].notna().any()

avg_actual = df["ANNUAL_WAGE"].mean() if has_actual else None
avg_pred = df["PRED_WAGE"].mean() if has_pred else None
mae_val = (df["ANNUAL_WAGE"] - df["PRED_WAGE"]).abs().mean() if (has_actual and has_pred) else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tổng bản ghi đã nhận", f"{total_rows:,}")
c2.metric("Lương thực tế trung bình", f"${avg_actual:,.0f}/năm" if avg_actual is not None else "—")
if avg_pred is not None and avg_actual is not None:
    c3.metric(
        "Lương dự đoán trung bình",
        f"${avg_pred:,.0f}/năm",
        delta=f"{avg_pred - avg_actual:+,.0f} USD so với thực tế",
    )
else:
    c3.metric("Lương dự đoán trung bình", f"${avg_pred:,.0f}/năm" if avg_pred is not None else "—")
c4.metric("Sai số trung bình (MAE)", f"${mae_val:,.0f}" if mae_val is not None else "—")

# Khung hiển thị mô hình đang dự đoán (để trống khi mới tải lại trang)
if active_label:
    st.success(f"🤖 **Mô hình đang dự đoán:** `{active_label}`")
else:
    st.info("🤖 **Mô hình đang dự đoán:** —")

# Vùng chứa riêng cho 3 biểu đồ/bảng -> tự động xóa trắng hoàn toàn khi df rỗng hoặc đổi mô hình
results_box = st.empty()

if df.empty:
    results_box.empty()
    if status_code == "loading":
        st.warning("⏳ Đã xóa sạch toàn bộ dữ liệu & 3 biểu đồ của mô hình trước. Đang nạp mô hình mới lên 2 Workers...")
    elif processed_total > 0 and is_ready:
        st.warning(
            f"⏳ Spark đã xử lý **{processed_total:,}** bản ghi và đang đồng bộ tệp Parquet lên HDFS..."
        )
    else:
        st.info(
            "👈 **Hướng dẫn thao tác:**\n"
            "1. Chọn mô hình ở thanh bên trái rồi bấm **⚡ Nạp & Chạy** *(tự động xóa sạch toàn bộ dữ liệu & 3 biểu đồ cũ, đặt lại stream về bản ghi đầu tiên)*.\n"
            "2. Đợi khoảng 5–15 giây cho đến khi hiện thông báo màu xanh **'Mô hình đã sẵn sàng trên 2 Workers!'**.\n"
            "3. Bấm **🚀 Phát dữ liệu vào Kafka** để đọc tập `stream` từ HDFS và xem toàn bộ kết quả dự đoán trực tiếp."
        )
else:
    with results_box.container():
        # Hiển thị TOÀN BỘ bản ghi đã nhận được theo thứ tự thời gian và đánh STT đồng bộ (0 -> N-1)
        all_df = df.iloc[::-1].reset_index(drop=True)
        all_df.index.name = "STT"

        # 1. Biểu đồ so sánh Lương thực tế vs Lương dự đoán
        st.subheader(f"📈 So sánh Lương thực tế vs Lương dự đoán (Tất cả {total_rows:,} bản ghi)")
        chart_df = all_df[["ANNUAL_WAGE", "PRED_WAGE"]].rename(
            columns={
                "ANNUAL_WAGE": "Lương thực tế (USD)",
                "PRED_WAGE": "Lương dự đoán (USD)",
            }
        )
        st.line_chart(chart_df, height=450, use_container_width=True)

        # 2. Bảng chi tiết TẤT CẢ bản ghi đã nhận
        st.subheader(f"📋 Toàn bộ số liệu hồ sơ tuyển dụng & kết quả dự đoán ({total_rows:,} bản ghi)")
        preferred_order = [
            "CASE_NUMBER",
            "JOB_FAMILY",
            "WORKSITE_STATE",
            "ANNUAL_WAGE",
            "PRED_WAGE",
            "latency_ms",
            "sent_at",
            "pred_at",
        ]
        all_cols = [c for c in preferred_order if c in all_df.columns] + [
            c for c in all_df.columns if c not in preferred_order
        ]
        st.dataframe(all_df[all_cols].iloc[::-1], use_container_width=True)

        # 3. Biểu đồ biến động độ trễ ở cuối
        if "latency_ms" in all_df.columns:
            st.subheader(f"⏱️ Biến động độ trễ xử lý End-to-End (Tất cả {total_rows:,} bản ghi)")
            lat_df = all_df[["latency_ms"]].rename(columns={"latency_ms": "Độ trễ xử lý (ms)"})
            st.area_chart(lat_df, height=300, use_container_width=True)

if auto_refresh:
    time.sleep(1)
    st.rerun()