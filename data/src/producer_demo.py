"""Kafka Producer phục vụ trình diễn Demo trên Streamlit Dashboard.
Đọc trực tiếp tập dữ liệu kiểm thử stream (.parquet) từ HDFS qua WebHDFS,
tự động lưu vị trí (offset) để phát nối tiếp

Lưu tại: data/src/producer_demo.py
"""

import argparse
import glob
import io
import json
import os
import signal
import time
import urllib.request
import pandas as pd
from kafka import KafkaProducer

WEBHDFS_BASE = "http://namenode:9870/webhdfs/v1"
DEFAULT_STATE_FILE = "/tmp/producer_demo_offset.txt"

FIELDS = [
    "CASE_NUMBER",
    "JOB_TITLE",
    "JOB_FAMILY",
    "PW_WAGE_LEVEL",
    "WORKSITE_STATE",
    "VISA_CLASS",
    "FULL_TIME_POSITION",
    "NAICS_CODE",
    "EMPLOYER_NAME",
    "FISCAL_YEAR",
    "ANNUAL_WAGE",
]


def load_offset(state_file: str) -> int:
    if not os.path.exists(state_file):
        return 0
    try:
        with open(state_file, "r", encoding="utf-8") as f:
            return max(0, int(f.read().strip() or 0))
    except Exception:
        return 0


def save_offset(state_file: str, offset: int):
    try:
        with open(state_file, "w", encoding="utf-8") as f:
            f.write(str(offset))
    except Exception:
        pass


def load_stream_from_hdfs(hdfs_uri: str, webhdfs_base: str) -> pd.DataFrame:
    """Đọc toàn bộ tệp .parquet từ thư mục HDFS qua WebHDFS REST API theo thứ tự tên tệp."""
    if hdfs_uri.startswith("hdfs://"):
        parts = hdfs_uri.split("/", 3)
        hdfs_path = "/" + parts[3] if len(parts) > 3 else "/"
    else:
        hdfs_path = hdfs_uri
    hdfs_path = hdfs_path.rstrip("/")

    list_url = f"{webhdfs_base}{hdfs_path}?op=LISTSTATUS"
    with urllib.request.urlopen(list_url, timeout=10) as resp:
        statuses = json.loads(resp.read().decode()).get("FileStatuses", {}).get("FileStatus", [])

    parquet_files = sorted(
        f["pathSuffix"]
        for f in statuses
        if f.get("type") == "FILE" and f.get("pathSuffix", "").endswith(".parquet") and f.get("length", 0) > 0
    )
    if not parquet_files:
        raise FileNotFoundError(f"Không tìm thấy tệp .parquet nào trong HDFS: {hdfs_path}")

    dfs = []
    for fname in parquet_files:
        open_url = f"{webhdfs_base}{hdfs_path}/{fname}?op=OPEN"
        with urllib.request.urlopen(open_url, timeout=30) as resp:
            dfs.append(pd.read_parquet(io.BytesIO(resp.read())))

    return pd.concat(dfs, ignore_index=True)


def load_stream_from_local(local_dir: str) -> pd.DataFrame:
    """Đọc toàn bộ tệp .parquet từ thư mục cục bộ theo thứ tự tên tệp."""
    files = sorted(glob.glob(os.path.join(local_dir, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"Không tìm thấy tệp .parquet nào trong: {local_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description="Kafka Producer Demo đọc tập stream từ HDFS và phát nối tiếp")
    ap.add_argument("--bootstrap", default="kafka:29092", help="Kafka broker")
    ap.add_argument("--topic", default="lca-stream", help="Tên Kafka topic")
    ap.add_argument(
        "--data",
        default="hdfs://namenode:9000/lca/stream",
        help="Đường dẫn thư mục stream trên HDFS (hdfs://namenode:9000/lca/stream) hoặc local",
    )
    ap.add_argument("--webhdfs", default=WEBHDFS_BASE, help="Địa chỉ WebHDFS NameNode")
    ap.add_argument("--rate", type=float, default=1.0, help="Số bản ghi/giây (0 = phát tối đa)")
    ap.add_argument("--limit", type=int, default=60, help="Số bản ghi cần phát (0 = phát nốt đến hết tập)")
    ap.add_argument("--state_file", default=DEFAULT_STATE_FILE, help="Tệp lưu vị trí bản ghi đã phát")
    ap.add_argument("--reset", action="store_true", help="Đặt lại vị trí phát về 0")
    args = ap.parse_args()

    print(f"[DEMO] Đang tải tập dữ liệu stream từ: {args.data} ...", flush=True)
    if args.data.startswith("hdfs://"):
        df = load_stream_from_hdfs(args.data, args.webhdfs)
    else:
        df = load_stream_from_local(args.data)

    keep_cols = [c for c in FIELDS if c in df.columns]
    df = df[keep_cols]
    total_available = len(df)
    if total_available == 0:
        raise ValueError("Tập dữ liệu stream rỗng.")

    start_idx = 0 if args.reset else load_offset(args.state_file)
    if start_idx >= total_available:
        start_idx = 0

    # Khi limit == 0 (phát toàn bộ), chỉ phát nốt phần còn lại từ start_idx đến cuối tập (không lặp lại bản ghi đầu)
    count = args.limit if (args.limit and args.limit > 0) else (total_available - start_idx)

    # Lấy nối tiếp từ start_idx; nếu limit > phần còn lại thì quay vòng về đầu
    if start_idx + count <= total_available:
        batch_df = df.iloc[start_idx : start_idx + count]
    else:
        part1 = df.iloc[start_idx:]
        remain = count - len(part1)
        part2 = df.iloc[: remain % total_available]
        batch_df = pd.concat([part1, part2], ignore_index=True)

    records = batch_df.to_dict(orient="records")
    total = len(records)

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
    )

    stop_requested = False

    def handle_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    print(
        f"[DEMO] Bắt đầu phát {total:,} bản ghi (từ vị trí {start_idx:,}/{total_available:,}) "
        f"vào topic '{args.topic}' (rate={args.rate} rec/s)...",
        flush=True,
    )
    t0 = time.time()
    interval = (1.0 / args.rate) if args.rate and args.rate > 0 else 0.0
    sent_count = 0

    try:
        for i, rec in enumerate(records, start=1):
            if stop_requested:
                break
            clean_rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
            clean_rec["sent_at"] = int(time.time() * 1000)
            producer.send(args.topic, value=clean_rec)
            sent_count += 1

            # Chỉ lưu offset mỗi 50 bản ghi (hoặc từng bản ghi nếu rate chậm) để không nghẽn I/O đĩa
            if args.rate <= 20 or sent_count % 50 == 0:
                next_idx = (start_idx + sent_count) % total_available
                save_offset(args.state_file, next_idx)

            if interval > 0:
                # Chỉ flush từng gói khi tốc độ thấp; tốc độ cao để Kafka tự gom batch đạt 500-1000 rec/s
                if args.rate <= 20:
                    producer.flush()
                target_t = t0 + i * interval
                sleep_s = target_t - time.time()
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        producer.flush()
        producer.close()
        next_idx = (start_idx + sent_count) % total_available
        save_offset(args.state_file, next_idx)
        elapsed = time.time() - t0
        actual_rate = sent_count / elapsed if elapsed > 0 else sent_count
        print(
            f"[DEMO] Đã gửi {sent_count:,} bản ghi trong {elapsed:.2f}s "
            f"(tốc độ: {actual_rate:.1f} rec/s | vị trí kế tiếp: {next_idx:,})",
            flush=True,
        )


if __name__ == "__main__":
    main()