"""Bước 6: Python producer phát tập stream FY2026 vào Kafka topic lca-stream.

Chạy từ thư mục gốc đồ án:
  python src/producer.py --rate 50 --limit 2000
  python src/producer.py --rate 0 --limit 5000
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from kafka import KafkaProducer

COLS = [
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


def main():
    ap = argparse.ArgumentParser(description="Phát tập stream LCA FY2026 vào Kafka")
    ap.add_argument(
        "--rate",
        type=float,
        default=50,
        help="Tốc độ phát (bản ghi/giây); đặt 0 để phát nhanh nhất có thể",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Giới hạn số bản ghi phát (0 = phát toàn bộ tập stream)",
    )
    ap.add_argument(
        "--bootstrap",
        default="localhost:9092",
        help="Địa chỉ Kafka broker từ máy local (mặc định localhost:9092)",
    )
    ap.add_argument("--topic", default="lca-stream", help="Tên Kafka topic")
    ap.add_argument("--data", default="data/stream", help="Đường dẫn thư mục/file parquet stream")
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu stream tại '{data_path}'. "
            "Hãy kéo từ HDFS bằng: docker compose exec namenode hdfs dfs -get /lca/stream /data/stream"
        )

    df = pd.read_parquet(data_path)
    if "DD" in df.columns:
        df = df.sort_values("DD")
    if args.limit > 0:
        df = df.head(args.limit)

    available_cols = [c for c in COLS if c in df.columns]
    records = df[available_cols].to_dict("records")

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap,
        value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
    )

    total = len(records)
    print(f"Bắt đầu phát {total:,} bản ghi vào topic '{args.topic}' (rate={args.rate} rec/s)...")

    t_start = time.perf_counter()
    gap = (1.0 / args.rate) if args.rate > 0 else 0.0

    for i, rec in enumerate(records, start=1):
        rec["sent_at"] = int(time.time() * 1000)
        producer.send(args.topic, rec)

        if gap > 0:
            target_time = t_start + i * gap
            sleep_sec = target_time - time.perf_counter()
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    producer.flush()
    producer.close()
    elapsed = time.perf_counter() - t_start
    actual_rate = total / elapsed if elapsed > 0 else 0.0
    print(f"Đã gửi xong {total:,} bản ghi trong {elapsed:.2f}s (tốc độ phát thực tế: {actual_rate:.1f} rec/s)")


if __name__ == "__main__":
    main()
