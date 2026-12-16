""" Tổng hợp bảng độ trễ (TB, p95) và thông lượng thực tế từ kết quả đo streaming.

"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/bench_results")
    if not base_dir.exists():
        print(f"Chưa có thư mục kết quả đo tại: {base_dir}")
        return

    rows = []
    for folder in sorted(base_dir.iterdir()):
        if not folder.is_dir():
            continue
        parquet_files = list(folder.glob("*.parquet"))
        if not parquet_files:
            continue

        df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
        if df.empty:
            continue

        mean_lat = float(df["latency_ms"].mean())
        p95_lat = float(np.percentile(df["latency_ms"], 95))
        duration_sec = (float(df["pred_at"].max()) - float(df["sent_at"].min())) / 1000.0
        throughput = len(df) / duration_sec if duration_sec > 0 else 0.0

        rows.append(
            {
                "test_case": folder.name,
                "records": len(df),
                "mean_latency_ms": round(mean_lat, 1),
                "p95_latency_ms": round(p95_lat, 1),
                "duration_sec": round(duration_sec, 2),
                "throughput_rec_s": round(throughput, 1),
            }
        )

    if not rows:
        print(f"Không tìm thấy file .parquet nào trong các thư mục con của {base_dir}")
        return

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))

    out_csv = base_dir / "summary_metrics.csv"
    summary_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu bảng tổng hợp tại: {out_csv}")


if __name__ == "__main__":
    main()
