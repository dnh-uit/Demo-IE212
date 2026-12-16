""" Job Spark Structured Streaming dự đoán trực tuyến và ghi nhận độ trễ.

Hỗ trợ cả 6 mô hình của nhóm:
  - xgb      (nạp thư mục gồm model.json, employer_counts.json, categories.json, params.json)
  - catboost (nạp model.cbm + employer_counts.json)
  - sklearn  (nạp lr.joblib / lasso.joblib / model.joblib của rf, ensemble + employer_counts.json)
"""

import argparse
import json
import os
import sys
import time

import joblib
from catboost import CatBoostRegressor
from pyspark.sql import SparkSession, functions as F, types as T

sys.path.insert(0, "/src")
from features import build_features  # noqa: E402
import xgb_model  # noqa: E402


def fetch_from_hdfs(spark, model_dir: str, filenames, local_dir: str):
    os.makedirs(local_dir, exist_ok=True)
    jvm = spark.sparkContext._jvm
    fs = jvm.org.apache.hadoop.fs.FileSystem.get(
        jvm.java.net.URI(model_dir),
        spark.sparkContext._jsc.hadoopConfiguration(),
    )
    for fname in filenames:
        src = jvm.org.apache.hadoop.fs.Path(f"{model_dir.rstrip('/')}/{fname}")
        dst = jvm.org.apache.hadoop.fs.Path(f"{local_dir}/{fname}")
        if not fs.exists(src):
            raise FileNotFoundError(f"Không tìm thấy file trên HDFS: {src}")
        fs.copyToLocalFile(False, src, dst, True)


def main():
    ap = argparse.ArgumentParser(description="Spark Structured Streaming dự đoán lương LCA")
    ap.add_argument(
        "--model_type",
        required=True,
        choices=["xgb", "catboost", "sklearn"],
        help="Loại mô hình: xgb, catboost, hoặc sklearn (cho lr, lasso, rf, ensemble)",
    )
    ap.add_argument(
        "--model_dir",
        required=True,
        help="Đường dẫn thư mục mô hình trên HDFS, VD: hdfs://namenode:8020/models/xgboost/2026-12-03",
    )
    ap.add_argument(
        "--model_file",
        default="model.joblib",
        help="Tên file mô hình (bỏ qua nếu model_type=xgb; VD: model.cbm, lr.joblib, lasso.joblib)",
    )
    ap.add_argument("--bootstrap", default="kafka:9092", help="Kafka broker trong mạng Docker")
    ap.add_argument("--topic", default="lca-stream", help="Tên Kafka topic")
    ap.add_argument(
        "--output",
        default="hdfs://namenode:8020/lca/predictions",
        help="Thư mục HDFS lưu kết quả dự đoán",
    )
    ap.add_argument(
        "--checkpoint",
        default="hdfs://namenode:8020/lca/checkpoints/stream",
        help="Thư mục checkpoint trên HDFS",
    )
    ap.add_argument("--trigger", default="2 seconds", help="Chu kỳ xử lý micro-batch")
    args = ap.parse_args()

    spark = SparkSession.builder.appName(f"lca-stream-{args.model_type}").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    local_dir = "/tmp/current_model"
    if args.model_type == "xgb":
        files_to_fetch = ["model.ubj", "employer_counts.json", "categories.json", "params.json"]
    else:
        files_to_fetch = [args.model_file, "employer_counts.json"]

    print(f"Đang tải mô hình từ {args.model_dir} về {local_dir}...")
    fetch_from_hdfs(spark, args.model_dir, files_to_fetch, local_dir)

    xgb_bundle = None
    model = None
    counts = None

    if args.model_type == "xgb":
        xgb_bundle = xgb_model.load(local_dir)
    else:
        with open(f"{local_dir}/employer_counts.json", encoding="utf-8") as f:
            counts = json.load(f)
        if args.model_type == "catboost":
            model = CatBoostRegressor()
            model.load_model(f"{local_dir}/{args.model_file}")
        else:
            model = joblib.load(f"{local_dir}/{args.model_file}")

    print(f"Đã nạp xong mô hình ({args.model_type}). Bắt đầu lắng nghe topic '{args.topic}'...")

    str_cols = [
        "CASE_NUMBER",
        "JOB_TITLE",
        "JOB_FAMILY",
        "PW_WAGE_LEVEL",
        "WORKSITE_STATE",
        "VISA_CLASS",
        "FULL_TIME_POSITION",
        "NAICS_CODE",
        "EMPLOYER_NAME",
    ]
    schema = T.StructType(
        [T.StructField(c, T.StringType()) for c in str_cols]
        + [
            T.StructField("FISCAL_YEAR", T.IntegerType()),
            T.StructField("ANNUAL_WAGE", T.DoubleType()),
            T.StructField("sent_at", T.LongType()),
        ]
    )

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", args.topic)
        .option("startingOffsets", "latest")
        .load()
    )

    records = raw.select(
        F.from_json(F.col("value").cast("string"), schema).alias("r")
    ).select("r.*")

    def predict_batch(batch_df, batch_id):
        pdf = batch_df.toPandas()
        if pdf.empty:
            return

        if args.model_type == "xgb":
            pdf["PRED_WAGE"] = xgb_model.predict(xgb_bundle, pdf)
        else:
            X = build_features(pdf, counts)
            pdf["PRED_WAGE"] = model.predict(X)

        pdf["pred_at"] = int(time.time() * 1000)
        pdf["latency_ms"] = pdf["pred_at"] - pdf["sent_at"]

        out = pdf[
            [
                "CASE_NUMBER",
                "JOB_FAMILY",
                "WORKSITE_STATE",
                "ANNUAL_WAGE",
                "PRED_WAGE",
                "sent_at",
                "pred_at",
                "latency_ms",
            ]
        ]
        spark.createDataFrame(out).write.mode("append").parquet(args.output)
        print(
            f"batch {batch_id}: {len(out)} bản ghi | "
            f"Độ trễ TB: {out['latency_ms'].mean():.1f} ms | "
            f"p95: {out['latency_ms'].quantile(0.95):.1f} ms"
        )

    (
        records.writeStream.foreachBatch(predict_batch)
        .option("checkpointLocation", args.checkpoint)
        .trigger(processingTime=args.trigger)
        .start()
        .awaitTermination()
    )


if __name__ == "__main__":
    main()
