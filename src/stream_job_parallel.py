"""Spark Structured Streaming hop nhat cho ca 6 mo hinh (catboost, xgb, lr, lasso, rf, ens).
Su dung mapInPandas + Apache Arrow, cache mo hinh tren RAM Worker (builtins),
hien thi chi tiet so ban ghi moi batch va tong tich luy.
Luu tai: E:\IE212\ai-salary-infra\data\src\stream_job_parallel.py
"""

import argparse
import json
import os
import shutil
import sys
import time

import joblib
from catboost import CatBoostRegressor
from pyspark import SparkFiles
from pyspark.sql import SparkSession, functions as F, types as T

PROGRESS_FILE = "/tmp/stream_total_records.txt"


def write_progress(total: int):
    try:
        with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
            f.write(str(total))
    except Exception:
        pass


def fetch_from_hdfs(spark, model_dir: str, filenames: list[str], local_dir: str):
    # Xoa thu muc tam cu de tranh lan file giua cac mo hinh
    shutil.rmtree(local_dir, ignore_errors=True)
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
            raise FileNotFoundError(f"Khong tim thay file tren HDFS: {src}")
        fs.copyToLocalFile(False, src, dst, True)


def get_worker_model(model_type: str, model_file: str):
    """Nap mo hinh dung 1 lan duy nhat tren moi tien trinh Python Worker va giu trong builtins."""
    import builtins

    if not hasattr(builtins, "_SPARK_MODEL_CACHE"):
        builtins._SPARK_MODEL_CACHE = {}
    cache = builtins._SPARK_MODEL_CACHE

    key = (model_type, model_file)
    if key in cache:
        return cache[key]

    for p in ["/opt/spark/data/src", SparkFiles.getRootDirectory()]:
        if p not in sys.path:
            sys.path.insert(0, p)

    if model_type == "xgb":
        import xgb_model

        spark_dir = SparkFiles.getRootDirectory()
        bundle = xgb_model.load(spark_dir)
        # Khoa nthread=1 cho moi worker/task de tranh tranh chap CPU
        bundle["booster"].set_param({"nthread": 1})
        cache[key] = ("xgb", bundle, None)
    else:
        with open(SparkFiles.get("employer_counts.json"), encoding="utf-8") as f:
            counts = json.load(f)

        if model_type == "catboost":
            model = CatBoostRegressor()
            model.load_model(SparkFiles.get(model_file))
        else:
            model = joblib.load(SparkFiles.get(model_file))
            # Ep n_jobs=1 cho RandomForest (don le hoac nam trong VotingRegressor)
            if hasattr(model, "named_steps") and "rf" in model.named_steps:
                model.named_steps["rf"].n_jobs = 1
            if hasattr(model, "estimators_"):
                for est in model.estimators_:
                    if hasattr(est, "named_steps") and "rf" in est.named_steps:
                        est.named_steps["rf"].n_jobs = 1

        cache[key] = (model_type, model, counts)

    return cache[key]


def main():
    ap = argparse.ArgumentParser(description="Spark Structured Streaming hop nhat cho tat ca mo hinh")
    ap.add_argument("--model_type", required=True, choices=["xgb", "catboost", "sklearn"])
    ap.add_argument("--model_name", default="", help="Ten hien thi tren Spark UI (vd: lr, lasso, rf, ens, catboost, xgb)")
    ap.add_argument("--model_dir", required=True, help="Duong dan thu muc mo hinh tren HDFS")
    ap.add_argument("--model_file", default="model.joblib", help="Ten file mo hinh (bo qua neu xgb)")
    ap.add_argument("--bootstrap", default="kafka:29092", help="Kafka broker noi bo Docker")
    ap.add_argument("--topic", default="lca-stream", help="Ten Kafka topic")
    ap.add_argument("--output", default="hdfs://namenode:9000/lca/predictions", help="Thu muc HDFS dau ra")
    ap.add_argument("--checkpoint", default="hdfs://namenode:9000/lca/checkpoints/stream", help="Thu muc checkpoint")
    ap.add_argument("--trigger", default="2 seconds", help="Chu ky micro-batch")
    ap.add_argument("--min_partitions", type=int, default=2, help="So partition doc tu Kafka (khop 2 workers)")
    args = ap.parse_args()

    display_name = args.model_name if args.model_name else args.model_type

    spark = (
        SparkSession.builder.appName(f"lca-stream-parallel-{display_name}")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "2500")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # 1. Tai file mo hinh tu HDFS ve Driver va phan phoi xuong 2 Workers qua SparkFiles
    local_dir = "/tmp/current_model_parallel"
    if args.model_type == "xgb":
        files_to_fetch = ["model.ubj", "employer_counts.json", "categories.json", "params.json"]
    else:
        files_to_fetch = [args.model_file, "employer_counts.json"]

    print(f"[INIT] Dang tai mo hinh '{display_name}' ({args.model_type}) tu {args.model_dir}...", flush=True)
    fetch_from_hdfs(spark, args.model_dir, files_to_fetch, local_dir)

    for fname in files_to_fetch:
        spark.sparkContext.addFile(f"{local_dir}/{fname}")

    src_base = "/opt/spark/data/src" if os.path.exists("/opt/spark/data/src/features.py") else "/src"
    spark.sparkContext.addPyFile(f"{src_base}/features.py")
    if args.model_type == "xgb":
        spark.sparkContext.addPyFile(f"{src_base}/xgb_model.py")

    # Dat lai bo dem tien do ve 0 khi mo hinh moi san sang
    write_progress(0)

    print(
        f"[READY] Da phan phoi mo hinh '{display_name}' ({args.model_type}) toi 2 Workers. "
        f"Dang lang nghe topic '{args.topic}' (minPartitions={args.min_partitions}, trigger='{args.trigger}')...",
        flush=True,
    )

    # 2. Schema du lieu vao tu Kafka
    str_cols = [
        "CASE_NUMBER", "JOB_TITLE", "JOB_FAMILY", "PW_WAGE_LEVEL",
        "WORKSITE_STATE", "VISA_CLASS", "FULL_TIME_POSITION",
        "NAICS_CODE", "EMPLOYER_NAME",
    ]
    in_schema = T.StructType(
        [T.StructField(c, T.StringType()) for c in str_cols]
        + [
            T.StructField("FISCAL_YEAR", T.IntegerType()),
            T.StructField("ANNUAL_WAGE", T.DoubleType()),
            T.StructField("sent_at", T.LongType()),
        ]
    )

    # 3. Schema ket qua ghi xuong HDFS
    out_schema = T.StructType([
        T.StructField("CASE_NUMBER", T.StringType()),
        T.StructField("JOB_FAMILY", T.StringType()),
        T.StructField("WORKSITE_STATE", T.StringType()),
        T.StructField("ANNUAL_WAGE", T.DoubleType()),
        T.StructField("PRED_WAGE", T.DoubleType()),
        T.StructField("sent_at", T.LongType()),
        T.StructField("pred_at", T.LongType()),
        T.StructField("latency_ms", T.LongType()),
    ])

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", args.topic)
        .option("startingOffsets", "latest")
        .option("minPartitions", str(args.min_partitions))
        .load()
    )

    records = raw.select(F.from_json(F.col("value").cast("string"), in_schema).alias("r")).select("r.*")

    model_type_arg = args.model_type
    model_file_arg = args.model_file

    def predict_partition(iterator):
        for p in ["/opt/spark/data/src", SparkFiles.getRootDirectory()]:
            if p not in sys.path:
                sys.path.insert(0, p)

        m_type, model_obj, counts = get_worker_model(model_type_arg, model_file_arg)

        if m_type == "xgb":
            import xgb_model
        else:
            from features import build_features

        for pdf in iterator:
            if pdf.empty:
                continue

            if m_type == "xgb":
                pdf["PRED_WAGE"] = xgb_model.predict(model_obj, pdf)
            else:
                X = build_features(pdf, counts)
                if m_type == "catboost":
                    pdf["PRED_WAGE"] = model_obj.predict(X, thread_count=1)
                elif hasattr(model_obj, "estimators_"):
                    preds = []
                    weights = (
                        model_obj.weights
                        if model_obj.weights is not None
                        else [1.0] * len(model_obj.estimators_)
                    )
                    for est in model_obj.estimators_:
                        if isinstance(est, CatBoostRegressor):
                            preds.append(est.predict(X, thread_count=1))
                        else:
                            preds.append(est.predict(X))
                    w_sum = sum(weights)
                    pdf["PRED_WAGE"] = sum(w * p for w, p in zip(weights, preds)) / w_sum
                else:
                    pdf["PRED_WAGE"] = model_obj.predict(X)

            pred_ts = int(time.time() * 1000)
            pdf["pred_at"] = pred_ts
            pdf["latency_ms"] = pred_ts - pdf["sent_at"]

            yield pdf[[
                "CASE_NUMBER", "JOB_FAMILY", "WORKSITE_STATE",
                "ANNUAL_WAGE", "PRED_WAGE", "sent_at", "pred_at", "latency_ms",
            ]]

    total_records = 0

    def process_parallel_batch(batch_df, batch_id: int):
        nonlocal total_records
        batch_df.persist()
        try:
            n = batch_df.count()
            if n == 0:
                return
            t0 = time.time()
            print(f"[Batch {batch_id}] Nhan: {n} ban ghi -> Dang du doan va ghi HDFS...", flush=True)

            pred_df = batch_df.mapInPandas(predict_partition, schema=out_schema)
            pred_df.write.mode("append").parquet(args.output)

            elapsed = time.time() - t0
            total_records += n
            write_progress(total_records)
            print(
                f"[Batch {batch_id}] HOAN TAT: {n} ban ghi ({elapsed:.2f}s) | Tong tich luy: {total_records}",
                flush=True,
            )
        finally:
            batch_df.unpersist()

    (
        records.writeStream.foreachBatch(process_parallel_batch)
        .option("checkpointLocation", args.checkpoint)
        .trigger(processingTime=args.trigger)
        .start()
        .awaitTermination()
    )


if __name__ == "__main__":
    main()