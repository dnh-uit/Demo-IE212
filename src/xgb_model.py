"""Phần dùng chung cho XGBoost: chuẩn bị đặc trưng, nạp thư mục mô hình và dự đoán

Spark (hoặc bất kỳ ai cần dự đoán) chỉ cần:

    from xgb_model import load, predict
    bundle = load("models/xgb")
    y_pred = predict(bundle, df)   # df là DataFrame pandas có các cột gốc của LCA

predict() trả về lương USD/năm, đã đổi từ log về USD và cộng lại phần tăng theo năm nếu có
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from features import NUM, TARGET, build_features

# 4 vùng theo Cục Thống kê Mỹ, lãnh thổ ngoài 50 bang xếp vào vùng gần nhất
REGION = {
    **dict.fromkeys(["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"], "Northeast"),
    **dict.fromkeys(["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"], "Midwest"),
    **dict.fromkeys(["DE", "FL", "GA", "MD", "NC", "SC", "VA", "DC", "WV", "AL", "KY", "MS", "TN",
                     "AR", "LA", "OK", "TX", "PR", "VI"], "South"),
    **dict.fromkeys(["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA",
                     "GU", "MP", "AS"], "West"),
}


def prepare(X: pd.DataFrame, use_region: bool, categories: dict = None):
    """Đổi bang thành vùng (nếu bật) và ép các cột phân loại về kiểu category

    categories=None: lấy danh sách giá trị từ chính X (chỉ dùng lúc huấn luyện)
    categories có sẵn: dùng đúng danh sách đó, giá trị chưa gặp thành NaN
    """
    X = X.copy()
    if use_region:
        X["WORKSITE_STATE"] = X["WORKSITE_STATE"].map(REGION).fillna("Unknown")
        X = X.rename(columns={"WORKSITE_STATE": "REGION"})
    cat_cols = [c for c in X.columns if c not in NUM]
    if categories is None:
        categories = {c: sorted(X[c].astype(str).unique().tolist()) for c in cat_cols}
    for c in cat_cols:
        X[c] = pd.Categorical(X[c].astype(str), categories=categories[c])
    return X, categories


def trend_rate(df: pd.DataFrame) -> float:
    """Tốc độ tăng lương mỗi năm (theo log), ước lượng từ trung vị lương từng năm của dữ liệu fit"""
    med = df.groupby(df["FISCAL_YEAR"].astype(int))[TARGET].median()
    return float(np.polyfit(med.index.astype(float), np.log(med.to_numpy(float)), 1)[0])


def trend_factor(years, trend):
    """Hệ số nhân theo năm; cây không tự suy ra được năm chưa gặp nên phần tăng theo năm tách riêng ra"""
    if not trend:
        return 1.0
    return np.exp(trend["rate"] * (np.asarray(years, dtype=float) - trend["base_year"]))


def to_usd(y, log_target: bool):
    return np.expm1(y) if log_target else np.asarray(y)


def save(model_dir, model, counts: dict, categories: dict, info: dict):
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    model.save_model(str(d / "model.json"))
    (d / "employer_counts.json").write_text(json.dumps(counts, ensure_ascii=False), encoding="utf-8")
    (d / "categories.json").write_text(json.dumps(categories, ensure_ascii=False), encoding="utf-8")
    (d / "params.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def load(model_dir="models/xgb") -> dict:
    d = Path(model_dir)
    # dùng Booster thay vì XGBRegressor cho nhẹ, chỉ cần dự đoán
    booster = xgb.Booster()
    booster.load_model(str(d / "model.ubj"))
    return {
        "booster": booster,
        "counts": json.loads((d / "employer_counts.json").read_text(encoding="utf-8")),
        "categories": json.loads((d / "categories.json").read_text(encoding="utf-8")),
        "info": json.loads((d / "params.json").read_text(encoding="utf-8")),
    }


def predict(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    info = bundle["info"]
    X = build_features(df, bundle["counts"])
    X, _ = prepare(X, info["use_region"], bundle["categories"])
    dm = xgb.DMatrix(X[info["features"]], enable_categorical=True)
    y = to_usd(bundle["booster"].predict(dm), info["log_target"])
    return y * trend_factor(df["FISCAL_YEAR"], info.get("trend"))
