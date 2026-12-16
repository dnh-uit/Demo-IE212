import re
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "ANNUAL_WAGE"
CAT = ["JOB_FAMILY", "SENIORITY", "PW_WAGE_LEVEL", "WORKSITE_STATE",
       "VISA_CLASS", "FULL_TIME_POSITION", "NAICS2", "EMPLOYER"]
NUM = ["FISCAL_YEAR", "EMPLOYER_LCA_COUNT"]

# các cột dùng để tính ANNUAL_WAGE, không được đưa vào mô hình
LEAKY = ["WAGE_RATE_OF_PAY_FROM", "WAGE_RATE_OF_PAY_TO", "PREVAILING_WAGE",
         "WAGE_UNIT_OF_PAY", "PW_UNIT_OF_PAY"]


def load_splits(data_dir="data"):
    """Trả về (train, val, test) theo đúng cách chia chung của nhóm

    train: FY2020-2024, val: FY2025, test: FY2026 (thư mục stream/)
    """
    d = Path(data_dir)
    if (d / "train").exists():
        full_train = pd.read_parquet(d / "train")
        test = pd.read_parquet(d / "stream")
    else:
        # máy chưa có pyarrow thì đọc tạm bản csv
        df = pd.read_csv(d / "ai_data.csv", low_memory=False)
        full_train = df[df["FISCAL_YEAR"] <= 2025]
        test = df[df["FISCAL_YEAR"] == 2026]

    full_train = full_train.copy()
    full_train["FISCAL_YEAR"] = full_train["FISCAL_YEAR"].astype(int)
    train = full_train[full_train["FISCAL_YEAR"] <= 2024].reset_index(drop=True)
    val = full_train[full_train["FISCAL_YEAR"] == 2025].reset_index(drop=True)
    return train, val, test.reset_index(drop=True)


def seniority(title) -> str:
    t = str(title).lower()
    if re.search(r"\b(manager|director|head|vp)\b", t):
        return "Manager"
    if re.search(r"\b(lead|principal|staff|architect)\b", t):
        return "Lead"
    if re.search(r"\b(senior|sr\.?|iii|iv)\b", t):
        return "Senior"
    if re.search(r"\b(junior|jr\.?|associate|intern|i)\b", t):
        return "Junior"
    return "Mid"


def norm_employer(name) -> str:
    s = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper())
    s = re.sub(r"\b(INC|LLC|LTD|CORP|CORPORATION|CO|COMPANY|L L C|N A)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def employer_counts(df: pd.DataFrame) -> dict:
    """Số hồ sơ LCA của mỗi công ty, chỉ đếm trên dữ liệu dùng để fit mô hình"""
    return df["EMPLOYER_NAME"].map(norm_employer).value_counts().to_dict()


def build_features(df: pd.DataFrame, counts: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["JOB_FAMILY"] = df["JOB_FAMILY"].astype(str)
    X["SENIORITY"] = df["JOB_TITLE"].map(seniority)
    X["PW_WAGE_LEVEL"] = df["PW_WAGE_LEVEL"].replace({"N/A": None, "": None}).fillna("Unknown").astype(str)
    X["WORKSITE_STATE"] = df["WORKSITE_STATE"].fillna("Unknown").astype(str)
    X["VISA_CLASS"] = df["VISA_CLASS"].astype(str)
    X["FULL_TIME_POSITION"] = df["FULL_TIME_POSITION"].fillna("Y").astype(str)
    # NAICS_CODE có thể bị đọc thành số thực (541511.0) nên chuẩn hóa về chuỗi trước
    naics = pd.to_numeric(df["NAICS_CODE"], errors="coerce").astype("Int64").astype(str)
    X["NAICS2"] = naics.str[:2].replace("<N", "NA")
    X["EMPLOYER"] = df["EMPLOYER_NAME"].map(norm_employer)
    X["EMPLOYER_LCA_COUNT"] = X["EMPLOYER"].map(counts).fillna(0).astype(float)
    X["FISCAL_YEAR"] = df["FISCAL_YEAR"].astype(int)
    return X[CAT + NUM]


def target(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET].astype(float).to_numpy()
