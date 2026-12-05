"""Cleaning, validation, outlier flagging and imputation for data/orders.csv (Part A).

Order of operations used by scripts/partA_clean_and_audit.py:
    raw = load_raw_orders()
    clean = clean_orders(raw, log)          # cleaning steps 1-4
    validate_clean(clean)                   # loud assertions
    train/test split (80/20, seed 42, stratified on cancelled)
    flag_outliers(train, test)              # IQR fences learned on train only
    impute_train_test(train, test)          # medians / mode learned on train only
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")
YEAR_FIRST_RE = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$"
DAY_FIRST_RE = r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$"


def load_raw_orders(path=RAW_PATH):
    """Load the raw file keeping the text 'NA' as text (only empty cells become missing)."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df):
    """Total missing cells across the four columns that can be missing."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, description, df):
    if log is not None:
        log.append({"step": step, "description": description,
                    "rows": len(df), "missing_cells": missing_cells(df)})


def parse_order_ts(s):
    """Parse the two timestamp formats, each with its own explicit format string."""
    s = s.astype(str).str.strip()
    year_first = s.str.match(YEAR_FIRST_RE)
    day_first = s.str.match(DAY_FIRST_RE)
    unknown = ~(year_first | day_first)
    assert not unknown.any(), f"{int(unknown.sum())} timestamps match neither format"
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[year_first] = pd.to_datetime(s[year_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def parse_inr(s):
    """'INR 1,240' -> 1240.0 ; '1240.0' -> 1240.0"""
    return (s.astype(str).str.replace("INR", "", regex=False)
            .str.replace(",", "", regex=False).str.strip().astype(float))


def clean_orders(df, log=None):
    """Apply cleaning steps 1-4 in order. If `log` is a list, one entry per step is appended
    (rows and missing cells after the step). Missing values in distance_km, prep_time_min,
    rider_load and weather are left in place; items and order_value_inr magnitudes are untouched."""
    df = df.copy()
    _log(log, "raw", "raw file as loaded", df)

    # step 1: exact duplicate rows, keep first occurrence
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "1", "remove exact duplicate rows (keep first)", df)

    # step 2: standardise strings
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object:
            df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.strip())
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].mask(df["weather"] == "NA")
    _log(log, "2", "strip strings, title-case city, Bangalore->Bengaluru, weather 'NA'->missing", df)

    # step 3: correct types
    df["order_value_inr"] = parse_inr(df["order_value_inr"])
    df["order_ts"] = parse_order_ts(df["order_ts"])
    _log(log, "3", "order_value_inr text->float, order_ts parsed per format", df)

    # step 4: impossible values (NaN distance is not negative, so it is kept)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    _log(log, "4", "remove rows with items == 0 or distance_km < 0", df)
    return df


def validate_clean(df):
    """Loud post-cleaning assertions."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    d = df["distance_km"].dropna()
    assert (d > 0).all(), "non-positive distance_km found"
    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), "order_ts not datetime"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr has missing values"
    return True


def flag_outliers(train, test, col="order_value_inr"):
    """Add is_value_outlier using IQR fences computed on train only; rows are kept."""
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d[col] < lo) | (d[col] > hi)).astype(int)
    fences = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": float(lo), "upper": float(hi)}
    return train, test, fences


def impute_train_test(train, test):
    """Median for numeric columns, mode for weather; both learned on train only."""
    train, test = train.copy(), test.copy()
    fill = {}
    for c in train.columns:
        if c == "weather":
            continue
        if pd.api.types.is_numeric_dtype(train[c]) and (train[c].isna().any() or test[c].isna().any()):
            fill[c] = float(train[c].median())
    fill["weather"] = train["weather"].mode().iloc[0]
    train = train.fillna(fill)
    test = test.fillna(fill)
    assert train.isna().sum().sum() == 0, "missing values remain in train after imputation"
    assert test.isna().sum().sum() == 0, "missing values remain in test after imputation"
    return train, test, fill
