"""Leak-free feature engineering and preprocessing shared by every Part B model (and Part E serving).

The saved pipelines all start with
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
so the training-set restaurant frequency counts travel inside the pickled pipeline and are never
recomputed from new data. Then a ColumnTransformer (imputation, scaling, one-hot) fitted on training
data only, then the model.
"""
import functools
import hashlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RESTAURANTS_PATH = "data/restaurants.csv"

# Raw order fields a model may receive at the moment the estimate / risk score is produced.
# prep_time_min is deliberately absent (actual kitchen time, only known once the food is ready);
# the restaurant's historical avg_prep_min is joined in its place.
RAW_INPUT_COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]

NUMERIC_FEATURES = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
                    "hour_sin", "hour_cos", "is_peak", "restaurant_freq", "rest_rating",
                    "avg_prep_min", "price_tier", "distance_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

# Distance bands: the binned feature, and the same cut points used for the error analysis.
DISTANCE_EDGES = [0.0, 3.0, 7.0, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]

ETA_TARGET = "delivery_time_min"
CANCEL_TARGET = "cancelled"


@functools.lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH).set_index("restaurant_id")


def compute_freq_counts(train):
    """{restaurant_id: number of training orders}. Computed once on the training set (no target used)."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def distance_band(distance):
    band = pd.cut(distance, bins=DISTANCE_EDGES, labels=DISTANCE_LABELS, right=True)
    return band.astype(object).where(band.notna(), "unknown")


def build_features(df, freq_counts):
    """Stateless row-wise features plus the restaurant join and training-set frequency lookup.

    (a) joins restaurants.csv (cuisine, rating, avg_prep_min, price_tier)
    (b) hour and peak-hour flag (19 to 21 inclusive) from order_ts
    (c) cyclical hour encoding (sine, cosine)
    (d) restaurant_id frequency encoding from freq_counts (unseen id -> 0)
    (e) interaction distance_km x rain indicator, and binned distance_band
    """
    out = df.copy()
    rest = _restaurants()
    rid = out["restaurant_id"].astype(int)
    out["cuisine"] = rid.map(rest["cuisine"]).astype(object)
    out["rest_rating"] = rid.map(rest["rating"]).astype(float)
    out["avg_prep_min"] = rid.map(rest["avg_prep_min"]).astype(float)
    out["price_tier"] = rid.map(rest["price_tier"]).astype(float)

    ts = pd.to_datetime(out["order_ts"], format="ISO8601")
    hour = ts.dt.hour.astype(float)
    out["hour"] = hour
    out["is_peak"] = hour.between(19, 21).astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    out["restaurant_freq"] = rid.map(freq_counts).fillna(0).astype(float)

    weather = out["weather"].astype(object)
    rain = weather.isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = out["distance_km"].astype(float) * rain
    out["distance_band"] = distance_band(out["distance_km"].astype(float))

    for c in ["city", "weather", "payment_mode", "cuisine", "distance_band"]:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


def make_preprocessor(linear, extra_numeric=()):
    """linear=True -> OneHotEncoder(drop='first') so the design matrix with an intercept is full rank."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", num, NUMERIC_FEATURES + list(extra_numeric)), ("cat", cat, CATEGORICAL_FEATURES)],
        remainder="drop", verbose_feature_names_out=False)


def feature_step(freq_counts):
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})


def make_pipeline(model, freq_counts, linear, extra_numeric=()):
    return Pipeline([
        ("features", feature_step(freq_counts)),
        ("prep", make_preprocessor(linear, extra_numeric)),
        ("model", model),
    ])


def load_split():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    return train, test


def eta_validation_split(train):
    """The one ETA validation split: 80/20 random split of the training set, seed 42."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
