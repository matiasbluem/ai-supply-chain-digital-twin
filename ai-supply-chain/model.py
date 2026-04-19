"""
model.py — Two XGBoost models powering the AI layer of the digital twin.

Model 1: Demand forecasting
  Predicts next-day demand per product per warehouse. Uses lag features,
  rolling stats, and day-of-week encoding. XGBoost handles the non-linearities
  from demand spikes better than linear regression did.

Model 2: Shipment delay prediction
  Binary classifier — will this shipment be late? Features are supplier
  reliability, order size, day of week, and product lead time. This feeds
  into the decision engine to flag at-risk orders proactively.

Both models are intentionally kept simple (shallow trees, low n_estimators)
so they're fast to train inside Streamlit without needing a GPU.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, accuracy_score, roc_auc_score

# XGBoost is the primary model — faster and more accurate than linear regression
# for this kind of noisy, spike-heavy demand data
try:
    from xgboost import XGBRegressor, XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    from sklearn.linear_model import LinearRegression, LogisticRegression
    XGB_AVAILABLE = False
    print("[model] XGBoost not found — falling back to sklearn. Run: pip install xgboost")


# ── Feature engineering ───────────────────────────────────────────────────────

def build_demand_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features for the demand forecasting model.

    The lag and rolling features are the most important here — demand tomorrow
    is heavily influenced by what happened the last few days. The cyclic
    day-of-week encoding avoids the "day 7 to day 1" discontinuity problem.
    """
    df = df.copy()

    # Cyclic day-of-week encoding
    df["dow_sin"] = np.sin(2 * np.pi * df["day"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day"] / 7)

    # Lag features — 1-day and 3-day lookback
    df["demand_lag1"] = df.groupby(["warehouse", "product"])["demand"].shift(1)
    df["demand_lag3"] = df.groupby(["warehouse", "product"])["demand"].shift(3)

    # Rolling stats — mean and std over last 7 days
    df["demand_roll7_mean"] = (
        df.groupby(["warehouse", "product"])["demand"]
        .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )
    df["demand_roll7_std"] = (
        df.groupby(["warehouse", "product"])["demand"]
        .transform(lambda x: x.rolling(7, min_periods=1).std().fillna(0))
    )

    # Regional spike flag — was there a spike recently?
    if "had_regional_spike" in df.columns:
        df["recent_spike"] = (
            df.groupby(["warehouse", "product"])["had_regional_spike"]
            .transform(lambda x: x.rolling(3, min_periods=1).max())
            .astype(int)
        )
    else:
        df["recent_spike"] = 0

    return df


def _fill_demand_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaNs from lag/rolling features. Group-aware so we don't bleed between products."""
    for col in ["demand_lag1", "demand_lag3"]:
        df[col] = (
            df.groupby(["warehouse", "product"])[col]
            .transform(lambda x: x.fillna(x.median()))
        )
    df = df.fillna(0)
    return df


# ── Demand forecasting model ──────────────────────────────────────────────────

def train_forecast_model(demand_df: pd.DataFrame):
    """
    Train an XGBoost regressor to forecast daily demand.

    Returns the trained model and the list of feature columns used,
    so predict_demand can reconstruct the same feature space.
    """
    df = build_demand_features(demand_df)
    df = _fill_demand_features(df)

    df_encoded = pd.get_dummies(df, columns=["product", "warehouse"], drop_first=False)

    feature_cols = (
        ["day", "dow_sin", "dow_cos", "demand_lag1", "demand_lag3",
         "demand_roll7_mean", "demand_roll7_std", "recent_spike"]
        + [c for c in df_encoded.columns if c.startswith("product_") or c.startswith("warehouse_")]
    )

    X = df_encoded[feature_cols]
    y = df_encoded["demand"]

    if XGB_AVAILABLE:
        model = XGBRegressor(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
    else:
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()

    model.fit(X, y)

    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    print(f"[demand model] Training MAE: {mae:.2f} units")

    return model, feature_cols


def predict_demand(model, feature_cols: list, demand_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate demand predictions for each day/product/warehouse.

    In a production system you'd roll this forward into future days.
    Here we're evaluating on the training window since it's a simulation.
    """
    df = build_demand_features(demand_df)
    df = _fill_demand_features(df)

    df_encoded = pd.get_dummies(df, columns=["product", "warehouse"], drop_first=False)

    for col in feature_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    X = df_encoded[feature_cols]
    predictions = model.predict(X)
    df["predicted_demand"] = np.clip(np.round(predictions), 0, None)

    return df[["day", "warehouse", "product", "demand", "predicted_demand"]]


# ── Shipment delay prediction model ──────────────────────────────────────────

DELAY_FEATURE_COLS = [
    "supplier_reliability",
    "day_of_week",
    "is_large_order",
    "qty",
]

def train_delay_model(shipments_df: pd.DataFrame):
    """
    Train an XGBoost classifier to predict whether a shipment will be delayed.

    Features are all things you'd know at the time the order is placed —
    so this can be used proactively, before the delay happens.

    Returns the trained classifier.
    """
    df = shipments_df.copy()

    # Add a lead time feature from the product catalog
    from data import PRODUCTS
    df["lead_time"] = df["product"].map(lambda p: PRODUCTS[p]["lead_time_days"])

    feature_cols = DELAY_FEATURE_COLS + ["lead_time"]

    X = df[feature_cols]
    y = df["is_delayed"]

    if XGB_AVAILABLE:
        model = XGBClassifier(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.1,
            scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),  # handle class imbalance
            random_state=42,
            verbosity=0,
            eval_metric="logloss",
        )
    else:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(max_iter=500)

    model.fit(X, y)

    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    try:
        auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
        print(f"[delay model] Training accuracy: {acc:.2%}, AUC: {auc:.3f}")
    except Exception:
        print(f"[delay model] Training accuracy: {acc:.2%}")

    return model, feature_cols


def predict_delays(delay_model, feature_cols: list, shipments_df: pd.DataFrame) -> pd.DataFrame:
    """
    Score each shipment with a delay probability.

    The decision engine uses this to flag at-risk orders and recommend
    switching to a more reliable supplier before it's too late.
    """
    from data import PRODUCTS

    df = shipments_df.copy()
    df["lead_time"] = df["product"].map(lambda p: PRODUCTS[p]["lead_time_days"])

    X = df[feature_cols]
    df["delay_probability"] = delay_model.predict_proba(X)[:, 1]
    df["predicted_delayed"] = (df["delay_probability"] > 0.4).astype(int)

    return df
