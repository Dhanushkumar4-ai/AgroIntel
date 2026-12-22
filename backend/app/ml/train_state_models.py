"""
train_state_models.py — Train State-Aware Residual-Return XGBoost Models (v4.4.0).

Methodology (matches production models/xgboost_state_<crop>.pkl):
  1. Loads real_historical_prices_state.csv and filters confirmed invalid
     placeholders (y <= 10.0 Rs./quintal) so they cannot contaminate lags,
     rolling stats, or training targets.
  2. Builds 12 scale-invariant causal features using group-wise shift(1):
       DELTA_FEATS = [
         state_enc, d_l7, d_l14, d_l30, d_r7, d_r30, rel_std7,
         day_of_year, month, day_of_week, year, bs
       ]
  3. Target: 1-day residual return y_ret = (y - lag_1) / lag_1.
     TRAINING-TARGET CLIPPING ONLY: y_ret is clipped to [-0.30, +0.30] during
     training to prevent extreme historical outliers from destabilizing trees.
     NO inference-time prediction clamping is performed.
  4. Evaluates strictly chronologically (train < 2026-01-01, test >= 2026-01-01)
     against 1-day Persistence baseline, then trains the production model on
     full clean data.

NOTE: Running this script directly overwrites models/xgboost_state_<crop>.pkl.
      Always back up models/ before running a retrain.
"""

import json
import pickle
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

from app.ml.feature_engineering import is_black_swan_period

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR = BASE_DIR / "app" / "data"

CROPS = ["rice", "wheat", "maize", "onion", "potato"]

DELTA_FEATS = [
    "state_enc", "d_l7", "d_l14", "d_l30", "d_r7", "d_r30",
    "rel_std7", "day_of_year", "month", "day_of_week", "year", "bs",
]

# Training-target clipping bounds (applied ONLY to training y_ret, NEVER to inference output)
TRAIN_TARGET_CLIP_LOW = -0.30
TRAIN_TARGET_CLIP_HIGH = 0.30

# Confirmed placeholder floor (Rs./quintal) excluded prior to feature engineering
MIN_VALID_PRICE_RS_QTL = 10.0


def load_state_dataset() -> pd.DataFrame:
    path = DATA_DIR / "real_historical_prices_state.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist.")
    df = pd.read_csv(path)
    df["ds"] = pd.to_datetime(df["ds"])
    # Exclude confirmed invalid placeholders (e.g., Rs. 1.00/quintal) before lag calculation
    df = df[df["y"] > MIN_VALID_PRICE_RS_QTL].copy()
    df = df.drop_duplicates(subset=["ds", "crop", "state"], keep="last")
    df = df.sort_values(["crop", "state", "ds"]).reset_index(drop=True)
    return df


def build_residual_return_features(group: pd.DataFrame) -> pd.DataFrame:
    df = group.copy().sort_values("ds").reset_index(drop=True)
    df["lag_1"] = df["y"].shift(1)
    df["lag_7"] = df["y"].shift(7)
    df["lag_14"] = df["y"].shift(14)
    df["lag_30"] = df["y"].shift(30)
    # Causal rolling windows (shift(1) prevents target leakage)
    df["r7"] = df["y"].shift(1).rolling(7, min_periods=1).mean()
    df["r30"] = df["y"].shift(1).rolling(30, min_periods=1).mean()
    df["rs7"] = df["y"].shift(1).rolling(7, min_periods=2).std().fillna(0.0)

    df["d_l7"] = (df["lag_1"] - df["lag_7"]) / df["lag_7"].clip(lower=1.0)
    df["d_l14"] = (df["lag_1"] - df["lag_14"]) / df["lag_14"].clip(lower=1.0)
    df["d_l30"] = (df["lag_1"] - df["lag_30"]) / df["lag_30"].clip(lower=1.0)
    df["d_r7"] = (df["lag_1"] - df["r7"]) / df["r7"].clip(lower=1.0)
    df["d_r30"] = (df["lag_1"] - df["r30"]) / df["r30"].clip(lower=1.0)
    df["rel_std7"] = df["rs7"] / df["r7"].clip(lower=1.0)

    df["day_of_year"] = df["ds"].dt.dayofyear
    df["month"] = df["ds"].dt.month
    df["day_of_week"] = df["ds"].dt.dayofweek
    df["year"] = df["ds"].dt.year
    df["bs"] = [is_black_swan_period(d.date()) for d in df["ds"]]

    # Residual return target (clipped ONLY on training rows in train_crop_models)
    df["y_ret_raw"] = (df["y"] - df["lag_1"]) / df["lag_1"].clip(lower=1.0)
    return df


def process_crop_dataframe(crop_df: pd.DataFrame) -> pd.DataFrame:
    groups = []
    for _, grp in crop_df.groupby("state"):
        if len(grp) >= 15:
            groups.append(build_residual_return_features(grp))
    if not groups:
        return pd.DataFrame()
    out = pd.concat(groups, ignore_index=True)
    return out.dropna(subset=["lag_1", "lag_7", "lag_14", "lag_30"]).reset_index(drop=True)


def _new_estimator() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )


def train_crop_models(save_artifacts: bool = True):
    df_all = load_state_dataset()
    now_iso = datetime.now(timezone.utc).isoformat()
    eval_summary = {}

    for crop in CROPS:
        crop_raw = df_all[df_all["crop"] == crop].copy()
        if crop_raw.empty:
            continue
        crop_df = process_crop_dataframe(crop_raw)
        if crop_df.empty:
            continue

        le = LabelEncoder()
        crop_df["state_enc"] = le.fit_transform(crop_df["state"])

        split_dt = pd.to_datetime("2026-01-01")
        train_df = crop_df[crop_df["ds"] < split_dt].copy()
        test_df = crop_df[crop_df["ds"] >= split_dt].copy()
        if test_df.empty:
            cut = int(len(crop_df) * 0.8)
            train_df, test_df = crop_df.iloc[:cut].copy(), crop_df.iloc[cut:].copy()

        # Clip training target ONLY (never clamp test targets or inference predictions)
        y_train_clipped = train_df["y_ret_raw"].clip(TRAIN_TARGET_CLIP_LOW, TRAIN_TARGET_CLIP_HIGH)

        eval_model = _new_estimator()
        eval_model.fit(train_df[DELTA_FEATS], y_train_clipped)
        pred_ret = eval_model.predict(test_df[DELTA_FEATS])
        pred_price = np.maximum(50.0, test_df["lag_1"].values * (1.0 + pred_ret))
        actual_price = test_df["y"].values
        pers_mae = float(mean_absolute_error(actual_price, test_df["lag_1"].values))
        mae = float(mean_absolute_error(actual_price, pred_price))
        rmse = float(np.sqrt(mean_squared_error(actual_price, pred_price)))
        mape = float(np.mean(np.abs((actual_price - pred_price) / np.maximum(actual_price, 1.0))) * 100.0)
        r2 = float(r2_score(actual_price, pred_price))

        logger.info(
            f"[{crop.upper()}] 2026 OOS MAE=Rs.{mae:.2f} (Persistence={pers_mae:.2f}) | "
            f"RMSE=Rs.{rmse:.2f} | MAPE={mape:.2f}% | R2={r2:.4f}"
        )

        # Production model trained on full clean data (with training-target clipping)
        prod_model = _new_estimator()
        prod_model.fit(
            crop_df[DELTA_FEATS],
            crop_df["y_ret_raw"].clip(TRAIN_TARGET_CLIP_LOW, TRAIN_TARGET_CLIP_HIGH),
        )
        max_dt = crop_df["ds"].max().strftime("%Y-%m-%d")

        if save_artifacts:
            with open(MODELS_DIR / f"state_encoder_{crop}.pkl", "wb") as f:
                pickle.dump(le, f)
            artifact = {
                "mode": "residual_return",
                "model": prod_model,
                "feature_cols": DELTA_FEATS,
                "trained_at": now_iso,
                "max_training_date": max_dt,
                "eval_split": "train < 2026-01-01, test >= 2026-01-01",
                "train_target_clip": [TRAIN_TARGET_CLIP_LOW, TRAIN_TARGET_CLIP_HIGH],
                "inference_clamping": False,
            }
            with open(MODELS_DIR / f"xgboost_state_{crop}.pkl", "wb") as f:
                pickle.dump(artifact, f)

            data_tail = {}
            tail_cols = [c for c in ["ds", "y", "min_price", "max_price", "price_range"] if c in crop_df.columns]
            for st, grp in crop_df.groupby("state"):
                recs = grp.sort_values("ds").tail(60)[tail_cols].to_dict(orient="records")
                for r in recs:
                    if hasattr(r.get("ds"), "strftime"):
                        r["ds"] = r["ds"].strftime("%Y-%m-%d")
                data_tail[st] = recs
            with open(MODELS_DIR / f"data_tail_state_{crop}.pkl", "wb") as f:
                pickle.dump(data_tail, f)

        eval_summary[crop] = {
            "mode": "residual_return",
            "train_target_clip": [TRAIN_TARGET_CLIP_LOW, TRAIN_TARGET_CLIP_HIGH],
            "inference_clamping": False,
            "state_aware": {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2), "r2": round(r2, 4)},
            "persistence_1d_mae": round(pers_mae, 2),
            "test_samples": len(test_df),
            "total_records": len(crop_df),
            "states_covered": len(le.classes_),
            "max_training_date": max_dt,
            "feature_cols": DELTA_FEATS,
        }

    return eval_summary


if __name__ == "__main__":
    print(json.dumps(train_crop_models(save_artifacts=True), indent=2))
