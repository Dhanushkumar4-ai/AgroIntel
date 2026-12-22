"""
price_persistence.py — Atomic Revised-Observation Persistence with Audit History.

Whenever official Agmarknet 2.0 revises an intraday or previously stored
same-date (ds, crop, state) modal price, this module:
  1. Preserves the prior value in an append-only JSONL revision ledger.
  2. Updates real_historical_prices_state.csv atomically (.tmp -> replace)
     with deduplication on (ds, crop, state) and causal rolling_std_7 recomputation.
  3. Refreshes data_tail_state_<crop>.pkl, clears inference cache, and updates
     the dynamic crop-state availability matrix.

Never deletes genuine market crashes or fabricates missing observations.
"""

from __future__ import annotations

import json
import logging
import pickle
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "app" / "data"
EXP_DIR = DATA_DIR / "experimental"
MODELS_DIR = BASE_DIR / "models"
CSV_PATH = DATA_DIR / "real_historical_prices_state.csv"
REVISION_LOG_PATH = EXP_DIR / "price_revision_history.jsonl"

_write_lock = threading.Lock()


def _append_revision_log(entry: Dict[str, Any]) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    with open(REVISION_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _refresh_crop_tail(df: pd.DataFrame, crop: str) -> Optional[str]:
    crop_df = df[df["crop"] == crop]
    if crop_df.empty:
        return None
    tails: Dict[str, Any] = {}
    for st, grp in crop_df.groupby("state"):
        tail_cols = [c for c in ["ds", "y", "min_price", "max_price", "price_range"] if c in grp.columns]
        recs = grp.sort_values("ds").tail(60)[tail_cols].to_dict(orient="records")
        for r in recs:
            r["ds"] = str(r.get("ds", ""))[:10]
        tails[str(st)] = recs
    tail_path = MODELS_DIR / f"data_tail_state_{crop}.pkl"
    tmp_path = tail_path.with_suffix(".pkl.tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(tails, f)
    tmp_path.replace(tail_path)
    return str(crop_df["ds"].max())[:10]


def record_verified_revision(
    crop: str,
    state: str,
    obs_date: str,
    new_price: float,
    source_endpoint: str = "https://api.agmarknet.gov.in/v1/dashboard-data/",
    reason: str = "OFFICIAL_INTRADAY_REVISION",
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Atomically persist a verified official Agmarknet observation or revision for (obs_date, crop, state).
    Rejects non-positive or confirmed placeholder values (<= ₹10/quintal).
    """
    crop_l = str(crop).strip().lower()
    state_n = str(state).strip()
    obs_d = str(obs_date)[:10]
    new_p = round(float(new_price), 2)

    if new_p <= 10.0:
        return {"status": "REJECTED_INVALID_PRICE", "price": new_p}

    if not CSV_PATH.exists():
        return {"status": "SKIPPED_CSV_MISSING"}

    with _write_lock:
        df = pd.read_csv(CSV_PATH)
        mask = (df["ds"].astype(str).str[:10] == obs_d) & (df["crop"] == crop_l) & (df["state"] == state_n)
        existing = df[mask]

        if not existing.empty:
            old_p = round(float(existing.iloc[-1]["y"]), 2)
            if abs(old_p - new_p) < 0.01:
                return {"status": "UNCHANGED", "price": new_p, "obs_date": obs_d}
            df.loc[mask, "y"] = new_p
            if "min_price" in df.columns:
                df.loc[mask, "min_price"] = round(float(min_price), 2) if min_price is not None else None
            if "max_price" in df.columns:
                df.loc[mask, "max_price"] = round(float(max_price), 2) if max_price is not None else None
            if "price_range" in df.columns:
                if min_price is not None and max_price is not None:
                    df.loc[mask, "price_range"] = round(max(0.0, float(max_price) - float(min_price)), 2)
                else:
                    df.loc[mask, "price_range"] = 0.0
            action = "REVISED"
        else:
            old_p = None
            new_row = {col: None for col in df.columns}
            new_row.update({
                "ds": obs_d,
                "crop": crop_l,
                "state": state_n,
                "y": new_p,
                "min_price": round(float(min_price), 2) if min_price is not None else None,
                "max_price": round(float(max_price), 2) if max_price is not None else None,
                "price_range": round(max(0.0, float(max_price) - float(min_price)), 2) if (min_price is not None and max_price is not None) else 0.0,
            })
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            action = "INSERTED"

        df = df.drop_duplicates(subset=["ds", "crop", "state"], keep="last")
        df = df.sort_values(["crop", "state", "ds"]).reset_index(drop=True)
        # Recompute causal rolling_std_7 (shift(1) prevents leakage)
        df["rolling_std_7"] = df.groupby(["crop", "state"])["y"].transform(
            lambda s: s.shift(1).rolling(7, min_periods=2).std()
        ).fillna(0.0).round(2)

        tmp_csv = CSV_PATH.with_suffix(".csv.tmp")
        df.to_csv(tmp_csv, index=False)
        tmp_csv.replace(CSV_PATH)

        log_entry = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "crop": crop_l,
            "state": state_n,
            "obs_date": obs_d,
            "old_price": old_p,
            "new_price": new_p,
            "source_endpoint": source_endpoint,
            "reason": reason,
        }
        _append_revision_log(log_entry)

        latest_tail_ds = _refresh_crop_tail(df, crop_l)
        try:
            from app.ml.inference import clear_model_cache
            clear_model_cache()
        except Exception:
            pass
        try:
            from app.services.availability_service import generate_availability_matrix
            generate_availability_matrix(save=True)
        except Exception:
            pass

        logger.info(
            f"[PERSIST] {action} {crop_l}/{state_n} {obs_d}: {old_p} -> {new_p} "
            f"(latest_tail={latest_tail_ds})"
        )
        return {"status": action, **log_entry, "latest_tail_date": latest_tail_ds}
