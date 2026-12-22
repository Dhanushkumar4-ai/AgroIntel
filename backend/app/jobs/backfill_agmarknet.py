"""
backfill_agmarknet.py — Resumable, Rate-Limit-Aware Official Agmarknet 2.0 Backfill.

Uses ONLY the public official endpoint:
  POST https://api.agmarknet.gov.in/v1/dashboard-data/ (dashboard: statewise_price_arrival_sp)

Features:
  - Single-threaded polite pacing (default 1.2s delay between requests)
  - Respects HTTP 429 & Retry-After header; stops cleanly without hammering
  - Incremental progress checkpointing (backfill_progress.json)
  - Zero fabrication: skips Sundays/holidays/empty reports cleanly
  - Deduplicates on (ds, crop, state) & refreshes data_tail_state_<crop>.pkl
  - Uses cmdt_id=2 (Paddy Common) for 'rice' to match 2019-2026 training target
"""

import argparse
import json
import logging
import pickle
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import httpx
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("app.jobs.backfill_agmarknet")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "app" / "data"
EXP_DIR = DATA_DIR / "experimental"
MODELS_DIR = BASE_DIR / "models"
CSV_PATH = DATA_DIR / "real_historical_prices_state.csv"
PROGRESS_PATH = EXP_DIR / "backfill_progress.json"

AGMARKNET_URL = "https://api.agmarknet.gov.in/v1/dashboard-data/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Content-Type": "application/json",
    "Accept": "application/json",
    "Origin": "https://agmarknet.gov.in",
    "Referer": "https://agmarknet.gov.in/",
}
CROP_IDS = {"wheat": 1, "rice": 2, "maize": 4, "onion": 23, "potato": 24}
BOUNDS = {"wheat": (800, 10000), "rice": (800, 12000), "maize": (600, 8000), "onion": (150, 15000), "potato": (150, 10000)}


def _load_progress() -> Dict:
    if PROGRESS_PATH.exists():
        try:
            return json.load(open(PROGRESS_PATH))
        except Exception:
            pass
    return {"completed_keys": [], "rows_added_total": 0, "last_run_status": "NEVER"}


def _save_progress(prog: Dict) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS_PATH, "w") as f:
        json.dump(prog, f, indent=2)


def refresh_state_tails(df: pd.DataFrame) -> Dict[str, str]:
    latest_dates = {}
    for crop in CROP_IDS:
        cdf = df[df["crop"] == crop].copy()
        if cdf.empty:
            continue
        tails = {}
        for st, grp in cdf.groupby("state"):
            avail = [c for c in ("ds", "y", "min_price", "max_price", "price_range") if c in grp.columns]
            rows = grp.sort_values("ds").tail(60)[avail].to_dict(orient="records")
            for r in rows:
                r["ds"] = str(r["ds"])[:10]
            tails[st] = rows
        with open(MODELS_DIR / f"data_tail_state_{crop}.pkl", "wb") as f:
            pickle.dump(tails, f)
        latest_dates[crop] = str(cdf["ds"].max())[:10]
    return latest_dates


def run_backfill(start_str: str = "2026-10-17", end_str: str = "", delay_s: float = 1.2, max_requests: int = 400) -> Dict:
    from app.ml.build_state_dataset import _norm_state

    start_d = date.fromisoformat(start_str)
    end_d = date.fromisoformat(end_str) if end_str else date.today()
    prog = _load_progress()
    done = set(prog.get("completed_keys", []))

    new_rows: List[Dict] = []
    requests_sent = 0
    rate_limited = False
    empty_days = 0

    cur_d = start_d
    while cur_d <= end_d and requests_sent < max_requests and not rate_limited:
        dt_str = cur_d.isoformat()
        for crop, cid in CROP_IDS.items():
            key = f"{crop}:{dt_str}"
            if key in done:
                continue
            if requests_sent >= max_requests:
                break
            payload = {"dashboard": "statewise_price_arrival_sp", "from_date": dt_str, "to_date": dt_str, "commodity": [cid], "limit": 60}
            try:
                r = httpx.post(AGMARKNET_URL, json=payload, headers=HEADERS, timeout=15)
                requests_sent += 1
                if r.status_code == 429:
                    retry_after = r.headers.get("Retry-After")
                    logger.warning(f"[BACKFILL] HTTP 429 rate-limited at {key} (Retry-After={retry_after}). Stopping cleanly to respect server.")
                    rate_limited = True
                    break
                if r.status_code == 200:
                    recs = r.json().get("data", {}).get("records", [])
                    lo, hi = BOUNDS[crop]
                    day_count = 0
                    for rec in recs:
                        st_raw = rec.get("state_name")
                        val_raw = rec.get("as_on")
                        if not st_raw or val_raw in (None, "", "None"):
                            continue
                        try:
                            val = float(val_raw)
                        except ValueError:
                            continue
                        if not (lo <= val <= hi):
                            continue
                        new_rows.append({
                            "ds": dt_str,
                            "crop": crop,
                            "state": _norm_state(str(st_raw)),
                            "y": round(val, 2),
                            "min_price": float("nan"),
                            "max_price": float("nan"),
                            "market_count": None,
                            "price_range": 0.0,
                            "rolling_std_7": 0.0,
                        })
                        day_count += 1
                    if day_count == 0:
                        empty_days += 1
                    done.add(key)
                else:
                    logger.warning(f"[BACKFILL] Unexpected HTTP {r.status_code} for {key}")
            except Exception as e:
                logger.warning(f"[BACKFILL] Error fetching {key}: {e}")
                rate_limited = True
                break
            time.sleep(delay_s)
        cur_d += timedelta(days=1)

    net_added = 0
    latest_dates = {}
    if new_rows:
        df_old = pd.read_csv(CSV_PATH)
        before_len = len(df_old)
        df_old["ds"] = pd.to_datetime(df_old["ds"]).dt.strftime("%Y-%m-%d")
        df_comb = pd.concat([df_old, pd.DataFrame(new_rows)], ignore_index=True)
        df_comb = df_comb.drop_duplicates(subset=["ds", "crop", "state"], keep="last")
        df_comb = df_comb.sort_values(["crop", "state", "ds"]).reset_index(drop=True)
        df_comb["rolling_std_7"] = df_comb.groupby(["crop", "state"])["y"].transform(
            lambda s: s.shift(1).rolling(7, min_periods=2).std()
        ).fillna(0.0).round(2)
        tmp_csv = CSV_PATH.with_suffix(".csv.tmp")
        df_comb.to_csv(tmp_csv, index=False)
        tmp_csv.replace(CSV_PATH)
        net_added = len(df_comb) - before_len
        latest_dates = refresh_state_tails(df_comb)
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

    prog["completed_keys"] = sorted(done)
    prog["rows_added_total"] = prog.get("rows_added_total", 0) + net_added
    prog["last_run_status"] = "RATE_LIMITED_PAUSED" if rate_limited else "COMPLETE"
    prog["last_run_date"] = date.today().isoformat()
    _save_progress(prog)

    return {
        "status": prog["last_run_status"],
        "requests_sent": requests_sent,
        "raw_rows_fetched": len(new_rows),
        "net_new_rows_added": net_added,
        "empty_days_skipped": empty_days,
        "completed_keys_total": len(done),
        "latest_tail_dates": latest_dates,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Resumable Agmarknet 2.0 Historical Backfill")
    p.add_argument("--start", default="2026-10-17")
    p.add_argument("--end", default="")
    p.add_argument("--delay", type=float, default=1.2)
    p.add_argument("--max-requests", type=int, default=400)
    args = p.parse_args()
    print(json.dumps(run_backfill(args.start, args.end, args.delay, args.max_requests), indent=2))

