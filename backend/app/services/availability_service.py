"""
availability_service.py — Dynamic Crop-State Availability Matrix for AgroIntel.

Computes exact, evidence-based availability for every (crop, state/UT) pair
dynamically from:
  - backend/frontend/indian_districts.json (all 28 states + 8 UTs)
  - backend/models/state_encoder_<crop>.pkl
  - backend/models/data_tail_state_<crop>.pkl
  - backend/app/data/mandi_cache.json (structured live API entries only)
  - AGMARKNET_STATE_IDS official mapping status

Never hardcodes supported counts (e.g., 113). Refreshes automatically whenever
daily synchronization or historical backfill updates underlying data files.
"""

from __future__ import annotations

import json
import logging
import pickle
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "app" / "data"
EXP_DIR = DATA_DIR / "experimental"
DISTRICTS_PATH = BASE_DIR / "frontend" / "indian_districts.json"
CACHE_PATH = DATA_DIR / "mandi_cache.json"
AVAILABILITY_PATH = EXP_DIR / "crop_state_availability.json"

SUPPORTED_CROPS = ["wheat", "rice", "maize", "onion", "potato"]

# Official Agmarknet 2.0 UT discrepancies verified via /v1/daily-price-arrival/filters
COMPOSITE_SPLIT_UTS = {
    "dadra and nagar haveli and daman and diu": [8, 9],  # Split as Dadra & NH (8) and Daman & Diu (9)
}
UNMAPPED_OFFICIAL_UTS = {
    "ladakh",  # Absent from official Agmarknet 2.0 /v1/daily-price-arrival/filters
}

_memory_cache: Dict[str, Any] = {"mtime": 0.0, "data": None}


def _latest_source_mtime() -> float:
    paths: List[Path] = [DISTRICTS_PATH, CACHE_PATH]
    for crop in SUPPORTED_CROPS:
        paths.append(MODELS_DIR / f"state_encoder_{crop}.pkl")
        paths.append(MODELS_DIR / f"data_tail_state_{crop}.pkl")
    mtimes = [p.stat().st_mtime for p in paths if p.exists()]
    return max(mtimes) if mtimes else 0.0


def _load_entities() -> List[str]:
    if not DISTRICTS_PATH.exists():
        return []
    data = json.loads(DISTRICTS_PATH.read_text(encoding="utf-8"))
    return sorted(s["state"] for s in data.get("states", []) if s.get("state"))


def _load_structured_api_cache() -> Dict[str, Dict[str, Any]]:
    if not CACHE_PATH.exists():
        return {}
    try:
        raw = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in raw.items():
        if isinstance(v, dict) and v.get("modal_price") and v.get("arrival_date") and "source" in v:
            out[k.lower()] = v
    return out


def _span_days(origin: date, d_str: Optional[str]) -> Optional[int]:
    if not d_str:
        return None
    try:
        return (origin - date.fromisoformat(str(d_str)[:10])).days
    except ValueError:
        return None


def _evaluate_freshness(raw_dates: List[str], origin_dt: date) -> tuple[bool, List[str], Dict[str, Optional[int]]]:
    """Exact same freshness thresholds as app.ml.inference._predict_state_aware_xgboost."""
    issues: List[str] = []
    tail_latest = raw_dates[-1] if raw_dates else None
    tail_gap = _span_days(origin_dt, tail_latest)
    lag_7_span = _span_days(origin_dt, raw_dates[-7] if len(raw_dates) >= 7 else None)
    lag_30_span = _span_days(origin_dt, raw_dates[-30] if len(raw_dates) >= 30 else None)

    recent_7_gaps: List[int] = []
    if len(raw_dates) >= 2:
        last_8 = raw_dates[-8:]
        for a, b in zip(last_8, last_8[1:]):
            try:
                recent_7_gaps.append((date.fromisoformat(b[:10]) - date.fromisoformat(a[:10])).days)
            except ValueError:
                pass
    max_gap_last_7 = max(recent_7_gaps) if recent_7_gaps else None

    if len(raw_dates) < 15:
        issues.append(f"insufficient_observations ({len(raw_dates)} < 15)")
    if tail_gap is not None and tail_gap > 14:
        issues.append(f"tail_gap_days={tail_gap}d (>14d)")
    if max_gap_last_7 is not None and max_gap_last_7 > 14:
        issues.append(f"max_gap_last_7={max_gap_last_7}d (>14d)")
    if lag_7_span is not None and lag_7_span > 21:
        issues.append(f"lag_7_span_days={lag_7_span}d (>21d)")
    if lag_30_span is not None and lag_30_span > 65:
        issues.append(f"lag_30_span_days={lag_30_span}d (>65d)")

    metrics = {
        "tail_gap_days": tail_gap,
        "max_gap_last_7": max_gap_last_7,
        "lag_7_span_days": lag_7_span,
        "lag_30_span_days": lag_30_span,
    }
    return len(issues) == 0, issues, metrics


def _mapping_status(state: str, agmarknet_ids: Dict[str, int]) -> tuple[str, Optional[Any]]:
    sl = state.strip().lower()
    if sl in COMPOSITE_SPLIT_UTS:
        return "COMPOSITE_UT_SPLIT", COMPOSITE_SPLIT_UTS[sl]
    if sl in UNMAPPED_OFFICIAL_UTS:
        return "UNMAPPED_OFFICIAL_STATE", None
    if sl in agmarknet_ids:
        return "MAPPED", agmarknet_ids[sl]
    return "UNMAPPED_OFFICIAL_STATE", None


def generate_availability_matrix(save: bool = True) -> Dict[str, Any]:
    """Compute the complete crop-state availability matrix dynamically."""
    from app.ml.build_state_dataset import _norm_state
    from app.services.mandi_service import AGMARKNET_STATE_IDS

    entities = _load_entities()
    api_cache = _load_structured_api_cache()
    today = date.today()

    matrix: Dict[str, Dict[str, Any]] = {}
    summary_by_crop: Dict[str, Dict[str, int]] = {}
    total_forecast = total_price_only = total_unavailable = 0

    for crop in SUPPORTED_CROPS:
        enc_path = MODELS_DIR / f"state_encoder_{crop}.pkl"
        tail_path = MODELS_DIR / f"data_tail_state_{crop}.pkl"

        encoder_classes = set()
        if enc_path.exists():
            try:
                with open(enc_path, "rb") as f:
                    enc = pickle.load(f)
                encoder_classes = set(getattr(enc, "classes_", []))
            except Exception as e:
                logger.warning(f"Failed loading encoder for {crop}: {e}")

        tails: Dict[str, List[Dict[str, Any]]] = {}
        if tail_path.exists():
            try:
                with open(tail_path, "rb") as f:
                    loaded = pickle.load(f)
                if isinstance(loaded, dict):
                    tails = loaded
            except Exception as e:
                logger.warning(f"Failed loading tail for {crop}: {e}")

        states_out: List[Dict[str, Any]] = []
        counts = {"FORECAST_AVAILABLE": 0, "PRICE_ONLY": 0, "UNAVAILABLE": 0}

        for state in entities:
            norm_st = _norm_state(state)
            map_status, state_id = _mapping_status(state, AGMARKNET_STATE_IDS)
            in_encoder = norm_st in encoder_classes
            st_tail = tails.get(norm_st, []) or tails.get(state, [])
            tail_dates = [str(r.get("ds", ""))[:10] for r in st_tail if r.get("ds") and float(r.get("y", 0) or 0) > 0]
            tail_latest_date = tail_dates[-1] if tail_dates else None
            tail_latest_price = round(float(st_tail[-1]["y"]), 2) if (st_tail and st_tail[-1].get("y")) else None

            cache_entry = api_cache.get(f"{crop}_{state.strip().lower()}")
            cache_date = str(cache_entry.get("arrival_date", ""))[:10] if cache_entry else None
            cache_price = round(float(cache_entry["modal_price"]), 2) if (cache_entry and cache_entry.get("modal_price")) else None

            # Use live cache price/date if newer than tail; otherwise tail
            latest_date = tail_latest_date
            latest_price = tail_latest_price
            price_source = "historical_apmc_tail" if tail_latest_price is not None else "unavailable"
            if cache_date and cache_price is not None:
                if not latest_date or cache_date >= latest_date:
                    latest_date = cache_date
                    latest_price = cache_price
                    price_source = "agmarknet_v2_live_cache"

            # Anchor freshness check to the most recent genuine observation date
            # (or today if evaluating recency of the historical tail against today).
            origin_dt = today
            if latest_date:
                try:
                    obs_dt = date.fromisoformat(latest_date)
                    if obs_dt <= today:
                        origin_dt = obs_dt
                except ValueError:
                    pass

            tail_for_check = list(tail_dates)
            if cache_date and cache_price is not None and tail_for_check and cache_date > tail_for_check[-1]:
                tail_for_check.append(cache_date)

            hist_ok, issues, gap_metrics = _evaluate_freshness(tail_for_check, origin_dt)
            data_age_days = (today - date.fromisoformat(latest_date)).days if latest_date else None
            # Reject extremely stale observations (> 14 days old relative to today) for forecasting
            recent_enough = data_age_days is not None and data_age_days <= 14

            if in_encoder and hist_ok and recent_enough and latest_price is not None:
                status = "FORECAST_AVAILABLE"
                reason_code = "OK"
                reason = "State-specific historical coverage and recent observation are verified."
                forecast_allowed = True
                price_available = True
            elif latest_price is not None:
                status = "PRICE_ONLY"
                forecast_allowed = False
                price_available = True
                if not in_encoder:
                    reason_code = "INSUFFICIENT_STATE_DATA"
                    reason = (
                        f"Only {len(tail_dates)} historical observation(s) available; "
                        f"insufficient to train a state-specific forecast."
                    )
                elif not recent_enough:
                    reason_code = "STALE_OBSERVATION"
                    reason = f"Latest verified observation is {data_age_days} days old ({latest_date}); forecast paused."
                else:
                    reason_code = "UNRELIABLE_HISTORY_GAP"
                    reason = f"Historical reporting gaps detected ({', '.join(issues)}); forecast paused."
            else:
                status = "UNAVAILABLE"
                forecast_allowed = False
                price_available = False
                if map_status == "COMPOSITE_UT_SPLIT":
                    reason_code = "COMPOSITE_UT_SPLIT"
                    reason = (
                        "Official Agmarknet 2.0 reports Dadra & Nagar Haveli (ID 8) and "
                        "Daman & Diu (ID 9) separately; no merged UT price series exists."
                    )
                elif map_status == "UNMAPPED_OFFICIAL_STATE":
                    reason_code = "UNMAPPED_OFFICIAL_STATE"
                    reason = "Not listed in official Agmarknet 2.0 state filters; no official APMC series available."
                else:
                    reason_code = "NO_HISTORICAL_RECORDS"
                    reason = "Official Agmarknet mapping exists, but no genuine APMC price records were reported for this crop."

            counts[status] += 1
            states_out.append({
                "state": state,
                "status": status,
                "status_label": (
                    "State-specific forecast available" if status == "FORECAST_AVAILABLE"
                    else ("Latest price only (forecast unavailable)" if status == "PRICE_ONLY"
                          else "Market data unavailable")
                ),
                "forecast_allowed": forecast_allowed,
                "price_available": price_available,
                "reason_code": reason_code,
                "reason": reason,
                "mapping_status": map_status,
                "agmarknet_state_id": state_id,
                "in_encoder": in_encoder,
                "tail_records_count": len(tail_dates),
                "latest_observation_date": latest_date,
                "latest_price": latest_price,
                "price_source": price_source,
                "data_age_days": data_age_days,
                "freshness_issues": issues,
                **gap_metrics,
            })

        # Sort priority: FORECAST_AVAILABLE -> PRICE_ONLY -> UNAVAILABLE, alphabetical within group
        order = {"FORECAST_AVAILABLE": 0, "PRICE_ONLY": 1, "UNAVAILABLE": 2}
        states_out.sort(key=lambda x: (order[x["status"]], x["state"]))

        total_forecast += counts["FORECAST_AVAILABLE"]
        total_price_only += counts["PRICE_ONLY"]
        total_unavailable += counts["UNAVAILABLE"]
        summary_by_crop[crop] = counts
        matrix[crop] = {
            "crop": crop,
            "counts": counts,
            "states": states_out,
        }

    result: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_entities": len(entities),
        "crops_count": len(SUPPORTED_CROPS),
        "total_pairs": len(entities) * len(SUPPORTED_CROPS),
        "totals": {
            "FORECAST_AVAILABLE": total_forecast,
            "PRICE_ONLY": total_price_only,
            "UNAVAILABLE": total_unavailable,
        },
        "summary_by_crop": summary_by_crop,
        "crops": matrix,
    }

    if save:
        EXP_DIR.mkdir(parents=True, exist_ok=True)
        tmp = AVAILABILITY_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        tmp.replace(AVAILABILITY_PATH)
        _memory_cache["mtime"] = _latest_source_mtime()
        _memory_cache["data"] = result
        logger.info(
            f"[AVAILABILITY] Refreshed matrix: {total_forecast} FORECAST_AVAILABLE, "
            f"{total_price_only} PRICE_ONLY, {total_unavailable} UNAVAILABLE"
        )
    return result


def get_availability_matrix(force_refresh: bool = False) -> Dict[str, Any]:
    """Return cached matrix if underlying data files have not changed; else recompute."""
    src_mtime = _latest_source_mtime()
    if (
        not force_refresh
        and _memory_cache.get("data") is not None
        and _memory_cache.get("mtime", 0.0) >= src_mtime
    ):
        return _memory_cache["data"]

    if not force_refresh and AVAILABILITY_PATH.exists():
        if AVAILABILITY_PATH.stat().st_mtime >= src_mtime:
            try:
                data = json.loads(AVAILABILITY_PATH.read_text(encoding="utf-8"))
                _memory_cache["mtime"] = src_mtime
                _memory_cache["data"] = data
                return data
            except Exception:
                pass

    return generate_availability_matrix(save=True)


def get_state_availability(crop: str, state: str) -> Optional[Dict[str, Any]]:
    crop_clean = (crop or "").strip().lower()
    state_clean = (state or "").strip().lower()
    mat = get_availability_matrix()
    crop_block = mat.get("crops", {}).get(crop_clean)
    if not crop_block:
        return None
    for row in crop_block.get("states", []):
        if row["state"].strip().lower() == state_clean:
            return row
    return None

