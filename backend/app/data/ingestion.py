import pandas as pd
import numpy as np
import requests
import logging
import json
import time
from pathlib import Path
from datetime import datetime, date, timedelta
from app.core.config import settings

logger = logging.getLogger(__name__)

# ── Agmarknet 2.0 commodity and state IDs (confirmed via public API) ──────────
_AGMARKNET_BASE = "https://api.agmarknet.gov.in/v1"
_AGMARKNET_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120",
    "Origin": "https://agmarknet.gov.in",
    "Referer": "https://agmarknet.gov.in/",
    "Accept": "application/json",
}
_AGMARKNET_COMMODITY_IDS = {
    "wheat": 1, "rice": 3, "maize": 4, "onion": 23, "potato": 24,
}
_AGMARKNET_STATE_IDS = {
    "andhra pradesh": 2, "assam": 4, "bihar": 5, "chandigarh": 6,
    "chhattisgarh": 7, "gujarat": 11, "haryana": 12, "himachal pradesh": 13,
    "jharkhand": 15, "karnataka": 16, "kerala": 17, "madhya pradesh": 19,
    "maharashtra": 20, "manipur": 21, "odisha": 26, "punjab": 28,
    "rajasthan": 29, "telangana": 32, "tamil nadu": 31,
    "uttar pradesh": 34, "uttarakhand": 35, "west bengal": 36,
    "delhi": 38, "jammu and kashmir": 14,
}

class DataIngestion:
    
    @staticmethod
    def fetch_live_weather(location: str = "Delhi") -> dict:
        """
        Fetches real-time weather from OpenWeather API.
        Falls back to simulation if no API key or API fails.
        """
        api_key = settings.OPENWEATHER_API_KEY
        if api_key and api_key != "mock_weather_key":
            try:
                url = f"http://api.openweathermap.org/data/2.5/weather?q={location}&appid={api_key}&units=metric"
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    data = response.json()
                    return {
                        "temperature": data["main"]["temp"],
                        "humidity": data["main"]["humidity"],
                        "rainfall": data.get("rain", {}).get("1h", 0) * 24 * 30, # Approx seasonal rainfall based on current
                    }
            except Exception as e:
                logger.warning(f"Live Weather API failed for {location}: {e}. Falling back to simulation.")
                
        # 2. Fallback Simulator — seeded to today's date so values are stable within a day
        seed = int(datetime.now().strftime("%Y%m%d")) + hash(location) % 10000
        rng = np.random.default_rng(abs(seed))
        return {
            "temperature": round(28.5 + rng.normal(0, 3), 1),
            "humidity":    round(60.0 + rng.normal(0, 10), 1),
            "rainfall":    round(150.0 + rng.normal(0, 50), 1),
        }

    @staticmethod
    def fetch_live_market_data(crop_name: str, state: str = "All") -> dict:
        """
        Fetches mandi prices from data.gov.in (updates every ~3 days, not live-streaming).
        Multi-source strategy:
          1. data.gov.in OGD API (primary, 3-day update cycle)
          2. Cache fallback (≤3 days old)
          3. Historical CSV median (informed estimate)
          4. Simulation (last resort)

        Always returns data_quality badge and data_age_hours for UI transparency.
        """
        crop_clean  = crop_name.lower().strip()
        state_clean = state.strip()

        # 1. Setup cache path
        base_dir   = Path(__file__).resolve().parent.parent.parent
        cache_path = base_dir / "app" / "data" / "mandi_cache.json"

        # Load existing cache
        cache = {}
        if cache_path.exists():
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    cache = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to read mandi cache: {e}")

        def _save_cache(key: str, price: float, source: str, arrival_date: str):
            """Helper: write only verified API-origin price entries to cache file."""
            if source not in ("agmarknet_v2_live", "api_data_gov_in") or not arrival_date:
                return
            cache[key] = {
                "price": price,
                "source": source,
                "arrival_date": arrival_date,
                "timestamp": datetime.now().isoformat(),
            }
            try:
                tmp = cache_path.with_suffix(".tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(cache, f, indent=2)
                tmp.replace(cache_path)
            except Exception as ce:
                logger.warning(f"Failed to write mandi cache: {ce}")

        def _age_hours(timestamp_str: str) -> float:
            """Return how many hours ago a timestamp was."""
            try:
                ts = datetime.fromisoformat(timestamp_str)
                return round((datetime.now() - ts).total_seconds() / 3600, 1)
            except Exception:
                return 9999.0

        # 2a. Agmarknet 2.0 API (PRIMARY — official live government mandi prices)
        try:
            from app.services.mandi_service import get_latest_price
            m_res = get_latest_price(crop_clean, state_clean if state_clean.lower() != "all" else None)
            if m_res and m_res.modal_price > 0:
                src_lower = str(m_res.source or "").lower()
                is_agmarknet_live = bool(m_res.from_api and "agmarknet" in src_lower)
                is_datagov_live = bool(m_res.from_api and "data.gov.in" in src_lower)
                resolved_source = (
                    "agmarknet_v2_live" if is_agmarknet_live
                    else ("api_data_gov_in" if is_datagov_live else "historical_apmc_baseline")
                )
                logger.info(
                    f"[MANDI] Hit for {crop_clean}/{state_clean} ({resolved_source}): "
                    f"Rs.{m_res.modal_price}/q ({m_res.market}) on {m_res.arrival_date}"
                )
                return {
                    "current_price":              m_res.modal_price,
                    "data_source":                resolved_source,
                    "data_quality":               m_res.freshness_label.lower(),
                    "data_age_hours":             m_res.data_age_days * 24,
                    "data_age_days":              m_res.data_age_days,
                    "arrival_date":               m_res.arrival_date,
                    "observation_date":           m_res.observation_date or m_res.arrival_date,
                    "market":                     m_res.market,
                    "state":                      m_res.state,
                    "market_scope":               m_res.market_scope,
                    "variety":                    m_res.variety,
                    "price_type":                 m_res.price_type,
                    "period_start":               m_res.period_start,
                    "period_end":                 m_res.period_end,
                    "unit":                       m_res.unit,
                    "min_price":                  m_res.min_price,
                    "max_price":                  m_res.max_price,
                    "msp_price":                  m_res.msp_price,
                    "msp_season":                 m_res.msp_season,
                    "farm_gate_modal_price":      m_res.farm_gate_modal_price,
                    "farm_gate_range":            m_res.farm_gate_range,
                    "state_composite_index":      m_res.state_composite_index,
                    "reconciliation_notice":      m_res.reconciliation_notice,
                    "district_breakdown":         m_res.district_breakdown,
                    "market_scope_type":          m_res.market_scope_type,
                    "contributing_records_count": m_res.contributing_records_count,
                    "contributing_records":       m_res.contributing_records,
                    "aggregation_method":         m_res.aggregation_method,
                    "price_transparency":         m_res.to_transparency_dict(),
                    "price_status":               m_res.price_status,
                    "note":                       f"{m_res.source} ({m_res.market})",
                }
        except Exception as ag_e:
            logger.warning(f"[AGMARKNET-2.0] Live query failed in DataIngestion: {ag_e}")

        # 2b. data.gov.in OGD (SECONDARY — legacy AGMARKNET 1.0)
        api_key = settings.MARKET_DATA_API_KEY
        if api_key and api_key != "mock_market_key":
            api_commodity_map = {
                "wheat":  "Wheat",
                "rice":   "Paddy (Dhan)(Common)",
                "maize":  "Maize",
                "potato": "Potato",
                "onion":  "Onion",
            }
            api_crop = api_commodity_map.get(crop_clean, crop_name.capitalize())

            try:
                url = (
                    f"https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
                    f"?api-key={api_key}&format=json&filters[commodity]={api_crop}&limit=100"
                )
                if state_clean.lower() != "all":
                    url += f"&filters[state]={state_clean.capitalize()}"

                logger.info(f"Fetching data.gov.in mandi price for {api_crop} in {state_clean}...")
                response = requests.get(
                    url, timeout=8.0,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/120",
                        "Accept": "application/json",
                    },
                )

                if response.status_code == 200:
                    data    = response.json()
                    records = data.get("records", [])
                    if records:
                        dated  = sorted([(r.get("arrival_date", ""), r) for r in records], reverse=True)
                        latest_date    = dated[0][0] if dated else ""
                        recent_records = [r for d, r in dated if d == latest_date] if latest_date else records
                        prices = [
                            float(r["modal_price"])
                            for r in recent_records
                            if str(r.get("modal_price", "")).replace(".", "", 1).isdigit()
                        ]
                        if prices:
                            avg_price = round(sum(prices) / len(prices), 2)
                            cache_key = f"{crop_clean}:{state_clean}"
                            _save_cache(cache_key, avg_price, "api_data_gov_in", latest_date)
                            return {
                                "current_price":  avg_price,
                                "data_source":    "api_data_gov_in",
                                "data_quality":   "fresh",
                                "data_age_hours": 0,
                                "note": "data.gov.in updates every 2-3 days",
                                "arrival_date":   latest_date,
                            }
            except Exception as e:
                logger.warning(f"data.gov.in API failed for {crop_name}/{state}: {e}.")

        # 3. Cache Fallback — only trust verified API-origin entries with explicit arrival_date and source
        cache_key = f"{crop_clean}:{state_clean}"
        if cache_key in cache:
            cached_data = cache[cache_key]
            ts_str      = cached_data.get("timestamp", "")
            src_str     = str(cached_data.get("source", "")).lower()
            if src_str in ("agmarknet_v2_live", "api_data_gov_in") and cached_data.get("arrival_date"):
                age_h = _age_hours(ts_str)
                try:
                    ts = datetime.fromisoformat(ts_str)
                    if datetime.now() - ts < timedelta(days=3):
                        logger.info(f"Serving verified cached mandi price for {cache_key} (age: {age_h:.1f}h)")
                        quality = "fresh" if age_h < 24 else ("stale" if age_h < 72 else "old")
                        return {
                            "current_price":  cached_data["price"],
                            "data_source":    "cached_api",
                            "data_quality":   quality,
                            "data_age_hours": age_h,
                            "cached_time":    ts_str,
                            "arrival_date":   cached_data["arrival_date"],
                        }
                except Exception as te:
                    logger.warning(f"Error parsing cache timestamp: {te}")

        # 4. State-Aware Historical APMC Tail Fallback (real_historical_prices_state.csv tail)
        # Never applies hardcoded price floors, never writes back to mandi_cache.json,
        # and reports the REAL tail observation date and age honestly.
        state_tail_path = base_dir / "models" / f"data_tail_state_{crop_clean}.pkl"
        if state_tail_path.exists():
            try:
                import pickle
                with open(state_tail_path, "rb") as tf:
                    tails_data = pickle.load(tf)
                if isinstance(tails_data, dict):
                    state_key = state_clean.strip().title()
                    recs = tails_data.get(state_key)
                    if not recs:
                        for k, v in tails_data.items():
                            if k.lower() == state_clean.lower():
                                recs = v
                                state_key = k
                                break

                    if recs and len(recs) > 0:
                        recent_recs = [r for r in recs if "y" in r and float(r["y"]) > 0]
                        if recent_recs:
                            latest_rec = recent_recs[-1]
                            latest_p = round(float(latest_rec["y"]), 2)
                            latest_date = str(latest_rec.get("ds", ""))[:10]
                            age_days = None
                            if latest_date:
                                try:
                                    age_days = (date.today() - date.fromisoformat(latest_date)).days
                                except ValueError:
                                    age_days = None
                            quality = "fresh" if (age_days is not None and age_days <= 3) else "historical_fallback"
                            price_status = "LIVE_TODAY" if age_days == 0 else ("PREVIOUS_DAY" if age_days == 1 else "HISTORICAL_FALLBACK")
                            logger.info(f"State Tail Historical Fallback: ₹{latest_p}/Q for {crop_name} in {state_key} (obs={latest_date})")
                            return {
                                "current_price":  latest_p,
                                "data_source":    "historical_apmc_tail",
                                "data_quality":   quality,
                                "price_status":   price_status,
                                "data_age_days":  age_days,
                                "data_age_hours": (age_days * 24) if age_days is not None else None,
                                "arrival_date":   latest_date or None,
                                "observation_date": latest_date or None,
                                "market":         f"State-Level Aggregated Wholesale Price ({state_key})",
                                "state":          state_key,
                                "market_scope":   f"State-wide Historical APMC Archive ({state_key})",
                                "variety":        "All Reporting Varieties (State Composite)",
                                "contributing_records_count": None,
                                "aggregation_method": "Historical State-Level Official Agmarknet Modal Price",
                                "note":           f"Latest verified historical Agmarknet observation for {state_key} on {latest_date} (live API unavailable)",
                            }
            except Exception as se:
                logger.warning(f"State Tail Fallback failed for {crop_name} in {state}: {se}")

        # 5. No state-level APMC price available — return honest UNAVAILABLE status
        # Statutory MSP is provided strictly as reference metadata (NEVER as a mandi price or cached value).
        MSP_PRICES = {
            "wheat":     2425,  # 2025-26 MSP benchmark
            "rice":      2300,
            "maize":     2225,
            "cotton":    7121,
            "soybean":   4892,
            "mustard":   5650,
            "groundnut": 6783,
            "potato":    None,
            "onion":     None,
            "tomato":    None,
        }
        ref_msp = MSP_PRICES.get(crop_clean)
        logger.info(f"No official APMC price available for {crop_name} in {state_clean} (MSP ref: {ref_msp})")
        return {
            "current_price":  None,
            "msp_price":      ref_msp,
            "data_source":    "unavailable",
            "data_quality":   "unavailable",
            "price_status":   "STATE_PRICE_UNAVAILABLE",
            "data_age_days":  None,
            "data_age_hours": None,
            "arrival_date":   None,
            "observation_date": None,
            "market":         None,
            "state":          state_clean,
            "note":           f"No official APMC market price reported for {crop_name.capitalize()} in {state_clean}. Statutory MSP is shown for reference only where applicable.",
        }


