"""
sync_manager.py — Startup-Aware, Lock-Protected, Resumable Data Synchronization.

Separates daily data collection from model retraining.
Features:
  - Immediate freshness check at application startup (non-blocking background thread)
  - Persistent last successful timestamps in sync_state.json
  - fcntl file lock to prevent duplicate schedulers under Uvicorn --reload
  - Exponential backoff retries on transient API errors
  - Never fabricates missing observations or news
"""

import fcntl
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("app.jobs.sync_manager")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
EXP_DIR = BASE_DIR / "app" / "data" / "experimental"
EXP_DIR.mkdir(parents=True, exist_ok=True)

SYNC_STATE_PATH = EXP_DIR / "sync_state.json"
SYNC_LOCK_PATH = EXP_DIR / ".sync.lock"
SCHEDULER_LOCK_PATH = EXP_DIR / ".scheduler.lock"

DEFAULT_MAX_AGE_HOURS = {
    "mandi": 12.0,
    "news_rss": 12.0,
    "news_process": 12.0,
    "weather": 24.0,
    "historical_backfill": 24.0,
}

_scheduler_lock_fd = None


def acquire_scheduler_lock() -> bool:
    """Ensure only one background scheduler runs across Uvicorn --reload worker processes."""
    global _scheduler_lock_fd
    try:
        fd = open(SCHEDULER_LOCK_PATH, "w")
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd.write(f"{os.getpid()} {datetime.now(timezone.utc).isoformat()}\n")
        fd.flush()
        _scheduler_lock_fd = fd
        return True
    except BlockingIOError:
        logger.info("Duplicate scheduler prevented (lock already held by another process).")
        return False
    except Exception as e:
        logger.warning(f"Could not acquire scheduler lock: {e}")
        return False


def release_scheduler_lock() -> None:
    global _scheduler_lock_fd
    if _scheduler_lock_fd is not None:
        try:
            fcntl.flock(_scheduler_lock_fd.fileno(), fcntl.LOCK_UN)
            _scheduler_lock_fd.close()
        except Exception:
            pass
        _scheduler_lock_fd = None


def load_sync_state() -> Dict[str, Any]:
    if SYNC_STATE_PATH.exists():
        try:
            with open(SYNC_STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read sync_state.json: {e}")
    return {"subsystems": {}, "last_run_at": None}


def save_sync_state(state: Dict[str, Any]) -> None:
    tmp = SYNC_STATE_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    tmp.replace(SYNC_STATE_PATH)


def is_subsystem_stale(name: str, state: Optional[Dict[str, Any]] = None, max_age_hours: Optional[float] = None) -> bool:
    st = state if state is not None else load_sync_state()
    sub = st.get("subsystems", {}).get(name, {})
    last_ok = sub.get("last_success_at")
    if not last_ok:
        return True
    try:
        dt = datetime.fromisoformat(str(last_ok).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_h = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
        limit = max_age_hours if max_age_hours is not None else DEFAULT_MAX_AGE_HOURS.get(name, 24.0)
        return age_h >= limit
    except Exception:
        return True


def _run_with_backoff(fn: Callable[[], Any], label: str, max_retries: int = 2, base_delay: float = 2.0) -> Dict[str, Any]:
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            result = fn()
            return {"status": "SUCCESS", "result": result, "attempts": attempt + 1}
        except Exception as e:
            last_err = str(e)
            logger.warning(f"[SYNC] {label} attempt {attempt + 1}/{max_retries + 1} failed: {e}")
            if attempt < max_retries:
                time.sleep(base_delay * (2 ** attempt))
    return {"status": "FAILED", "error": last_err, "attempts": max_retries + 1}


def run_data_sync(subsystems: Optional[List[str]] = None, force: bool = False) -> Dict[str, Any]:
    """
    Execute stale data synchronization jobs sequentially with persistent state & locking.
    Model retraining is intentionally NOT executed here.
    """
    target_order = subsystems or ["mandi", "news_rss", "news_process", "weather"]
    lock_fd = None
    try:
        lock_fd = open(SYNC_LOCK_PATH, "w")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        logger.info("[SYNC] Another sync run is already active — skipping duplicate trigger.")
        return {"status": "SKIPPED_LOCKED", "subsystems": {}}

    try:
        state = load_sync_state()
        subs = state.setdefault("subsystems", {})
        summary: Dict[str, Any] = {}
        t0 = time.time()

        def _do_mandi():
            from app.jobs.fetch_mandi import MandiIngestionJob
            return MandiIngestionJob().run()

        def _do_news_rss():
            from app.jobs.fetch_news import NewsIngestionJob
            return NewsIngestionJob().run()

        def _do_news_process():
            from app.jobs.process_news import NewsProcessingJob
            return NewsProcessingJob().run()

        def _do_weather():
            from app.jobs.update_weather import WeatherUpdateJob
            return WeatherUpdateJob().run()

        runners = {
            "mandi": _do_mandi,
            "news_rss": _do_news_rss,
            "news_process": _do_news_process,
            "weather": _do_weather,
        }

        for name in target_order:
            if name not in runners:
                continue
            if not force and not is_subsystem_stale(name, state):
                summary[name] = {"status": "SKIPPED_FRESH"}
                continue
            logger.info(f"[SYNC] Running subsystem '{name}'...")
            res = _run_with_backoff(runners[name], name, max_retries=2, base_delay=2.0)
            now_iso = datetime.now(timezone.utc).isoformat()
            rec = subs.setdefault(name, {})
            rec["last_attempt_at"] = now_iso
            rec["last_status"] = res["status"]
            rec["attempts"] = res["attempts"]
            if res["status"] == "SUCCESS":
                rec["last_success_at"] = now_iso
                rec.pop("last_error", None)
                if isinstance(res.get("result"), dict):
                    rec["summary"] = {
                        k: v for k, v in res["result"].items()
                        if isinstance(v, (int, float, str, bool))
                    }
                summary[name] = {"status": "SUCCESS", "summary": rec.get("summary", {})}
            else:
                rec["last_error"] = res.get("error")
                summary[name] = {"status": "FAILED", "error": res.get("error")}
            state["last_run_at"] = now_iso
            save_sync_state(state)

        # Dynamically refresh crop-state availability matrix after mandi sync
        if summary.get("mandi", {}).get("status") == "SUCCESS" or force:
            try:
                from app.services.availability_service import generate_availability_matrix
                av = generate_availability_matrix(save=True)
                summary["availability_refresh"] = {"status": "SUCCESS", "totals": av.get("totals")}
            except Exception as av_e:
                logger.warning(f"[SYNC] Availability refresh failed: {av_e}")
                summary["availability_refresh"] = {"status": "FAILED", "error": str(av_e)}

        return {
            "status": "COMPLETED",
            "duration_seconds": round(time.time() - t0, 2),
            "last_run_at": state.get("last_run_at"),
            "subsystems": summary,
        }
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
                lock_fd.close()
            except Exception:
                pass


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="AgroIntel Data Synchronization Manager")
    parser.add_argument("--force", action="store_true", help="Run all subsystems even if fresh")
    parser.add_argument("--only", nargs="*", choices=["mandi", "news_rss", "news_process", "weather"], help="Run selected subsystems only")
    args = parser.parse_args()
    out = run_data_sync(subsystems=args.only, force=args.force)
    print(json.dumps(out, indent=2))

