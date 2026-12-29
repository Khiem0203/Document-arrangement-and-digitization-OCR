"""Manage Celery workers through Flower."""

import os
import subprocess
import time
import httpx
from datetime import datetime
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(BASE_DIR, "logs")
STATE_DIR = os.path.join(BASE_DIR, "worker_state")

# Log folder per queue
_QUEUE_LOG_SUBDIR = {
    "prepare_queue":          "chinhly",
    "webhook_queue":          "chinhly",
    "process_queue":          "process",
    "db_queue":               "db",
    "phieutin_prepare_queue": "phieutin",
    "phieutin_db_queue":      "phieutin",
}

for _subdir in set(_QUEUE_LOG_SUBDIR.values()):
    os.makedirs(os.path.join(LOG_DIR, _subdir), exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(STATE_DIR, exist_ok=True)

# Flower API
FLOWER_URL = os.getenv("FLOWER_URL", "http://localhost:5555")
FLOWER_TIMEOUT = 10

# Celery settings
CELERY_BIN = "/path/to/anaconda3/envs/ocr/bin/celery"
CELERY_APP = "app.celery_app"

# Worker presets
WORKER_PRESETS = {
    "prepare_queue":          {"num_workers": 4, "concurrency": 2, "description": "Preparation & Routing (CPU/IO-bound)"},
    "process_queue":          {"num_workers": 2, "concurrency": 1, "description": "Processing (GPU-bound)"},
    "webhook_queue":          {"num_workers": 4, "concurrency": 2, "description": "Webhook (Network-bound)"},
    "db_queue":               {"num_workers": 4, "concurrency": 2, "description": "Database Operations (I/O-bound)"},
    "phieutin_prepare_queue": {"num_workers": 2, "concurrency": 2, "description": "Phieutin Preparation (CPU/IO-bound)"},
    "phieutin_db_queue":      {"num_workers": 2, "concurrency": 2, "description": "Phieutin DB Update (I/O-bound)"},
}


# Flower API calls

def _flower_get(path: str) -> Optional[dict]:
    """Send a GET to Flower."""
    try:
        resp = httpx.get(f"{FLOWER_URL}{path}", timeout=FLOWER_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error(f"Flower GET {path} failed: {e}")
        return None


def _flower_post(path: str, **kwargs) -> bool:
    """Send a POST to Flower."""
    try:
        resp = httpx.post(f"{FLOWER_URL}{path}", timeout=FLOWER_TIMEOUT, **kwargs)
        resp.raise_for_status()
        return True
    except Exception as e:
        logger.error(f"Flower POST {path} failed: {e}")
        return False


def _get_workers_for_queue(queue_name: str) -> List[str]:
    """Get the workers of a queue."""
    data = _flower_get("/api/workers?refresh=true")
    if not data:
        return []

    workers = []
    for worker_name, info in data.items():
        active_queues = info.get("active_queues") or []
        for q in active_queues:
            if q.get("name") == queue_name:
                workers.append(worker_name)
                break
    return workers


def _get_all_workers() -> dict:
    """Get all workers."""
    return _flower_get("/api/workers?refresh=true") or {}


# Worker control

def start_workers(queue_name: str, num_workers: int, concurrency: int) -> Dict:
    """Start workers for a queue."""
    if num_workers <= 0:
        return {"status": "skipped", "message": f"num_workers={num_workers}", "pids": []}

    pids = []
    failed = []

    for i in range(1, num_workers + 1):
        worker_hostname = f"{queue_name}_worker_{i}@%h"
        subdir = _QUEUE_LOG_SUBDIR.get(queue_name, "chinhly")
        log_file = os.path.join(
            LOG_DIR, subdir,
            f"{queue_name}_worker_{i}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )

        cmd = [
            CELERY_BIN, "-A", CELERY_APP, "worker",
            "--loglevel=INFO",
            f"--queues={queue_name}",
            f"--hostname={worker_hostname}",
            f"--concurrency={concurrency}",
            f"--logfile={log_file}",
        ]

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=os.setsid,
                cwd=BASE_DIR
            )
            pids.append({"worker_id": i, "pid": process.pid, "log_file": log_file})
            logger.info(f"Started {queue_name} worker {i} (PID: {process.pid})")

        except Exception as e:
            failed.append({"worker_id": i, "error": str(e)})
            logger.error(f"Failed to start {queue_name} worker {i}: {e}")

    if failed:
        return {
            "status": "partial",
            "message": f"Started {len(pids)}/{num_workers} workers, {len(failed)} failed",
            "pids": pids, "failed": failed
        }

    return {
        "status": "success",
        "message": f"Started {len(pids)} worker(s) for {queue_name}",
        "pids": pids
    }


def stop_workers(queue_name: str) -> Dict:
    """Stop the workers of a queue."""
    workers = _get_workers_for_queue(queue_name)

    if not workers:
        logger.warning(f"No workers found for {queue_name} in Flower")
        return {
            "status": "not_found",
            "message": f"No workers found for {queue_name}",
            "stopped": []
        }

    stopped = []
    failed = []

    for worker_name in workers:
        ok = _flower_post(f"/api/worker/shutdown/{worker_name}")
        if ok:
            stopped.append({"worker": worker_name})
            logger.info(f"Shutdown {worker_name} via Flower")
        else:
            failed.append({"worker": worker_name, "reason": "Flower shutdown failed"})
            logger.error(f"Failed to shutdown {worker_name}")

    return {
        "status": "success" if stopped else "error",
        "message": f"Stopped {len(stopped)}/{len(workers)} worker(s) for {queue_name}",
        "stopped": stopped,
        "not_found": failed if failed else None
    }


def restart_workers(queue_name: str, num_workers: int = None, concurrency: int = None) -> Dict:
    """Restart workers."""
    stop_result = stop_workers(queue_name)

    time.sleep(3)

    if num_workers is None or concurrency is None:
        if queue_name in WORKER_PRESETS:
            preset = WORKER_PRESETS[queue_name]
            num_workers = num_workers or preset["num_workers"]
            concurrency = concurrency or preset["concurrency"]
        else:
            num_workers = num_workers or len(stop_result.get("stopped", []))
            concurrency = concurrency or 1

    start_result = start_workers(queue_name, num_workers, concurrency)

    return {
        "status": "success",
        "message": f"Restarted {queue_name}",
        "stop_result": stop_result,
        "start_result": start_result
    }


def get_worker_status(queue_name: str = None) -> Dict:
    """Get worker status."""
    all_workers = _get_all_workers()
    workers = []

    for worker_name, info in all_workers.items():
        active_queues = [q.get("name", "") for q in (info.get("active_queues") or [])]

        if queue_name and queue_name not in active_queues:
            continue

        stats = info.get("stats") or {}
        workers.append({
            "worker_name": worker_name,
            "queue": ", ".join(active_queues) if active_queues else "none",
            "status": "running",
            "stats": {
                "pool_size": stats.get("pool", {}).get("max-concurrency", "?"),
                "tasks_completed": stats.get("total", {}).get("tasks.total", 0),
            }
        })

    return {
        "total_workers": len(workers),
        "workers": workers,
        "filter": queue_name,
        "source": "flower"
    }






def get_presets() -> Dict:
    """Get worker presets."""
    return WORKER_PRESETS
