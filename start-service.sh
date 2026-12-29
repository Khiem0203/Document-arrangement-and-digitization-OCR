#!/bin/bash
# Start OCR: Detectron2, ProtonX, API and worker groups.

# Configuration

CONDA_PATH="/path/to/miniconda3/condabin/conda"
CONDA_ENV_NAME="ocr"
PROJECT_DIR="/path/to/OCR_CELERY"

# Derived paths, no need to edit
CONDA_ENV_BIN="$(dirname "$CONDA_PATH")/../envs/$CONDA_ENV_NAME/bin"
PYTHON="$CONDA_ENV_BIN/python"
UVICORN="$CONDA_ENV_BIN/uvicorn"
CELERY="$CONDA_ENV_BIN/celery"

# Workers per queue
DEFAULT_PREPARE_WORKERS=1
DEFAULT_PROCESS_WORKERS=1
DEFAULT_WEBHOOK_WORKERS=1
DEFAULT_DB_WORKERS=1
DEFAULT_PHIEUTIN_PREPARE_WORKERS=1
DEFAULT_PHIEUTIN_PROCESS_WORKERS=1
DEFAULT_PHIEUTIN_DB_WORKERS=1

CPU_CONCURRENCY=1
GPU_CONCURRENCY=1

# Load .env
ENV_FILE="$PROJECT_DIR/.env"
if [ -f "$ENV_FILE" ]; then
    set -a
    source "$ENV_FILE"
    set +a
    echo "Loaded env from $ENV_FILE"
else
    echo "Warning: $ENV_FILE not found, using shell environment variables."
fi

# Required variables
if [ -z "$CELERY_BROKER_URL" ] || [ -z "$CELERY_RESULT_BACKEND" ]; then
    echo "Error: CELERY_BROKER_URL and CELERY_RESULT_BACKEND must be set." >&2
    exit 1
fi

echo "Using CELERY_BROKER_URL:    $CELERY_BROKER_URL"
echo "Using CELERY_RESULT_BACKEND: $CELERY_RESULT_BACKEND"

# Parse PostgreSQL settings from CELERY_RESULT_BACKEND
_PG_URL="${CELERY_RESULT_BACKEND#db+postgresql://}"
_PG_URL="${_PG_URL#postgresql://}"
PG_HOST=$(echo "$_PG_URL" | sed 's/.*@//' | cut -d: -f1 | cut -d/ -f1)
PG_PORT=$(echo "$_PG_URL" | sed 's/.*@//' | cut -d: -f2 | cut -d/ -f1)
PG_USER=$(echo "$_PG_URL" | cut -d: -f1)
PG_DB=$(echo "$_PG_URL"   | sed 's/.*\///' | cut -d? -f1)
PG_PORT="${PG_PORT:-5432}"

# Startup
LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR/api" "$LOG_DIR/chinhly" "$LOG_DIR/phieutin" "$LOG_DIR/process" "$LOG_DIR/db" "$LOG_DIR/spellfix"

if [ -f "$(dirname "$CONDA_PATH")/../etc/profile.d/conda.sh" ]; then
    source "$(dirname "$CONDA_PATH")/../etc/profile.d/conda.sh"
else
    echo "Error: conda.sh not found. Check your Conda installation."
    exit 1
fi

# Wait for PostgreSQL
echo "Waiting for PostgreSQL at $PG_HOST:$PG_PORT/$PG_DB ..."
for i in {1..30}; do
    if pg_isready -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d "$PG_DB" --timeout=1 > /dev/null 2>&1; then
        echo "PostgreSQL is ready!"
        break
    fi
    echo "  Not ready yet, waiting 5s... ($i/30)"
    sleep 5
done

if ! pg_isready -h "$PG_HOST" -p "$PG_PORT" -U "$PG_USER" -d "$PG_DB" --timeout=1 > /dev/null 2>&1; then
    echo "Error: Timed out waiting for PostgreSQL." >&2
    exit 1
fi

conda activate "$CONDA_ENV_NAME"
if [ $? -ne 0 ]; then echo "Error: Failed to activate Conda env '$CONDA_ENV_NAME'."; exit 1; fi

cd "$PROJECT_DIR" || { echo "Error: Could not change to project directory $PROJECT_DIR"; exit 1; }

# Wait for RabbitMQ with a real login using CELERY_BROKER_URL
wait_rabbitmq() {
    echo "Waiting for RabbitMQ ..."
    for i in {1..30}; do
        if "$PYTHON" -c 'import os; from kombu import Connection; Connection(os.environ["CELERY_BROKER_URL"], connect_timeout=3).connect()' 2>/dev/null; then
            echo "RabbitMQ is ready!"
            return
        fi
        echo "  Not ready yet, waiting 5s... ($i/30)"
        sleep 5
    done
    echo "Error: Timed out waiting for RabbitMQ (check CELERY_BROKER_URL, service, user/password)." >&2
    exit 1
}
wait_rabbitmq

# Service start functions

start_fastapi_server() {
    local log_file="$LOG_DIR/api/api_server_$(date +%Y%m%d_%H%M%S).log"
    echo "Starting FastAPI API Server on port 9090..."
    nohup "$UVICORN" app.main_celery:app --host 0.0.0.0 --port 9090 > "$log_file" 2>&1 &
    echo "  PID: $!  Log: $log_file"
}

start_detectron2_service() {
    local log_file="$LOG_DIR/chinhly/detectron2_service_$(date +%Y%m%d_%H%M%S).log"
    echo "Starting Detectron2 Microservice on port 8003..."
    nohup "$UVICORN" app.detectron2_api:app --host 0.0.0.0 --port 8003 > "$log_file" 2>&1 &
    echo "  PID: $!  Log: $log_file"
}

start_spellfix_service() {
    local log_file="$LOG_DIR/spellfix/spellfix_service_$(date +%Y%m%d_%H%M%S).log"
    echo "Starting ProtonX Spellfix Microservice on port 8006..."
    nohup "$UVICORN" app.spellfix_api:app --host 0.0.0.0 --port 8006 > "$log_file" 2>&1 &
    SPELLFIX_PID=$!
    SPELLFIX_LOG="$log_file"
    echo "  PID: $SPELLFIX_PID  Log: $log_file"
}

start_detectron2_phieutin_service() {
    local log_file="$LOG_DIR/phieutin/detectron2_phieutin_service_$(date +%Y%m%d_%H%M%S).log"
    echo "Starting Detectron2 Phieutin Microservice on port 8010..."
    nohup "$UVICORN" app.detectron2_phieutin_api:app --host 0.0.0.0 --port 8010 > "$log_file" 2>&1 &
    echo "  PID: $!  Log: $log_file"
}

_get_log_subdir() {
    case "$1" in
        prepare_queue|webhook_queue) echo "chinhly" ;;
        process_queue)               echo "process" ;;
        db_queue)                    echo "db" ;;
        phieutin_prepare_queue|\
        phieutin_process_queue|\
        phieutin_db_queue)           echo "phieutin" ;;
        *)                           echo "chinhly" ;;
    esac
}

start_celery_workers() {
    local queue_name=$1 num_workers=$2 concurrency=$3
    local subdir; subdir=$(_get_log_subdir "$queue_name")
    if [ "$num_workers" -eq 0 ]; then
        echo "Skipping workers for queue '$queue_name' (count is 0)."
        return
    fi
    echo "Starting $num_workers worker(s) for queue: '$queue_name' (concurrency: $concurrency)"
    for ((i=1; i<=num_workers; i++)); do
        local log_file="$LOG_DIR/$subdir/${queue_name}_worker_${i}_$(date +%Y%m%d_%H%M%S).log"
        "$CELERY" -A app.celery_app worker \
            --loglevel=INFO \
            --queues="$queue_name" \
            --hostname="${queue_name}_worker_${i}@%h" \
            --concurrency="$concurrency" \
            --logfile="$log_file" \
            --detach
        echo "  -> Worker $i started. Log: $log_file"
    done
}

# Run

echo "Starting OCR Pipeline Services"

start_detectron2_service
start_detectron2_phieutin_service
sleep 1

# Wait for ProtonX to load: workers check it only once at startup.
_SPELL_ON=$(echo "${ENABLE_ML_SPELL_FIX:-true}" | tr -d ' \r' | tr 'A-Z' 'a-z')
if [[ "$_SPELL_ON" =~ ^(1|true|yes)$ ]]; then
    start_spellfix_service
    _SPELLFIX_BASE=$(echo "${SPELLFIX_API_URL:-http://localhost:8006/spellfix/correct}" | sed -E 's#^(https?://[^/]+).*#\1#')
    _SPELLFIX_WAIT=${SPELLFIX_WAIT_SECONDS:-120}
    echo "Waiting for ProtonX spellfix at $_SPELLFIX_BASE/health (max ${_SPELLFIX_WAIT}s) ..."
    _waited=0
    until curl -sf --max-time 3 "$_SPELLFIX_BASE/health" > /dev/null 2>&1; do
        # Stop waiting if ProtonX has exited
        if [ -n "$SPELLFIX_PID" ] && ! kill -0 "$SPELLFIX_PID" 2>/dev/null; then
            echo "Warning: ProtonX service exited during startup (see $SPELLFIX_LOG) -> workers will bypass ProtonX (flow: OCR -> rules)."
            break
        fi
        if [ "$_waited" -ge "$_SPELLFIX_WAIT" ]; then
            echo "Warning: ProtonX not ready after ${_SPELLFIX_WAIT}s -> workers will bypass ProtonX (flow: OCR -> rules)."
            break
        fi
        sleep 1
        _waited=$((_waited + 2))
    done
    if curl -sf --max-time 3 "$_SPELLFIX_BASE/health" > /dev/null 2>&1; then
        echo "ProtonX spellfix is ready."
    fi
else
    echo "ENABLE_ML_SPELL_FIX=$_SPELL_ON -> ProtonX (8006) not started, not checked."
fi

start_fastapi_server
sleep 1

# Wait for models before starting workers, otherwise pending tasks fail and are lost
wait_service() {
    local name=$1 url limit=${SERVICE_WAIT_SECONDS:-300} waited=0
    url="$(echo "$2" | sed -E 's#^(https?://[^/]+).*#\1#')$3"
    echo "Waiting for $name at $url (max ${limit}s) ..."
    until curl -sf --max-time 3 "$url" > /dev/null 2>&1; do
        if [ "$waited" -ge "$limit" ]; then
            echo "Error: $name not ready after ${limit}s: workers not started, jobs stay in RabbitMQ. Run ./stop-service.sh, fix $name, start again." >&2
            exit 1
        fi
        sleep 1
        waited=$((waited + 2))
    done
}
wait_service "Detectron2" "${DETECTRON2_API_URL:-http://localhost:8003/detectron2/detect}" /docs
wait_service "vLLM" "${VLLM_API_URL:-http://localhost:8005/v1/chat/completions}" /health
if [ "$DEFAULT_PHIEUTIN_PROCESS_WORKERS" -gt 0 ]; then
    wait_service "Detectron2 Phieutin" "${DETECTRON2_PHIEUTIN_API:-http://localhost:8010/detectron2_phieutin/detect}" /docs
fi

echo "--- Starting Celery Worker Groups ---"
start_celery_workers "prepare_queue"          "$DEFAULT_PREPARE_WORKERS"          "$CPU_CONCURRENCY"
start_celery_workers "process_queue"          "$DEFAULT_PROCESS_WORKERS"          "$GPU_CONCURRENCY"
start_celery_workers "webhook_queue"          "$DEFAULT_WEBHOOK_WORKERS"          "$CPU_CONCURRENCY"
start_celery_workers "db_queue"               "$DEFAULT_DB_WORKERS"               "$CPU_CONCURRENCY"
start_celery_workers "phieutin_prepare_queue"  "$DEFAULT_PHIEUTIN_PREPARE_WORKERS"  "$CPU_CONCURRENCY"
start_celery_workers "phieutin_process_queue"  "$DEFAULT_PHIEUTIN_PROCESS_WORKERS"  "$GPU_CONCURRENCY"
start_celery_workers "phieutin_db_queue"       "$DEFAULT_PHIEUTIN_DB_WORKERS"       "$CPU_CONCURRENCY"

echo ""
echo "All application services have been started."
echo "--------------------------------"
echo "RAM Usage:"
free -h | awk '/^Mem:/ {print "  Used: "$3" / Total: "$2" (Free: "$4")"}'
echo "VRAM Usage (GPU):"
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits | awk -F', ' '{print "  Total: "$1" MiB, Used: "$2" MiB, Free: "$3" MiB"}'
echo "--------------------------------"
echo "To stop: ./stop-service.sh"
echo "--------------------------------"
