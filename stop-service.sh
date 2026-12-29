#!/bin/bash
# Stop OCR components (RabbitMQ and PostgreSQL in Docker are not included).

echo "Stopping OCR Pipeline Services"

STOP_WAIT_SECONDS=${STOP_WAIT_SECONDS:-300}
CELERY_PATTERN="celery -A app.celery_app worker"

# Main worker PIDs; signal only these so workers stop cleanly.
_celery_main_pids() {
    local all p ppid
    all=$(pgrep -f "$CELERY_PATTERN")
    for p in $all; do
        ppid=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
        echo "$all" | grep -qx "$ppid" || echo "$p"
    done
}

# Stop the API first so no new requests arrive
echo "Sending TERM signal to FastAPI (Uvicorn) server..."
pkill -f "uvicorn app.main_celery:app"
if [ $? -eq 0 ]; then
    echo "Signal sent."
else
    echo "FastAPI server not found."
fi

# Stop workers before Detectron2 and ProtonX so running tasks do not get empty results
MAIN_PIDS=$(_celery_main_pids)
if [ -z "$MAIN_PIDS" ]; then
    echo "No running Celery workers found."
else
    if [ "$1" != "--now" ]; then
        echo "Stopping Celery workers gracefully (waiting up to ${STOP_WAIT_SECONDS}s for running tasks)..."
        kill -TERM $MAIN_PIDS 2>/dev/null
        _waited=0
        while pgrep -f "$CELERY_PATTERN" > /dev/null && [ "$_waited" -lt "$STOP_WAIT_SECONDS" ]; do
            sleep 2
            _waited=$((_waited + 2))
        done
    fi
    if pgrep -f "$CELERY_PATTERN" > /dev/null; then
        echo "Stopping Celery workers now: running tasks are returned to RabbitMQ and will rerun on next start."
        MAIN_PIDS=$(_celery_main_pids)
        [ -n "$MAIN_PIDS" ] && kill -QUIT $MAIN_PIDS 2>/dev/null
        sleep 5
        pkill -KILL -f "$CELERY_PATTERN"
    fi
    echo "Celery workers stopped."
fi

# Text Detectron2
echo "Sending TERM signal to Detectron2 service..."
pkill -f "uvicorn app.detectron2_api:app"
if [ $? -eq 0 ]; then
    echo "Signal sent."
else
    echo "Detectron2 service not found."
fi

# Phieutin Detectron2
echo " Sending TERM signal to Detectron2 Phieutin service..."
pkill -f "uvicorn app.detectron2_phieutin_api:app"
if [ $? -eq 0 ]; then
    echo "    Signal sent."
else
    echo " Detectron2 Phieutin service not found."
fi

# ProtonX
echo "Sending TERM signal to Spellfix service..."
pkill -f "uvicorn app.spellfix_api:app"
if [ $? -eq 0 ]; then
    echo "Signal sent."
else
    echo "Spellfix service not found."
fi


echo "All application services have been sent the stop signal."
echo "Note: This script does NOT stop the Dockerized services (RabbitMQ & PostgreSQL) & VLLM service"
echo "To stop them, run the following command in your project directory:"
echo "docker-compose down"
echo "sudo systemctl stop vllm"
