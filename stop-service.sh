#!/bin/bash
# Dừng các thành phần OCR (không gồm RabbitMQ, PostgreSQL chạy bằng Docker).

echo "========================================"
echo "  Stopping OCR Pipeline Services"
echo "========================================"

#   ./stop-service.sh        chờ task đang chạy xong (tối đa STOP_WAIT_SECONDS, mặc định 300s)
#   ./stop-service.sh --now  dừng ngay, task trả lại RabbitMQ
# Task chưa xong được xử lý tiếp khi chạy lại start-service.sh.

STOP_WAIT_SECONDS=${STOP_WAIT_SECONDS:-300}
CELERY_PATTERN="celery -A app.celery_app worker"

# PID tiến trình chính của worker; chỉ gửi tín hiệu cho tiến trình chính để worker dừng đúng cách.
_celery_main_pids() {
    local all p ppid
    all=$(pgrep -f "$CELERY_PATTERN")
    for p in $all; do
        ppid=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
        echo "$all" | grep -qx "$ppid" || echo "$p"
    done
}

# Dừng API trước để không nhận yêu cầu mới
echo "--> Sending TERM signal to FastAPI (Uvicorn) server..."
pkill -f "uvicorn app.main_celery:app"
if [ $? -eq 0 ]; then
    echo "    Signal sent."
else
    echo "    FastAPI server not found."
fi

# Dừng worker trước Detectron2/ProtonX, để task đang chạy không nhận kết quả rỗng
MAIN_PIDS=$(_celery_main_pids)
if [ -z "$MAIN_PIDS" ]; then
    echo "--> No running Celery workers found."
else
    if [ "$1" != "--now" ]; then
        echo "--> Stopping Celery workers gracefully (waiting up to ${STOP_WAIT_SECONDS}s for running tasks)..."
        kill -TERM $MAIN_PIDS 2>/dev/null
        _waited=0
        while pgrep -f "$CELERY_PATTERN" > /dev/null && [ "$_waited" -lt "$STOP_WAIT_SECONDS" ]; do
            sleep 2
            _waited=$((_waited + 2))
        done
    fi
    if pgrep -f "$CELERY_PATTERN" > /dev/null; then
        echo "--> Stopping Celery workers now: running tasks are returned to RabbitMQ and will rerun on next start."
        MAIN_PIDS=$(_celery_main_pids)
        [ -n "$MAIN_PIDS" ] && kill -QUIT $MAIN_PIDS 2>/dev/null
        sleep 5
        pkill -KILL -f "$CELERY_PATTERN"
    fi
    echo "    Celery workers stopped."
fi

# Detectron2 văn bản
echo "--> Sending TERM signal to Detectron2 service..."
pkill -f "uvicorn app.detectron2_api:app"
if [ $? -eq 0 ]; then
    echo "    Signal sent."
else
    echo "    Detectron2 service not found."
fi

# Detectron2 phiếu tin
echo "--> Sending TERM signal to Detectron2 Phieutin service..."
pkill -f "uvicorn app.detectron2_phieutin_api:app"
if [ $? -eq 0 ]; then
    echo "    Signal sent."
else
    echo "    Detectron2 Phieutin service not found."
fi

# ProtonX
echo "--> Sending TERM signal to Spellfix service..."
pkill -f "uvicorn app.spellfix_api:app"
if [ $? -eq 0 ]; then
    echo "    Signal sent."
else
    echo "    Spellfix service not found."
fi


echo ""
echo "----------------------------------------"
echo "All application services have been sent the stop signal."
echo ""
echo "Note: This script does NOT stop the Dockerized services (RabbitMQ & PostgreSQL)."
echo "To stop them, run the following command in your project directory:"
echo "  docker-compose down"
echo "----------------------------------------"
