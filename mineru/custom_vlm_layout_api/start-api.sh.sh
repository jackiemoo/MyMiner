#!/usr/bin/env bash

set -euo pipefail

APP_MODULE="${APP_MODULE:-mineru.custom_vlm_layout_api.app:app}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30001}"
WORKERS="${WORKERS:-2}"
UVICORN_BIN="${UVICORN_BIN:-uvicorn}"
PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/api.log}"
PID_FILE="${PID_FILE:-${LOG_DIR}/api.pid}"


print_usage() {
    cat <<EOF
用法:
  bash start-api.sh.sh start
  bash start-api.sh.sh stop
  bash start-api.sh.sh restart
  bash start-api.sh.sh status

可选环境变量:
  HOST=0.0.0.0
  PORT=30001
  WORKERS=2
  UVICORN_BIN=uvicorn
  LOG_DIR=${LOG_DIR}
  LOG_FILE=${LOG_FILE}
  PID_FILE=${PID_FILE}
EOF
}


ensure_log_dir() {
    mkdir -p "${LOG_DIR}"
}


is_pid_running() {
    local pid="$1"
    [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}


is_port_listening() {
    ss -ltn 2>/dev/null | grep -qE "[[:space:]]:${PORT}[[:space:]]"
}


find_matching_pids() {
    pgrep -af "${UVICORN_BIN}" 2>/dev/null | grep -F -- "${APP_MODULE}" | grep -F -- "--host ${HOST}" | grep -F -- "--port ${PORT}" | awk '{print $1}' || true
}


get_child_pids() {
    local pid="$1"
    pgrep -P "${pid}" 2>/dev/null || true
}


kill_process_tree_term() {
    local pid="$1"
    local child_pids=""

    if ! is_pid_running "${pid}"; then
        return 0
    fi

    child_pids="$(get_child_pids "${pid}")"
    if [[ -n "${child_pids}" ]]; then
        while IFS= read -r child_pid; do
            [[ -n "${child_pid}" ]] || continue
            kill_process_tree_term "${child_pid}"
        done <<< "${child_pids}"
    fi

    kill -TERM "${pid}" 2>/dev/null || true
}


kill_process_tree_kill() {
    local pid="$1"
    local child_pids=""

    if ! is_pid_running "${pid}"; then
        return 0
    fi

    child_pids="$(get_child_pids "${pid}")"
    if [[ -n "${child_pids}" ]]; then
        while IFS= read -r child_pid; do
            [[ -n "${child_pid}" ]] || continue
            kill_process_tree_kill "${child_pid}"
        done <<< "${child_pids}"
    fi

    kill -9 "${pid}" 2>/dev/null || true
}


wait_for_process_exit() {
    local pid="$1"
    local timeout="${2:-20}"

    for _ in $(seq 1 "${timeout}"); do
        if ! is_pid_running "${pid}"; then
            return 0
        fi
        sleep 1
    done

    return 1
}


read_pid_file() {
    if [[ -f "${PID_FILE}" ]]; then
        tr -d '[:space:]' < "${PID_FILE}"
    fi
}


remove_pid_file() {
    rm -f "${PID_FILE}"
}


collect_running_pids() {
    local pid_from_file=""
    local -a all_pids=()
    local -A unique_pids=()

    pid_from_file="$(read_pid_file || true)"
    if [[ -n "${pid_from_file}" ]] && is_pid_running "${pid_from_file}"; then
        unique_pids["${pid_from_file}"]=1
    fi

    while IFS= read -r pid; do
        if [[ -n "${pid}" ]] && is_pid_running "${pid}"; then
            unique_pids["${pid}"]=1
        fi
    done < <(find_matching_pids)

    for pid in "${!unique_pids[@]}"; do
        all_pids+=("${pid}")
    done

    if [[ "${#all_pids[@]}" -gt 0 ]]; then
        printf "%s\n" "${all_pids[@]}" | sort -n
    fi
}


stop_server() {
    local -a pids=()
    mapfile -t pids < <(collect_running_pids)

    if [[ "${#pids[@]}" -eq 0 ]]; then
        echo "服务未运行，无需停止。"
        remove_pid_file
        return 0
    fi

    echo "准备停止进程: ${pids[*]}"
    for pid in "${pids[@]}"; do
        kill_process_tree_term "${pid}"
    done

    for _ in $(seq 1 20); do
        local -a remaining_pids=()
        mapfile -t remaining_pids < <(collect_running_pids)
        if [[ "${#remaining_pids[@]}" -eq 0 ]]; then
            echo "服务已停止。"
            remove_pid_file
            return 0
        fi
        sleep 1
    done

    local -a remaining_pids=()
    mapfile -t remaining_pids < <(collect_running_pids)
    if [[ "${#remaining_pids[@]}" -gt 0 ]]; then
        echo "优雅停止超时，强制结束进程: ${remaining_pids[*]}"
        for pid in "${remaining_pids[@]}"; do
            kill_process_tree_kill "${pid}"
        done
    fi

    for pid in "${pids[@]}"; do
        wait_for_process_exit "${pid}" 5 || true
    done

    remove_pid_file
    echo "服务已强制停止。"
}


start_server() {
    local -a running_pids=()
    mapfile -t running_pids < <(collect_running_pids)
    if [[ "${#running_pids[@]}" -gt 0 ]]; then
        echo "检测到已有运行中的进程: ${running_pids[*]}"
        echo "如需重启，请执行: bash start-api.sh.sh restart"
        return 1
    fi

    ensure_log_dir

    local -a cmd=(
        "${UVICORN_BIN}"
        "${APP_MODULE}"
        "--host" "${HOST}"
        "--port" "${PORT}"
        "--workers" "${WORKERS}"
    )

    echo "启动命令: ${cmd[*]}"
    nohup env PYTHONUNBUFFERED="${PYTHONUNBUFFERED}" "${cmd[@]}" >> "${LOG_FILE}" 2>&1 &

    local main_pid=$!
    echo "${main_pid}" > "${PID_FILE}"

    for _ in $(seq 1 15); do
        if is_pid_running "${main_pid}" && is_port_listening; then
            echo "服务启动成功。"
            echo "主进程 PID: ${main_pid}"
            echo "日志文件: ${LOG_FILE}"
            return 0
        fi
        sleep 1
    done

    echo "服务启动失败，请检查日志: ${LOG_FILE}"
    tail -n 50 "${LOG_FILE}" || true
    remove_pid_file
    return 1
}


status_server() {
    local -a pids=()
    mapfile -t pids < <(collect_running_pids)
    if [[ "${#pids[@]}" -eq 0 ]]; then
        echo "服务未运行。"
        return 1
    fi

    echo "服务运行中，进程: ${pids[*]}"
    echo "端口监听: $(is_port_listening && echo 是 || echo 否)"
    echo "日志文件: ${LOG_FILE}"
}


restart_server() {
    stop_server
    start_server
}


ACTION="${1:-restart}"

case "${ACTION}" in
    start)
        start_server
        ;;
    stop)
        stop_server
        ;;
    restart)
        restart_server
        ;;
    status)
        status_server
        ;;
    *)
        print_usage
        exit 1
        ;;
esac
