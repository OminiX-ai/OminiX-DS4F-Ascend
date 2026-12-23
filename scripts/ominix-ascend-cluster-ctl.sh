#!/usr/bin/env bash
# Lifecycle helper for multi-node Ascend 910B1 RoCE HCCL DeepSeek-V4.1-Flash serving.
#
# Modes (`DSV41_MODE`):
#   cluster-throughput : 2x8 DP2 / TP8 / EP16 (Node 0 = DP0 intra-node HCCS TP8, Node 1 = DP1 intra-node HCCS TP8, RoCE EP16)
#   cluster-dp4        : 2x8 DP4 / TP4 / EP16 (Node 0 = DP0+DP1 intra-node HCCS TP4, Node 1 = DP2+DP3 intra-node HCCS TP4, RoCE EP16)
#   auto               : dynamic ParallelPlan from DSV41_NNODES x DSV41_LOCAL_NPUS (+ optional DSV41_DP / DSV41_TP / DSV41_EP / DSV41_DSPARK_EP)
#   dp<D>-tp<T>-ep<E>  : explicit topology (e.g. dp4-tp8-ep32, dp3-tp8-ep24-dspark8, 4node)
#
# Example (Node 0 — Master + OpenAI/OASP HTTP server on :8000):
#   DSV41_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214 \
#   DSV41_MODE=cluster-throughput \
#   DSV41_NODE_RANK=0 \
#   DSV41_MASTER_ADDR=192.168.23.132:29500 \
#   HCCL_IF_IP=192.168.23.132 \
#   HCCL_SOCKET_IFNAME=enp67s0f0 \
#   ./scripts/ominix-ascend-cluster-ctl.sh start
#
# Example (Node 1 — Lockstep RoCE worker daemon, no HTTP port):
#   DSV41_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214 \
#   DSV41_MODE=cluster-throughput \
#   DSV41_NODE_RANK=1 \
#   DSV41_MASTER_ADDR=192.168.23.132:29500 \
#   HCCL_IF_IP=192.168.23.184 \
#   HCCL_SOCKET_IFNAME=enp67s0f0 \
#   ./scripts/ominix-ascend-cluster-ctl.sh start

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${DSV41_BIN:-$ROOT_DIR/target/release/dsv41-ascend-serve}"
export DSV41_MODEL_DIR="${DSV41_MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1214}"
export DSV41_MODEL_NAME="${DSV41_MODEL_NAME:-dsv41}"
export DSV41_MODE="${DSV41_MODE:-cluster-throughput}"
export DSV41_NNODES="${DSV41_NNODES:-2}"
export DSV41_NODE_RANK="${DSV41_NODE_RANK:-0}"
export DSV41_LOCAL_NPUS="${DSV41_LOCAL_NPUS:-}"
export DSV41_DP="${DSV41_DP:-}"
export DSV41_TP="${DSV41_TP:-}"
export DSV41_EP="${DSV41_EP:-}"
export DSV41_DSPARK_EP="${DSV41_DSPARK_EP:-}"
export DSV41_KDN_PROFILE_ID="${DSV41_KDN_PROFILE_ID:-}"
export DSV41_RANK_TABLE_FILE="${DSV41_RANK_TABLE_FILE:-}"
export DSV41_MASTER_ADDR="${DSV41_MASTER_ADDR:-192.168.23.132:29500}"
export DSV41_HOST="${DSV41_HOST:-0.0.0.0}"
export DSV41_PORT="${DSV41_PORT:-8000}"
export DSV41_MAX_SEQS_PER_DP="${DSV41_MAX_SEQS_PER_DP:-32}"
export DSV41_MAX_BATCHED_TOKENS="${DSV41_MAX_BATCHED_TOKENS:-2048}"
export DSV41_MAX_MODEL_LEN="${DSV41_MAX_MODEL_LEN:-131072}"
export DSV41_LOAD_MTP="${DSV41_LOAD_MTP:-1}"
export DSV41_SPEC_K="${DSV41_SPEC_K:-5}"
export DSV41_PRE_CAPTURE="${DSV41_PRE_CAPTURE:-1}"
export DSV41_CLUSTER_TIMEOUT_SECS="${DSV41_CLUSTER_TIMEOUT_SECS:-300}"

PID_FILE="${DSV41_PID_FILE:-/tmp/dsv41-cluster-node${DSV41_NODE_RANK}.pid}"
LOG_FILE="${DSV41_LOG_FILE:-/tmp/dsv41-cluster-node${DSV41_NODE_RANK}.log}"

ASCEND_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export ASCEND_HOME_PATH="$ASCEND_HOME"
export ASCEND_TOOLKIT_HOME="$ASCEND_HOME"
export ASCEND_OPP_PATH="$ASCEND_HOME/opp"
export ASCEND_AICPU_PATH="$ASCEND_HOME"
export LD_LIBRARY_PATH="$ASCEND_HOME/aarch64-linux/lib64:$ASCEND_HOME/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"

# Cross-node RoCE HCCL defaults (verified optimal on 2x8 Ascend 910B1: AIV expansion + default HCCS intra-node;
# leave HCCL_INTRA_ROCE_ENABLE unset so intra-node collectives stay on 392 GB/s full-mesh HCCS)
export HCCL_DETERMINISTIC="${HCCL_DETERMINISTIC:-true}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_WHITELIST_DISABLE="${HCCL_WHITELIST_DISABLE:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export ACLNN_CACHE_LIMIT="${ACLNN_CACHE_LIMIT:-100000}"

cmd="${1:-status}"
shift || true

case "$cmd" in
  start)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "dsv41 cluster node ${DSV41_NODE_RANK} already running (PID $(cat "$PID_FILE"))"
      exit 0
    fi
    echo "Starting dsv41-ascend-serve cluster node ${DSV41_NODE_RANK}/${DSV41_NNODES} (mode=${DSV41_MODE}, master=${DSV41_MASTER_ADDR}, spec_k=${DSV41_SPEC_K})..."
    nohup "$BIN" "$@" > "$LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"
    echo "PID=$(cat "$PID_FILE") | log=$LOG_FILE"
    ;;
  stop)
    if [[ -f "$PID_FILE" ]]; then
      pid="$(cat "$PID_FILE")"
      if kill -0 "$pid" 2>/dev/null; then
        echo "Stopping dsv41 cluster node ${DSV41_NODE_RANK} (PID $pid)..."
        kill "$pid" || true
        for _ in $(seq 1 30); do
          kill -0 "$pid" 2>/dev/null || break
          sleep 1
        done
        kill -9 "$pid" 2>/dev/null || true
      fi
      rm -f "$PID_FILE"
      echo "Stopped."
    else
      echo "Not running."
    fi
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "RUNNING node ${DSV41_NODE_RANK}/${DSV41_NNODES} (PID $(cat "$PID_FILE"))"
      if [[ "${DSV41_NODE_RANK}" == "0" ]]; then
        curl -sS "http://127.0.0.1:${DSV41_PORT}/health" 2>/dev/null || true
        echo ""
      fi
    else
      echo "STOPPED (node ${DSV41_NODE_RANK})"
    fi
    ;;
  logs)
    tail -n "${1:-60}" "$LOG_FILE"
    ;;
  *)
    echo "Usage: $0 {start|stop|status|logs}"
    exit 1
    ;;
esac
