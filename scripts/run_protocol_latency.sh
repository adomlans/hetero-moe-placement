#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 延迟腿驱动：每策略先 1 个预热进程（不计入），再 3 个独立进程（seed 1/2/3），
# 最后汇总中位。任一步失败即停（set -e）。输出默认落仓外目录，不进仓库。
# 用法：bash scripts/run_protocol_latency.sh [--calibration 路径] [--out 目录]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/home/adomlans/miniconda3/envs/dl_lab/bin/python}"
CAL="${CAL:-$HOME/.local/share/gv_k/protocol/run1/calibration_w256.jsonl}"
OUT="${OUT:-$HOME/.local/share/gv_k/protocol/run1}"
while [ $# -gt 0 ]; do
  case "$1" in
    --calibration) CAL="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
  esac
done
if [ ! -f "$CAL" ]; then
  echo "🚨缺标定件 $CAL（先跑 calibrate）" >&2; exit 6
fi
mkdir -p "$OUT"
for s in u heat idx; do
  echo "=== 策略 $s：预热进程（不计入）==="
  "$PY" scripts/run_protocol.py latency --calibration "$CAL" --out "$OUT" \
      --strategy "$s" --warmup
  for seed in 1 2 3; do
    echo "=== 策略 $s：seed $seed ==="
    "$PY" scripts/run_protocol.py latency --calibration "$CAL" --out "$OUT" \
        --strategy "$s" --seed "$seed"
  done
done
echo "=== 汇总中位 ==="
"$PY" scripts/run_protocol.py adjudicate-latency --out "$OUT"
