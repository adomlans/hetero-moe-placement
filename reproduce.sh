#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 最小 CPU 复现（阶段 B 第 1 组 · 2026-12-23）
#
# 只跑纯合成 CPU 用例 pricing_gap.py --only scan（标准库 only · 零权重 · 零 GPU），
# 并检查：退出码 0 + --out 表体文件存在且非空 + stdout 含自检行与表体 md5 行。
# 🚨 不跑任何 bench_*.py / run_all.sh 档（需 GPU 与本地权重缓存，外部不可复现，
#    见 README.md §3 硬约束）；不声称任何 GPU 结果已复现。
# 用法：bash reproduce.sh            # 默认解释器 = python3（可用 PYTHON=... 覆盖）
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
echo "== 解释器 =="
"$PY" --version

echo "== 安装依赖（requirements.txt 中仅注释行，CPU toy 用例零第三方依赖）=="
"$PY" -m pip install -r requirements.txt

TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT
OUT="$TMPD/repro_scan.txt"
LOG="$TMPD/repro_scan.log"

echo "== toy CPU 用例：pricing_gap.py --only scan --n 5 --seed 1 =="
"$PY" pricing_gap.py --only scan --n 5 --seed 1 --out "$OUT" | tee "$LOG"

echo "== 检查 =="
test -s "$OUT" || { echo "❌ --out 表体文件缺失或为空：$OUT" >&2; exit 1; }
grep -q '自检：DP 精确解 vs 暴力穷举' "$LOG" \
  || { echo "❌ stdout 缺自检行" >&2; exit 1; }
grep -q '^表体 md5（押数，现算）=' "$LOG" \
  || { echo "❌ stdout 缺表体 md5 行" >&2; exit 1; }
echo "✅ --out 存在且非空：$OUT（$(wc -l < "$OUT") 行）"
echo "✅ stdout 含自检行与表体 md5 行"
echo "✅ 退出码 0（set -e 下到达此处即全程 rc=0）"
echo "TODO: GPU / 真权重档未在本脚本复现（需 CUDA + 本地权重缓存 · 见 README.md §3）"
