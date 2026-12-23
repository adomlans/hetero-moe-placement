#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 一键计时：把 llama.cpp 的 --n-cpu-moe 当唯一自变量，逐档测 pp / tg 两条腿，同窗口采显存与主机内存。
# 只测量，不判定：不做任何「谁优于谁」的比较；表体由脚本末尾的 python 现算，不由人抄。
# 用法：
#   BIN=~/opt/llama.cpp/build/bin GG=~/models/gguf/xxx.gguf OUT=/tmp/t.txt bash bench_moe_offload.sh
# 可选：NCMOE_L="0 2 4 8 12 16" THREADS=6 NGL=999 FA=off NP=512 NG=128 REPS=3 PY=python3
# 口径要点（都是踩过的坑）：
#   · pp 与 tg 必须拆成**独立进程调用**：llama-bench 的 csv/json/jsonl 没有 test 列 ⇒ 混在一次调用里两腿会串
#   · 每格 REPS 次独立调用（不是 -r REPS），报均值与极差 (max-min)/mean
#   · 采样只在 tg 腿开：pp 腿短到几百毫秒，采样器起不来就没有意义 ⇒ 表里那一列只对 tg 有含义
set -u
export LC_ALL=C
BIN=${BIN:-$HOME/opt/llama.cpp/build/bin}
GG=${GG:?必须给 GG=<gguf 路径>}
OUT=${OUT:-$PWD/moe_offload_$(date +%Y%m%d_%H%M%S).txt}
NCMOE_L=${NCMOE_L:-"0 2 4 8 12 16"}
THREADS=${THREADS:-6} NGL=${NGL:-999} FA=${FA:-off} NP=${NP:-512} NG=${NG:-128} REPS=${REPS:-3}
PY=${PY:-python3}
HOST_S=${HOST_S:-0.1} GPU_MS=${GPU_MS:-100}
LA_MAX=${LA_MAX:-0.8}   # 开跑门槛：loadavg 首数上限。默认 0.8；调高只为冒烟测试装置，正式跑不许动
[ -x "$BIN/llama-bench" ] || { echo "缺 $BIN/llama-bench ⇒ 先构建（见 ISSUE.md §1）"; exit 8; }
[ -e "$GG" ] || { echo "缺 gguf：$GG"; exit 7; }
[ -e "$OUT" ] && { echo "落盘目标已存在 ⇒ 本脚本不覆盖不重跑：$OUT"; exit 9; }
command -v "$PY" >/dev/null 2>&1 || { echo "缺 python：$PY"; exit 8; }
WORK=$(mktemp -d "${TMPDIR:-/tmp}/moebench.XXXXXX") || exit 8
: > "$OUT"; : > "$WORK/cmds.txt"
HERE=$(cd "$(dirname "$0")" && pwd)
say(){ printf '%s\n' "$*" | tee -a "$OUT"; }

samp_host(){ # $1=被测pid $2=落地文件 ⇒ 每行 t_us,MemAvailable_MiB,RSS_MiB
  ( local pid=$1 t0=${EPOCHREALTIME/./} k v ma rs
    while kill -0 "$pid" 2>/dev/null; do
      ma=0; rs=0
      while read -r k v _; do [ "$k" = MemAvailable: ] && ma=$v; done < /proc/meminfo
      while read -r k v _; do [ "$k" = VmRSS: ] && rs=$v; done < /proc/$pid/status 2>/dev/null
      printf '%s,%s,%s\n' "$((${EPOCHREALTIME/./}-t0))" "$((ma/1024))" "$((rs/1024))"
      sleep "$HOST_S"
    done ) > "$2" 2>/dev/null
}
gpu_stream(){ # 连续显存流；逐行盖绝对 epoch_us。$1=落地文件
  ( while IFS= read -r L; do printf '%s,%s\n' "${EPOCHREALTIME/./}" "$L"; done \
      < <(timeout -s INT 7200 nvidia-smi --query-gpu=memory.used,utilization.gpu,clocks.sm,temperature.gpu \
             --format=csv,noheader,nounits -lms "$GPU_MS" 2>/dev/null) ) > "$1" 2>/dev/null &
  echo $!
}
kill_gpu(){ kill "${1:-}" 2>/dev/null; pkill -f "[n]vidia-smi --query-gpu=memory.used" 2>/dev/null; return 0; }

say "== 一键计时 $(date '+%F %T %Z') =="
say "-- 被测系统身份（缺任何一项 ⇒ 这行的数字不该进任何表）--"
say "binary        = $BIN/llama-bench"
say "--version 原文 = $("$BIN/llama-bench" --version 2>&1 | tr '\n' ' ')"
say "gguf          = $(basename "$GG") 字节=$(stat -c %s "$GG") sha256=$(sha256sum "$GG" | cut -d' ' -f1)"
say "工装          = bench_moe_offload.sh sha256=$(sha256sum "$HERE/bench_moe_offload.sh" | cut -c1-12) env_fp.sh sha256=$(sha256sum "$HERE/env_fp.sh" 2>/dev/null | cut -c1-12)"
say "-- 冻结的跑法（全档共用，唯一自变量 = -ncmoe）--"
say "llama-bench -m <gguf> -ngl $NGL -ncmoe <N> -t $THREADS -fa $FA -p <NP> -n <NG> -r 1 --offline -o jsonl ; 每腿独立调用 $REPS 次"
say "pp 腿 = -p $NP -n 0   ·   tg 腿 = -p 0 -n $NG"
say "-- 环境指纹 --"
bash "$HERE/env_fp.sh" >> "$OUT" 2>&1
sed -n '/== 环境指纹/,$p' "$OUT" | sed 's/^/  /' | head -40

# 采样器自校准：空载现算两条流的真实频率（只印实测 Hz，不印设计值）
say "-- 采样器自校准（空载 5s 现算）--"
samp_host $$ "$WORK/hz.host" & HP=$!
# 坑照登：samp_host 的循环条件是「被测 pid 还活着」⇒ 自校准拿 $$ 当被测对象 ⇒ 必须先 kill 再 wait；
# 只 wait 会永远等不到（本机第一版就卡死在这一行）
GP=$(gpu_stream "$WORK/hz.gpu"); sleep 5; kill_gpu "$GP"; sleep 1
NH=$(wc -l < "$WORK/hz.host")
kill "$HP" 2>/dev/null; wait "$HP" 2>/dev/null
NGC=$(wc -l < "$WORK/hz.gpu" 2>/dev/null || echo 0)
say "主机内存流 $NH 条 ⇒ $(awk -v n="$NH" 'BEGIN{printf "%.1fHz", n/5}') · 显存流 $NGC 条 ⇒ $(awk -v n="$NGC" 'BEGIN{printf "%.1fHz", n/5}')"

L=$(awk '{print $1}' /proc/loadavg)
awk -v L="$L" -v M="$LA_MAX" 'BEGIN{exit !(L<M)}' || { say "开跑门槛不过：loadavg 首数 = $L（门槛 <$LA_MAX）⇒ 一条不跑。等机器安静后重跑"; exit 5; }
say "开跑门槛过：loadavg=$(awk '{print $1,$2,$3}' /proc/loadavg) 时刻=$(date '+%T')"
T0=$(date +%s)
run_leg(){ # $1=ncmoe $2=leg(pp|tg) $3=rep
  local N=$1 LEG=$2 R=$3 P=0 G=0 args pid rc t0 t1 hp gp
  [ "$LEG" = pp ] && P=$NP || G=$NG
  args="-m $GG -ngl $NGL -ncmoe $N -t $THREADS -fa $FA -p $P -n $G -r 1 --offline -o jsonl"
  printf '%s %s/llama-bench %s\n' "$(date '+%T')" "$BIN" "$args" >> "$WORK/cmds.txt"
  local J="$WORK/${LEG}_n${N}_r${R}.jsonl"
  t0=${EPOCHREALTIME/./}
  "$BIN/llama-bench" $args > "$J" 2>"$WORK/${LEG}_n${N}_r${R}.err" & pid=$!
  if [ "$LEG" = tg ]; then
    samp_host "$pid" "$WORK/${LEG}_n${N}_r${R}.host.csv" & hp=$!
    gp=$(gpu_stream "$WORK/${LEG}_n${N}_r${R}.gpu.csv")
  fi
  wait "$pid"; rc=$?
  t1=${EPOCHREALTIME/./}
  if [ "$LEG" = tg ]; then
    kill_gpu "$gp"; kill "$hp" 2>/dev/null; wait "$hp" 2>/dev/null
    printf '%s,%s,%s,%s,%s,%s\n' "$N" "$R" "$((t1-t0))" "$(wc -l < "$WORK/${LEG}_n${N}_r${R}.host.csv")" "$(wc -l < "$WORK/${LEG}_n${N}_r${R}.gpu.csv" 2>/dev/null || echo 0)" "$rc" >> "$WORK/samp.csv"
  else
    printf '%s,%s,%s,0,0,%s\n' "$N" "$R" "$((t1-t0))" "$rc" >> "$WORK/samp.csv"
  fi
  [ "$rc" = 0 ] || say "  跑失败 rc=$rc 档 -ncmoe $N 腿 $LEG 第 $R 次 ⇒ stderr 见 $WORK/${LEG}_n${N}_r${R}.err"
}
for N in $NCMOE_L; do
  for LEG in pp tg; do
    for R in $(seq 1 "$REPS"); do run_leg "$N" "$LEG" "$R"; done
  done
  printf '  档 -ncmoe %s 跑完 %s 累计 %smin\n' "$N" "$(date '+%T')" "$(( (($(date +%s)-T0)/60) ))"
done
say "全部跑完 总用时=$(( ($(date +%s)-T0)/60 ))min 收尾 loadavg=$(awk '{print $1,$2,$3}' /proc/loadavg)"
say "=== 表体起 ==="
"$PY" - "$WORK" "$NCMOE_L" "$REPS" "$NGL" "$THREADS" "$FA" >> "$OUT" <<'PY'
import json, os, sys
work, tiers, reps, n_gl, thr, fa = sys.argv[1], sys.argv[2].split(), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
def rows(leg, n):
    out = []
    for r in range(1, reps + 1):
        p = os.path.join(work, "%s_n%s_r%d.jsonl" % (leg, n, r))
        if not os.path.exists(p):
            continue
        keep = None
        for line in open(p, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if "avg_ts" in d:
                keep = d
        if keep is not None:
            out.append(keep)
    return out
def stat(ds):
    v = [float(d["avg_ts"]) for d in ds]
    if not v:
        return None
    mean = sum(v) / len(v)
    rng = (max(v) - min(v)) / mean * 100 if mean else 0.0
    return mean, rng, len(v), sorted({str(d.get("build_commit")) for d in ds})
samp = {}
sp = os.path.join(work, "samp.csv")
if os.path.exists(sp):
    for line in open(sp):
        f = line.strip().split(",")
        if len(f) == 6:
            samp.setdefault(f[0], []).append(f)
print("| 档 | 腿 | 命令行 | 次数 | t/s 均值 | 极差% | ms/token | Δms/token（减本腿首档） | tg 主机采样条数 | tg 显存采样条数 | build_commit |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
base = {}
for leg in ("pp", "tg"):
    for n in tiers:
        ds = rows(leg, n)
        st = stat(ds)
        if st is None:
            print("| -ncmoe %s | %s | -ngl %s -ncmoe %s -t %s -fa %s | 0 | — | — | — | — | — | — | 缺读数 |"
                  % (n, leg, n_gl, n, thr, fa))
            continue
        mean, rng, k, commits = st
        ms = 1000.0 / mean if mean else 0.0
        base.setdefault(leg, ms)
        hs = sum(int(x[3]) for x in samp.get(n, [])) if leg == "tg" else "—"
        gs = sum(int(x[4]) for x in samp.get(n, [])) if leg == "tg" else "—"
        print("| -ncmoe %s | %s | -ngl %s -ncmoe %s -t %s -fa %s | %d | %.2f | %.1f | %.3f | %+.3f | %s | %s | %s |"
              % (n, leg, n_gl, n, thr, fa, k, mean, rng, ms, ms - base[leg], hs, gs, "/".join(commits)))
print("")
print("> 口径：每格 = %d 次**独立进程调用**（不是 `-r %d`）；t/s 取 llama-bench 自报的 `avg_ts`，极差 = (最大−最小)/均值；"
      "ms/token = 1000/t/s；Δ 以本腿第一个 `-ncmoe` 档为零点。采样只在 tg 腿开（pp 腿短到几百毫秒，采样器起不来）。"
      "本表只做测量记录，不含任何优劣判断。" % (reps, reps))
PY
say "=== 表体止 ==="
"$PY" - "$OUT" <<'PY'
import sys, hashlib
lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().split("\n")
try:
    a = lines.index("=== 表体起 ==="); b = lines.index("=== 表体止 ===")
except ValueError:
    print("表体标记缺失 ⇒ 无押数"); sys.exit(0)
body = [l for l in lines[a + 1:b] if l.startswith("|")]
print("表体 md5（押数，现算）= " + hashlib.md5(("\n".join(body) + "\n").encode("utf-8")).hexdigest())
print("# 押数配方：两个「=== 表体 ===」标记之间、以竖线开头的行（含表头与分隔行）按原文顺序、行尾 LF、utf-8，"
      "行间单 LF 相连且末尾补一个 LF，取 md5。以 `>` 开头的读法行不进配方。")
PY
say "-- 逐次调用命令行原文（含时刻）--"
sed 's/^/- /' "$WORK/cmds.txt" >> "$OUT"
say "-- 原始读数留档（每条调用的 jsonl / stderr / 采样流都在这个目录）--"
say "工作目录 = $WORK"
