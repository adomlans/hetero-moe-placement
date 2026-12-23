#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 环境指纹采集：只读、不写盘，打到 stdout（调用方决定往哪落）。
# 覆盖项：NVCC=<路径> PY=<python> LANG/LC_ALL 本脚本内部钉成 C（lscpu 摘要要可逐字比对）。
LANG=C LC_ALL=C
echo "== 环境指纹 $(date '+%F %T %Z') =="
echo "host=$(hostname) kernel=$(uname -r) arch=$(uname -m) 用户=$(whoami)"
echo "CPU=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
echo "核：逻辑=$(nproc) 物理=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l) 每核线程=$(lscpu | awk -F: '/Thread\(s\) per core/{gsub(/ /,"",$2);print $2}')"
echo "lscpu 摘要：$(lscpu | awk -F: '/Thread|Core|Socket|CPU\(s\)|Model name|MHz/{gsub(/^ /,"",$2);printf "%s=%s ", $1,$2}')"
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null) MHz=$(awk '{printf "%.3f",$1/1000}' /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null)"
echo "loadavg=$(awk '{print $1,$2,$3}' /proc/loadavg)"
# loadavg 只作**保鲜凭据**不作判据：本机实测 D 态任务能把 /proc/loadavg 顶到两位数而 procs_running 只有个位数
# ⇒ 同印下面两条独立口径（D 态计数 + 2 秒窗口的实测核忙），让读的人能自己判这句凭据可不可信。
echo "loadavg 凭据：procs_running=$(awk '/^procs_running/{print $2}' /proc/stat) procs_blocked=$(awk '/^procs_blocked/{print $2}' /proc/stat) D态任务=$(ps -eo stat= 2>/dev/null | grep -c '^D') 开机时长=$(uptime -p 2>/dev/null)"
read -r _ u1 n1 s1 i1 w1 q1 sq1 st1 _ < <(head -1 /proc/stat); sleep 2
read -r _ u2 n2 s2 i2 w2 q2 sq2 st2 _ < <(head -1 /proc/stat)
BUSY=$(( (u2+n2+s2+sq2+st2) - (u1+n1+s1+sq1+st1) )); IDLE=$(( (i2+w2) - (i1+w1) )); NCPU=$(nproc); LA=$(awk '{print $1}' /proc/loadavg)
echo "实测核忙（2s 窗口 /proc/stat，与 loadavg 无关的独立口径）= $(awk -v b=$BUSY -v i=$IDLE -v n=$NCPU -v la=$LA 'BEGIN{t=b+i; if(t<=0)t=1; printf "忙=%.1f%%（归一到 %d 核 = %.3f 核当量，loadavg 首数此刻=%s）", 100*b/t, n, (b/t)*n, la}')"
free -b | awk '/^Mem:/{printf "内存：总=%.1fG 可用=%.1fG\n", $2/2^30, $7/2^30} /^Swap:/{printf "swap：用=%.1fG 总=%.1fG\n", $3/2^30, $2/2^30}'
echo "透明大页=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
# 🚨故意不用 df：本机 df 读挂载表会进 D 态永久阻塞 ⇒ 一律 timeout 3 stat -f
A=$(timeout 3 stat -f -c '%a' /); S=$(timeout 3 stat -f -c '%s' /); I=$(timeout 3 stat -f -c '%b' /)
echo "磁盘(/)：总块=$I 可用块=$A 块大小=$S ⇒ 可用≈$(( A * S / 1073741824 ))G【本机 df 阻塞 ⇒ 改用 stat -f，不是脚本取巧】"
echo "--- GPU ---"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader 2>/dev/null || echo "nvidia-smi 不可用"
echo "--- 工具链 ---"
echo "gcc=$(gcc --version 2>/dev/null | head -1 | grep -oE '[0-9]+(\.[0-9]+)+' | head -1)  $(gcc --version 2>/dev/null | head -1)"
echo "cmake=$(cmake --version 2>/dev/null | head -1)"
NVCC=${NVCC:-$(command -v nvcc)}
echo "nvcc=${NVCC:-未找到} ⇒ $([ -x "${NVCC:-}" ] && "$NVCC" --version | tail -1 || echo 不可执行)"
echo "libcublasLt=$( { ls -la "$(dirname "${NVCC:-/nonexistent}")/../lib*/libcublasLt.so*" 2>/dev/null; ls -la /usr/lib/x86_64-linux-gnu/libcublasLt.so* 2>/dev/null; } | head -2 | tr '\n' ' ')"
PY=${PY:-$(command -v python3)}
[ -x "${PY:-}" ] && echo "python=$("$PY" -c 'import sys;print(sys.version.split()[0])' 2>/dev/null) torch=$("$PY" -c 'import torch;print(torch.__version__,torch.version.cuda,torch.cuda.is_available())' 2>/dev/null || echo 无 torch)"
echo "--- 内存条标称（dmidecode 需 root ⇒ 拿不到就只报实测带宽，不许拿标称值顶上去）---"
dmidecode -t memory 2>/dev/null | awk -F: '/Configured Memory Speed|^Size/{gsub(/^ +/,"",$2);print $1"="$2}' | grep -vi 'no module' | head -8
echo "--- 未特权可测性（决定归因能写多硬）---"
echo "perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null) ⇒ perf 可用=$({ perf stat -e cycles true >/dev/null 2>&1 && echo 是; } || echo 否)  RAPL域=$(ls /sys/devices/virtual/powercap/intel-rapl/ 2>/dev/null | tr '\n' ' ')"
