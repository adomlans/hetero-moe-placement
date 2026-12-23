#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 编译期两个现象的最小复现（只读源码树与构建目录，不改任何文件、不改任何编译开关）。
#   用法 A  负载相关编译器内部错误：  MODE=ice  JOBS=8  N=96  bash repro_compile_pathology.sh
#   用法 B  cicc 零进展挂死：         MODE=hang TU=mmq-instance-q8_0.cu TIMEOUT=1800 bash repro_compile_pathology.sh
# 前置：先按你本机的 cmake 配置命令配好构建目录（本包用 -B build -DGGML_CUDA=ON），使 build/compile_commands.json 存在。
set -u
export LC_ALL=C
BUILD=${BUILD:-$PWD/build}   # 也可 BUILD=/路径/build；只要下面 DB 存在即可
DB=$BUILD/compile_commands.json
MODE=${MODE:-ice}; JOBS=${JOBS:-8}; N=${N:-96}; TIMEOUT=${TIMEOUT:-1800}
TU=${TU:-mmq-instance-q8_0.cu}
PY=${PY:-python3}
[ -s "$DB" ] || { echo "缺 $DB ⇒ 先跑 cmake 配置"; exit 9; }

fp(){   # 环境指纹（不用 df：部分内核状态下读挂载表会永久阻塞，改用 stat -f）
  echo "== 指纹 $(date '+%F %T %Z') host=$(hostname) kernel=$(uname -r) arch=$(uname -m)"
  echo "   CPU=$(grep -m1 'model name' /proc/cpuinfo|cut -d: -f2|sed 's/^ //') 逻辑核=$(nproc) loadavg=$(awk '{print $1,$2,$3}' /proc/loadavg)"
  echo "   gcc=$(gcc --version|head -1) cmake=$(cmake --version|head -1)"
  echo "   可用内存=$(free -b|awk '/^Mem:/{printf "%.1fG",$7/2^30}') 磁盘可用=$(timeout 3 stat -f -c '%a' /)块×$(timeout 3 stat -f -c '%s' /)B"
  echo "   nvidia=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null) nvcc=$(nvcc --version 2>/dev/null|tail -1)"
}

if [ "$MODE" = hang ]; then
  fp
  echo "== 用法 B：单飞编译 $TU（原文命令，只改 -o 到临时路径、去掉 -MD/-MT/-MF），硬时限 ${TIMEOUT}s =="
  "$PY" - "$DB" "$TU" "$TIMEOUT" <<'PY'
import json,os,shlex,subprocess,sys,time
db,tuwant,limit=sys.argv[1],sys.argv[2],int(sys.argv[3])
e=[c for c in json.load(open(db)) if os.path.basename(c["file"])==tuwant]
assert len(e)==1, "在 compile_commands.json 里匹配到 %d 条"%len(e); e=e[0]
a=e.get("arguments") or shlex.split(e["command"])
cmd=[];i=0;out=None
while i<len(a):
    x=a[i]
    if x=="-o": out=a[i+1]; cmd+=["-o","/tmp/repro_hang.o"]; i+=2; continue
    if x in ("-MD","-MT","-MF"): i+= 2 if x=="-MD" else 3; continue
    cmd.append(x); i+=1
print("命令逐字（除上述两处）："," ".join(cmd)[:300],"…")
t0=time.time()
try:
    p=subprocess.run(cmd,cwd=e["directory"],capture_output=True,text=True,timeout=limit); rc=p.returncode; err=p.stderr
except subprocess.TimeoutExpired: rc="TIMEOUT"; err=""
dt=time.time()-t0
print("结果：用时 %.1fs rc=%s 产物 %s"%(dt,rc,os.path.getsize("/tmp/repro_hang.o") if os.path.exists("/tmp/repro_hang.o") else "无"))
E2=(err or "").strip()
if E2: print("stderr 尾 8 行：\n"+"\n".join(E2.splitlines()[-8:]))
else: print("stderr：空（TimeoutExpired 分支不回收 stderr；挂死判读请看下面 wchar 口径）")
print("判读：rc=0 且几周内 ⇒ 该 TU 正常；到时限且 cicc 全程不写任何字节（/proc/<pid>/io 的 wchar 恒 0）⇒ 零进展挂死")
PY
  exit $?
fi

fp
echo "== 用法 A：并行跑 N=$N 个 TU、路数=$JOBS，统计编译器内部错误/段错误计数 =="
"$PY" - "$DB" "$JOBS" "$N" <<'PY'
import json,os,shlex,subprocess,sys,time
from queue import Queue
from threading import Thread,Lock
db,J,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
cc=json.load(open(db))
def tr(c):
    a=c.get("arguments") or shlex.split(c["command"]); cmd=[];i=0
    while i<len(a):
        x=a[i]
        if x=="-o": cmd+=["-o","/tmp/repro_ice/%s.%d.o"%(os.path.basename(c["file"]),abs(hash(c["command"])))]; i+=2; continue
        if x in ("-MD","-MT","-MF"): i+= 2 if x=="-MD" else 3; continue
        cmd.append(x); i+=1
    os.makedirs("/tmp/repro_ice",exist_ok=True); return cmd
q=Queue()
for c in cc[:N]: q.put(c)
lock=Lock(); st={"n":0,"ice":0,"seg":0,"other":0,"slow":[]}
def w():
    while True:
        try: c=q.get_nowait()
        except Exception: return
        t0=time.time()
        try: p=subprocess.run(tr(c),cwd=c["directory"],capture_output=True,text=True,timeout=900); rc,er=p.returncode,p.stderr
        except subprocess.TimeoutExpired: rc,er="TIMEOUT",""
        dt=time.time()-t0
        with lock:
            st["n"]+=1
            if rc==0: st["slow"].append((dt,os.path.basename(c["file"])))
            elif "internal compiler error" in (er or ""): st["ice"]+=1; print("  ICE  %s"%os.path.basename(c["file"]))
            elif "Segmentation fault" in (er or ""): st["seg"]+=1; print("  SEGV %s"%os.path.basename(c["file"]))
            else: st["other"]+=1; print("  rc=%s %s ← %s"%(rc,os.path.basename(c["file"]),(er or "").strip().splitlines()[-1:] or [""])[0][:120])
        if st["n"]%20==0: print("  …%d/%d"%(st["n"],min(N,len(cc))))
ts=[Thread(target=w,daemon=True) for _ in range(J)]
[t.start() for t in ts]; [t.join() for t in ts]
st["slow"].sort(reverse=True)
print("== 汇总：跑 %d 个 TU｜ICE=%d｜段错误=%d｜其它失败=%d｜最慢三个=%s =="%(st["n"],st["ice"],st["seg"],st["other"],
      ["%s %.0fs"%x for x in st["slow"][:3]]))
print("对照做法：同一批命令把 JOBS 降到 1 再跑一遍。ICE/SEGV 只在 JOBS 高时成批出现 ⇒ 与并发负载相关；空载不复现。")
PY
