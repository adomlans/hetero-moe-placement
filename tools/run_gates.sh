#!/usr/bin/env bash
# 六道闸门的一条命令版（本仓自带 ⇒ 任何一个绿灯对外都可复算）。在仓库任意子目录跑都行，脚本自己回到仓库根。
#
#   bash tools/run_gates.sh              # 全跑，末尾给聚合结论与总退出码
#   bash tools/run_gates.sh 1 5          # 只跑指定闸门（编号见下面①~⑥）
#
# 闸门清单：
#   ① 结构   tools/gv_md_check.py     表列数 / 缺分隔行 / 引用块缺空行        退出码 0 = 全绿
#   ② 溯源   tools/gv_num_trace.py    每个 EN 件的数值与 md5 逐字回查中文正本   退出码 0 = 全绿
#   ③ 对齐   tools/gv_align_check.py  中英对译件结构 1:1、数字不丢不造、正文零汉字
#   ④ 对账   writeups/make_ledger.py  两张图上的每个数回归档，对不上脚本自己 SystemExit
#   ⑤ 口径   tools/gv_claim_check.py  红线（不许出现「动态放置有效」的肯定句）+ 负结果 scope
#   ⑥ 计数   （只报不判）受版本控制文件数 / commit 条数 / 归档张数 / 工作树是否干净
#
# 🚨**故意不含第七道 = 隐私扫描**：那个脚本要从交互/环境读模式串，模式串本身不许进任何被提交的文件
#   （写进去 = 断言自伤），所以它**有意不入库** ⇒ 「六道绿灯对外可复算」有这一处已知例外，
#   边界与替代自查写法见 `ATTRIBUTION.md` §3 第 ⑤ 条。
#
# 解释器：①②③⑤ 只用标准库 ⇒ 默认 `python3` 即可（可用 `PY=` 覆盖）；
#         ④ 要 `pillow` ⇒ 默认本项目那一个解释器（可用 `LEDGER_PY=` 覆盖），拿不到就**判失败**不静默跳过。
cd "$(dirname "$0")/.." || exit 1
G="$PWD"
PY="${PY:-python3}"
LEDGER_PY="${LEDGER_PY:-/home/adomlans/miniconda3/envs/dl_lab/bin/python}"
export PYTHONUTF8=1
WANT=("$@"); [ ${#WANT[@]} -eq 0 ] && WANT=(1 2 3 4 5 6)
has() { local w; for w in "${WANT[@]}"; do [ "$w" = "$1" ] && return 0; done; return 1; }
fail=0; note() { printf '%s\n' "$*"; }
rule() { printf '\n=== %s ===\n' "$*"; }

# ── ① 结构 ────────────────────────────────────────────────────────────────────
if has 1; then rule "① 结构闸门：$PY tools/gv_md_check.py（全部受版本控制的 MD）"
  mapfile -d '' -t MD < <(git ls-files -z '*.md')
  note "  扫描集 = ${#MD[@]} 件 MD（现算，不写死）"
  "$PY" tools/gv_md_check.py "${MD[@]}" | sed 's/^/  /'
  rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨结构闸门退出码 $rc"; } || note "  → 退出码 0"
fi

# ── ② 溯源 ────────────────────────────────────────────────────────────────────
if has 2; then rule "② 数字溯源闸门：$PY tools/gv_num_trace.py（EN 件，清单现算）"
  mapfile -t EN < <(git ls-files | grep -E '_en\.md$|README\.en\.md$')
  note "  EN 件 = ${#EN[@]} 件：${EN[*]}"
  "$PY" tools/gv_num_trace.py "${EN[@]}" | sed 's/^/  /'
  rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨溯源闸门退出码 $rc"; } || note "  → 退出码 0"
fi

# ── ③ 对齐 ────────────────────────────────────────────────────────────────────
if has 3; then rule "③ 中英对齐闸门：$PY tools/gv_align_check.py（配对关系现算，不写死）"
  # 配对判据：EN 件去掉 `_en` 之后那个中文正本在库内 ⇒ 才算一对。
  # 🚨`README.en.md` 因此**不参与对齐**：它是 `README.md` 的**改写件**（首屏重写、术语对照表只存在于英文面），
  #    不是逐段对译件 ⇒ 它只过 ② 溯源。对译件必须过本闸门，改写件不必 ⇒ 这条区分是有意为之，不是漏配。
  pairs=0
  for en in $(git ls-files | grep -E '_en\.md$'); do
    zh="${en%_en.md}.md"
    git ls-files --error-unmatch "$zh" >/dev/null 2>&1 || continue
    pairs=$((pairs+1)); note "  ### $zh  <->  $en"
    "$PY" tools/gv_align_check.py "$zh" "$en" 2>&1 | sed 's/^/  /'
    rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "    🚨该对退出码 $rc"; }
  done
  note "  对齐件数 = $pairs 对（现算）· 另：README.en.md 只过 ②（理由见上）"
fi

# ── ④ 对账 ────────────────────────────────────────────────────────────────────
if has 4; then rule "④ 台账对账：$LEDGER_PY writeups/make_ledger.py"
  if [ -x "$LEDGER_PY" ]; then
    b="$(md5sum writeups/fig1_ladder.png writeups/fig2_exchange.png | md5sum | cut -c1-12)"
    "$LEDGER_PY" writeups/make_ledger.py 2>&1 | grep -v '^wrote ' | sed 's/^/  /'
    rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨对账退出码 $rc"; }
    a="$(md5sum writeups/fig1_ladder.png writeups/fig2_exchange.png | md5sum | cut -c1-12)"
    # 图是产物 ⇒ 重画若产生字节差就**回滚**，闸门不许把工作树弄脏（复现同输入 ⇒ 应当逐字节相同）
    if [ "$b" != "$a" ]; then
      git checkout -- writeups/fig1_ladder.png writeups/fig2_exchange.png
      fail=1; note "  🚨两张图重画后字节变了（$b -> $a）⇒ 已回滚，但这条判失败：同输入必须逐字节相同"
    else
      note "  → 两张图重画后字节不变（$b）⇒ 工作树未被本闸门弄脏"
    fi
  else
    fail=1; note "  🚨拿不到 $LEDGER_PY（要 pillow）⇒ 本闸门判失败，不静默跳过；换解释器： LEDGER_PY=<python> bash tools/run_gates.sh 4"
  fi
fi

# ── ⑤ 口径 ────────────────────────────────────────────────────────────────────
if has 5; then rule "⑤ 口径闸门：$PY tools/gv_claim_check.py（红线 + 负结果 scope）"
  "$PY" tools/gv_claim_check.py 2>&1 | sed 's/^/  /'   # 不隐藏任何行（扫描集清单本身就是要给外人看的）
  rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨口径闸门退出码 $rc"; } || note "  → 退出码 0"
fi

# ── ⑥ 计数（只报不判 ⇒ 正文里任何写死这些数的地方都以本行为准）────────────────
if has 6; then rule "⑥ 计数（只报不判）"
  note "  受版本控制文件数 = $(git ls-files | wc -l)（本行现算 ⇒ 正文不许抄死）"
  note "  commit 条数      = $(git rev-list --count HEAD)（同上）"
  note "  归档             = $(ls results/*.txt 2>/dev/null | wc -l) 张 .txt + $(ls results/dt_r5_dumps/*.json 2>/dev/null | wc -l) 份 r5 dump"
  dirty="$(git status --porcelain | wc -l)"
  note "  工作树未提交改动 = $dirty 行（提交前非 0 是正常的，提交后应为 0）"
fi

rule "总退出码"
[ "$fail" -eq 0 ] && { echo "  ✅ 六道闸门全绿（①结构 ②溯源 ③对齐 ④对账 ⑤口径 ⑥计数）⇒ 本仓库的绿灯可对外复算"; exit 0; }
echo "  🚨有闸门不绿 ⇒ 不许 commit / 不许外发"; exit 1
