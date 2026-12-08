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
#   ④ 对账   writeups/make_ledger.py  SWAP/前沿/双峰逐格对回 `results/`、LADDER 逐格对回 `OPTLOG §1`
#          （它只核这四个数据结构）+ 画布注记一律由已核数据**现算** + 存盘前逐数回查语料，
#          任一对不上或注记里出现语料查无的数 ⇒ 脚本自己 `SystemExit` 拒绝出图
#   ⑤ 口径   tools/gv_claim_check.py  红线（不许出现「动态放置有效」的肯定句）+ 负结果 scope
#          └ ⭐第五十五刀「走法甲」起本闸门含两段：C 段 = 上面这条 · D 段 = tools/gv_scope_check.py（跨件口径对账）
#          └ ⭐第九十六刀起 D 段含一条附项 = 抄死的 git 短码可达性，扫描集把 **commit 消息**也算进去
#            （第九十五刀 tip 被 --amend 改写成不可达短码，文件面五道门一条都没问，消息面此前零机检）
#          └ ⭐第一百一十四刀起本闸门再加一段 = E 段 tools/gv_decline_check.py（表 3 印面可复算性对账，**只报不判**）
#            （它抓：表 3 印面是 4 位小数、自检行里的序列/逆序对数/判定是程序内部 6 位算的 ⇒ 外人照印面复算可能得出相反判定）
#          └ ⭐第一百一十五刀 = 上面那句「只报不判」由用户裁决升成**判据**，形态 = 棘轮 + 在册豁免（册在 gv_decline_check.py 的 EXEMPTIONS）
#            ⇒ 现算入集与在册册逐条全等才绿：多一条判红、少一条判红、身份字段不符判红；条数一律由脚本现算，本文件文案一个数都不抄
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
# 🚨第四十二刀守卫（只收紧不放宽）：编号只认 1~6。实测 `bash tools/run_gates.sh 48`（把刀号误当参数）
#   ⇒ 旧版一个闸门都不跑却 exit 0，聚合行印「本次只跑了」（后面是空的）⇒ 这种 rc=0 会被误读成「六道绿」
for w in "${WANT[@]}"; do case "$w" in 1|2|3|4|5|6) ;; *) echo "🚨未知闸门编号 '$w'（只认 1 2 3 4 5 6）⇒ 空跑不算绿" >&2; exit 2 ;; esac; done
# 🚨第四十二刀守卫二（只收紧）：闸门 ④ 会**改写工作树**（重画两张 PNG，不符还会 git checkout 回滚）⇒ 两个闸门并发、
#   或「闸门与 commit / --amend 并发」会竞态出一条**与内容无关的红**（实测：同一 HEAD `7f00849` 上一轮红、随后连跑两次全绿
#   且图字节 = HEAD）。故整轮跑之前先抢一把非阻塞锁，抢不到 ⇒ exit 3，不与在跑的那次互踩。锁文件放 .git/ 内 ⇒ 不被跟踪。
LOCK="${GATES_LOCK:-$G/.git/gates.lock}"
if command -v flock >/dev/null 2>&1; then
  exec 9>"$LOCK" || { echo "🚨打不开锁文件 $LOCK" >&2; exit 3; }
  flock -n 9 || { echo "🚨已有一个 run_gates.sh 在跑（锁 $LOCK）⇒ 并发会让 ④ 竞态出假红，本次不跑" >&2; exit 3; }
else
  echo "ℹ 本机无 flock ⇒ 并发守卫不生效（有意不静默：④ 改写工作树，并发会出假红）" >&2
fi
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
  # 🚨第四十一刀：`git ls-files` 默认把非 ASCII 路径转义成带引号的一行 ⇒ 尾锚 `_en\.md$` 会**静默漏件**
  #   （同形缺陷第四次：那次是打印给人抄的判据）。今天七个 EN 件名全 ASCII ⇒ 加与不加**都回 7 件**（无行为差），
  #   但将来新增一个中文名 EN 件就会脱检 ⇒ 两道都换成显式 core.quotePath=false（与第 ⑥ 段一致）
  mapfile -t EN < <(git -c core.quotePath=false ls-files | grep -E '_en\.md$|README\.en\.md$')
  note "  EN 件 = ${#EN[@]} 件：${EN[*]}"
  "$PY" tools/gv_num_trace.py "${EN[@]}" | sed 's/^/  /'
  rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨溯源闸门退出码 $rc"; } || note "  → 退出码 0"
fi

# ── ③ 对齐 ────────────────────────────────────────────────────────────────────
if has 3; then rule "③ 中英对齐闸门：$PY tools/gv_align_check.py（配对关系现算，不写死）"
  # 配对判据：EN 件去掉 `_en` 之后那个中文正本在库内 ⇒ 才算一对。
  # 🚨`README.en.md` 因此**不参与对齐**：它是 `README.md` 的**改写件**（首屏重写、术语对照表只存在于英文面），
  #    不是逐段对译件 ⇒ 它只过 ② 溯源。对译件必须过本闸门，改写件不必 ⇒ 这条区分是有意为之，不是漏配。
  pairs=0; ens=0
  for en in $(git -c core.quotePath=false ls-files | grep -E '_en\.md$'); do
    ens=$((ens+1)); zh="${en%_en.md}.md"
    if ! git ls-files --error-unmatch "$zh" >/dev/null 2>&1; then
      # 🚨第三十九刀修的假绿：旧版这里 continue ⇒ 把中文正本 git mv 走，该 EN 件就**静默脱离对译断言**
      fail=1; note "  🚨$en 在库内但它的中文正本 $zh 不在 ⇒ 这件 EN 交付物脱离了 1:1 对译断言（配对数下限断言）"
      continue
    fi
    pairs=$((pairs+1)); note "  ### $zh  <->  $en"
    "$PY" tools/gv_align_check.py "$zh" "$en" 2>&1 | sed 's/^/  /'
    rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "    🚨该对退出码 $rc"; }
  done
  note "  对齐件数 = $pairs 对 / EN 件（不含 README.en.md）= $ens 件（两个数必须相等 ⇒ 下限断据；现算）"
  [ "$pairs" -eq "$ens" ] || { fail=1; note "  🚨$pairs != $ens ⇒ 有 EN 交付物没被对译断言覆盖"; }
fi

# ── ④ 对账 ────────────────────────────────────────────────────────────────────
if has 4; then rule "④ 台账对账：$LEDGER_PY writeups/make_ledger.py"
  if [ -x "$LEDGER_PY" ]; then
    # 🚨第三十九刀修的假绿（两处）：
    #   a) 旧版基线 = **工作树重画前**的字节 ⇒ 只要把「改了注记的脚本 + 跟着变的图」一起提交，前后就自洽 ⇒ ④ 绿
    #      （凭据：/tmp/vc3 = committed mutant，合并哈希 8991b04d5307，④ 照绿）；
    #   b) 于是「字节不变」这条读数的**绿/红取决于工作树脏不脏** ⇒ 同一份发布内容在脏树里绿、在干净树里红。
    #   现在基线换成 **HEAD 里的 blob**（= 对外发布的那两件产物）⇒ 判据与本机工作树状态**无关**，
    #   红 = 发布件与「由库内脚本 + 库内归档重画出来的产物」不一致（陈旧 / 手改 / 注记没核）。
    hb="$( { git show HEAD:writeups/fig1_ladder.png; git show HEAD:writeups/fig2_exchange.png; } | md5sum | cut -c1-12)"
    "$LEDGER_PY" writeups/make_ledger.py 2>&1 | grep -v '^wrote ' | sed 's/^/  /'
    rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨对账退出码 $rc"; }
    a="$( { cat writeups/fig1_ladder.png; cat writeups/fig2_exchange.png; } | md5sum | cut -c1-12)"
    if [ "$hb" != "$a" ]; then
      git checkout -- writeups/fig1_ladder.png writeups/fig2_exchange.png
      fail=1; note "  🚨重画产物与 HEAD 里的发布件字节不符（HEAD $hb -> 重画 $a）⇒ 已回滚，但这条判失败"
      note "    两种成因都要查：① 库内脚本/归档改了而发布件没跟着提交（陈旧）② 发布件被手改过。修法 = 把重画件提交上去"
      note "    🚨第三种成因（第四十三刀登记，§5.2z18）= 产物字节由**环境**决定：LC_CTYPE 参与 raqm→HarfBuzz 的语言条件化字距，"
      note "      同一份脚本在 zh_CN.UTF-8 与非 CJK locale 下画出两族字节（库里已钉死 LC_CTYPE ⇒ 本闸门不再随环境变）。红时现场一并印出："
      note "      LC_CTYPE=${LC_CTYPE:-未设} LC_ALL=${LC_ALL:-未设} LANG=${LANG:-未设} LEDGER_PY=$("$LEDGER_PY" -V 2>&1 | head -1) PIL=$(LC_ALL=C "$LEDGER_PY" -c 'import PIL;print(PIL.__version__)' 2>/dev/null)"
    else
      note "  → 重画产物 = HEAD 里的发布件（$hb）⇒ 图不是陈的，且本闸门没把工作树弄脏"
    fi
  else
    fail=1; note "  🚨拿不到 $LEDGER_PY（要 pillow）⇒ 本闸门判失败，不静默跳过；换解释器： LEDGER_PY=<python> bash tools/run_gates.sh 4"
  fi
fi

# ── ⑤ 口径 ────────────────────────────────────────────────────────────────────
if has 5; then rule "⑤ 口径闸门：$PY tools/gv_claim_check.py（红线 + 负结果 scope）"
  "$PY" tools/gv_claim_check.py 2>&1 | sed 's/^/  /'   # 不隐藏任何行（扫描集清单本身就是要给外人看的）
  rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨口径闸门退出码 $rc"; } || note "  → 退出码 0"
  # ⭐D 段（第五十五刀「走法甲」）= 跨件口径对账。它抓的虫是第 45→54 刀那笔「首屏挂着五棵/五次、
  #   writeups 早已是六棵/六次」漂了三刀无人见：② 只盯「比较词 + 带单位数」的短码配对、③ 只比同名中英件、
  #   ⑤C 段只现算 `results/` 张数 ⇒ 三处都放过「跨件中文数词主张」的口径漂。
  # 🚨为什么挂在 ⑤ 下面而不是加第七道门：门数一改 ⇒ 受版本控制件里的 27 处「六道闸门全绿」文案（🚨第九十六刀现算：这条写死的计数本身也漂了 —— `git -c core.quotePath=false grep -o 六道闸门全绿 | wc -l` 回 78、分布在 5 件；旧字不删，只在此照登更正 ⇒ 写死的计数连闸门自己的注释都不放过）、
  #   历史凭据的同形性、以及用户关刀命令里的 `^=== [①②③④⑤⑥]` 与绿字全都要动 = 撞「旧字一句不删」。
  #   挂在 ⑤ 下 ⇒ 门数、对外文案、关刀命令一字不动，收益相同。（与上面「故意不含第七道 = 隐私扫描」是两回事）
  note "  ⭐本闸门现含两段：C 段 = gv_claim_check.py（红线 + 负结果 scope）· D 段 = gv_scope_check.py（跨件口径对账）
        · 第九十六刀起 D 段含一条附项 = 抄死的 git 短码可达性（扫描集含 HEAD 与未 push 的 commit 消息）
        · 🚨第一百一十四刀起本闸门**现含三段** ⇒ 上面那句「现含两段」是第五十五刀的旧读数，照登不删；
          现三段 = C 段（红线 + scope）· D 段（跨件口径对账）· **E 段 = gv_decline_check.py（表 3 印面可复算性对账，只报不判）**
        · E 段为什么也不加第七道门、且只报不判：库内已实测有「照印面 4 位复算会把自检行的『否』复算成『是』」的格，
          而归档件印面不许追改 ⇒ 升成判据是一条永远修不掉的红灯；先只报不判、把数登进台账，升不升由用户裁决
        · ⭐第一百一十五刀 = 上面那句「升不升由用户裁决」已由用户裁决为**升**，形态取棘轮 + 在册豁免 ⇒ 上面那句「只报不判」与下面那条旧接线照登不删：
          现算入集的「印面复算不出印面」读数行必须与在册册**逐条全等**（多一条判红、少一条判红、身份字段不符判红）
          ⇒ 存量归档件一字不改、增量一枚都不许无声通过；册条目数另有一层写死基线专防偷偷加条目；本闸门从这里开始会把 E 段计入 fail"
  "$PY" tools/gv_scope_check.py 2>&1 | sed 's/^/  /'
  rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨⑤ 的 D 段（跨件口径对账）退出码 $rc"; } || note "  → D 段退出码 0"
  # ⭐E 段（第一百一十四刀）= 表 3 印面可复算性对账 —— 放在 D 段之后
  # 🚨第一百一十四刀旧接线（只报不判、不参与 fail）照登不删：
  #   rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && note "  🚨⑤ 的 E 段（表 3 印面可复算性）退出码 $rc ⇒ **只报不判 ⇒ 不改 fail**" || note "  → E 段退出码 0（只报不判，不参与总退出码）"
  "$PY" tools/gv_decline_check.py 2>&1 | sed 's/^/  /'
  # ⭐第一百一十五刀（用户裁决 = 升成判据，棘轮 + 在册豁免）⇒ E 段从本刀起参与 fail
  rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨⑤ 的 E 段（表 3 印面可复算性）退出码 $rc ⇒ 现算入集与在册豁免册不逐条全等 ⇒ 判红：不许 commit / 不许 push"; } || note "  → E 段退出码 0（在册豁免册逐条命中 ⇒ 判据绿）"
  # ⭐E 段附（第一百二十八刀 · 上一刀候选①）= 上面那条 E 段判据**自己的**在册回归 —— 同族缺陷第八次的直接出口：
  #   那 8 条红路原先是 /tmp 下的一次性脚本，跑完即弃 ⇒ 「验机制」这件事本身不进任何回归、下次改册无人能重跑。
  #   现搬进 tools/gv_decline_check.py 的 --self-red，进版本控制 + 进本闸门 fail（🚨不许从 fail 里摘出去：
  #   这条红了 = 在册豁免册的判定机制自己坏了，比单条读数红更该拦）。仍挂在 ⑤ 下不加第七道门（理由同上）。
  note "  ⭐第一百二十八刀起本闸门 E 段另含一条「--self-red」= 在册红路一条命令重跑 + 正对照
        · 它机检的是**判据字面本身**，不是又一个读数：尺子甲【专属串】每条红路的点名串必须在**其余各条**输出里 0 次出现
          ⇒ 裸「🚨」「对不上」这类通用字面进不了在册断言（第八次第三口 = 断言比判决树更严、被正常绿面命中）
        · 尺子乙【patch 生效自检】patch 完在**子进程里**现算 effect，为假取退出码 **9**
          ⇒ 与 1 判据红 / 2 操作错误三件事分开（第八次第二口 = patch 打在多一个 S 的孤儿名上、拿 rc=0 冒充「机制不成立」）
        · 正对照 = 一字未 patch 必须 rc=0 ⇒ 证明红全在 patch 里，在册册与归档件一个字节都没被改"
  "$PY" tools/gv_decline_check.py --self-red 2>&1 | sed 's/^/  /'
  rc=${PIPESTATUS[0]}; [ "$rc" -ne 0 ] && { fail=1; note "  🚨⑤ 的 E 段红路在册回归退出码 $rc ⇒ 在册判据机制自己坏了 ⇒ 判红：不许 commit / 不许 push"; } || note "  → E 段红路在册回归退出码 0（在册红路 + 正对照全过 ⇒ 判据绿）"
fi

# ── ⑥ 计数（只报不判 ⇒ 正文里任何写死这些数的地方都以本行为准）────────────────
if has 6; then rule "⑥ 计数（只报不判）"
  note "  受版本控制文件数 = $(git ls-files | wc -l)（本行现算 ⇒ 正文不许抄死）"
  note "  commit 条数      = $(git rev-list --count HEAD)（同上）"
  # 🚨第三十九刀修的同闸门双口径：旧版这里用 `ls results/*.txt`（工作树列举），而上面「受版本控制文件数」用
  #   `git ls-files` ⇒ 把一张判决表从版本控制里摘掉，这条读数照旧报原数。现在两条都用 git ls-files（口径一致）
  note "  归档             = $(git -c core.quotePath=false ls-files results | grep -c '\.txt$') 张 .txt + $(git -c core.quotePath=false ls-files results | grep -c '\.json$') 份 dump（口径 = 受版本控制，与上面两行一致）"
  # ⭐第一百三十四刀（候选②前半 · 用户点头）= 把「我自己看不见的那部分」交给门 ⑥ 自己说出口。
  #   旧版这里只有一个总数（旧字照登不删）：
  #     note "  工作树未提交改动 = $dirty 行（提交前非 0 是正常的，提交后应为 0）"
  #   ⇒ 同一行总数里「改了三个库内件」与「多出三张没入库的判决表」长得一模一样，而后者正是门 ⑤ 的 E 段
  #     **一个字都没读过**的那批件（它的扫描集口径 = git ls-files；第一百二十三刀整刀把它当「读了全部」跑了一轮空转绿）
  #   🚨本闸门仍是只报不判：门标题一字未动、不判红、门数仍是六道（用户关刀命令靠 `^=== [①②③④⑤⑥]` 与那句绿字）
  mapfile -t ST < <(git status --porcelain)   # ⭐一次快照算三个数 ⇒ 不许跑两次 status（两次之间别人写盘会让守恒式假红）
  dirty=${#ST[@]}
  modn=0; newn=0
  for l in "${ST[@]}"; do case "$l" in '?? '*) newn=$((newn+1)) ;; *) modn=$((modn+1)) ;; esac; done
  # ⭐P9 机检实测（第一百三十四刀 · 克隆树工装跑出，非推测）：`git add` 过的新件在 porcelain 里是 `A ` 不是 `?? `
  #   ⇒ 它落在「已入库」这一侧**是对的**（门 ⑤ 扫描集 = git ls-files 读索引 ⇒ 已 add 的新件不是盲区）
  #   但措辞不许说成「被改」⇒ 桶名取「已入库件有改动」并写明含待提交新件，桶的划分一字未动
  note "  工作树未提交改动 = $dirty 行 = 已入库件有改动 $modn 行（含已 add 待提交的新件）+ 未跟踪新件 $newn 行（成因拆开报，总数与旧行同口径；提交前非 0 正常，提交后应为 0）"
  # ⭐点名只点名不判红：results/ 下「工作树有但没入库」的判决表 = 门 ⑤ E 段的扫描集盲区（-uall ⇒ 未跟踪目录也要摊开到件）
  mapfile -t STRAY < <(git -c core.quotePath=false status --porcelain -uall -- results | sed -n 's/^?? //p' | grep '\.txt$')
  note "  ⭐results/ 下「工作树有但未受版本控制」的 .txt = ${#STRAY[@]} 张（0 也照印 ⇒ 「没这条读数」与「读数是 0」不能混）"
  for f in "${STRAY[@]}"; do note "    · $f"; done
  if [ ${#STRAY[@]} -gt 0 ]; then
    note "    ⇒ 门 ⑤ 的 E 段本轮**没读过它们一个字**（扫描集口径 = git ls-files）⇒ 要让它验到 = 先 git add 或走 tools/gv_decline_check.py --extra 逐件并进"
  fi
fi

rule "总退出码"
NAME=(1:"①结构" 2:"②溯源" 3:"③对齐" 4:"④对账" 5:"⑤口径" 6:"⑥计数")
RAN=""
for w in "${WANT[@]}"; do for kv in "${NAME[@]}"; do [ "${kv%%:*}" = "$w" ] && RAN="$RAN ${kv#*:}"; done; done
ALL="1 ①结构 2 ②溯源 3 ③对齐 4 ④对账 5 ⑤口径 6 ⑥计数"
if [ "$fail" -eq 0 ]; then
  if [ "${#WANT[@]}" -eq 6 ]; then
    echo "  ✅ 六道闸门全绿（$RAN）⇒ 本仓库的绿灯可对外复算"; exit 0
  fi
  # 🚨第三十九刀修的假绿：旧版**无条件**印「六道闸门全绿」，即使只传了一个参数 ⇒ 跑子集被替你吹成六道
  echo "  ✅ 本次**只跑了** $RAN —— 其余闸门本轮**未验证**（$ALL 才是全绿）⇒ 本行不构成「全绿」声明"; exit 0
fi
echo "  🚨有闸门不绿（本次跑的：$RAN）⇒ 不许 commit / 不许外发"; exit 1
