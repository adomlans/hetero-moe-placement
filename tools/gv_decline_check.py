#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""⑤ 口径闸门的 **E 段 = 表 3 印面可复算性对账**（第一百一十四刀，**只报不判**）。

它抓的虫：判决表 `表 3` 的每一行同时印在两处 ——
  · **印面**：表 3 的「单价序 delta 均值」列，第 114 刀时是 **4 位**小数（`%.4f`）；⭐第 121 刀出口 A 后新增件是 **6 位** ⇒ 本段一律按各件**自家**位宽，不认常量；
  · **自检行**：紧跟着的「阶梯自检（目标 A/B）」与「阶梯自检补充（目标 A/B）」两行，
    里面那条 `按 rho 升序的序列`、`逆序对数`、`单调不降 = 是/否`、`首尾差` 全由**程序内部的 6 位**值算出。
⇒ 外人手里只有 4 位印面 ⇒ 他按印面逐格复算出来的逆序对数/判定，**可能与自检行印的不是一回事**
   （4 位下两档变相等 ⇒ 逆序对消失 ⇒ 逆序数只会 ≤ 印面，最坏能把「否」复算成「是」）。
这正是本项目反复复发的同一族缺陷：**打印面精度低于判据内部精度** ⇒ 主张不可由印面复算
（第七十刀 gap 放大、第九十二刀写死跨件字面、② 溯源的同形缺陷，同一类）。

口径（v1）：
  · 只读 `results/` 里受版本控制的 `.txt`（清单走 `git ls-files -z`，与 ①②③⑥ 同一口径）；
  · 表 3 必须先 `split('### 表 3-附')` 截断 ⇒ 附表行首同样形如 `| A(`，不截断会串台；
  · 复算只用印面**自家那一位宽**（第一百一十四刀写的是 4 位）：`|delta| < 5e-5` 的档印面本就是全零面值
    ⇒ 不再二次归零；该位宽下**相等不算逆序**（严格 `>`），因为印面没有更多信息可用；
  · 剔档（补充行）= 去掉 `rho = 1` 那一档，与印面那句话同一口径；
  · 对账三件事：逆序对数是否逐字同、单调不降判定是否同、首尾差绝对偏差（自检行面值 vs 表 3 列按印面位宽复算）。
⭐**新增（第一百二十一道 · 用户裁决 = 先 A 后 B）**：出口 A 落地 = `pricing_gap.py` 的表 3 与表 3-附
  全部 delta 列印面从 4 位提到 **6 位**（= 自检行早就在用的那一位宽 ⇒ 一件之内不再有两套精度）。
  由此归档库分两代：4 位存量（第 121 刀以前归档的全部件，押数与印面**一律不追改**）/ 6 位增量（此后新跑）。
  🚨代价照登：同点位复跑**不再能印出与归档件逐字相同的押面** ⇒ 「同押数复跑」那类凭据只对同代点位成立。
  本段的谓词（`float(单元格)` + 严格 `>` + 不二次归零 + 同一条容差）一行未动 ⇒ A 不是把灯拧宽，是**把
  印面提到判据自己的位宽**，让「外人照印面复算不出」这一整类此后无法产生；存量 4 枚仍按 B 入册。

🚨**只报不判**：本脚本**恒 `exit 0`**，不新增判据、不改绿基线、门数仍是六道。
  为什么不升成判据：库里已实测有「4 位印面复算不出印面那条旗」的格 ⇒ 一旦升成判据，
  已归档件当场全红，而归档件印面**不许追改**（协议 §硬约束）⇒ 那是一条永远修不掉的红灯。
  先只报不判、把数登进台账，是否升成判据由用户裁决。

⭐**更正（第一百一十五刀 · 用户在场裁决 = 升）**：上面那四行是第一百一十四刀的旧口径，照登不删。
  本脚本自第一百一十五刀起**不再恒 `exit 0`** —— 它升成了判据，形态 = **棘轮 + 在册豁免**：
  判据对象 = 「外人照表 3 印面 4 位复算会得到不同读数」的读数行全集；判据内容 = 现算集合必须与
  下面 `EXEMPTIONS` 那张在册册**逐条全等**（不多、不少、身份字段逐字同），不等即 `exit 1`。
  为什么这个形态修得掉而直判修不掉：直判要求归档件改印面（归档件不许追改 ⇒ 永远红）；
  棘轮只要求「已实测的那几枚进册 + 新出现的任何一枚都不许无声通过」⇒ 存量不追改、增量必现形。
  册内条目数另由 `EXEMPTION_BASELINE` 钉一层：往里偷偷塞一条 ⇒ 现算追不上 ⇒ 判红 ⇒ 放宽只能改这里并过台账。
  门数仍是六道（仍挂 ⑤ 下面作 E 段 ⇒ 对外文案、关刀命令、绿字一字不动）；本刀只改 ⑤ 的 fail 判定。
⭐**更正（第一百一十六刀 · 上一刀候选②落地）**：判红时的**处置流程**从本刀起有明文 —— 完整半页 SOP 在
  台账第 5.2z88 节，本脚本红灯分支当场印出那七步的摘要（只在 `rc != 0` 时打印 ⇒ **绿路输出逐字节不变**）。
  为什么要有它：棘轮只让「无声通过」变贵，挡不住「有声灭灯」—— 删在册条目、把复算口径改宽、把 E 段接线
  摘出 fail 三样都能让 ⑤ 变绿而判据失效 ⇒ 流程不写下来，第一次真红的实际处置就会是最省力那条错路。
⭐**新增（第一百二十刀 · 上一刀候选③落地）**：E 段再加**己套 = 三批点名点位对照**（**只报不判** ⇒ 不改退出码、门数仍是六道）。
  它回答的是此前一向没人问的一件事：甲（逐行 4 位复算不符）/ 丁（表 3-附 翻旗格）/ 戊（归零面值落在非平凡档）三批
  各自点名的那些格，是不是**同一枚点位**被三套口径各自数出来的（= 有没有共同成因）。做法 = 四级点位键
  （件 → 件+侧 → 件+侧+rho → 物理点位 (E, phi, 侧, rho)）逐级收紧求两两交集与三者交集；E/phi/n 取自件自己的
  「考核位口径」行（不拿文件名兜底）；三批点位与三家自家分子另有一条逐项相等自检，防己套多数或漏数。
  为什么放在 E 段而不另立第七道：它不新增判据也不给判据供料，只是把已有三套的点名单拉平对照 ⇒ 另立门会把
  「一件描述性的事」伪装成「一条通过/不通过」，那正是本项目反复写死的边界。
⭐**新增（第一百二十三刀 · 上一刀候选④）**：扫描集**多一条显式并入的路** = `--extra PATH`（可重复）——
  归档边界 = commit，所以「入库之前」按定义就是「不在 `git ls-files` 里」⇒ 上一刀把「E 段读工作树」当成事实、
  跑了一轮**空转绿**（打印面第一行一直印着「扫描集口径 = 受版本控制（git ls-files）」，它从来没错过，错的是我的转述）。
  要真验「先验后落」只有一条路：把那件工作树文件**显式并进来**。默认（不给 `--extra`）扫描集与全部输出
  **逐字节不变**（凭 md5 对账），并进来的那批在打印面当场点名并写明「不是归档件 ⇒ 只作入库前预验」；
  同一物理文件已在清单里 ⇒ 按解析后绝对路径去重并现形（数两遍会把五套分母当场吹大）；
  文件读不到 / 参数拼错 ⇒ `exit 2`（操作错误），与 `exit 1`（判据红）分成两个数，不许拿判据的面子遮操作的漏。
⭐**同刀第二件**：表 3 逐格对账搬进脚本 = `--pair 新件 旧件`，配对键 = `(目标, rho)` 而不是行序，
  门槛由**旧件自家** `face_width()` 现算 = `0.5 × 10^-位宽 + 1e-12`。上一刀那版把 `5e-5` 写死在比较式里：
  旧件是 `4` 位时恰好等价、旧件换成 `6` 位就自动放宽一百倍（同点位真换了实例照样放过）
  ⇒ 与第九十二刀「写死跨件字面」同一族缺陷，本刀修因不修判。
⭐**新增（第一百二十四刀 · 上一刀候选①）**：扫描集退化时的**两道闸**，都落在读数之前：
  ① **口径降级点名** —— 扫描集来源一旦不是「受版本控制（git ls-files）」，打印面当场点名来源与降级原因。上一刀那版
    只在口径句里换了措辞，且「git 明明可用而受控清单为空」那一支还 `raise` 进兜底、谎称「git 不可用」；
  ② **空扫描集硬失败** —— 并入 `--extra` **之前**的清单为空即 `exit 2`，一条读数都不印。
  为什么要这两道：现算复现过（`/tmp/k124/base_outside.txt`）—— 工具被挪出仓库根跑 ⇒ 件数 `0` ⇒ 甲乙丙丁戊五套分母
  静默归零 ⇒ 打印面上会出现一张「全 `0`、看着像全过」的面，最后靠一处 `%.1e` 崩掉才拿到非零码；而那个码是 `1`
  = 判据红所用的码 ⇒ 崩掉还额外冒充了一次判据红（这条属第三个机制，本刀不修，只在台账照登）。
⭐**新增（第一百二十五刀 · 上一刀候选①+②并一刀 · 同文件同处）**：把上面那句「本刀不修」真修掉，并把第三个码
  `2` 的口径从三类扩到五类 —— ① 参数拼错 ② `--extra` 指的文件读不到（以上第一百二十三刀在册）③ 扫描集为空
  （第一百二十四刀在册）④ **口径降级**（本刀：上一刀只点名不改码 ⇒ 现算真值 `rc=0` = 绿，一张与默认路只差 `2` 行
  措辞的面在自动化手里就是「判据全过」⇒ 升为「点名 + 拒绝出读数 + `exit 2`」；裁决在册 = 用户点头，理由是
  `rc` 是自动化唯一消费的东西、口径行没人逐行读）⑤ **甲分母 = 0 行**（本刀：守卫从「扫描集件数」搬到「甲分母」——
  扫描集里有件但一件都不带可解析自检行时件数 != `0` 不响上一刀那道闸，五套分母照样归零、全 `0` 面照印，
  最后崩在丙那行 `%.1e` 拿到的还是 `1`）⇒ 丙那行补 `None` 兜底（与戊-5 的 `w_min_nz` 同一写法），并把整个读数过程
  套进一层兜底 `main()`：未预期异常 ⇒ traceback 照进 stderr（诊断不许因为换码而丢）+ stdout 点名 + 取 `2`。
  ⭐三个码从此不许混用：`0` = 判据全绿 · `1` = **只**留给 E 段判据红 · `2` = 操作错误 / 来源降级 / 分母为 `0` / 内部崩。
⭐**新增（第一百二十七刀 · 上一刀候选①由用户裁决 = 「分」）**：在册豁免册从**一本混装**改成**两册 + 归属由谓词现算**。
  成因 = 第一百二十一道出口 B 那次登记时 `why` 是**照抄**上面那两条的，抄进来那句「降幅小于归零阈 ⇒ 印面上没有
  存在形式」对附26 那枚**是错数**：它降幅 6.7e-05、归零阈 5e-5、比值 1.34 大于 1 ⇒ 它在印面上**确有**存在形式
  （6 位可分辨），真实理由只剩「归档件不许追改」这一条协议硬约束。两种理由混在一册 ⇒ 下一次登记继续照抄那条错数
  ⇒ 分册 + **归属不许手写**：降幅 < `half_unit(该件自家印面位宽)` ⇒ **硬理由册**（这枚回头在印面上没有存在形式，
  修无可修）· 降幅 >= 同一个 `half_unit(...)` ⇒ **弱理由册**（印面上确有存在形式 ⇒ 豁免只剩协议那条，开一版新印面
  就能抵销它）。降幅从册内 `decline` 字面现解、位宽从该件表 3 印面现算 ⇒ 串册 `exit 1`、无法归类 `exit 1`（不许默认放过）。
  ⭐上面那句「下面 `EXEMPTIONS` 那张在册册」（第一百一十五刀的更正块里，照登不删）自本刀起**名字过期**：扁平的
    `EXEMPTIONS` 不存在了（不留第二真源），内容在 `EXEMPTIONS_HARD` / `EXEMPTIONS_WEAK` 两册，取用只走 `book_entries()`
    —— 它在**调用时**拼接而不是导入时快照 ⇒ 测试能换掉其中一册来验「串册必红」这个机制本身，而不是验一句散文。
  同刀第二件：`0.5 × 10^-位宽 + 1e-12` 这把尺子原来只在 `do_pair` 里裸写一处，本刀归属要用第二次 ⇒ 收拢成 `half_unit()`
    一处（与第一百二十六刀收拢 `is_trivial_rho()` 同一族做法）⇒ `--pair` 输出**逐字节不变**就是这一件的凭据。
"""
import ast
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROW_RE = re.compile(r"^\|\s*[AB]\(")
SEQ_RE = re.compile(r"按 rho 升序的序列 = (.+?) ⇒")
INV_RE = re.compile(r"逆序对数 (\d+) / 共 (\d+) 对")
FLAG_RE = re.compile(r"单调不降 = ([是否])")
DIFF_RE = re.compile(r"首尾差 = ([+\-][0-9.]+)")
DECLINE_PAIR_RE = re.compile(r"印面\s*([0-9.]+)→([0-9.]+)")   # 第一百二十七刀：册内降沿字面 -> （前档, 后档）
YASHU_RE = re.compile(r"押数，现算）= ([0-9a-f]{32})")
FU_TITLE = "### 表 3-附"
FU_COLS = ("比值", "热度", "下标")
FACE6 = 6                             # 自检行序列印面的小数位（与 pricing_gap.py 的 seq_faces 同一口径）
PRIMARY_SRC = "受版本控制（git ls-files）"   # 第一百二十四刀：口径降级的对照基准 = 第一百一十四刀以来的原句，一字未动
ZERO_FACE = "0." + "0" * FACE6        # 印面归零面值：nz 归零窗与 6 位取整都会印成它 ⇒ 光看印面分不开
FACE6_ULP = 10.0 ** -FACE6            # 印面末位单位 ⇒ 两个非零面值之差必是它的整数倍，取整坍缩阈 = 半个单位
# ⭐第一百二十六刀（候选②）：「平凡档」谓词此前裸写在三处（甲挑剔档 / 归零面值分堆 / 戊取非平凡下标），各自 `!= 1.0`，
#   谁改谁红且互相看不见。丁的新口径要与甲的剔档**同一把尺子** ⇒ 收拢成下面一处（谓词全库只有一份）。
#   口径出处 = 归档件印面那句话：`rho = 1` ⇒ 专家同尺寸 ⇒ 预算按个数等价 ⇒ 单价序必然命中精确最优 ⇒ 它印 0 是应当的。
TRIVIAL_RHO = 1.0
# 己套（第一百二十刀候选③）：点位口径 (E, phi, n) 一律取自**件自己的**「考核位口径」行 ⇒ 不许拿文件名兜底冒充
KOU_RE = re.compile(r"lad_E=(\S+)\s+lad_phi=(\S+)\s+n=(\d+)")
# 第一百二十三刀 `--pair`：表 3 里参与逐格对账的 8 列（跳过 c[9] = 单价序=最优 占比那一列印成 `100%`，不是小数）
T3_IDX = (5, 6, 7, 8, 10, 11, 12, 13)
USAGE = (u"用法：tools/gv_decline_check.py [--extra PATH]... | --pair 新件 旧件\n"
         u"  （不给参数 = 默认口径，与第一百一十四刀以来的输出逐字节相同）\n"
         u"  --extra PATH  可重复 · 把一份工作树文件并进扫描集 = 入库前预验；不是归档件，读数不许当归档凭据\n"
         u"  --pair A B    表 3 逐格对账 · 门槛由 B（旧件）自家印面位宽现算 = 0.5 × 10^-位宽 + 1e-12\n"
         # 旧版这里打字写死「在册的 8 条红路」⇒ 加一条红路 USAGE 自己就变成错数（与第九十二刀那处
    #   「打字写死的跨件字面」同族 · 第一百三十一刀起改 %d 现算填，旧字面照登于此）
         u"  --self-red  红路在册回归：一条命令重跑在册的 %d 条红路 + 1 条正对照，并机检判据字面本身\n"
         u"  退出码：0 = 绿 · 1 = 判据红 · 2 = 操作错误（参数拼错 / 文件读不到 / 口径不唯一），2 与 1 不许混用")


def usage_text():
    """USAGE 里的在册条数 = `RED_ROADS` 现算 ⇒ 进册一条红路，用法面自己跟着变，不必回来改字。"""
    return USAGE % (sum(1 for r in RED_ROADS if r["id"] != u"G0"),)


# ── 在册豁免册（第一百一十五刀 · 用户裁决 = 把 E 段从「只报不判」升成判据）────────────────
# 口径（前四条 = 第一百一十五刀在册 · 第⑤条 = 第一百二十七刀在册 · 逐条可机检）：
#   ① 判据对象 = 「外人照表 3 印面（该件自家位宽，第 121 刀以前 = 4 位）复算，会得到与自检行不同的读数」的那一行 (件, 口径, 目标)
#      —— 逆序对数**或**单调不降判定任一不符即入集（不只收翻旗；库里现算 4 条入集、4 条恰好都翻旗）。
#   ② 判据 = 现算集合与这张册逐条全等：多一条判红、少一条判红、身份字段不符判红。
#      多（现算有 · 册内无）= 新归档件带进新的一枚「印面复算不出印面」⇒ 要么改印面精度（动 pricing_gap.py
#        的表 3 打印位宽 —— 第一百二十一道出口 A 已做 = 提到 6 位），要么由用户裁决往册里加一条并登记台账；判红时本脚本直接把可粘贴的册条目印出来。
#      少（册内有 · 现算无）= 归档件印面不许追改 ⇒ 在册格凭空消失只能是归档件被改/被删、或本脚本口径被改
#        ⇒ 这两种都必须现形，不许当成「变好了」。
#      身份不符 = 同一条 (件, 口径, 目标) 的印面逆序数 / 判定 / 首尾差变了 = 归档件被改的另一表现。
#   ③ 棘轮 = 下面 EXEMPTION_BASELINE 把册内条目数 / 件数 / 全档降沿枚数再钉一层，专防「偷偷往册里塞条目」。
#   ④ 首尾差偏差**不入判据**（只报）：4 位印面必带 5e-5 量级舍入残差 ⇒ 入判据则全库皆红、零信息量。
#   ⑤ ⭐第一百二十七刀（用户裁决 = 「分」）：**入册理由分册 + 归属由现算谓词判定，不许手写**。谓词 = 该条降沿幅度
#      落在 `half_unit(该件自家印面位宽)` 的哪一侧：`<` ⇒ 硬理由册（印面上无存在形式）· `>=` ⇒ 弱理由册（印面上确有
#      存在形式 ⇒ 豁免只剩「归档件不许追改」这条协议硬约束）。降幅现解自册内 `decline` 字面、位宽现算自该件表 3 印面
#      ⇒ 串册判红、无法归类判红（不许默认放过）。棘轮由一层变三层：两册各钉一层 + 总账钉一层，且「两册之和 = 总账」
#      本身也是判据 —— 只放一册的数会在合计行了，只在总账动手会在册级露。
# ⭐归属谓词与降幅解析各一把尺子，全库只此一份（`do_pair` 的门槛与在册归属共用 `half_unit`）。
def half_unit(w):
    """印面归零阈 = 最低位的一半（`+ 1e-12` 只喂浮点表示误差，第一百二十三刀在册）。
    ⭐第一百二十七刀：这把尺子原先只在 `do_pair` 里裸写一处，本刀在册归属要用第二次 ⇒ 收拢成一处。
      收拢是**纯搬尺子**：`--pair` 的输出逐字节不变（第一百二十七刀 Q7 凭 md5 验），本函数不改任何判据口径。"""
    return 0.5 * (10.0 ** -w) + 1e-12


def decline_span(decline):
    """从册内 `decline` 字面现解出（前一档面值, 后一档面值）；解不出返回 None ⇒ 交给「无法归类」判红，不猜。"""
    m = DECLINE_PAIR_RE.search(decline or u"")
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


# ── 两册（第一百二十七刀）：同一批条目按**入册理由**分开放，条目字面一个字节没改（Q2 用 AST 逐字节比）──
# 硬理由册：降沿幅度 < `half_unit(该件自家印面位宽)` ⇒ 这枚回头在印面上**没有任何存在形式**，修无可修。
EXEMPTIONS_HARD = [
    dict(file="2026-12-05_P2-⑪附7_rho阶梯_E16phi035第三考核位_pricing_gap_ladder7.txt", kind="全档", side="B", inv_p=1, tot_p=36, inv_r=0,
         flag_p="否", flag_r="是", diff_p=0.008227,
         decline="rho 6→8 印面 0.002714→0.002677 印面 4 位同为 0.0027",
         why="降沿幅度小于印面自己那条归零阈值 ⇒ 这枚回头在印面上没有任何存在形式；第一百一十四刀普查发现"),
    dict(file="2026-12-05_P2-⑪附7_rho阶梯_E16phi035第三考核位_pricing_gap_ladder7.txt", kind="剔档", side="B", inv_p=1, tot_p=28, inv_r=0,
         flag_p="否", flag_r="是", diff_p=0.007835, decline="",
         why="与同件全档那条同一枚虫（剔档 = 去 rho=1 后的子集）；剔档行不做档对普查 ⇒ decline 留空"),
    dict(file="2026-12-05_P2-⑪附10_rho阶梯_E20phi035难度轴第四点_pricing_gap_ladder10.txt", kind="全档", side="B", inv_p=1, tot_p=36, inv_r=0,
         flag_p="否", flag_r="是", diff_p=0.007331,
         decline="rho 3→4 印面 0.001636→0.001599 印面 4 位同为 0.0016",
         why="同上：降幅小于印面归零阈值 ⇒ 印面无存在形式；第一百一十四刀普查发现"),
    dict(file="2026-12-05_P2-⑪附10_rho阶梯_E20phi035难度轴第四点_pricing_gap_ladder10.txt", kind="剔档", side="B", inv_p=1, tot_p=28, inv_r=0,
         flag_p="否", flag_r="是", diff_p=0.006501, decline="",
         why="与同件全档那条同一枚虫；第一百一十五刀随册入判据（存量不追改、增量必现形）"),
    # ⭐第一百二十一道出口 B（用户裁决 = 先 A 后 B）：第一百一十九～一百二十刀新归档的附26 / 附27 各带一枚新降沿
    # ⇒ 判红现场点名 4 条（全档 + 剔档 = 同一枚虫的两行）。归档件印面**不许追改**（协议硬约束）⇒ 存量只能走 B；
    #   增量由同一刀的出口 A（表 3 印面 4 位 -> 6 位）从根上灭掉 ⇒ 在册后不许再有第三枚 4 位虫进来。
    dict(file="2026-12-07_P2-⑪附27_rho阶梯_E20phi060_第三条phi线E20补第二档n180全库最贵一档_pricing_gap_ladder27.txt", kind="全档", side="A", inv_p=1, tot_p=36, inv_r=0,
         flag_p="否", flag_r="是", diff_p=0.016485,
         decline="rho 8→12 印面 0.014519→0.014512 印面 4 位同为 0.0145",
         why="降幅 7.0e-06 **小于**印面 5e-5 归零阈 ⇒ 这枚回头在印面上没有任何存在形式（与上面附7 / 附10 那两枚同源）；且这是**翻旗那一型**（印面「否」被 4 位印面复算成「是」）⇒ 归档件不许追改、修不动，只能登记；6 位下面值 0.014519 与 0.014512 可分辨 ⇒ 出口 A 后同类无法再产生"),
    dict(file="2026-12-07_P2-⑪附27_rho阶梯_E20phi060_第三条phi线E20补第二档n180全库最贵一档_pricing_gap_ladder27.txt", kind="剔档", side="A", inv_p=1, tot_p=28, inv_r=0,
         flag_p="否", flag_r="是", diff_p=0.012770, decline="",
         why="与同件全档那条同一枚虫（剔档 = 去 rho=1 后的子集）；剔档行不做档对普查 ⇒ decline 留空"),
]
# ↑ 上面那三行旧注释留在原地照登（它同时讲附26 与附27）：附26 那两条自第一百二十七刀起按现算归属**移进下面的弱理由册**。
# 弱理由册：降幅 >= 同一个 `half_unit(...)` ⇒ 它在印面上**确有**存在形式（6 位可分辨），豁免只剩「归档件不许追改」这一条
# 协议硬约束 ⇒ 这一册的条目天生带着一个出口：将来开一版新印面（第 5.2z93 节出口 A 那条路）就能把它抵销掉。
EXEMPTIONS_WEAK = [
    dict(file="2026-12-07_P2-⑪附26_rho阶梯_E16phi050_第二条phi线E16补第三档n227_pricing_gap_ladder26.txt", kind="全档", side="B", inv_p=4, tot_p=36, inv_r=3,
         flag_p="否", flag_r="否", diff_p=0.002482,
         decline="rho 6→8 印面 0.003026→0.002959 印面 4 位同为 0.0030",
         why="入册理由与上面两条**不同源**，不许照抄：这枚降幅 6.7e-05 **大于**印面那条 5e-5 归零阈 ⇒ 它在印面上确有存在形式（6 位可分辨），旧册「降幅小于归零阈 ⇒ 无存在形式」这句在这里是错数。真实理由只剩硬约束那一条 = 归档件印面不许追改 ⇒ 存量无法修，只能登记；且它不改结论（印面「否」复算仍「否」，只把逆序对数 4 数成 3）⇒ 外人照印面会少看一对逆序但不会翻旗；同一刀的出口 A 已把增量印面提到 6 位 ⇒ 这一枚是纯存量、此后同类无法再产生"),
    dict(file="2026-12-07_P2-⑪附26_rho阶梯_E16phi050_第二条phi线E16补第三档n227_pricing_gap_ladder26.txt", kind="剔档", side="B", inv_p=4, tot_p=28, inv_r=3,
         flag_p="否", flag_r="否", diff_p=0.001845, decline="",
         why="与同件全档那条同一枚虫（剔档 = 去 rho=1 后的子集，本例降沿不在 rho=1 上故两行都在）；剔档行不做档对普查 ⇒ decline 留空"),
]


def book_entries():
    """取用两册的**唯一**入口。**调用时**拼接而不是导入时快照 ⇒ 测试可换掉其中一册来验「串册必红」这个机制本身。"""
    return [(u"硬理由", e) for e in EXEMPTIONS_HARD] + [(u"弱理由", e) for e in EXEMPTIONS_WEAK]


BOOK_MEANING = {u"硬理由": u"降沿幅度 < 归零阈 ⇒ 印面上无存在形式，修无可修",
                u"弱理由": u"降幅 >= 归零阈 ⇒ 印面上确有存在形式，豁免只剩「归档件不许追改」这一条协议硬约束"}


def attribute(e, full_decl, got):
    """一条条目（册内的或现算那条）的**现算归属** = (册名或 None, 降幅或 None, 阈或 None, 取不出的原因)。
    ⭐全库唯一的归属谓词：分册对账与判红现场那句「应入哪册」都调这一个 ⇒ 不许有第二把尺子。
    取不出 ⇒ 返回 None 加原因，**不许默认放过**。"""
    sp = decline_span(e.get(u"decline") or full_decl.get(e["file"], u""))
    j = got.get((e["file"], e["kind"], e["side"]))
    wf = j["w"] if j is not None else None
    w = wf[0] if isinstance(wf, (list, tuple)) and len(wf) == 1 else None
    if sp is None:
        return None, None, None, u"降幅取不出（该条 `decline` 为空，且同件全档在册那条也没带降沿字面）"
    if w is None:
        return None, sp[0] - sp[1], None, u"该件表 3 印面位宽取不出（这条不在现算入集里 或 同件多位宽）"
    drop = sp[0] - sp[1]
    th = half_unit(w)
    return (u"硬理由" if drop < th else u"弱理由"), drop, th, u""


# 棘轮基线：与上面同一笔改动里同改（只改一侧必红 = 放宽必须留两次痕迹）
#   旧值 rows=4 / files=2 / decline_pairs=2（第一百一十五刀终态，照登不删）
EXEMPTION_BASELINE = dict(rows=8, files=4, decline_pairs=4)   # 总账（原样留任 · 一个数没动 · 第一百二十七刀）
EXEMPTION_BASELINE_HARD = dict(rows=6, files=3, decline_pairs=3)   # 第一百二十七刀：硬理由册那一层
EXEMPTION_BASELINE_WEAK = dict(rows=2, files=1, decline_pairs=1)   # 第一百二十七刀：弱理由册那一层
ID_FIELDS = ("inv_p", "tot_p", "inv_r", "flag_p", "flag_r", "diff_p")


def book_line(j):
    """判红时把现算那条直接印成可粘贴的册条目（登记成本压到一次复制粘贴）。"""
    return ('    dict(file="%s", kind="%s", side="%s", inv_p=%s, tot_p=%s, inv_r=%s,\n'
            '         flag_p="%s", flag_r="%s", diff_p=%.6f, decline="%s", why="待登记：为什么这枚可以不改印面")'
            % (j["file"], j["kind"], j["side"], j["inv_p"], j["tot_p"], j["inv_r"],
               j["flag_p"], j["flag_r"], j["diff_p"], j["decline"]))



def is_trivial_rho(v):
    """`rho = 1` = 平凡档。甲的剔档、归零面值分堆、戊的非平凡下标、丁的剔档口径**共用此一处**（第一百二十六刀）。"""
    return v == TRIVIAL_RHO


def rho_key(v):
    """点位 rho 坐标的**唯一**规范化写法。三批各家都只许过这里：一处写 `"rho 1.5"`、另一处写 `"1.5"`
    ⇒ 两个集合永不相等 ⇒ 第③④级交集会**假空**（合成件 SYN 单元验证当场抓到，第一百二十刀）。"""
    try:
        return "%g" % float(v)
    except (TypeError, ValueError):
        return str(v)


def point_meta(text):
    """己套：从件自己的「考核位口径」行取 (E, phi, n)；取不到返回 ("?", "?", None) 并由调用方现算点名。
    为什么不用文件名兜底：文件名是人写的，口径行是程序印的 ⇒ 己套要回答的是「同一组条件有没有被两套各自咬到」，
    拿人写的名字当坐标就是把台账的话当成表的话（第九十二刀那族写死跨件字面同一类错）。"""
    m = KOU_RE.search(text)
    return (m.group(1), m.group(2), int(m.group(3))) if m else ("?", "?", None)


def norm_scan_path(p):
    """把 `--extra` 给的路径折成与 `git ls-files` 同一口径的**库内相对写法**；库外路径保留绝对写法。
    绝对路径时 `ROOT / 绝对路径` 就是它本身（pathlib 既有语义）⇒ 读取处 `(ROOT / rel)` 一行不用改。"""
    q = Path(p)
    q = (q if q.is_absolute() else ROOT / q).resolve()
    try:
        return str(q.relative_to(ROOT))
    except ValueError:
        return str(q)


def parse_opts(argv):
    """只认 `--extra PATH`（可重复）· `--pair 新件 旧件` · `--self-red`（第一百二十八刀红路在册回归），别的 raise。
    🚨未知参数不许静默吞：拼错一个参数却当「跑了」= 第一百二十二刀那处空转绿的同款，宁可不跑不许假跑。"""
    extra, pair, i = [], [], 0
    self_red = False
    while i < len(argv):
        a = argv[i]
        if a == "--extra":
            if i + 1 >= len(argv):
                raise ValueError(u"--extra 后面要跟一个路径")
            extra.append(argv[i + 1])
            i += 2
        elif a == "--pair":
            if i + 2 >= len(argv):
                raise ValueError(u"--pair 要跟两个路径（新件 旧件）")
            if pair:
                raise ValueError(u"--pair 只接受一对路径")
            pair = [argv[i + 1], argv[i + 2]]
            i += 3
        elif a == "--self-red":
            self_red = True
            i += 1
        else:
            raise ValueError(u"不认识的参数 %r" % a)
    if extra and pair:
        raise ValueError(u"--extra（预验扫描集）与 --pair（逐格对账）是两件事，不许同时给")
    if self_red and (extra or pair):
        raise ValueError(u"--self-red（红路在册回归）与 --extra/--pair 是两件事，不许同时给")
    return extra, pair, self_red


def list_files(extra=()):
    """返回 `(清单, 口径那一句话, 本次并入清单, 本次去重跳过清单)`。
    ⭐第一百二十三刀（上一刀候选④）：不给 `--extra` ⇒ 清单与口径句与第一百一十四刀以来**逐字节相同**（`extra=[]` 那两行原样）。
    去重键 = **解析后的绝对路径**：同一枚物理文件被数两遍会当场把五套分母吹大（甲 +4 行 / 乙 +72 对 / 丙 +128 对 / 丁 +18 格 / 戊 +4 行），
    那不是「多验一件」而是**假增分母** ⇒ 撞键必须去重 + 在打印面现形，不许静默。"""
    try:
        out = subprocess.run(["git", "-c", "core.quotePath=false", "ls-files", "-z", "results"],
                             cwd=ROOT, capture_output=True, check=True).stdout
        names = [n.decode("utf-8", "replace") for n in out.split(b"\0") if n]
        names = [n for n in names if n.endswith(".txt")]
        if names:
            base, src = sorted(names), PRIMARY_SRC
        else:
            # ⭐第一百二十四刀（上一刀候选①）：这一支从前 `raise RuntimeError("empty")` 落进兜底 ⇒ 打印面谎称
            # 「git 不可用」，而 git 明明可用（只是受控清单里没有 `.txt`）⇒ 改为如实报来源，且**不去 glob 未入库的
            # 工作树件**：拿没进归档边界的件当分母 = 假凭据，比空分母更坏。
            base, src = [], "git 可用但 git ls-files 返回空清单（受控清单里没有 .txt ⇒ 不数未入库件）"
    except Exception as e:
        res = ROOT / "results"
        base = sorted(str(p.relative_to(ROOT)) for p in res.glob("*.txt")) if res.is_dir() else []
        src = "工作树列举（git 不可用时的兜底：%s）" % type(e).__name__
    if not extra:
        return base, src, [], []
    have = set(str((ROOT / b).resolve()) for b in base)
    merged, skipped = [], []
    for p in extra:
        rel = norm_scan_path(p)
        ap = str((ROOT / rel).resolve())
        if ap in have:
            skipped.append(rel)
            continue
        have.add(ap)
        merged.append(rel)
        base = base + [rel]
    return sorted(base), "%s + 显式并入 %d 件（--extra）" % (src, len(merged)), merged, skipped


def blindspot_count(in_scan):
    u"""⭐第一百三十四刀（候选②后半）：K = 工作树 `results/` 下的 `.txt` 里**没进本轮扫描集**的张数。
    由来 = 扫描集口径自第一百一十四刀起一直是「受版本控制（git ls-files）」，那句印面**从来没错过**，
    错的是把它在心里转述成「E 段读了 results/ 全部」——第一百二十三刀那轮空转绿就是拿这层没入库的转述当事实
    （脚本头那条「打印面第一行一直印着…错的是我的转述」照登在册）。本函数把那层转述交还给机检自己印。
    ⭐只报不判 ⇒ 不改扫描集、不改分母、不改退出码、不碰任何在册条目：一条自反性读数不许有权力改判据。
    口径与 `list_files` 严格同源 = `results` 递归 `.txt` 减 `in_scan`（传进来的是**本轮真正在扫的那份清单** `names`
    ⇒ 给了 `--extra` 并进来的那些自动从 K 里扣掉：同一枚件不许既算「本轮已验」又算「本轮盲区」）。
    K=0 也必须由调用方印出来 ⇒「没有这条读数」与「读数是 0」在外人眼里是同一件事，前者才是盲区本身。"""
    res = ROOT / "results"
    wt = set(str(p.relative_to(ROOT)) for p in res.rglob(u"*.txt")) if res.is_dir() else set()
    return len(wt - set(in_scan))


def guard_reasons(src, names, merged):
    u"""读数**之前**那两道闸的理由清单 = `[(口径名, 那一整行文本)]`（第一百三十二刀 · 上一刀候选⑥）。
    ⭐**只算不印**：两行措辞自第一百二十五刀以来**逐字未动**（整体搬动、一个字没改 ⇒ 默认路 / R6 凭 md5 对账），
      变的只有「谁决定在哪儿印」—— 上一版是这两条各自 `print` 完就地 `return`，于是它与 `--extra` 缺件那一条
      **互相吞**：一条早退，同一环境下另外几条就**永不现形**。改前实测 = 库内单因 / 库外双因 / 库外三因三支印面
      **逐字节同一个 md5**（凭据 `/tmp/k132/A_extra_R7.txt` · `A_outside_extra.txt` · `A_outside_seed_extra.txt`）
      ⇒ 「少报两条」是跑出来的事实，不是措辞问题。理由清单先算齐，才谈得上「一次点齐」。"""
    out = []
    if not src.startswith(PRIMARY_SRC):
        out.append((u"口径降级",
                    u"  🚨口径降级点名：本次扫描集来源 = 「%s」，不是「%s」⇒ 本段**拒绝出读数**、退出码取 2 = 操作错误"
                    u"（第一百二十五刀起从「只点名」升为硬失败：来源不受控时印出来的读数不是归档凭据，那就一开始别印）"
                    % (src, PRIMARY_SRC)))
    if len(names) - len(merged) == 0:
        out.append((u"扫描集为空",
                    u"  🚨扫描集为空（来源 = 「%s」）⇒ 一条读数都不印、退出码取 2 = 操作错误：一张「全 `0`」的面在打印面上"
                    u"与「判据全过」分不开，退化环境下它比红更危险" % src))
    return out


def t3_cells(text):
    """`--pair` 用：表 3 主体按 `(目标, rho)` 取**印面字符串**（不按行序配对 ⇒ 少一行/多一行都能点名而不是错位比）。
    读之前必须先按 `### 表 3-附` 截断（附表数据行的行首与表 3 一样都是 `| A(`，不截断就串台）。"""
    out = {}
    for ln in text.split(FU_TITLE)[0].split("\n"):
        if not ROW_RE.match(ln):
            continue
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 14:
            continue
        try:
            key = ("A" if c[0].startswith("A(") else "B", rho_key(c[2]))
        except (TypeError, ValueError):
            continue
        out[key] = [c[i] for i in T3_IDX]
    return out


def do_pair(new_path, old_path):
    """表 3 逐格对账（同点位复跑那种「只换一个自变量」的场合）。
    ⭐门槛由**旧件自家** `face_width()` 现算 = `0.5 × 10^-w + 1e-12`：`w` 取错一位，门槛就错一个数量级
      —— 第一百二十二刀那版把 `5e-5` 写死，旧件是 `4` 位时恰好等价（`0.5 × 10^-4`），旧件一旦换成 `6` 位
      它就把「本来该红的一格」放过去 ⇒ 同族缺陷第三次咬人，本刀修因。
      `+ 1e-12` 只喂浮点表示误差（上一刀那枚读数**恰 = 5e-05**、零余量压线，不是巧合是门槛写死的必然）。"""
    print(u"── 表 3 逐格对账（--pair · 配对键 = (目标, rho) 不是行序 · 第一百二十三刀）──")
    # ⭐第一百三十一刀（候选② · 用户点头）：存在性**先一次查完两枚** ⇒ 两枚都缺时一次点齐两枚。
    #   旧版边查边 return ⇒ 只点第一枚：`--pair 两枚都缺` 与 `--pair 缺新件` 两支输出**逐字节相同**
    #   （改前实测同为 2 行 md5 098f41de）⇒ 红面上少报一枚，人会以为只有一个漏 = 第十六次那一口
    #   （拿猜的件名去跑，跑出来的其实是「读不到」支路）的另一面。
    #   可读那一侧的信息行照旧先印 ⇒ 在册 R8（缺旧件）那一支逐字节不变，凭 md5 对账。
    both = ((u"新件", new_path), (u"旧件", old_path))
    miss = [(t, ROOT / norm_scan_path(p)) for t, p in both if not (ROOT / norm_scan_path(p)).is_file()]
    txt = {}
    wo = None
    for tag, p in both:
        f = ROOT / norm_scan_path(p)
        if not f.is_file():
            continue
        txt[tag] = f.read_text(encoding="utf-8", errors="replace")
        w = face_width(txt[tag])
        print(u"  %s = %s ｜表 3 印面位宽（现算）= %s ｜表 3 数据行 = %d" % (tag, Path(p).name, width_txt(w), len(t3_cells(txt[tag]))))
        if tag == u"旧件" and not miss:
            # 🚨guard `not miss`：两个 rc=2 的理由不许互相吞 —— 缺件时先点缺件，
            #   不许拿「旧件位宽取不出」盖掉缺件点名（否则又变成少报一枚）
            if len(w) != 1:
                print(u"  🚨旧件自家印面位宽不唯一 ⇒ 门槛算不出来，拒算（不挑一个用 = 不替旧件编一个位宽）")
                return 2
            wo = w[0]
    if miss:
        if len(miss) == 1:
            print(u"  🚨%s 读不到：%s ⇒ 拒算（不许拿半份件出对账结论）" % (miss[0][0], miss[0][1]))
        else:
            print(u"  🚨两枚都读不到：%s ⇒ 拒算（不许拿半份件出对账结论 · ⭐一次点齐 = 不许第一枚修好才露第二枚）"
                  % u" ｜ ".join(u"%s = %s" % (t, f) for t, f in miss))
        return 2
    th = half_unit(wo)
    print(u"  门槛 = 0.5 × 10^-旧件自家位宽 %d + 1e-12 = %.15g（🚨不是写死的 5e-5 ⇒ 旧件换一代位宽，门槛必须跟着换）" % (wo, th))
    a, b = t3_cells(txt[u"新件"]), t3_cells(txt[u"旧件"])
    keys = sorted(set(a) & set(b))
    only = sorted(set(a) ^ set(b))
    print(u"  键数：新件 %d · 旧件 %d ｜两侧都有 = %d ｜只在一侧出现 = %d%s"
          % (len(a), len(b), len(keys), len(only), (u"（%s）" % u" ".join("%s/rho=%s" % k for k in only[:6])) if only else u""))
    worst, where, ok, rnd_bad, cut_bad = 0.0, u"", 0, 0, 0
    for k in keys:
        for j in range(len(T3_IDX)):
            x, y = a[k][j], b[k][j]
            try:
                d = abs(float(x) - float(y))
            except ValueError:
                print(u"  🚨格不是数：%s 第 %d 列 %r / %r" % (k, j + 1, x, y))
                return 2
            if d <= th:
                ok += 1
            if d > worst:
                worst, where = d, u"%s rho=%s 第%d列 %s vs %s" % (k[0], k[1], j + 1, x, y)
            if u"%.*f" % (wo, float(x)) != y:
                rnd_bad += 1
            if x[:2 + wo] != y:
                cut_bad += 1
    tot = len(keys) * len(T3_IDX)
    print(u"  同格对数 = %d ｜界内 = %d ｜最大偏差 = %.3g（%s）⇒ 硬门槛（最大偏差 <= 门槛）= %s"
          % (tot, ok, worst, where or u"无", u"过" if worst <= th and tot and not only else u"🚨不过"))
    print(u"  另报（不判红）：新件按旧件位宽 %d 位**四舍五入**后与旧件印面逐字不同 = %d 对 ｜按前缀**截断**比 = %d 对"
          u"（⇒ 取整边界，不是实例差异；两种比法在「末位恰是 5」处可以差几对，第一百二十二刀那版只用了截断）" % (wo, rnd_bad, cut_bad))
    rc = 0
    if only:
        print(u"  🚨配对键不重合 ⇒ 两件不是同一条 rho 阶梯或某一行没印出来 ⇒ 逐格对账没有意义，判红")
        rc = 1
    if not tot:
        print(u"  🚨一件表 3 都没解析出来 ⇒ 判红")
        rc = 1
    elif worst > th:
        print(u"  🚨最大偏差越过由旧件位宽现算的门槛 ⇒ 同点位复跑换了实例（或旧件位宽不是 %d 位）⇒ 判红" % wo)
        rc = 1
    return rc


def table3_rows(text):
    """返回 [(side, rho, delta4)] —— 只取表 3 主体，附表不参与。"""
    body = text.split("### 表 3-附")[0]
    out = []
    for ln in body.split("\n"):
        if not ROW_RE.match(ln):
            continue
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 14:
            continue
        side = "A" if c[0].startswith("A(") else "B"
        try:
            out.append((side, float(c[2]), float(c[6])))
        except ValueError:
            continue
    return out


def face_width(text):
    """现算这一件表 3 的 delta 列**印出来的小数位数**（外人手里唯一看得见的位宽凭据），返回升序表。
    ⭐第一百二十一道出口 A 新增：`pricing_gap.py` 的表 3 / 表 3-附 打印位宽由 4 位提到 6 位 ⇒
    归档库从此有两代印面（4 位存量 / 6 位增量；归档件印面不许追改 ⇒ 存量永远停在 4 位）。
    于是任何把「4 位」写死进印行的句子，对新那一代就是**当场印出来的错数** —— 与第九十二刀
    「写死跨件字面」同一族缺陷 ⇒ 本段位宽一律现算、逐件取自家面值，不沿用常量。
    🚨谓词本身一行没动：`table3_rows` 一直是 `float(单元格)` ⇒ 印面印几位就按几位复算。
    本函数只服务「印行不许说谎」这一件事，**不改任何判据口径、不改任何容差**。"""
    ws = set()
    for ln in text.split("\n"):
        if not ROW_RE.match(ln):
            continue
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 14:
            continue
        for idx in (5, 6, 7, 8, 10, 11, 12, 13):      # 跳过 c[9]（占比那一列印成 `100%`，不是小数）
            cell = c[idx]
            if "." in cell and cell.lstrip("-+").replace(".", "").isdigit():
                ws.add(len(cell.split(".")[1]))
    return sorted(ws)


def width_txt(ws):
    """位宽表 -> 印面用的一句话。一件之内多位宽 = 结构变化，必须现形而不是挑一个用。"""
    if len(ws) == 1:
        return "%d 位" % ws[0]
    return "🚨同件多位宽 %s" % "/".join(str(w) for w in ws)


def printed_selfcheck(text, kind, side):
    """kind: '全档' -> 「阶梯自检（目标 X）」 · '剔档' -> 「阶梯自检补充（目标 X）」"""
    key = "阶梯自检补充（目标 %s）" % side if kind == "剔档" else "阶梯自检（目标 %s）" % side
    for ln in text.split("\n"):
        if key in ln:
            m = SEQ_RE.search(ln)
            if not m:
                return None
            faces = [x.strip() for x in re.split(r"\s*<\s*", m.group(1).strip())]   # 第一百一十九刀：戊套要的是**面值字符串**本身
            seq = [float(x) for x in faces]
            inv, tot, fl, df = None, None, None, None
            mi = INV_RE.search(ln)
            if mi:
                inv, tot = int(mi.group(1)), int(mi.group(2))
            mf = FLAG_RE.search(ln)
            if mf:
                fl = mf.group(1)
            md = DIFF_RE.search(ln)
            if md:
                df = float(md.group(1))
            return dict(seq=seq, faces=faces, inv=inv, tot=tot, flag=fl, diff=df)
    return None


def recompute(vals):
    """vals: 已按 rho 升序的 4 位印面值。返回 (逆序数, 总对数, 判定, 首尾差, 同值对数)"""
    n = len(vals)
    inv = 0
    eq = 0
    for i in range(n):
        for j in range(i + 1, n):
            if vals[i] > vals[j]:
                inv += 1
            elif vals[i] == vals[j]:
                eq += 1
    return inv, n * (n - 1) // 2, ("是" if inv == 0 else "否"), vals[-1] - vals[0], eq


def eaten_pairs(vals4, seq6):
    """档对级普查（去重口径 = 只在「全档」行上做，剔档是全档的子集不重复计）。
    返回 (4 位相等的档对, 其中 6 位不等的 = 印面精度吞掉的序信息, 其中 6 位还是降沿的 = 可能被吃掉的逆序)"""
    eq = []
    lost = []
    decline = []
    for i in range(len(vals4)):
        for j in range(i + 1, len(vals4)):
            if vals4[i] == vals4[j]:
                eq.append((i, j))
                if seq6[i] != seq6[j]:
                    lost.append((i, j))
                    if seq6[i] > seq6[j]:
                        decline.append((i, j))
    return eq, lost, decline

def fu_cells(text):
    """丁套 = 表 3-附（跨序 delta 均值对照表）的**格级**普查（第一百一十八刀，对象与甲乙丙都不同）。
    一格 = (件, 目标, rho 档)；**同值** = 单价序那一列与某对照列在 4 位印面上印成同一个值；
    **翻旗** = 同值 且 那一列的「不劣」旗印「否」—— 4 位既同值，外人复算 `单价 <= 该序 + 1e-9` 必得「是」
    ⇒ 他与印面读出相反的旗（第一百一十刀在册的那族格，同一口径搬进本脚本使成可复算面）。
    返回 (格数, 同值格数, 翻旗格数, 同值处按对照序列计数, 翻旗处按对照序列计数)；无附表返回 None。
    ⭐第一百二十六刀追加第 7 / 8 个返回值 = 同一批格按「剔掉 `rho = 1` 平凡档」与「只数平凡档」各自独立数一遍
    ⇒ 自洽等式（全档 = 剔档 + 平凡档）才有东西可验；谓词共用 `is_trivial_rho`，**不重跑第二套同值判断**。
    ⭐第一百二十刀追加第 6 个返回值 = 翻旗格的**点位级**点名 [(侧, rho, 对照列名, 同印面值)]：谓词与上面一字未动
    ⇒ 丁的前五个读数逐字节不变，己套只是把同一批点名单列一遍，**不在己套里再数第二遍**。"""
    if FU_TITLE not in text:
        return None
    body = text.split(FU_TITLE, 1)[1]          # 必须截断：附表行首同样形如 `| A(`，不截会串进表 3
    cells = eq = flip = 0
    by_col = [0, 0, 0]
    flip_col = [0, 0, 0]
    pts = []
    # ⭐第一百二十六刀（候选②）：同批格再数一遍「剔掉 `rho = 1` 平凡档」的口径 + 把平凡档那一侧也独立数一遍
    #   （独立数才谈得上自洽等式；拿「全档 − 剔档」当平凡档数 = 恒等式自己验自己，零信息量）。
    ex_cells = ex_eq = ex_flip = 0
    ex_by_col = [0, 0, 0]
    tv_cells = tv_eq = 0
    tv_by_col = [0, 0, 0]
    for ln in body.split("\n"):
        if not ROW_RE.match(ln):
            continue
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) < 12:
            continue
        side = "A" if c[0].startswith("A(") else "B"
        try:
            v = [float(c[5]), float(c[6]), float(c[7]), float(c[8])]
            rho_f = float(c[2])
        except ValueError:
            continue
        flags = c[9:12]
        cells += 1
        hit = fl = False
        for k in range(3):
            if v[0] == v[k + 1]:
                by_col[k] += 1
                hit = True
                if flags[k] == "否":
                    flip_col[k] += 1
                    fl = True
                    pts.append((side, rho_f, FU_COLS[k], v[0]))
        eq += bool(hit)
        flip += bool(fl)
        # 分子只从上面已判过的 hit / fl 里搬 —— 谓词全库一份，这里不重跑第二套同值判断。
        if is_trivial_rho(rho_f):
            tv_cells += 1
            tv_eq += bool(hit)
            if hit:
                for k in range(3):
                    if v[0] == v[k + 1]:
                        tv_by_col[k] += 1
        else:
            ex_cells += 1
            ex_eq += bool(hit)
            ex_flip += bool(fl)
            if hit:
                for k in range(3):
                    if v[0] == v[k + 1]:
                        ex_by_col[k] += 1
    return cells, eq, flip, by_col, flip_col, pts, (ex_cells, ex_eq, ex_flip, ex_by_col), (tv_cells, tv_eq, tv_by_col)


def pair_denom(dist):
    """把 {档数: 行数} 展成「行 × C(档数,2) 求和」的可读分母串（分母一律现算，不许写死）。"""
    parts = []
    tot = 0
    for k in sorted(dist):
        sub = dist[k] * k * (k - 1) // 2
        tot += sub
        parts.append("%d 行 × C(%d,2)" % (dist[k], k))
    return " + ".join(parts), tot


def _diff_fields(e, j):
    """在册条目 vs 现算那条的身份字段差异（全档行另比降沿档字符串）。"""
    out = []
    for f in ID_FIELDS:
        if e[f] != j[f]:
            out.append("%s 册=%s 现算=%s" % (f, e[f], j[f]))
    if e["kind"] == "全档" and e["decline"] != j["decline"]:
        out.append("decline 册=%s 现算=%s" % (e["decline"], j["decline"]))
    return out


# ══ 红路在册回归 `--self-red`（第一百二十八刀 · 上一刀候选①）══════════════════════
# 由来 = 同族缺陷第八次：那 8 条红路当时是 /tmp 下的一次性脚本，跑完即弃、没进任何回归，
#   而它自己就咬过我三口（① 自造字面多一个空格 ⇒ 走错支路 ② patch 打在孤儿属性上拿到 rc=0
#   ③ must_not 写裸子串被正常绿面命中 = 断言比判决树更严）。
#   ⇒ 光把脚本搬进版本控制不够，**判据字面本身**也得过机检 ⇒ 本刀把两把尺子做成机制：
#   尺子甲【专属串机检】每条红路另钉一个 own 串，要求在**其余各条**（条数随进册现算，第一百三十一刀起
#     不再写死「8 条」）的输出里 0 次出现
#     ⇒ 「命中点名」不再等价于「命中通用字面」；裸「🚨」这类串一进这条就拦下（就是第八次那一口）。
#   尺子甲·补【own 独立来源】（第一百二十九刀 · 上一刀候选①）own 还得是**本条断言字面之外**的来源
#     ⇒ 三条判红（与本条 must 互斥 / 与本条 must_not 互斥 / own 两两互斥）+ 一条只报不判（与别条断言字面互含
#       = 在册实测 4 处合法引用，判红会把分支鉴别器一起判掉）⇒ 全静态不起子进程。
#   尺子乙【patch 生效自检】patch 类各带一句 effect 表达式，patch 完在**子进程里**现算；
#     为假 ⇒ 子进程退出码取 **9** = 「patch 没落到真名上」，与 1 判据红 / 2 操作错误三件事分开
#     ⇒ 孤儿属性那一类再也冒充不了 rc=0（第八次的第二口）。
# 期望值（rc / 行数 / own / 点名串）= 第一百二十七刀实测读数照登 ⇒ 不许拿今天的现算反改昨天的期望。
# 造法 = 一个子进程只造一个红、跑完即弃 ⇒ 不存在跨 case 残留；红全在 patch 里，文件里一个都没有
#   （凭正对照 G0：一字未 patch 必须 rc=0；G0 若红 = harness 自己坏，判红并点名，不许算作「机制红」）。
RED_PATCH_BOOT = u'''
import sys
sys.path.insert(0, "@TOOLS@")
import gv_decline_check as G
@PATCH@
if not (@EFFECT@):
    sys.stderr.write("PATCH_NOEFFECT")
    sys.exit(9)
sys.exit(G.main([]))
'''
FAKE_FILE = u"2099-99-99_P2-⑪附99_库外自造件_pricing_gap_ladder99.txt"
MISSING = u"results/2099-99-99_不存在的件.txt"
# 第一百三十一刀：`--pair 两枚都缺` 那一支要有第二枚可缺的件 ⇒ 另立一枚（不复用 MISSING，
#   否则印面上两枚同名 ⇒ 「一次点齐两枚」这件事在打印面上分不出来）
MISSING_B = u"results/2099-99-99_不存在的第二枚件.txt"
NEW_OF_PAIR = u"results/2026-12-07_P2-⑪附28_rho阶梯_E16phi050_附26同点位复跑验六位印面n227_pricing_gap_ladder28.txt"
# 第一百三十二刀：「双因」要一枚**读得到**的件把「扫描集为空」那条压掉（种子件 = 空文件，内容永不会被读到 ⇒
#   它只负责让扫描集非空；不另起炉灶复用 FAKE_FILE，那枚归 R4 用，混用会让两条红路抢同一个名字）
SEED_FILE = u"results/2099-99-99_P2-⑪附98_库外自造件_pricing_gap_ladder98.txt"

# ⭐第一百三十四刀（候选②后半）照登：下面**跑默认路的那六条**（R1 R2 R3 R4 R5 G0 —— argv 为空或 patch 类跑
#   `G.main([])`）的 lines 各 +1，因为默认印面多了一行自反性读数；**跑三道 rc=2 早退的那七条**（R6~R12）一个数未动
#   ⇒ 这六个数不是判据，是默认印面行数的影子（判据 = 现算入集与在册豁免册逐条全等，那条一字未动）
#   旧值 = 第一百二十七刀实测照登（82/82/86/83/81/72），本刀由「默认路恰好加一行」这一处机械改动推出新值，非跑后反改
RED_ROADS = [
    dict(id=u"R1", name=u"串册 · 弱理由册的条目硬塞进硬理由册", kind=u"patch",
         patch=u'_E = [e for e in G.EXEMPTIONS_WEAK if e["kind"] == u"全档" and u"附26_" in e["file"]][0]\n'
               u"G.EXEMPTIONS_HARD = list(G.EXEMPTIONS_HARD) + [_E]\n",
         effect=u"sum(1 for e in G.EXEMPTIONS_HARD if e is _E) == 1",
         rc=1, lines=83, own=u"应入**弱理由册**",
         must=(u"🚨串册：2026-12-07_P2-⑪附26", u"比值 1.34"),
         must_not=(u"串册 0 条 · 无法归类 0 条",)),   # 禁字一律取点名形式（尺子丙在册）
    dict(id=u"R2", name=u"串册 · 硬理由册的条目硬塞进弱理由册", kind=u"patch",
         patch=u'_E = [e for e in G.EXEMPTIONS_HARD if e["kind"] == u"全档" and u"附27_" in e["file"]][0]\n'
               u"G.EXEMPTIONS_WEAK = list(G.EXEMPTIONS_WEAK) + [_E]\n",
         effect=u"sum(1 for e in G.EXEMPTIONS_WEAK if e is _E) == 1",
         rc=1, lines=83, own=u"应入**硬理由册**",
         must=(u"🚨串册：2026-12-07_P2-⑪附27", u"比值 0.14"),
         must_not=(u"串册 0 条 · 无法归类 0 条",)),   # 同上
    dict(id=u"R3", name=u"拆掉附7 全档在册 ⇒ 同件剔档行降幅取不出", kind=u"patch",
         patch=u'G.EXEMPTIONS_HARD = [e for e in G.EXEMPTIONS_HARD\n'
               u'                     if not (e["kind"] == u"全档" and u"附7_" in e["file"])]\n',
         effect=u"len(G.EXEMPTIONS_HARD) == 5",
         rc=1, lines=87, own=u"降幅取不出（该条 `decline` 为空",
         must=(u"🚨无法归类：2026-12-05_P2-⑪附7",),
         must_not=(u"该件表 3 印面位宽取不出", u"串册 0 条 · 无法归类 0 条")),
    dict(id=u"R4", name=u"造一条库外自造件 ⇒ 表 3 印面位宽取不出", kind=u"patch",
         patch=u'G.EXEMPTIONS_HARD = list(G.EXEMPTIONS_HARD) + [dict(\n'
               u'    file=u"%s", kind=u"全档", side=u"B", inv_p=1, tot_p=36, inv_r=0,\n'
               u'    flag_p=u"否", flag_r=u"是", diff_p=0.001,\n'
               u'    decline=u"rho 1\\u21922 印面 0.010000\\u21920.009000 印面 4 位同为 0.0100", why=u"机制自测")]\n' % FAKE_FILE,
         effect=u"len(G.EXEMPTIONS_HARD) == 7",
         rc=1, lines=84, own=u"该件表 3 印面位宽取不出",
         must=(u"🚨无法归类：" + FAKE_FILE,),
         must_not=(u"降幅取不出（该条 `decline` 为空", u"串册 0 条 · 无法归类 0 条")),
    dict(id=u"R5", name=u"只把硬册棘轮 rows 6 改 7 ⇒ 册级红而总账仍绿", kind=u"patch",
         patch=u"G.EXEMPTION_BASELINE_HARD = dict(rows=7, files=3, decline_pairs=3)\n",
         effect=u'G.EXEMPTION_BASELINE_HARD["rows"] == 7',
         rc=1, lines=82, own=u"棘轮基线（写死在册）= 7 条 / 3 件 / 3 枚",
         must=(u"硬理由册", u"🚨对不上", u"基线（写死在册）= 8 条 / 4 件 / 4 枚 ⇒ 对得上"),
         must_not=(u"🚨串册", u"🚨无法归类")),   # ⭐本条第一次跑就抓到裸写「无法归类」被健康行命中（尺子丙）
    dict(id=u"R6", name=u"库外（git 不可用）+ 空扫描集 ⇒ 一条读数都不印", kind=u"argv",
         argv=(), outside=True, rc=2, lines=3, own=u"🚨扫描集为空（来源 = 「工作树列举",
         must=(u"🚨口径降级点名",), must_not=(u"串册",),
         own_also_in=(u"R12",)),   # ⭐第一百三十二刀：R12 = 三条理由一次点齐 ⇒ 本条 own 在 R12 面**必然**现形 = 有意包含，在册登记
    dict(id=u"R7", name=u"--extra 指一份读不到的件 ⇒ 一条都不跑", kind=u"argv",
         argv=("--extra", MISSING), rc=2, lines=2, own=u"🚨--extra 指的文件读不到",
         must=(u"退出码取 2 = 操作错误",), must_not=(u"E 段判据绿",),
         own_also_in=(u"R11", u"R12")),   # ⭐同上：本条 own 是 R11/R12 那条「缺件」行的本体，一次点齐必现形
    dict(id=u"R8", name=u"--pair 指一份读不到的旧件 ⇒ 拒算不许拿半份件出结论", kind=u"argv",
         argv=("--pair", NEW_OF_PAIR, str(ROOT / MISSING)), rc=2, lines=3, own=u"🚨旧件 读不到",
         must=(u"表 3 逐格对账",), must_not=(u"同格对数",)),
    # ⭐第一百三十一刀（候选② · 用户点头）：`--pair` 缺件共三支，改前只有 R8（缺旧件）在册 ——
    #   另两支（缺新件 / 两枚都缺）跑没跑过没人管 = 第一百二十八刀那一口「红路只写不回归」的复发面。
    dict(id=u"R9", name=u"--pair 指一份读不到的新件 ⇒ 同样拒算", kind=u"argv",
         argv=("--pair", MISSING, NEW_OF_PAIR), rc=2, lines=3, own=u"🚨新件 读不到",
         must=(u"表 3 逐格对账",), must_not=(u"同格对数",)),
    dict(id=u"R10", name=u"--pair 两枚都读不到 ⇒ 一次点齐两枚（改前只点第一枚 = 少报一枚）", kind=u"argv",
         argv=("--pair", MISSING, str(ROOT / MISSING_B)), rc=2, lines=2, own=u"两枚都读不到",
         must=(u"不存在的件.txt", u"不存在的第二枚件.txt", u"一次点齐"),
         must_not=(u"同格对数", u"🚨新件 读不到", u"🚨旧件 读不到")),   # ⭐禁字取另两支的 own = 两枚缺件支路不许退化回单枚措辞
    # ⭐第一百三十二刀（候选⑥ · 用户点头）：改前「一条 rc=2 理由会吞掉同环境里的另外几条」——
    #   库内单因 / 库外双因 / 库外三因三支印面**逐字节同一个 md5**（`/tmp/k132/A_*.txt` 三张对得上）
    #   ⇒ 这两条是「少报」的回归凭据：改前 R11 只能印出缺件一条（2 行）、R12 同样只 2 行。
    #   own 只由尺子甲的「命中自身」验，**不许**把 own 抄进本条 must（尺子甲·补1 会判红 = own 零独立信息量）。
    dict(id=u"R11", name=u"库外 + 有件 + 缺件 ⇒ 两条理由一次点齐（改前只点缺件那一条）", kind=u"argv",
         argv=("--extra", MISSING), outside=True, seed=(SEED_FILE,), rc=2, lines=4,
         own=u"⭐本次同时触发 2 条", must=(u"口径降级点名",),
         must_not=(u"🚨扫描集为空", u"显式并入", u"E 段判据绿")),
    dict(id=u"R12", name=u"库外 + 空 + 缺件 ⇒ 三条理由一次点齐（改前三条只印一条）", kind=u"argv",
         argv=("--extra", MISSING), outside=True, rc=2, lines=5,
         own=u"⭐本次同时触发 3 条", must=(u"口径降级点名", u"一条读数都不印"),
         must_not=(u"显式并入", u"E 段判据绿")),
    dict(id=u"G0", name=u"正对照 · 一字未 patch 必须复绿（证明红全在 patch 里不在文件里）",
         kind=u"patch", patch=u"", effect=u"True", rc=0, lines=73,
         own=u"→ 在册豁免逐条命中 ⇒ E 段判据绿（exit 0）",
         must=(u"串册 0 条 · 无法归类 0 条", u"三者逐数相等"),
         must_not=(u"🚨串册", u"🚨无法归类", u"🚨对不上", u"不逐数相等", u"🚨见下面逐条点名")),
]


def _road_run(rd, tmpdir=None):
    """跑一条红路 ⇒ `(rc, stdout)`。patch 类走子进程 `-c`（一个进程只造一个红，跑完即弃）；
    argv 类走真实脚本本体（`outside=True` 先把脚本副本放进一个不在任何 git 库里的临时目录）。"""
    if rd["kind"] == "patch":
        code = (RED_PATCH_BOOT.replace("@TOOLS@", str(Path(__file__).resolve().parent))
                .replace("@PATCH@", rd["patch"]).replace("@EFFECT@", rd["effect"]))
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, cwd=str(ROOT))
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    script = Path(__file__).resolve()
    cwd = str(ROOT)
    if rd.get("outside"):
        # ⭐第一百三十二刀：一条路一个子目录。旧版各库外路**共用**同一个 tmpdir ⇒ 谁先跑谁把 `results/` 留在那儿
        #   ⇒ 「双因」与「三因」互相污染（三因面会被前一条留下的种子件压成两因）。改前 R6 用的就是这个共用目录，
        #   实测本条面与目录名无关（`/tmp/k132/B_outside_R6.txt` md5 不变），但「互相污染」不能靠实测侥幸留着。
        d = Path(tmpdir) / rd["id"]
        (d / "tools").mkdir(parents=True, exist_ok=True)
        shutil.copy(str(script), str(d / "tools" / script.name))
        for rel in rd.get("seed", ()):      # 种子件 = 造「有件但来源不受控」的环境（空文件 ⇒ 内容不进任何读数）
            f = d / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(u"", encoding="utf-8")
        script = d / "tools" / script.name
        cwd = str(d)
    p = subprocess.run([sys.executable, str(script)] + list(rd["argv"]), capture_output=True, cwd=cwd)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def own_source_audit(roads):
    u"""尺子甲·补（第一百二十九刀 · 上一刀候选①）：own 必须是**本条断言字面之外**的独立来源。
    由来 = own 若与本条 must 同串或互含 ⇒「own 命中自身 + 在其余各条输出里 0 次」按构造必真
      ⇒ 这条专属串零独立信息量 ⇒「这 %d 个串真在点名」被高估 = 命中点名被当成了命中自己的断言字面。
    三条判红：补1 own 与本条 must 互不为子串 · 补2 own 与本条 must_not 互不为子串
      · 补3 own 两两（含正对照）互不为子串
    一条只报不判：补4 own 与**别条** must / must_not 的静态互含 —— 在册实测有合法引用
      （R3 与 R4 互拿对方的 own 当禁字 = 分支鉴别器本身），判红会把鉴别器一起判掉 ⇒ 只印数不判红。
    全静态：只看在册字面，不起子进程 ⇒ 不挤 `--self-red` 的用时。"""
    def rel(a, b):
        return (a in b) or (b in a)

    def mark(a, b):
        return u"=" if a == b else (u"⊃" if b in a else u"⊂")

    v1, v2, v3, refs = [], [], [], []
    for rd in roads:
        for m in rd.get("must", ()):
            if rel(rd["own"], m):
                v1.append(u"%s 的 own「%s」与本条点名串「%s」互含 ⇒ 零独立信息量"
                          % (rd["id"], rd["own"][:20], m[:20]))
        for m in rd.get("must_not", ()):
            if rel(rd["own"], m):
                v2.append(u"%s 的 own「%s」与本条禁字「%s」互含 ⇒ own 要现形而禁字禁它现形，同条内不可能同时成立"
                          % (rd["id"], rd["own"][:20], m[:20]))
        for other in roads:
            if other["id"] == rd["id"]:
                continue
            for m in other.get("must", ()):
                if rel(rd["own"], m):
                    refs.append(u"%s.own%s%s.must「%s」" % (rd["id"], mark(rd["own"], m), other["id"], m[:14]))
            for m in other.get("must_not", ()):
                if rel(rd["own"], m):
                    refs.append(u"%s.own%s%s.must_not「%s」" % (rd["id"], mark(rd["own"], m), other["id"], m[:14]))
    for i in range(len(roads)):
        for j in range(i + 1, len(roads)):
            a, b = roads[i], roads[j]
            if rel(a["own"], b["own"]):
                v3.append(u"%s 与 %s 共用一个专属串「%s」⇒「专属」这个词不成立" % (a["id"], b["id"], a["own"][:16]))
    return v1, v2, v3, refs


# 第一百三十二刀（候选⑥另一半）：`return 2` 这类「跑不成」的出口**每多一处**，就多一个能冒充判据红的口子
#   ⇒ 加一条早退必须同时进册（红路 + 这里的面），只进一处都会在另一处露。基线 = 第一百三十二刀 AST 现算照登。
EXIT2_BASELINE = {u"gv_decline_check.py": {u"do_pair": 3, u"main": 1, u"run": 5}}


def exit_surface_audit(tools_dir=None):
    u"""尺子丁【rc=2 出口面棘轮】AST 现算 `tools/*.py` + `pricing_gap.py` 里取 2 的出口 ⇒ `{文件名: {函数名: 条数}}`。
    静态：只 parse 文本，不起子进程、不 import 被扫文件 ⇒ 不挤 `--self-red` 的用时，也不受 patch 类红路污染。
    命中形态三种：`return 2` / `sys.exit(2)` / `raise SystemExit(2)`；归属 = 最近的外层 `FunctionDef`。"""
    d = Path(tools_dir) if tools_dir else Path(__file__).resolve().parent
    files = sorted(d.glob("*.py")) + [d.parent / "pricing_gap.py"]
    tally = {}

    def is_two(v):
        return isinstance(v, ast.Constant) and v.value == 2

    for f in files:
        if not f.is_file():
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        par = {}
        for node in ast.walk(tree):
            for ch in ast.iter_child_nodes(node):
                par[ch] = node
        per = {}
        for node in ast.walk(tree):
            hit = (isinstance(node, ast.Return) and is_two(node.value)) or (
                isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                and getattr(node.exc.func, "id", getattr(node.exc.func, "attr", "")) in (u"SystemExit", u"exit")
                and any(is_two(a) for a in node.exc.args)) or (
                isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "attr", "") == u"exit"
                and any(is_two(a) for a in node.value.args))
            if not hit:
                continue
            cur, owner = node, u"<module>"
            while cur in par:
                cur = par[cur]
                if isinstance(cur, ast.FunctionDef):
                    owner = cur.name
                    break
            per[owner] = per.get(owner, 0) + 1
        if per:
            tally[f.name] = per
    return tally


def ruler_own_cross(roads, got):
    u"""尺子甲【专属串交叉】＝判据字面本身过机检（命中点名 ≠ 命中通用字面）。

    第一百三十三刀（候选④附）：这一段连同原注释整体从 `run_self_red` 搬进函数 —— 判据一字未动，
    搬动只为让**元红路（尺子的尺子）**能在不扰动真读数的前提下驱动同一段代码：探针改的是「尺子甲的输入」
    （在册册 / 当轮读数），断言的是「缺陷必须被抓到且点名」。返回 `(own_hit, leak, reg_ok, stale, n_reg)`。
    """
    own_hit = [rd["id"] for rd in roads if outs_get(got, rd["id"]).count(rd["own"]) == 0]
    # ⭐第一百三十二刀：在册红路开始**故意互含** —— R11/R12 就是把 R6/R7 的理由叠起来造的双因 / 三因面
    #   ⇒「本条 own 出现在别条输出里」不再一律是事故。但有意包含必须**在册登记**（own_also_in），
    #   且登记要能过期：登记了而那条输出里其实没有本条 own ⇒ 这条登记是死的 = stale ⇒ 与串味同判。
    #   ⇒ 尺子甲从「零容忍」改成「零容忍 + 在册豁免逐条兑现」= E 段豁免册（第一百一十五刀）同一条口径，
    #     不是把尺子放松，是把「放松了什么」写进册里让人能逐条查。
    leak, reg_ok, stale, n_reg = [], [], [], 0
    for rd in roads:
        also = list(rd.get(u"own_also_in", ()))
        n_reg += len(also)
        for other in roads:
            if other["id"] == rd["id"]:
                continue
            if rd["own"] in outs_get(got, other["id"]):
                if other["id"] in also:
                    reg_ok.append(u"%s→%s" % (rd["id"], other["id"]))
                else:
                    leak.append(u"%s 的专属串出现在 %s 里" % (rd["id"], other["id"]))
        for oid in also:
            if oid not in got:
                stale.append(u"%s 登记「own 也在 %s 现形」而 %s 不在册 ⇒ 过期登记" % (rd["id"], oid, oid))
            elif rd["own"] not in outs_get(got, oid):
                stale.append(u"%s 登记「own 也在 %s 现形」而 %s 输出里没有 ⇒ 过期登记（这条登记在替一个已消失的行为占名额）"
                             % (rd["id"], oid, oid))

    return own_hit, leak, reg_ok, stale, n_reg



def ruler_exit2_diff(face, baseline):
    u"""尺子丁【rc=2 出口面棘轮】的比对半段：现算面 vs 基线 ⇒ 逐文件逐函数全等才返回空清单。

    第一百三十三刀：整体从 `run_self_red` 搬进函数（判据一字未动），与尺子甲同因 —— 元红路要能在进程内
    直接对「现算面」注入已知缺陷（多一枚出口 / 基线多一枚 / 基线改一个数）而不必嵌套跑本子命令。
    """
    d_off = []
    for fn in sorted(set(face) | set(baseline)):
        now, base = face.get(fn, {}), baseline.get(fn, {})
        if fn not in baseline:
            d_off.append(u"%s 现算 %d 处（%s）而册内没有这个文件 ⇒ 新增取 2 出口没进基线"
                         % (fn, sum(now.values()), u" · ".join(u"%s=%d" % (k, v) for k, v in sorted(now.items()))))
        elif fn not in face:
            d_off.append(u"%s 册内登记 %d 处而现算取不到 ⇒ 册在替一个已消失的面占名额" % (fn, sum(base.values())))
        else:
            for k in sorted(set(now) | set(base)):
                if now.get(k, 0) != base.get(k, 0):
                    d_off.append(u"%s/%s 现算 %d ≠ 基线 %d" % (fn, k, now.get(k, 0), base.get(k, 0)))

    return d_off

def ruler_patch_ineffective(patches, got):
    u"""尺子乙【patch 生效自检】的比对半段：patch 类红路里**拿到退码 9** 的 ⇒ 返回其 id 清单（空 = 全部生效）。

    第一百三十五刀（候选④附之二）：整体从 `run_self_red` 搬进函数，判据一字未动 —— 与尺子甲/丁同因，
    元红路探针要能在进程内对「当轮读数」注入已知缺陷（把某条 patch 类红路的退码改成 9）而不必嵌套跑本子命令。
    搬动前原样照登（旧行逐字未改）：`nine = [rd["id"] for rd in patches if got[rd["id"]][0] == 9]`
    """
    nine = [rd["id"] for rd in patches if got[rd["id"]][0] == 9]
    return nine


def ruler_forbid_bite(rd, out):
    u"""尺子丙【禁字现形】的第一半段：该条在册禁字里哪些真出现在**该条自己的印面**里 ⇒ 命中清单。

    第一百三十五刀（候选④附之二）：从 `run_self_red` 的逐条循环里搬出，判据一字未动 —— 与尺子乙同因。
    搬动前原样照登（旧行逐字未改）：`bite = [m for m in rd.get("must_not", ()) if m in out]`
    """
    bite = [m for m in rd.get("must_not", ()) if m in out]
    return bite


def ruler_forbid_lines(rid, bite, got):
    u"""尺子丙【禁字现形】的第二半段：每枚现形的禁字给一行解释句 ⇒ **只返回那些详情行**。

    第一百三十五刀（候选④附之二）：从 `run_self_red` 的逐条循环里搬出，判据一字未动 —— 搬的只有那段双层
    `for`（含 `why` 这个局部名，逐行只差缩进层级），`禁字现形 = …` 那一行**摘要**留在调用点 ⇒ 印面一字不动。
    解释句两支就是尺子丙的判读：该串**也在**正对照健康面 = 断言比判决树更严（禁字选成了通用字面），
    **不在** = 禁的是别的支路 ⇒ 坐实该条走错支路。
    """
    out = got[rid][1]
    why = []
    for m in bite:
        for i, ln in enumerate(out.split(u"\n"), 1):
            if m in ln:
                why.append(u"尺子丙：第 %d 行命中禁字「%s」：该串%s ⇒ 命中行 %s" % (
                    i, m,
                    u"也在正对照健康面（⇒ 断言比判决树更严，换成点名形式或删掉）"
                    if m in got[u"G0"][1]
                    else u"不在正对照健康面（⇒ 禁的是别的支路，坐实走错支路）",
                    ln.strip()[:110]))
                break
    return why


# 第一百三十三刀（候选④附 · 元红路进册）：上一刀给「判据」造了红路，本刀给**尺子**造红路 ——
#   尺子甲/丁的断言若恒真（例如比对函数写错、永远返回空清单），上面所有的绿字都会静默变成零信息量。
#   形态与在册红路同构：每枚探针把**已知缺陷**注入尺子的输入，断言 = 缺陷必须被抓到且点名逐字命中；
#   另配良性探针（不注入 ⇒ 必须零判红），否则「探针恒红」也是一种失效。全部探针在 `--self-red` 进程内跑。
META_PROBES = [
    dict(id=u"M0a", name=u"良性 · 不扰动 ⇒ 尺子丁必须零判红", kind=u"benign-ding", benign=True,
         expect=u"", n_expect=0),
    dict(id=u"M0b", name=u"良性 · 不扰动 ⇒ 尺子甲必须零判红", kind=u"benign-jia", benign=True,
         expect=u"", n_expect=0),
    # 第一百三十五刀（候选④附之二）：尺子乙/丙也各有良性探针 —— 探针恒红同样是失效，不注入必须零判红
    dict(id=u"M0c", name=u"良性 · 不扰动 ⇒ 尺子乙必须零判红", kind=u"benign-yi", benign=True,
         expect=u"", n_expect=0),
    dict(id=u"M0d", name=u"良性 · 不扰动 ⇒ 尺子丙必须零判红", kind=u"benign-bing", benign=True,
         expect=u"", n_expect=0),
    # 尺子丁三枚：现算面多一枚未登记出口 / 基线多登记一个已消失的面 / 基线把某个函数的条数改 1
    dict(id=u"M1", name=u"丁 · 多一枚未登记的取 2 出口", kind=u"ghost-file", benign=False,
         expect=u"而册内没有这个文件", n_expect=1),
    dict(id=u"M2", name=u"丁 · 基线登记一个现算取不到的文件", kind=u"ghost-baseline", benign=False,
         ghost_file=u"gone_face.py", ghost_tally={u"ghost": 1},
         expect=u"册在替一个已消失的面占名额", n_expect=1),
    dict(id=u"M3", name=u"丁 · 基线把 run 的条数改 1", kind=u"count-off", benign=False,
         fn=u"run", delta=-1, expect=u"≠ 基线", n_expect=1),
    # 尺子甲两枚：撤掉一条在册豁免（⇒ 按构造必然串味）/ 凭空登记一条不存在的兑现（⇒ 过期登记）
    dict(id=u"M4", name=u"甲 · 撤掉 R7 的在册豁免", kind=u"unregister", benign=False, rid=u"R7",
         expect=u"的专属串出现在", n_expect=2),
    dict(id=u"M5", name=u"甲 · 凭空登记 R8 的 own 也在 R2 现形", kind=u"bogus-register", benign=False,
         rid=u"R8", add=u"R2", expect=u"过期登记", n_expect=1),
    # 第一百三十五刀（候选④附之二）：尺子乙一枚（某条 patch 类红路退码改 9 ⇒ 必须点名该条）
    #   + 尺子丙两枚（该条自己的禁字塞进该条印面 ⇒ 必须点名该串；健康面本有的串登记成禁字 ⇒ 解释句必须走「也在」那一支）
    dict(id=u"M6", name=u"乙 · 某条 patch 类红路退码改成 9", kind=u"patch-to-nine", benign=False,
         rid=u"R3", expect=u"R3", n_expect=1),
    dict(id=u"M7", name=u"丙 · 某条自己的禁字塞进该条印面", kind=u"forbid-inject", benign=False,
         rid=u"R5", mi=0, expect=u"", n_expect=1),   # expect 运行时现算 = 该条在册 must_not[0]（不把在册字面抄进探针）
    dict(id=u"M8", name=u"丙·反手 · 健康面本有的串登记成禁字", kind=u"forbid-healthy", benign=False,
         rid=u"R5", add=u"\u2b50第一百一十五刀起本段是判据", expect=u"也在正对照健康面", n_expect=1),
]


def run_meta_probes(roads, got, face):
    u"""尺子的尺子（第一百三十三刀 · 候选④附）：在册元红路一条命令重跑。

    每枚探针只动**尺子的输入**（当轮读数 `got` / `face`、在册册、基线），一个字都不动真件、不起子进程、
    也绝不嵌套 `--self-red`（嵌套会把尺子甲对全册的交叉检查套娃递归）。判据：注红探针必须抓到且点名，
    良性探针必须零判红；两者一律以「判红处数 == 在册期望数」为准（多抓一处也算未过，防探针钝到通吃）。
    """
    def roads_with(rid, field, add=None, drop=False):
        """在册红路的**影子副本**：只改探针要注入的那一处字段，真册一个字不动。"""
        rs = [dict(r) for r in roads]
        for r in rs:
            if r[u"id"] == rid:
                if drop:
                    r.pop(field, None)
                else:
                    r[field] = tuple(list(r.get(field, ())) + [add])
        return rs

    def road_of(rs, rid):
        u"""按 id 取一条（真册与影子副本都用它，影子副本之外的字段一个字不动）。"""
        return [r for r in rs if r[u"id"] == rid][0]

    def got_with(rid, rc=None, extra=None):
        u"""当轮读数的**影子副本**：只改一条（改退码 / 往该条 stdout 末尾追加一行），真读数一个字不动。

        第一百三十五刀：尺子乙的输入是「各条退码」、尺子丙的输入是「各条 stdout」⇒ 探针注入点就在这两样上，
        与 `roads_with` 同一条纪律 —— 改影子、不改真读数，探针跑完真印面照登。
        """
        gs = dict(got)
        rc0, out0, err0 = got[rid]
        gs[rid] = (rc0 if rc is None else rc,
                   out0 if extra is None else out0 + u"\n" + extra + u"\n", err0)
        return gs

    outs, bad, passed = [], [], 0
    tmp = Path(tempfile.mkdtemp(prefix=u"gv_metared_"))
    work = tmp / u"work"        # 注红探针的临时 tools 目录：单独一层 ⇒ 父目录是本次新建的，不受 /tmp 残留影响
    work.mkdir(parents=True, exist_ok=True)
    try:
        for pb in META_PROBES:
            diff = []
            if pb[u"kind"] == u"benign-ding":
                diff = ruler_exit2_diff(face, EXIT2_BASELINE)
            elif pb[u"kind"] == u"benign-jia":
                oh, lk, rg, st, nr = ruler_own_cross(roads, got)
                diff = oh + lk + st
            elif pb[u"kind"] == u"ghost-file":
                me = Path(__file__).resolve()      # 真件副本进临时目录 ⇒ 已登记的那枚文件面保持全等，只多一枚幽灵
                shutil.copy(str(me), str(work / me.name))
                (work / u"ghost_exit2.py").write_text(u"def f():\n    return 2\n", encoding=u"utf-8")
                diff = ruler_exit2_diff(exit_surface_audit(work), EXIT2_BASELINE)
            elif pb[u"kind"] == u"ghost-baseline":
                base = dict(EXIT2_BASELINE)
                base[pb[u"ghost_file"]] = dict(pb[u"ghost_tally"])
                diff = ruler_exit2_diff(face, base)
            elif pb[u"kind"] == u"count-off":
                base = dict(EXIT2_BASELINE)
                base[Path(__file__).name] = dict(base[Path(__file__).name])
                base[Path(__file__).name][pb[u"fn"]] = base[Path(__file__).name][pb[u"fn"]] + pb[u"delta"]
                diff = ruler_exit2_diff(face, base)
            elif pb[u"kind"] == u"unregister":
                oh, lk, rg, st, nr = ruler_own_cross(
                    roads_with(pb[u"rid"], u"own_also_in", drop=True), got)
                diff = oh + lk + st
            elif pb[u"kind"] == u"bogus-register":
                oh, lk, rg, st, nr = ruler_own_cross(
                    roads_with(pb[u"rid"], u"own_also_in", pb[u"add"]), got)
                diff = oh + lk + st
            elif pb[u"kind"] == u"benign-yi":
                diff = ruler_patch_ineffective([r for r in roads if r[u"kind"] == u"patch" and r[u"id"] != u"G0"], got)
            elif pb[u"kind"] == u"benign-bing":
                diff = []
                for r0 in roads:
                    diff += ruler_forbid_lines(r0[u"id"], ruler_forbid_bite(r0, got[r0[u"id"]][1]), got)
            elif pb[u"kind"] == u"patch-to-nine":
                diff = ruler_patch_ineffective([r for r in roads if r[u"kind"] == u"patch" and r[u"id"] != u"G0"],
                                               got_with(pb[u"rid"], rc=9))
            elif pb[u"kind"] == u"forbid-inject":
                m = road_of(roads, pb[u"rid"])[u"must_not"][pb[u"mi"]]      # 该条**自己的**在册禁字，现算取 ⇒ 不抄在册字面
                g1 = got_with(pb[u"rid"], extra=m)                          # 影子读数：把它塞进该条自己的印面
                diff = ruler_forbid_lines(pb[u"rid"], ruler_forbid_bite(road_of(roads, pb[u"rid"]),
                                            g1[pb[u"rid"]][1]), g1)
                pb = dict(pb)                                               # 影子探针：期望点名 = 刚注入的那一枚串
                pb[u"expect"] = m
            elif pb[u"kind"] == u"forbid-healthy":
                rd0 = road_of(roads_with(pb[u"rid"], u"must_not", pb[u"add"]), pb[u"rid"])
                diff = ruler_forbid_lines(pb[u"rid"], ruler_forbid_bite(rd0, got[pb[u"rid"]][1]), got)
            else:
                bad.append(u"%s：探针类型 %s 不在册 ⇒ 探针本身失效" % (pb[u"id"], pb[u"kind"]))
                outs.append(u"%s %-30s 🚨探针类型不在册" % (pb[u"id"], pb[u"name"][:30]))
                continue
            hits = [x for x in diff if pb[u"expect"] and pb[u"expect"] in x] if pb[u"expect"] else []
            ok = len(diff) == pb[u"n_expect"] and len(hits) == pb[u"n_expect"]
            if ok:
                passed += 1
            else:
                bad.append(u"%s（%s）：判红 %d 处（期望 %d）点名命中 %d 处（期望 %d 且须含「%s」）%s"
                           % (pb[u"id"], pb[u"name"], len(diff), pb[u"n_expect"], len(hits),
                              pb[u"n_expect"], pb[u"expect"] or u"（良性 ⇒ 不许有判红）",
                              (u" ｜实收：%s" % u" · ".join(x[:70] for x in diff)) if diff else u""))
            outs.append(u"%s %-30s %s 判红%d(期%d) 点名%d/%d ⇒ %s"
                        % (pb[u"id"], pb[u"name"][:30],
                           u"良性" if pb[u"benign"] else u"注红",
                           len(diff), pb[u"n_expect"], len(hits), pb[u"n_expect"],
                           u"过" if ok else u"🚨" + u" ｜".join(b for b in bad if b.startswith(pb[u"id"]))))
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)
    return bad, outs, passed


def run_self_red():
    """`--self-red` = 在册红路一条命令重跑 + 判据字面本身过机检（尺子甲专属串 / 尺子乙 patch 生效）。"""
    reds = [r for r in RED_ROADS if r["id"] != u"G0"]
    patches = [r for r in RED_ROADS if r["kind"] == u"patch" and r["id"] != u"G0"]
    print(u"── 红路在册回归（--self-red · 第一百二十八刀 · 一个子进程只造一个红 · 期望值 = 第一百二十七刀实测照登）──")
    print(u"  在册红路 %d 条（patch 类 %d · argv 类 %d）+ 正对照 1 条（一字未 patch 必须 rc=0）"
          % (len(reds), len(patches), len(reds) - len(patches)))
    print(u"  退出码口径：1 = 判据红 · 2 = 操作错误 · 9 = patch 没落到真名上（尺子乙）⇒ 三者不许混")
    got = {}
    tmp = tempfile.mkdtemp(prefix="gv_selfred_")
    try:
        for rd in RED_ROADS:                      # 一个进程只造一个红 ⇒ 不存在跨 case 残留
            got[rd["id"]] = _road_run(rd, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bad = []
    for rd in RED_ROADS:
        rc, out, err = got[rd["id"]]
        why = []
        if rc != rd["rc"]:
            why.append(u"退出码 %d ≠ 期望 %d%s" % (rc, rd["rc"], u"（尺子乙抓到：patch 没落到真名上）" if rc == 9 else u""))
        n = out.count(u"\n")
        if n != rd["lines"]:
            why.append(u"stdout %d 行 ≠ 期望 %d 行" % (n, rd["lines"]))
        miss = [m for m in rd["must"] if m not in out]
        if miss:
            why.append(u"点名缺 = %s" % u" · ".join(miss))
        bite = ruler_forbid_bite(rd, out)      # 第一百三十五刀：比对半段搬进尺子丙（判据一字未动，旧行照登在函数 docstring）
        if bite:
            why.append(u"禁字现形 = %s" % u" · ".join(bite))
            why += ruler_forbid_lines(rd["id"], bite, got)   # 同上：详情行搬走，摘要行留在原位 ⇒ 印面一字不动
        if err.strip():
            why.append(u"stderr %d 字节（在册各条当时的读数都是 0 字节）" % len(err.encode("utf-8")))
        if why:
            bad.append(u"%s：%s" % (rd["id"], u" ｜".join(why)))
        print(u"  %s %-40s rc=%-1d(期%-1d) %d行(期%d) 点名%d/%d 禁字%d ⇒ %s"
              % (rd["id"], rd["name"][:40], rc, rd["rc"], n, rd["lines"],
                 len(rd["must"]) - len(miss), len(rd["must"]), len(bite), u"过" if not why else u"🚨" + u" ｜".join(why)))
    # ── 尺子甲：专属串交叉 = 判据字面本身过机检（命中点名 ≠ 命中通用字面）──
    # 第一百三十三刀（候选④附）：上面那 24 行（含原注释）整体搬进 `ruler_own_cross`，判据一字未动 ——
    #   搬动只为让元红路探针能驱动同一段比对。旧措辞与逐行判据照登在该函数体内，本行以下只剩调用。
    own_hit, leak, reg_ok, stale, n_reg = ruler_own_cross(RED_ROADS, got)
    # 第一百三十二刀旧措辞（照登不删 · 那一版没有「有意包含」这一档 ⇒ 多因面按构造必然被判成串味）：
    # print(u"  ── 尺子甲 · 专属串交叉（本刀真正的新增量）：专属串没命中自身 %d 条 ｜跨条串味 %d 处 ⇒ 都为 0 才算这 %d 个串真在点名"...)
    print(u"  ── 尺子甲 · 专属串交叉（第一百三十二刀起加一档在册豁免）：专属串没命中自身 %d 条 ｜跨条串味 %d 处 "
          u"｜有意包含登记 %d 处（兑现 %d · 🚨过期 %d）⇒ 前两者为 0 且登记全部兑现，才算这 %d 个串真在点名"
          u"（裸「🚨」「对不上」这类通用字面一进这条就被拦下 = 第一百二十七刀第八次第三口的成因）"
          % (len(own_hit), len(leak), n_reg, len(reg_ok), len(stale), len(RED_ROADS)))
    for x in own_hit + leak + stale:
        print(u"    🚨%s" % x)
    # ── 尺子甲·补（第一百二十九刀 · 上一刀候选①）：own 独立来源 —— 全静态，不起子进程 ──
    v1, v2, v3, refs = own_source_audit(RED_ROADS)
    print(u"  ── 尺子甲·补 · own 独立来源（第一百二十九刀 · 全静态不起子进程）：补1 own 与本条点名串同源 %d 条 "
          u"｜补2 own 与本条禁字同源 %d 条 ｜补3 own 两两同源 %d 处 ⇒ 都为 0 才算这 %d 个专属串是本条断言字面"
          u"**之外**的独立证据（own 抄自己的 must ⇒「命中自身 + 别处 0 次」按构造必真 = 零信息量）"
          % (len(v1), len(v2), len(v3), len(RED_ROADS)))
    print(u"        补4 只报不判（own 与**别条**断言字面互含 = 分支鉴别器本身，判红会把鉴别器一起判掉）：现算 %d 处%s"
          % (len(refs), (u"：" + u" · ".join(refs)) if refs else u""))
    for x in v1 + v2 + v3:
        print(u"    🚨%s" % x)
    nine = ruler_patch_ineffective(patches, got)   # 第一百三十五刀：比对半段搬进尺子乙（判据一字未动，旧行照登在函数 docstring）
    print(u"  ── 尺子乙 · patch 生效自检：patch 类 %d 条里拿到达退码 9 的 %d 条 ⇒ 0 才算 patch 真落在被读的那个名字上"
          u"（第一百二十七刀第八次第二口 = 把 patch 打在多一个 S 的孤儿名上、拿到 rc=0 冒充「机制不成立」）"
          % (len(patches), len(nine)))
    for r in RED_ROADS:
        if r["kind"] == u"patch" and r["id"] != u"G0":
            print(u"    %s effect = %s ⇒ 生效" % (r["id"], r["effect"]))
    # ── 尺子丁 · rc=2 出口面棘轮（第一百三十二刀 · 候选⑥另一半）：全静态 AST 现算，不起子进程 ──
    face = exit_surface_audit()
    tot = sum(sum(v.values()) for v in face.values())
    base_tot = sum(sum(v.values()) for v in EXIT2_BASELINE.values())
    # 第一百三十三刀：同上 —— 比对半段搬进 `ruler_exit2_diff`（判据一字未动），现算面与总数打印留在原位。
    d_off = ruler_exit2_diff(face, EXIT2_BASELINE)
    print(u"  ── 尺子丁 · rc=2 出口面棘轮（第一百三十二刀 · 全静态 AST 现算）：全库取 2 的出口 = %d 处，"
          u"基线（写死在册）= %d 处 ⇒ 逐文件逐函数全等才算过：「跑不成」的出口每多一处，"
          u"就多一个能冒充「判据红」的口子（第一百二十五刀那一口 = 崩掉拿 2 冒充 1）"
          u"（在册 = %s）" % (tot, base_tot,
          u" · ".join(u"%s: %s" % (f, u" ".join(u"%s=%d" % (k, v) for k, v in sorted(EXIT2_BASELINE[f].items())))
                      for f in sorted(EXIT2_BASELINE))))
    for fn in sorted(face):
        print(u"        %-24s %d 处 ｜%s" % (fn, sum(face[fn].values()),
              u" · ".join(u"%s=%d" % (k, v) for k, v in sorted(face[fn].items()))))
    for x in d_off:
        print(u"    🚨%s" % x)
    # ── 尺子的尺子 · 元红路在册回归（第一百三十三刀 · 候选④附）：进程内跑，零子进程 ──
    meta_bad, meta_outs, meta_pass = run_meta_probes(RED_ROADS, got, face)
    n_benign = sum(1 for p in META_PROBES if p[u"benign"])
    print(u"  ── 尺子的尺子 · 元红路在册回归（第一百三十三刀 · 进程内零子进程）：在册探针 %d 枚 = 良性 %d 枚"
          u"（不扰动 ⇒ 必须零判红）+ 注红 %d 枚（已知缺陷 ⇒ 必须抓到且点名）⇒ 全过 %d/%d 才算上面那几把尺子"
          u"真在比对（红路的红路从此不活在 /tmp 一次性脚本里，改坏尺子甲/丁 ⇒ 本段直接 exit 1）"
          % (len(META_PROBES), n_benign, len(META_PROBES) - n_benign, meta_pass, len(META_PROBES)))
    for ln in meta_outs:
        print(u"    %s" % ln)
    for x in meta_bad:
        print(u"    🚨元红路 %s" % x)
    bad += [u"尺子的尺子：元红路探针未过 = %s" % u" ｜".join(meta_bad)] if meta_bad else []
    bad += [u"尺子甲：专属串没命中自身 = %s" % u" · ".join(own_hit)] if own_hit else []
    bad += [u"尺子甲：跨条串味 = %s" % u" · ".join(leak)] if leak else []
    bad += [u"尺子甲·补1 own 与本条点名串同源 = %s" % u" ｜".join(v1)] if v1 else []
    bad += [u"尺子甲·补2 own 与本条禁字同源 = %s" % u" ｜".join(v2)] if v2 else []
    bad += [u"尺子甲·补3 own 两两同源 = %s" % u" ｜".join(v3)] if v3 else []
    bad += [u"尺子乙：patch 未生效 = %s" % u" · ".join(nine)] if nine else []
    bad += [u"尺子甲·在册豁免过期 = %s" % u" ｜".join(stale)] if stale else []
    bad += [u"尺子丁：rc=2 出口面与基线不符 = %s" % u" ｜".join(d_off)] if d_off else []
    if bad:
        print(u"  🚨红路在册回归未过 %d 处 ⇒ 判据红（exit 1）：这些红路是「改错了东西」的凭据，"
              u"它们不红就是判据失效，不许把这一段从 fail 里摘出去灭灯" % len(bad))
        for b in bad:
            print(u"    %s" % b)
        return 1
    print(u"  → 红路在册回归 = %d 条红路 + 1 条正对照 ⇒ %d/%d 全过 ⇒ 判据绿（exit 0）"
          u"（门数仍是六道，红路本身跑的是默认路与 %d 条操作错误路（现算 = 在册 rc=2 的红路条数），"
          u"归档件一个字节没碰）"
          % (len(reds), len(RED_ROADS), len(RED_ROADS), sum(1 for r in reds if r["rc"] == 2)))
    return 0


def outs_get(got, rid):
    """从 `(rc, stdout, stderr)` 里取 stdout —— 只为尺子甲读字面，不另存一份真源。"""
    return got[rid][1]


def main(argv=None):
    """⭐第一百二十五刀（候选②另一半）：`main` 从此只做一层崩兜底，读数逻辑整体搬进 `run()`（一字未动）。
    未预期异常 ⇒ traceback 照进 stderr（诊断不许因为换码而丢）+ stdout 点名一行 + 取 `2`；`1` 只由 `run()` 里的
    E 段判据给出。`SystemExit` 不属 `Exception` ⇒ 上面那几处 `return` 与判据红的退出路径一律不受影响。"""
    try:
        return run(argv)
    except Exception as e:
        traceback.print_exc()
        print(u"🚨工具内部异常：%s: %s ⇒ 退出码取 2 = 操作错误（不是 1 = 判据红）：崩掉不许冒充判据红"
              % (type(e).__name__, e))
        return 2


def run(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        extra, pair, self_red = parse_opts(argv)
    except ValueError as e:
        print(u"🚨参数用法错误：%s" % e)
        print(usage_text())
        return 2
    if pair:
        return do_pair(pair[0], pair[1])
    missing = [p for p in extra if not (ROOT / norm_scan_path(p)).is_file()]
    # ⭐第一百三十二刀（上一刀候选⑥ · 用户点头）：读数之前那三条 rc=2 理由**一次算齐、一次点齐**。
    #   `list_files` 从「缺件支路之后」提到「任何打印之前」，且传进去的 extra **剔掉读不到的那些** ⇒ 读不到的件
    #   不许混进「显式并入 N 件」那句（拿缺件冒充并入 = 打印面说谎 ⇒ R11 / R12 的禁字「显式并入」就钉这一条）。
    #   默认路（不给 `--extra`）`missing` 恒空 ⇒ 这一句与改前逐字节同（判决树 P2 / P4 凭 md5 对账）。
    names, src, merged, skipped = list_files([p for p in extra if p not in missing])
    guards = guard_reasons(src, names, merged)
    if missing:
        print(u"🚨--extra 指的文件读不到：%s ⇒ 一条都不跑" % u" · ".join(missing))
        if guards:
            print(u"  ⭐本次同时触发 %d 条操作错误理由 ⇒ 一次点齐（第一百三十二刀 · 改前只点第一条 = 少报 %d 条）：%s"
                  % (len(guards) + 1, len(guards), u" · ".join((u"缺件",) + tuple(g for g, _ in guards))))
        for _name, _line in guards:
            print(_line)
        print(u"  退出码取 2 = 操作错误，与 1 = 判据红是两件事：把「没跑成」混进「跑出来是红」= 拿判据的面子遮操作的漏")
        return 2
    print("E 段 = 表 3 印面可复算性对账（第一百一十四刀）· 扫描集口径 = %s · 件数 %d（现算不写死）" % (src, len(names)))
    # ⭐第一百二十四刀（上一刀候选①）：两道闸都在**读数之前** ⇒ 一张全 `0` 的绿面根本没有机会被印出来
    # 第一百二十四刀旧措辞（照登不删 · 那一版降级**只点名不改码** ⇒ 现算 `rc=0` = 绿，凭据 /tmp/k125/base_q11.txt）：
    # print(u"  🚨口径降级点名：…⇒ 下面若有读数，它们**不是归档凭据**" % (src, PRIMARY_SRC))
    # ⭐第一百三十二刀（候选⑥）：上面第一百二十四刀那两段 print 的**措辞逐字**搬进 `guard_reasons()`（旧字不删 =
    #   搬动不是删改，册外无副本），本处只剩「把已算齐的理由逐行印出来 + 取 2」⇒ 缺件那一条不再吞掉这两条。
    if guards:
        for _name, _line in guards:
            print(_line)
        return 2
    # ⭐第一百二十八刀（上一刀候选①）= 红路在册回归。分支放在两道闸**之后** ⇒ 退化环境里先取 2 = 操作错误，
    #   不会拿「九条红路全红」冒充「判据红」= 第一百二十四刀「rc 说了算」的同一条口径。
    if self_red:
        return run_self_red()
    print("口径：只用表 3 那一列**按该件自家印面位宽**复算逆序对数/判定/首尾差，与自检行印的面值对账；该位宽下相等不算逆序；剔档 = 去掉 rho=1。")
    # 第一百一十四刀旧口径（位宽写死 4 位；第一百二十一道出口 A 后对新那一代就是错数 ⇒ 现算，旧句照登于此）：
    # print("口径：只用印面 4 位列复算逆序对数/判定/首尾差，与自检行印的 6 位内部值对账；4 位下相等不算逆序；剔档 = 去掉 rho=1。")
    # 第一百一十四刀旧打印（照登不删）：print("🚨本段只报不判 ⇒ 恒 exit 0（不升判据的理由见脚本头注释）。")
    print("⭐第一百一十五刀起本段是判据：现算入集必须与在册豁免册逐条全等，否则 exit 1（口径见脚本头）。")
    # ⭐第一百三十四刀（候选②后半 · 用户点头）= 扫描集口径**自己的**盲区读数，只报不判：
    #   上面「扫描集口径 = 受版本控制」那句从来是对的 ⇒ 本行不改它一个字，只在它后面补一句「除此之外还有几张我没看」
    #   ⇒ 放在三道 rc=2 早退**之后**：一条读数都没印的面上印「本轮对 K 张零主张」= 另一种谎（判决树 P3 那七支背书）
    print(u"  ⭐自反性读数（第一百三十四刀 · 只报不判）：工作树 `results/` 下有 %d 张 .txt **没进本轮扫描集**"
          u"（扫描集口径 = 受版本控制 ⇒ 上面全部读数对它们零主张；要验 = 先 git add 或走 --extra 逐件并进"
          u"；0 也照印 = 「没这条读数」与「读数是 0」不是一回事）" % blindspot_count(names))
    # ⭐第一百二十三刀（上一刀候选④）：并入点名只在给了 --extra 时打印 ⇒ 默认输出逐字节不变（凭 md5 对账）
    if merged:
        print(u"  ⭐--extra 显式并入 %d 件：%s" % (len(merged), u" · ".join(merged)))
        print(u"  🚨这批**不是受版本控制的归档件** ⇒ 读数只作「入库前预验」，不许当归档凭据、不许进台账作已归档读数")
    if skipped:
        print(u"  ⭐--extra 去重跳过 %d 件（同一物理文件已在受版本控制清单里 ⇒ 数两遍就是假增分母）：%s"
              % (len(skipped), u" · ".join(skipped)))
    hit = []
    judged = []
    n_read = 0
    n_mismatch = 0
    n_flag_flip = 0
    max_dev = 0.0
    max_dev_where = ""
    tot_eq = 0
    tot_lost = 0
    tot_decl = 0
    # 第一百一十八刀候选③ = 四套分母全部现算（甲乙丙丁各问各的，见下面的分母口径对照）
    files_read = set()
    len_full = {}        # 乙：仅全档行，按档数分布的行数
    d_en = 0             # 乙的分母（档对数）
    len_all = {}         # 丙：含剔档的全部序列，按档数分布的行数
    d_incl = 0           # 丙的分母
    eq6 = 0              # 丙的分子：6 位印面同值的档对
    lt1e5 = 0            # 丙的分子：|差| < 1e-5 的档对
    mind = None          # 丙的分子：非零最小差（坍缩余量）
    fu_files = 0         # 丁：带附表件数
    fu_cells_tot = 0
    ex_cells_tot = ex_eq_tot = ex_flip_tot = 0   # 丁的第三口径（剔掉平凡档）· 第一百二十六刀
    ex_col = [0, 0, 0]
    tv_cells_tot = tv_eq_tot = 0                 # 平凡档那一侧独立计数（给自洽等式用，不是第二套分子）
    tv_col = [0, 0, 0]
    ex_files = 0
    fu_eq_tot = 0
    fu_flip_tot = 0
    fu_len = {}
    fu_col = [0, 0, 0]
    fu_flip_col = [0, 0, 0]
    by_yashu = {}        # 丁的第二口径：按印面押数去重（同一枚押数只算第一件）
    gen_tally = {}       # 印面位宽代际（现算）：位宽 -> 件数。第一百二十一道出口 A 后库里必然两代并存
    gen_mixed = []       # 同一件里数出多种位宽 = 结构变化 ⇒ 现形，不挑一个用
    # 戊套（第一百一十九刀候选② · 用户裁决 = 三选一取中项）：把「外人只有印面」这件事做到 6 位那一层
    w_files = set()      # 戊的分母（件）
    w_read = 0           # 戊的分母（行）= 读得到印面序列且长度与表 3 对得上的读数行
    w_pairs = 0          # 戊的分母（档对，含剔档行）
    w_mismatch = 0       # 戊-1 分子：照印面 6 位面值复算，逆序数或判定与自检行印的不符
    w_flip = 0           #   （判定翻面单列一行报，仍属戊-1 那一格）
    w_tot_bad = 0        # 戊-2 分子：自检行印的「共 N 对」!= C(序列长度, 2) ⇒ 它自己没自证
    w_z1 = 0             # 戊-3 分子：序列里含 >=1 枚归零面值的行
    w_z2 = 0             # 戊-3 分子：含 >=2 枚（第一枚是 rho=1 平凡档 ⇒ 第二枚才是新闻）
    w_z_nt = 0           # 戊-4 分子：归零面值落在 `rho != 1` 的**非平凡档**上的行 ⇒ 真有一个非平凡档落进归零窗
    w_nt_rows = []       # 上面那一条的点名（谁、哪个口径、第几档）
    w_nz_pairs = 0       # 戊-5 分母：两枚都非归零的档对
    w_min_nz = None      # 戊-5 分子：这些档对里非零差的最小值（与 FACE6_ULP 比 ⇒ 6 位取整自身还剩多少余量）
    # 己套（第一百二十刀候选③ · 三批点名点位对照）：三批点位一律**运行时现算**，件名一个都不许写死
    bpts = {"甲": [], "丁": [], "戊": []}   # 每条 = dict(file/kind/side/rho/E/phi/n)，rho 为空串 = 这一枚没有 rho 坐标
    bkou_miss = set()    # 读不到「考核位口径」行的件 ⇒ 物理点位级对不上账的只能是这一批
    b6face = {"A": [], "B": []}      # 量级机制用：全档行自检行那串 6 位面值，按侧分堆（剔档是全档子集 ⇒ 不重复计）
    b6zero = {"A": [0, 0], "B": [0, 0]}   # [平凡档 rho=1 的归零面值枚数, 非平凡档归零面值枚数]
    bzero_rho = {}         # 己套结构性互斥自检用：{(件, 侧): {6 位面值恰为归零面值的那些档的 rho 坐标}}（只记全档行）
    for rel in names:
        try:
            text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print("  🚨读不到 %s：%s" % (rel, e))
            continue
        if "阶梯自检" not in text:
            continue
        wf = face_width(text)                # 这一件表 3 的印面位宽（现算 ⇒ 印行不许对新代说谎）
        pE, pphi, pn = point_meta(text)      # 己套坐标（现算）
        if pn is None:
            bkou_miss.add(Path(rel).name)
        fc = fu_cells(text)                    # 丁：格级（无附表的件返回 None ⇒ 不进丁的分母）
        if fc is not None:
            fu_files += 1
            fu_cells_tot += fc[0]
            fu_eq_tot += fc[1]
            fu_flip_tot += fc[2]
            fu_len[fc[0]] = fu_len.get(fc[0], 0) + 1
            ex_cells_tot += fc[6][0]
            ex_eq_tot += fc[6][1]
            ex_flip_tot += fc[6][2]
            tv_cells_tot += fc[7][0]
            tv_eq_tot += fc[7][1]
            if fc[6][0]:
                ex_files += 1
            for _k in range(3):
                ex_col[_k] += fc[6][3][_k]
                tv_col[_k] += fc[7][2][_k]
            for _k in range(3):
                fu_col[_k] += fc[3][_k]
                fu_flip_col[_k] += fc[4][_k]
            ym = YASHU_RE.search(text)
            key = ym.group(1) if ym else rel
            if key not in by_yashu:
                by_yashu[key] = (fc[0], fc[1], fc[2])
            for (fsd, frho, fcol, fsame) in fc[5]:
                bpts["丁"].append(dict(file=Path(rel).name, kind="附表", side=fsd,
                                       rho=rho_key(frho), rk=frozenset([rho_key(frho)]),
                                       E=pE, phi=pphi, n=pn, col=fcol, face=fsame))
        gen_tally[width_txt(wf)] = gen_tally.get(width_txt(wf), 0) + 1
        if len(wf) != 1:
            gen_mixed.append("%s（%s）" % (Path(rel).name, width_txt(wf)))
        rows = table3_rows(text)
        if not rows:
            print("  🚨%s 有自检行但表 3 没解析出数据行 ⇒ 本件跳过（口径不符，不是判红）" % rel)
            continue
        per = []
        for kind in ("全档", "剔档"):
            for side in ("A", "B"):
                sel = [x for x in sorted(rows, key=lambda x: x[1]) if x[0] == side]
                if kind == "剔档":
                    sel = [x for x in sel if not is_trivial_rho(x[1])]   # 第一百二十六刀：裸写 != 1.0 收拢进 is_trivial_rho，语义一字未动
                vals = [x[2] for x in sel]
                rhos = [x[1] for x in sel]
                pr = printed_selfcheck(text, kind, side)
                if pr is None:
                    per.append("      %s/%s：🚨没找到印面自检行（结构变化？）" % (kind, side))
                    continue
                if len(pr["seq"]) != len(vals):
                    per.append("      %s/%s：🚨印面序列 %d 个 vs 表 3 数据行 %d 个 ⇒ 长度不符，跳过数值对账"
                               % (kind, side, len(pr["seq"]), len(vals)))
                    continue
                n_read += 1
                files_read.add(rel)
                # 丙：6 位印面序列逐对（谓词在 6 位，与乙的 4 位谓词不是同一件事）
                k6 = len(pr["seq"])
                len_all[k6] = len_all.get(k6, 0) + 1
                d_incl += k6 * (k6 - 1) // 2
                for _i in range(k6):
                    for _j in range(_i + 1, k6):
                        dd2 = abs(pr["seq"][_i] - pr["seq"][_j])
                        if dd2 < 1e-9:
                            eq6 += 1
                        if dd2 < 1e-5:
                            lt1e5 += 1
                        if dd2 > 0 and (mind is None or dd2 < mind):
                            mind = dd2
                # ── 戊套读数（只报不判 · 谓词只许吃印面面值）──
                fa6 = pr["faces"]
                v6 = [float(x) for x in fa6]
                if kind == "全档":
                    b6face[side] += v6
                    for _i, _f in enumerate(fa6):
                        if _f == ZERO_FACE:
                            b6zero[side][0 if is_trivial_rho(rhos[_i]) else 1] += 1   # 同上收拢
                            # 第一百二十刀己套：顺手记下「这一件这一侧，6 位面值恰为归零面值的是哪几档」⇒ 供结构性互斥自检
                            bzero_rho.setdefault((Path(rel).name, side), set()).add(rho_key(rhos[_i]))
                rw = recompute(v6)
                w_files.add(rel)
                w_read += 1
                w_pairs += rw[1]
                if rw[1] != pr["tot"]:
                    w_tot_bad += 1
                if (rw[0] != pr["inv"]) or (rw[2] != pr["flag"]):
                    w_mismatch += 1
                    if rw[2] != pr["flag"]:
                        w_flip += 1
                zi = [i for i, f in enumerate(fa6) if f == ZERO_FACE]
                if zi:
                    w_z1 += 1
                if len(zi) >= 2:
                    w_z2 += 1
                nt = [i for i in zi if not is_trivial_rho(rhos[i])]   # 同上收拢；原注释：# 谓词落在**档本身**：剔档行摘掉 rho=1 后零面值会顶到首位 ⇒ 按位判会漏掉这一半
                if nt:
                    w_z_nt += 1
                    bpts["戊"].append(dict(file=Path(rel).name, kind=kind, side=side,
                                           rho=" ".join("rho %g" % rhos[i] for i in nt),
                                           rk=frozenset(rho_key(rhos[i]) for i in nt),
                                           E=pE, phi=pphi, n=pn))
                    w_nt_rows.append("%s %s/%s 的 rho=%s 档"
                                     % (Path(rel).name, kind, side,
                                        "/".join("%g" % rhos[i] for i in nt)))
                for _i in range(len(v6)):
                    for _j in range(_i + 1, len(v6)):
                        if fa6[_i] == ZERO_FACE or fa6[_j] == ZERO_FACE:
                            continue
                        w_nz_pairs += 1
                        dd3 = abs(v6[_i] - v6[_j])
                        if dd3 > 0 and (w_min_nz is None or dd3 < w_min_nz):
                            w_min_nz = dd3
                r = recompute(vals)
                dev = abs(round(r[3], 6) - pr["diff"])
                if dev > max_dev:
                    max_dev = max_dev if max_dev > dev else dev
                    max_dev_where = "%s %s/%s 印面 %+0.6f vs %s复算 %+0.6f" % (Path(rel).name[-24:], kind, side, pr["diff"], width_txt(wf), r[3])
                # 档对级普查只在「全档」行做（剔档行是全档行的子集，重复计会把同一个虫数两遍）
                hint = ""
                decline_str = ""
                declp = []
                if kind == "全档":
                    len_full[len(vals)] = len_full.get(len(vals), 0) + 1
                    d_en += len(vals) * (len(vals) - 1) // 2
                    eqp, lostp, declp = eaten_pairs(vals, pr["seq"])
                    tot_eq += len(eqp)
                    tot_lost += len(lostp)
                    tot_decl += len(declp)
                    if declp:
                        decline_str = " ".join(
                            "rho %g→%g 印面 %.6f→%.6f 印面 %s同为 %.*f" % (rhos[i], rhos[j], pr["seq"][i], pr["seq"][j], width_txt(wf), wf[0] if len(wf) == 1 else 4, vals[i])
                            for (i, j) in declp)
                        hint = "（被吃掉的降沿档：" + decline_str + "）"
                same = (r[0] == pr["inv"]) and (r[2] == pr["flag"])
                if not same:
                    n_mismatch += 1
                    if r[2] != pr["flag"]:
                        n_flag_flip += 1
                    judged.append(dict(file=Path(rel).name, kind=kind, side=side,
                                       inv_p=pr["inv"], tot_p=pr["tot"], inv_r=r[0],
                                       flag_p=pr["flag"], flag_r=r[2], diff_p=pr["diff"],
                                       decline=decline_str,
                                       # 只作印行用（点名那条属于哪一代印面）⇒ 不进 ID_FIELDS、不进谓词
                                       w=wf))
                    bpts["甲"].append(dict(file=Path(rel).name, kind=kind, side=side,
                                           rho=" ".join("rho %g" % rhos[i] for (i, j) in declp),
                                           rk=frozenset(rho_key(rhos[i]) for (i, j) in declp),
                                           E=pE, phi=pphi, n=pn))
                    per.append("      %s/%s：❌逆序 印面 %d/%d -> %s复算 %d/%d ｜判定 印面 %s -> 复算 %s ｜首尾差 印面 %+0.6f -> 复算 %+0.6f（偏差 %.1e）｜%s同值对 %d"
                               % (kind, side, pr["inv"], pr["tot"], width_txt(wf), r[0], r[1],
                                 pr["flag"], r[2], pr["diff"], r[3], dev, width_txt(wf), r[4]) + hint)
        if per:
            hit.append(rel)
            print("  ✳ %s" % Path(rel).name)
            for x in per:
                print(x)
    # ⭐第一百二十五刀（上一刀候选②）：守卫要守的是**甲分母**，不是扫描集件数。上一刀 Q10 现算抓到（本刀跑前基线
    # /tmp/k125/base_q10git.txt 复现）= 扫描集里有件、但一件都不带可解析自检行 ⇒ 件数 != 0 不响上一刀那道闸，
    # 甲乙丙丁戊五套分母照样全部归零、全 `0` 面照样印到丙，最后崩在 `%.1e` 拿 `rc=1` = 崩掉的码冒充判据红。
    if n_read == 0:
        print(u"  🚨甲分母 = 0 行（扫描集 %d 件里带可解析自检行的只有 %d 件）⇒ 一条读数都不印、退出码取 2 = 操作错误"
              % (len(names), len(files_read)))
        print(u"  「扫描集非空」不等于「有东西可对账」：上一刀守件数守的是容器，本刀守的是里面有没有货 ⇒"
              u" 分母为 `0` 时那张全 `0` 的面与「判据全过」在打印面上仍然分不开，这一条必须在印之前拦")
        return 2
    print("── E 段汇总（现算）──")
    print("  对账读数行数 = %d（= 有自检行的件数 × 2 目标 × 2 口径）· 逐件明细见上面 ✳ 段" % n_read)
    print("  印面位宽代际（现算）= %s ｜带自检行且表 3 可解析的件数 = %d" % (" · ".join("%s %d 件" % (k, v) for k, v in sorted(gen_tally.items())), sum(gen_tally.values())))
    if gen_mixed:
        print("  🚨同件多位宽 = %d 件（%s）⇒ 位宽不再唯一，本段对它们的印行按 🚨 印面不猜数" % (len(gen_mixed), " · ".join(gen_mixed)))
    print("  按印面自家位宽复算与自检行**不符**的读数行 = %d 行，分布在 %d 件" % (n_mismatch, len(hit)))
    print("  其中判定翻转（印面「否」被印面位宽复算成「是」）= %d 行 ⇒ 这类是「外人照印面能复算出相反结论」的硬伤" % n_flag_flip)
    print("  档对级普查（只在「全档」行做 ⇒ 剔档行是全档子集不重复计）：印面位宽下相等的档对 = %d，其中自检行 6 位并不相等 = %d，其中 6 位仍是降沿（= 可能被印面精度吃掉的逆序）= %d" % (tot_eq, tot_lost, tot_decl))
    print("  首尾差最大绝对偏差 = %.1e（%s）" % (max_dev, max_dev_where or "无读数"))
    # 第一百一十四刀旧印行（照登不删）：print("  → E 段只报不判 ⇒ 本段不改退出码（恒 0）")
    den_full, den_full_tot = pair_denom(len_full)
    den_all, den_all_tot = pair_denom(len_all)
    print("── 分母口径对照（第一百一十八刀候选③ · 四套分母全部现算 · 每套只许对自家的分子）──")
    print("  甲【逐行 · E 段判据就管这一套】分母 = %d 件有自检行 × 2 目标 × 2 口径 = %d 行（问「这一行的逆序数/判定能否由该件印面自家位宽复算」）⇒ 分子 = 不符 %d 行、其中判定翻面 %d 行"
          % (len(files_read), n_read, n_mismatch, n_flag_flip))
    print("  乙【档对 · 仅全档行 · 印面位宽谓词】分母 = %s = %d 对（问「印面位宽吞掉多少序信息」）⇒ 分子 = 同值 %d / 其中 6 位不等 %d / 其中 6 位仍是降沿 %d"
          % (den_full, den_full_tot, tot_eq, tot_lost, tot_decl))
    print("  丙【档对 · 含剔档 · 6 位谓词】分母 = %s = %d 对（问「6 位印面自己还剩多少可分辨性」）⇒ 分子 = 6 位同值 %d 对、|差|<1e-5 共 %d 对、非零最小差 %s（|差| 那一档用的是本段自家观察阈 1e-5，不是任何判据容差）"
          # 第一百二十五刀（候选②另一半）：`mind is None` 时这里曾 `TypeError: must be real number, not NoneType` 崩掉
          # ⇒ 拿到的非零码是判据红专用的 `1` ⇒ 兜底成「无」，与戊-5 那处 `w_min_nz` 同一写法；有读数时输出逐字节不变。
          % (den_all, den_all_tot, eq6, lt1e5,
             "%.1e" % mind if mind is not None else u"无（本扫描集里没有两枚都非归零的档对）"))
    print("  丁【表 3-附 格级】分母 = 带附表 %d 件（格数分布 %s）= %d 格（问「跨序对照的哪一格被印面位宽印成同一个值」）⇒ 分子 = 同值格 %d、翻旗格 %d（同值按对照序列 = %s，翻旗按对照序列 = %s）"
          % (fu_files, " / ".join("%d 格 × %d 件" % (k, fu_len[k]) for k in sorted(fu_len)), fu_cells_tot,
             fu_eq_tot, fu_flip_tot,
             "/".join("%s%d" % (FU_COLS[i], fu_col[i]) for i in range(3)),
             "/".join("%s%d" % (FU_COLS[i], fu_flip_col[i]) for i in range(3))))
    print("  丁的第二口径（按印面押数去重 · 与按件口径不许混写）= %d 枚押数 / %d 格 / 同值 %d / 翻旗 %d（与按件口径的差 = 同押数复跑那组归档对）"
          % (len(by_yashu), sum(v[0] for v in by_yashu.values()), sum(v[1] for v in by_yashu.values()),
             sum(v[2] for v in by_yashu.values())))
    print("  丁的第三口径（⭐剔掉 `rho = 1` 平凡档 · 与甲的剔档共用 `is_trivial_rho` · **只报不判** ⇒ 不改退出码）"
          u"= 有格件 %d / 格 %d / 同值 %d / 翻旗 %d（同值按对照序列 = %s）"
          u"｜全档同值 %d 里有 %d 枚（%s%%）是平凡档白送（平凡档格 %d 枚，占带附表 %d 件的 %s）"
          u"⇒ 全档那一行每入一件新档必 +2 枚 ⇒ **跨刀只比这一行，不比全档那一行**"
          % (ex_files, ex_cells_tot, ex_eq_tot, ex_flip_tot,
             "/".join("%s%d" % (FU_COLS[i], ex_col[i]) for i in range(3)),
             fu_eq_tot, tv_eq_tot,
             ("%.1f" % (100.0 * tv_eq_tot / fu_eq_tot)) if fu_eq_tot else u"无",
             tv_cells_tot, fu_files,
             ("%d 枚 × %d 件" % (tv_cells_tot // fu_files, fu_files)) if fu_files and tv_cells_tot % fu_files == 0
             else u"%d 枚 / %d 件（不整除 ⇒ 每件枚数不齐）" % (tv_cells_tot, fu_files)))
    # ⭐自洽等式三条：任一条不成立 = 本工具自家数漏了 = `exit 2`（第一百二十五刀定稿：`2` = 操作错误/工具自伤那一档，
    #    绝不占判据红专用的 `1` —— 那一位只留给 E 段在册册对账）。健康库上恒不触发 ⇒ 默认路仍 rc=0。
    _id_ok = (fu_cells_tot == ex_cells_tot + tv_cells_tot
              and fu_eq_tot == ex_eq_tot + tv_eq_tot
              and fu_flip_tot == ex_flip_tot)
    print("  丁的剔档自洽等式（现算 · 三条）：格 %d = 剔档 %d + 平凡档 %d ｜同值 %d = %d + %d ｜翻旗 %d = 剔档 %d（平凡档不翻旗）⇒ %s"
          % (fu_cells_tot, ex_cells_tot, tv_cells_tot,
             fu_eq_tot, ex_eq_tot, tv_eq_tot, fu_flip_tot, ex_flip_tot,
             u"✅ 三条全中" if _id_ok else u"🚨有不等 ⇒ 本工具自家数漏/重，读数不许当归档凭据"))
    if not _id_ok:
        print(u"🚨丁的剔档自洽等式不成立 ⇒ 拒绝把本段读数当凭据（`exit 2` = 工具自伤，不是 E 段判据红）")
        return 2
    print("── 戊套（第一百一十九刀候选② · 第五套 · ⭐**只报不判** ⇒ 不改退出码）──")
    print("  口径：外人手里**只有印面** ⇒ 本套只吃自检行自己印出的那串 %d 位面值（不碰表 3 那一列、也不碰任何内部值），"
          "把它反读成数再走一遍「逆序对数 / 单调不降 / 共 N 对」，看自检行是不是当场就能由印面复算出来" % FACE6)
    print("  分母 = %d 件有自检行 × 2 目标 × 2 口径 = %d 行 / %d 档对（含剔档行 · 现算 = 逐行 C(档数,2) 求和）" % (len(w_files), w_read, w_pairs))
    print("  戊-1 照印面 %d 位复算与自检行**不符** = %d 行（其中判定翻面 %d 行）⇒ 0 才算「印面即口径」" % (FACE6, w_mismatch, w_flip))
    print("  戊-2 自检行自印的「共 N 对」与 C(序列长度, 2) 不符 = %d 行（现算总对数 = %d）⇒ 这一条只验它自己有没有自证" % (w_tot_bad, w_pairs))
    print("  戊-3 序列里含 >=1 枚归零面值 `%s` 的行 = %d 行 ⇒ 其中含 >=2 枚的 = %d 行"
          "（`rho = 1` 那一档同尺寸 ⇒ 预算按个数等价 ⇒ 单价序必然命中精确最优 ⇒ 它印 0 是应当的）" % (ZERO_FACE, w_z1, w_z2))
    print("  戊-4 归零面值落在 **`rho != 1` 的非平凡档**上的行 = %d 行 ⇒ 这类是「非平凡档的真实值落进了归零窗」"
          "（`nz` 的 5e-5 窗与 6 位取整在印面上分不开）%s" % (w_z_nt, ("；点名：" + " · ".join(sorted(w_nt_rows))) if w_nt_rows else "（无）"))
    print("  戊-5 两枚都非归零的档对 = %d / %d ⇒ 非零差最小值 = %s = 印面末位单位 %.0e 的 %s"
          " ⇒ 6 位取整**自身**不会把两个非零档压成同一个面值（压合阈 = 末位的一半 = %.1e）"
          % (w_nz_pairs, w_pairs,
             "%.1e" % w_min_nz if w_min_nz is not None else "无", FACE6_ULP,
             "%.0f 倍" % (w_min_nz / FACE6_ULP) if w_min_nz else "无从比", FACE6_ULP / 2))
    print("  ⭐戊-1 的 0 分两种来源、不许混为一谈：**本刀之前的归档件**它是真对账（旧码在原始 float 上数逆序，印面看不见的那些降沿会现形）；"
          "**本刀之后的新件**它由构造成立（自检行的逆序对数吃的就是这份面值反读值）⇒ 新件的这一条恒 0 不构成任何新证据，"
          "要看新件的序信息还剩多少得看戊-3/戊-4/戊-5。")
    # ── 己套（第一百二十刀候选③ · 三批点名点位对照 · ⭐**只报不判** ⇒ 不改退出码、门数仍是六道）──
    def _sortk(s):
        try:
            return (0, float(s), "")
        except (TypeError, ValueError):
            return (1, 0.0, str(s))

    def _dom(b, f):
        return "/".join(sorted({str(p[f]) for p in bpts[b]}, key=_sortk))

    def _ks(b, lvl):
        """四级点位键：①件 ②件+侧 ③件+侧+rho ④物理点位(E,phi,侧,rho)。一枚点位可带多枚 rho 坐标；
        rk 为空（甲的剔档行）在第③④级**不参与** —— 不参与不等于未命中。"""
        out = set()
        for p in bpts[b]:
            if lvl == 1:
                out.add(p["file"])
            elif lvl == 2:
                out.add((p["file"], p["side"]))
            elif lvl == 3:
                for k in p["rk"]:
                    out.add((p["file"], p["side"], k))
            else:
                for k in p["rk"]:
                    out.add((p["E"], p["phi"], p["side"], k))
        return out

    def _p4(b):
        return {(p["E"], p["phi"], p["side"], k) for p in bpts[b] for k in p["rk"]}

    def _all_hits(lvl):
        out = set()
        for x, y in (("甲", "丁"), ("甲", "戊"), ("丁", "戊")):
            out |= _ks(x, lvl) & _ks(y, lvl)
        return out

    BATCH = ("甲", "丁", "戊")
    uni_files = sorted({p["file"] for b in BATCH for p in bpts[b]})
    uni_pts = sum(len(bpts[b]) for b in BATCH)
    print("── 己套（第一百二十刀候选③ · 三批点名点位对照 · ⭐**只报不判** ⇒ 不改退出码）──")
    print("  只问一件事：甲/丁/戊三批各自点名的那些格，是不是**同一枚点位**被三套口径各自数了出来（= 有没有共同成因）。"
          "点位键自上而下四级收紧：①件 ②件+侧 ③件+侧+rho ④物理点位 (E, phi, 侧, rho)；"
          "E/phi/n 取自件自己的「考核位口径」行（现算读不到 = %d 件：%s）"
          % (len(bkou_miss), " / ".join(sorted(bkou_miss)) if bkou_miss else "无"))
    print("  点名枚数：%s ⇒ 三批并集 = %d 枚 / %d 件（被咬到的件占有自检行 %d 件的 %s）"
          % (" ｜".join("%s %d 枚 / %d 件" % (b, len(bpts[b]), len({p["file"] for p in bpts[b]})) for b in BATCH),
             uni_pts, len(uni_files), len(files_read),
             "%.0f%%" % (100.0 * len(uni_files) / len(files_read)) if files_read else "无从计"))
    print("  自检（己 ↔ 三家分子逐项相等 · 防己多数也防漏数）：%s"
          % (" ｜".join("%s %d = 自家分子 %d %s" % (b, len(bpts[b]), c, "相等" if len(bpts[b]) == c else "🚨不等")
                 for b, c in (("甲", n_mismatch), ("丁", fu_flip_tot), ("戊", w_z_nt)))))
    for b in BATCH:
        print("  取值域【%s】E={%s} phi={%s} n={%s} 侧={%s} 口径={%s}"
              % (b, _dom(b, "E"), _dom(b, "phi"), _dom(b, "n"), _dom(b, "side"), _dom(b, "kind")))
    # rho 坐标一律过 rho_key()（否则第③④级假空）；一枚点位可带多枚坐标 ⇒ 枚数与坐标数两个数分开报
    print("  无 rho 坐标的点名 = %s ⇒ 第③④级交集对这一部分按「不参与」计（不算命中也不算未命中）；"
          "来源是甲的剔档行不做档对普查（丁/戊的点名天生带 rho）" % " ".join("%s %d 枚" % (b, len([p for p in bpts[b] if not p["rk"]])) for b in BATCH))
    print("  两两交集（四级键逐级收紧 · 现算）：")
    pw = {1: 0, 2: 0, 3: 0, 4: 0}
    for lvl, lab in ((1, "①件"), (2, "②件+侧"), (3, "③件+侧+rho"), (4, "④物理点位(E,phi,侧,rho)")):
        seg = []
        for x, y in (("甲", "丁"), ("甲", "戊"), ("丁", "戊")):
            it = sorted(_ks(x, lvl) & _ks(y, lvl), key=str)
            pw[lvl] += len(it)
            seg.append("%s∩%s = %d%s" % (x, y, len(it), ("【" + " · ".join(str(t) for t in it) + "】") if it else ""))
        print("    %s：%s" % (lab, " ｜".join(seg)))
    tri = sorted(_p4("甲") & _p4("丁") & _p4("戊"), key=str)
    print("  三者交集（第④级）= %d %s" % (len(tri), ("【" + " · ".join(str(t) for t in tri) + "】") if tri else "空"))
    # 结构性互斥 = **现算自检**不是假设：甲点名的 rho = 被 4 位印面吃掉降沿那对的**左端点** ⇒ 它的 %d 位面值必 > 归零面值
    # （降沿 = seq6[i] > seq6[j] >= 0 ⇒ 左端点面值严格为正）；戊点名的 rho = 6 位面值恰为归零面值那一档
    # ⇒ 同一 (件, 侧, rho) 上两谓词按定义不能同时命中；一旦命中 = 上面某个谓词被改坏 ⇒ 直接现形。
    jw_conf = sorted({(p["file"], p["side"], k) for p in bpts["甲"] for k in p["rk"]
                      if k in bzero_rho.get((p["file"], p["side"]), set())}, key=str)
    print("  结构性互斥（现算 · 甲的 rho 坐标 vs 戊的归零档）：甲点名 %d 枚 rho 坐标，其中落进「%d 位面值 = %s」的 = %d 枚"
          "（全库归零档共 %d 枚 (件, 侧, rho)）⇒ %s"
          % (sum(len(p["rk"]) for p in bpts["甲"]), FACE6, ZERO_FACE, len(jw_conf),
             sum(len(v) for v in bzero_rho.values()),
             ("自检成立 ⇒ 甲∩戊 在第③④级**按定义必空**：那两级的 0 是定义不是证据，这一对的真证据只看第①②级"
              if not jw_conf else "🚨定义被破坏 ⇒ 第③④级那个 0 不再可信，须回头查两家谓词；点名：" + " · ".join(jw_conf))))
    print("  ⇒ 所以三批两两里只有 **丁∩戊** 在第③④级有资格出非空（丁 = 附表格级 · 戊 = 自检行面值档级，两谓词不互斥）；"
          "甲∩戊 在那两级受上面那条互斥约束，它的 0 不构成证据；甲∩丁 不受此约束，它的 0 才是证据")
    lvl_hit = [lv for lv in (1, 2, 3, 4) if pw[lv] or tri]
    if not lvl_hit:
        verdict = ("四级全 0（两两与三者都是）⇒ 三批咬的是**互不重叠**的格 ⇒ 「同一枚点位被三套口径各自数出来」"
                   "这条假设被现算否掉；要说同源，只许说下面那一条侧别/量级，不许说同一格")
    elif not tri:
        verdict = ("三者交集空，但两两在第 %s 级共 %s 枚同点（%s）⇒ 有其中两批咬到同一枚点位，须并案查因；"
                   "但「三批同源」仍不成立" % ("/".join(str(lv) for lv in lvl_hit),
                       sum(pw[lv] for lv in lvl_hit), " · ".join(sorted({str(t) for lv in lvl_hit for t in _all_hits(lv)}, key=str))))
    else:
        verdict = "三者同点 %d 枚【%s】⇒ 三套口径同咬一枚物理点位，须并案查因" % (len(tri), " · ".join(str(t) for t in tri))
    print("  ⇒ 现算读法（三者交集 = %d 枚 · 两两交集四级合计 = %d 枚）：%s" % (len(tri), sum(pw.values()), verdict))
    print("  唯一没被现算否掉的候选共因 = 侧别：三批 %d 枚点位里 B(sum hit*u_e) 侧 = %d 枚、A(sum u_e) 侧 = %d 枚（逐批：%s）"
          % (uni_pts, len([p for p in bpts["甲"] + bpts["丁"] + bpts["戊"] if p["side"] == "B"]),
             len([p for p in bpts["甲"] + bpts["丁"] + bpts["戊"] if p["side"] == "A"]),
             " ".join("%s B%d/A%d" % (b, len([p for p in bpts[b] if p["side"] == "B"]),
                                      len([p for p in bpts[b] if p["side"] == "A"])) for b in BATCH)))
    mA = statistics.median(b6face["A"]) if b6face["A"] else 0.0
    mB = statistics.median(b6face["B"]) if b6face["B"] else 0.0
    print("  量级机制（现算 · 只报 · 全档行自检行自家那串 %d 位面值，含 `rho = 1` 平凡档那枚归零面值）："
          "A 侧 %d 枚 中位数 %s ｜B 侧 %d 枚 中位数 %s ⇒ A/B = %s 倍"
          % (FACE6, len(b6face["A"]), "%.*f" % (FACE6, mA), len(b6face["B"]), "%.*f" % (FACE6, mB),
             "%.1f" % (mA / mB) if mB else "无从比"))
    print("  归零面值 `%s` 按侧拆开（同一批全档行 · 数**枚**不数行）：A 侧 平凡档 %d + 非平凡档 %d ｜B 侧 平凡档 %d + 非平凡档 %d"
          " ⇒ 非平凡档归零 %s（与戊-4 那 %d 行的全档那一半同源；戊-4 数行、这里数枚 ⇒ 两个数不许混写）"
          % (ZERO_FACE, b6zero["A"][0], b6zero["A"][1], b6zero["B"][0], b6zero["B"][1],
             "一条都不在 A 侧" if not b6zero["A"][1] else "A 侧也有 %d 枚" % b6zero["A"][1], w_z_nt))
    print("  🚨己套**不新增分母**：它数的就是甲/丁/戊三家自家点名的点位，一枚都不许在己套里数第二遍"
          "（丁的点位由 `fu_cells` 同一处谓词顺手产出 ⇒ 谓词全库只有一份，己套不重跑第二套）")
    print("  🚨己套不许替任何一套报数：甲的分母 = %d 行（逐行 · 各按自家印面位宽）· 丁的分母 = %d 格（附表格级）· 戊的分母 = %d 行 / %d 档对（6 位面值）"
          "⇒ 己只说「交集与取值域」这一件事，报出的任何数不许挪去改那三套的分子或分母" % (n_read, fu_cells_tot, w_read, w_pairs))
    print("  🚨边界一句话：己套回答「三批是否同源」，**不回答**「哪一批的读数对」⇒ 它既不是判据也不给判据供料，"
          "三批各自的处置仍各按自家口径与第 5.2z88 节 SOP 走")
    # 第一百一十八刀旧印行（照登不删 · 第一百一十九刀加进戊套后「四套」这个数过期了）：
    # print("  🚨四套分母谁也不许替谁：甲无档对分母 · 乙与丙同为档对但谓词一个在 4 位一个在 6 位（分母差 %d 对 = 剔档行那部分）· 丁的分母是格不是档对（%d 格 vs 乙的 %d 对）· 拿丙的 %d 去比乙的 %d 就是本段自己的口径违规"
    #       % (den_all_tot - den_full_tot, fu_cells_tot, den_full_tot, den_all_tot, den_full_tot))
    print("  🚨五套分母谁也不许替谁：甲无档对分母 · 乙与丙同为档对但谓词一个在印面位宽一个在 6 位（分母差 %d 对 = 剔档行那部分）· 丁的分母是格不是档对（%d 格 vs 乙的 %d 对）· 拿丙的 %d 去比乙的 %d 就是本段自己的口径违规 · 戊与甲同一批行但谓词搬到自检行自家那串 %d 位面值上（戊的 %d 行 / %d 档对既不是甲的 %d 行印面位宽口径、也不是丙的 %d 档对 6 位内部口径）"
          % (den_all_tot - den_full_tot, fu_cells_tot, den_full_tot, den_all_tot, den_full_tot, FACE6, w_read, w_pairs, n_read, den_all_tot))
    print("── 在册豁免册对账（判据 · 第一百一十五刀 · 现算）──")
    entries = book_entries()
    book = {}
    for _, e in entries:
        book[(e["file"], e["kind"], e["side"])] = e
    got = {}
    for j in judged:
        got[(j["file"], j["kind"], j["side"])] = j
    rc = 0
    n_book_decl = len(set((e["file"], e["decline"]) for _, e in entries if e["kind"] == "全档" and e["decline"]))
    n_book_files = len(set(e["file"] for _, e in entries))
    base_ok = (len(entries) == EXEMPTION_BASELINE["rows"] and n_book_files == EXEMPTION_BASELINE["files"]
               and n_book_decl == EXEMPTION_BASELINE["decline_pairs"])
    print("  册内条目 = %d 条 / %d 件 / 全档降沿档 %d 枚 ｜棘轮基线（写死在册）= %d 条 / %d 件 / %d 枚 ⇒ %s"
          % (len(entries), n_book_files, n_book_decl, EXEMPTION_BASELINE["rows"],
             EXEMPTION_BASELINE["files"], EXEMPTION_BASELINE["decline_pairs"], "对得上" if base_ok else "🚨对不上"))
    if not base_ok:
        rc = 1
    # ⭐第一百二十七刀（用户裁决 = 「分」）：归属由现算谓词判定 ⇒ 串册即红、无法归类即红、两册之和必须等于总账
    full_decl = {}
    for _, e in entries:
        if e["kind"] == u"全档" and e["decline"]:
            full_decl[e["file"]] = e["decline"]
    tally = {u"硬理由": [0, set(), set(), EXEMPTION_BASELINE_HARD],
             u"弱理由": [0, set(), set(), EXEMPTION_BASELINE_WEAK]}
    cross, uncls = [], []
    for label, e in entries:
        sp = decline_span(e["decline"])
        src_txt = u"册内自带降沿字面" if sp else u"承同件全档那条的降沿字面"
        want, drop, th, err = attribute(e, full_decl, got)
        if want is None:
            uncls.append((label, e, err))
            continue
        if want != label:
            cross.append((label, want, e, drop, th, src_txt))
        t = tally[label]
        t[0] += 1
        t[1].add(e["file"])
        if e["kind"] == "全档" and e["decline"]:
            t[2].add((e["file"], e["decline"]))
    print(u"  ── 分册（第一百二十七刀 · 入册理由分册 · 归属由谓词现算 = 降幅 vs `half_unit(自家印面位宽)`，不由人手写字面）──")
    for label in (u"硬理由", u"弱理由"):
        t = tally[label]
        b = t[3]
        bok = (t[0] == b["rows"] and len(t[1]) == b["files"] and len(t[2]) == b["decline_pairs"])
        print(u"    %s册（%s）= %d 条 / %d 件 / 全档降沿档 %d 枚 ｜棘轮基线（写死在册）= %d 条 / %d 件 / %d 枚 ⇒ %s"
              % (label, BOOK_MEANING[label], t[0], len(t[1]), len(t[2]),
                 b["rows"], b["files"], b["decline_pairs"], "对得上" if bok else u"🚨对不上"))
        if not bok:
            rc = 1
    s_rows = tally[u"硬理由"][0] + tally[u"弱理由"][0]
    s_files = len(tally[u"硬理由"][1] | tally[u"弱理由"][1])
    s_decl = len(tally[u"硬理由"][2] | tally[u"弱理由"][2])
    sum_ok = (s_rows == len(entries) == EXEMPTION_BASELINE["rows"]
              and s_files == n_book_files == EXEMPTION_BASELINE["files"]
              and s_decl == n_book_decl == EXEMPTION_BASELINE["decline_pairs"])
    print(u"    两册之和 = %d 条 / %d 件 / %d 枚 ｜现算全册 = %d 条 / %d 件 / %d 枚 ｜总账棘轮 = %d 条 / %d 件 / %d 枚 ⇒ %s"
          % (s_rows, s_files, s_decl, len(entries), n_book_files, n_book_decl,
             EXEMPTION_BASELINE["rows"], EXEMPTION_BASELINE["files"], EXEMPTION_BASELINE["decline_pairs"],
             u"三者逐数相等" if sum_ok else u"🚨三者不逐数相等（分册改了一处没改另一处）"))
    if not sum_ok:
        rc = 1
    print(u"    串册自检 = 现算归属与所在册逐条全等（串册 %d 条 · 无法归类 %d 条）⇒ %s"
          % (len(cross), len(uncls), u"归属不是装饰：串册或取不出归属都当场判红" if not cross and not uncls
             else u"🚨见下面逐条点名"))
    for label, want, e, drop, th, src_txt in cross:
        print(u"  🚨串册：%s %s/%s 登在**%s册**，但按现算（降幅 %.6g vs half_unit = %.6g ⇒ 比值 %.2f，降幅来源 = %s）应入**%s册**"
              u" ⇒ 归属不许手写：把条目挪进那一册并按现算同改那一册的棘轮（总账那层跟着对），不许改谓词把灯拧灭"
              % (e["file"], e["kind"], e["side"], label, drop, th, drop / th, src_txt, want))
        rc = 1
    for label, e, err in uncls:
        print(u"  🚨无法归类：%s %s/%s 登在**%s册**，但 %s ⇒ 谓词给不出归属 ⇒ 明令不许默认放过（判红）"
              % (e["file"], e["kind"], e["side"], label, err))
        rc = 1
    print("  现算入集 = %d 条 / %d 件 ｜逐条命中 = %d ｜新增（现算有册内无）= %d ｜消失（册内有现算无）= %d ｜身份不符 = %d"
          % (len(got), len(set(k[0] for k in got)), len(set(got) & set(book)),
             len([k for k in got if k not in book]), len([k for k in book if k not in got]),
             len([k for k in (set(got) & set(book)) if _diff_fields(book[k], got[k])])))
    for k in sorted(k for k in got if k not in book):
        j = got[k]
        print("  🚨新增未在册：%s %s/%s（判定 印面 %s -> %s复算 %s，降沿档 %s）⇒ 要么改印面精度，要么由用户裁决入册并登记台账"
              % (k[0], k[1], k[2], j["flag_p"], width_txt(j["w"]), j["flag_r"],
                 j["decline"] or "（剔档行不做档对普查）"))
        print(book_line(j))
        alab, adrop, ath, aerr = attribute(j, full_decl, got)
        print(u"  ⇒ 现算归属 = %s ⇒ 要登记就加进这一册（归属由谓词给、不由人挑；加错册会另判一次「串册」红）%s"
              % (alab or u"🚨无法归类",
                 (u"（降幅 %.6g vs half_unit = %.6g ⇒ 比值 %.2f）" % (adrop, ath, adrop / ath)) if alab else u"（%s）" % aerr))
        rc = 1
    for k in sorted(k for k in book if k not in got):
        print("  🚨在册格从现算里消失：%s %s/%s ⇒ 归档件不许追改 ⇒ 只能是归档件被改/被删或本脚本口径被改，两种都要查到底"
              % (k[0], k[1], k[2]))
        rc = 1
    for k in sorted(k for k in (set(got) & set(book)) if _diff_fields(book[k], got[k])):
        print("  🚨在册格身份字段不符：%s %s/%s ⇒ %s" % (k[0], k[1], k[2], "；".join(_diff_fields(book[k], got[k]))))
        rc = 1
    if rc:
        print("  🚨E 段判红 ⇒ ⑤ 不绿 ⇒ 不许 commit / 不许 push。册与基线要一起改，且必须由用户裁决并登记台账")
        # ⭐第一百一十六刀（上一刀候选②落地）= 判红现场印处置摘要：只在红路打印 ⇒ 绿路输出逐字节不变
        print("  ── E 段判红处置（完整半页 SOP 见台账第 5.2z88 节 ⇒ 这九行只在判红时打印）──")
        print("  第 0 步 先分因：上面点名的是「新增未在册」/「在册格从现算里消失」/「在册格身份字段不符」/「棘轮基线对不上」哪一种 ⇒ 四种红出口不同，不许不分因就动手")
        print("  第 1 步 签字：裁决权在用户 ⇒ 模型的权限止于复现红灯、把上面那条可粘贴册条目连同现算读数整理成待签材料、把红灯原文照登进台账")
        print("  第 2 步 三条出口（其余都算灭灯）：A 改印面精度（动 pricing_gap.py 表 3 的打印位宽 ⇒ 印面开新版本、此后再跑的同点位押数与归档件不再逐字相同，且不许回头改已归档件印面 —— 第一百二十一道已按用户裁决落地 = 4 位提到 6 位）· B 由用户裁决入册（存量那几枚只能走这条，归档件不追改 ⇒ A 灭不掉已经印进归档的那几枚）· C 修因不修判（查归档件被改/被删或本脚本口径被改宽）")
        print("  第 3 步 出口 B 的操作 = 同一笔改动里把那条加进**现算归属给出的那一册**（`EXEMPTIONS_HARD` / `EXEMPTIONS_WEAK` ⇒ 由 `half_unit(该件自家印面位宽)` 与降幅现算，不由人挑一册顺手放）" + " + 那一册的棘轮三个数按现算同改 +（若改了件集合或降沿枚数）总账 `EXEMPTION_BASELINE` 三个数同改 + 把 why 的占位串换成实质理由（⭐不许照抄别条的 why —— 第一百二十一道就是照抄抄出一枚错数）" + " ⇒ 只改一侧、改错一册、或只改册不改棘轮，都必红（放宽必须留下两次以上独立痕迹）")
        print("  第 4 步 回验前四件：本脚本单跑 rc=0 且「逐条命中」= 册内条目 = 现算入集 · 棘轮行印「对得上」· 六道闸门自跑 rc=0 且 ①②③ 三段与红灯前那轮逐字相同（同一提取方法比 md5）· 台账新节登记红灯原文与所选出口")
        print("  第 5 步 回验第五件 = 防追改印面：results/ 全部归档件 md5 与台账在册短码逐字相同 ⇒ 出口 B 也必须过这一条，入册不等于允许动归档件")
        print("  第 6 步 边界一句话：E 段只管**印面可复算性**、不管读数对错 ⇒ 出口只有「让印面能复算」与「登记为已知不可复算」两类，没有第三条把灯拧灭的路")
        print("  🚨明令不许的灭灯法（每一处都已在台账留名）：删或改在册条目 · 把复算口径改宽（严格大于改大于等于、容差或归零阈值调大）· 把 E 段接线从 fail 里摘出去 · 把带新降沿的归档件不入库来躲判据 · 先登记读数再补处置")
    else:
        print("  → 在册豁免逐条命中 ⇒ E 段判据绿（exit 0）。门数仍是六道，①②③⑥ 与全部归档件一字未动")
    return rc


if __name__ == "__main__":
    sys.exit(main())
