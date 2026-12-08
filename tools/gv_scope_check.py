#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""⑤ 口径闸门的 **D 段 = 跨件口径对账**（第五十五刀，走法甲）。

🚨故意**不叫第七道门**：门数一改 ⇒ `六道闸门全绿` 这句对外文案（受版本控制件里 27 处）、
用户那条关刀命令里的 `^=== [①②③④⑤⑥]` 与绿字、以及历史凭据的同形性全都要动 = 撞「旧字一句不删」。
挂在 ⑤ 下面 ⇒ 门数不变、文案不变、关刀命令一字不改，收益相同。

它抓的虫（实测）：`writeups/README.md` 第 51 刀就写了「六次挂账」，而首屏 `README.md` 与
`RESUME_onepage.md` 一直挂着「五棵判决树 / 五次挂账」漂到第 54 刀才追上 = 三刀无人见。
②（只盯比较词+带单位数的短码配对）③（只比同名中英件）⑤C 段（只查 `results/` 现算张数）都放过它。

口径（v1 = 只查「同面跨件互不一致」，**不裁谁是真值**）：
  · 按 key 的门控词（zh `判决树`/`挂账`、EN `decision tree(s)`/`unsettled booking(s)`/`trees`）筛出相关行；
  · 行内取**最大读数**为该行当前值 —— 因为本项目「旧字一句不删 + 括注链只朝一个方向加」
    ⇒ 同一行里的历史括注永远是「更小的旧值」，取最大天然免疫历史残留
    （这一条**取代**了设计稿 `~/G7_GATE_DESIGN.md` §3 的「行内最后一个裸主张」规则，实测那样会读到
     交付物里作为 scope 故意保留的「四次尝试」，会把历史当现值 ⇒ 实施时纠正，已入账）；
  · 按 (件, key) 取全件最大 ⇒ 同一 key 在各件之间必须唯一，出现两个读数 ⇒ 不一致；
  · 棘轮（沿用 ② 的零余量做法）：`tools/claims_scope.baseline` 里已登记的旧不一致不算新红，**新增即 FAIL**；
    往 baseline 里塞东西之前必须先给用户看清单（本脚本只在 `--show-baseline` 时打印建议内容，不自动写盘）。
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tools" / "claims_scope.baseline"
SKIP = {"OPTLOG.md"}  # 台账本体：逐刀记账句里全是历史值，交给 ⑤C 段与新节自证

CN = {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,"十":10,
      "十一":11,"十二":12,"十三":13,"十四":14,"十五":15,"十六":16,"十七":17,
      "十八":18,"十九":19,"二十":20,"二十四":24,"四十八":48,"四十九":49,"五十三":53}
EN = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,
      "ten":10,"eleven":11,"twelve":12,"thirteen":13,"fourteen":14,"fifteen":15,
      "sixteen":16,"seventeen":17,"eighteen":18,"nineteen":19,"twenty":20}
# 序数词（第五十五刀补）：英文侧当前值大量写成 "the sixth booking" / "reasserted for the sixth time"，
# 只挂基数字词表会把「第六次」整类读成 None ⇒ 假红（实测首跑 8 条里有 3 条就是这么来的）。
ORD = {"first":1,"second":2,"third":3,"fourth":4,"fifth":5,"sixth":6,"seventh":7,"eighth":8,
       "ninth":9,"tenth":10,"eleventh":11,"twelfth":12,"thirteenth":13,"fourteenth":14,
       "fifteenth":15,"sixteenth":16,"seventeenth":17,"eighteenth":18,"nineteenth":19,
       "twentieth":20}

def num(tok):
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return CN.get(t, EN.get(t, ORD.get(t)))

# SEP（第五十五刀补）：本项目主张一律用 markdown 粗体/行内码强调 ⇒ 真实文本是 `**六次**挂账`、
# `**the sixth** booking`，数字与名词之间夹着 `**` 与空格。v1 的 `次挂账` 紧邻式正则抓不到 ⇒ 假红。
SEP = r"[\s*_`]*"
OPT = lambda w: f"(?:{w}{SEP})?"

KEYS = {
    "判决树棵数": dict(gate=("判决树", "decision tree", "trees"),
                    pats=[r'([一二三四五六七八九十]{1,3}|\d{1,2})\s*棵',
                          r'\b(\w+|\d{1,2})' + SEP + OPT('pre-registered') + OPT('decision') + r'trees']),
    "挂账次数":   dict(gate=("挂账", "booking", "booked"),
                    pats=[r'([一二三四五六七八九十]{1,3}|\d{1,2})' + SEP + r'次' + SEP + r'挂账',
                          r'\b(\w+|\d{1,2})' + SEP + OPT('unsettled') + r'bookings?',
                          r'\b(\w+|\d{1,2})' + SEP + r'booked' + SEP + r'tables?']),
}

def tracked_md():
    out = subprocess.run(["git", "-c", "core.quotePath=false", "ls-files", "*.md"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for p in out.split("\n") if p and p not in SKIP and (ROOT / p).is_file()]

def scan():
    """→ {key: {件: 最大读数}}"""
    res = {k: {} for k in KEYS}
    for rel in tracked_md():
        text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        for key, spec in KEYS.items():
            best = 0
            for line in text.split("\n"):
                low = line.lower()
                if not any(g in line or g in low for g in spec["gate"]):
                    continue
                for pat in spec["pats"]:
                    for tok in re.findall(pat, line, flags=re.I):
                        v = num(tok)
                        if v is not None and v > best:
                            best = v
            if best:
                res[key][rel] = best
    return res

# ── 〔D 段附项〕写死 git 短码可达性 · 含 commit 消息面（第九十六刀）─────────────────
# 它抓的虫（实测）：第九十五刀把公开面 tip 抄成 `6c75ab8`，而那条 commit 在 push 前被 `--amend`
# 改过消息 ⇒ 那个短码当场变成不可达对象，追平全靠人肉现算。文件面那五道闸门没有一条问「抄死的 SHA
# 还可达吗」，commit 消息面（`git log --pretty=%B`）更是从头到尾没有任何机检覆盖过。
# 口径：
#   · 扫描集 = 全部受版本控制 `.md`（本条**故意不**沿用上面 D 段的 SKIP = {OPTLOG.md} —— 台账恰恰是
#     抄死 SHA 最多的地方，跳过它等于让本条只查最不容易漂的那几件）
#     + HEAD 那条 commit 消息 + `origin/main..HEAD` 里尚未 push 的消息；
#   · 🚨消息只扫到「未 push」为止：已 push 的消息不可改写，把它判红只能逼一次强推 = 比抄死一个错值更糟；
#   · 候选 = 恰好 `7` 位十六进制、左右不挨 hex、不挨下划线、含至少一个字母（这条排除全十进制的 GitHub
#     工单号 `5065130` 与路径 `/tmp/t5065130`）、且不是科学计数法中段（`KL=1.102851e+152` 的 `102851e`）；
#   · 🚨`8` 位短码 = 归档件押数 md5 的前 8 位，那是「件内容」的指纹而不是 commit ⇒ 天然不在本条口径内
#     （同一仓里两套短码口径并存，这条边界不写出来，外人第一反应就是「押数为什么没被可达性判红」）；
#   · 判据 = 每个候选都要**从任一 ref 可达**（`rev-parse` 解析成完整 SHA 且该 SHA 在 `git rev-list --all`
#     里）；不可达且不在下面那份**在册名单** ⇒ FAIL 并列出全部出处。
#   · 🚨为什么不就用 `rev-parse` 的成功/失败：amend / force-push 甩掉的旧 commit 在本机对象库里仍然活着，
#     `rev-parse` 对它回成功 ⇒ 那是「本机算得出」而不是「外人算得出」，正是要判红的那一类（悬空对象）。名单每条都写清「它不可达为什么是既成事实」，整份随每次运行打印给外人看；
#   · 🚨名单只用来解释旧账，不许吸收新漂移：新增一个不可达短码必须显式写进这里 = 当众签字；
#   · `GV_NO_EXEMPT=1` 把名单清空 ⇒ 只为证「这条判据真能红」，红路径实测读数记在 OPTLOG 第九十六刀。
HEX7_RX = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{7}(?![0-9a-f])")
SHA7_EXEMPT = {
    "3abeced": "身份改写轮那条 hash 链的「根」（台账 L4382/L4575 逐字记的 根 → 改写后 HEAD → 本轮新提交）⇒ 改写后根 commit 不可达属预期",
    "dc43d70": "同那轮的「改写后 HEAD」⇒ 它自己又被后续改写甩掉",
    "29c7d84": "同那轮的「本轮新提交」⇒ 同上",
    "c6361f7": "第一次仓架体检那一笔（台账 L4331）在 PII 改写轮后被甩掉",
    "52dded8": "早期判决表入库那一笔（台账 L4351）同上",
    "7ae809b": "早期「去自指 / 归属表加行」两笔之一（台账 L4353/L4355）同上",
    "c4d04bc": "同那轮的另一笔（台账 L4353）同上",
    "2af3f7a": "被 `--force-with-lease` 甩掉的旧远端 tip（台账 L4691/L4712/L5019）⇒ 平台侧旧对象回收工单在册等的就是这类对象",
    "d539aa1": "外发机器**快照仓**那一笔（台账 L5149）= 另一个仓的 commit ⇒ 本仓不可达属预期",
    "6c75ab8": "第九十五刀那条公开面 commit 被 `--amend` 改消息后失效的旧 tip 抄值 ⇒ 它**不可达正是当时抄错的内容本身**，"
               "第九十六刀起在台账与 commit 消息里作为错值照登（旧值不删）⇒ 这条短码永远不可达，属既成事实",
    "d7ba14f": "第八十五刀那条公开面 commit 因误带主线身份签错作者而被 `--amend` 改写掉 ⇒ 台账 L6525 逐字记的"
               "就是「签错了作者 `d7ba14f`」这个错值本身（旧值不删）⇒ 本仓不可达属历史改写既成事实。"
               "🚨它在此前那一版判据下被算成「可达」：amend 甩掉的对象在本机对象库里还活着、`rev-parse` 回成功"
               "⇒ 本刀把判据收紧成「从任一 ref 可达」正是让它现形的那一条",
    "ed25519": "非 SHA：SSH 密钥类型名，恰好是 7 个十六进制字符（带下划线的写法 `id_ed25519_github` 由「不挨下划线」规则天然排除）",
}

_REF_COMMITS = None

def _ref_commits():
    """从**任一 ref** 可达的 commit 全集（`git rev-list --all` = 分支 + 标签 + 远端跟踪；🚨故意不带 `--reflog`，
    reflog 里的也是本机独有 = 外人算不出来，正是本条要判红的那一类）。"""
    global _REF_COMMITS
    if _REF_COMMITS is None:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-list", "--all"], capture_output=True, text=True)
        _REF_COMMITS = set(r.stdout.split())
    return _REF_COMMITS

def _sha7_reachable(tok):
    # 🚨第九十六刀自抓后收紧：单靠 `rev-parse --verify` 会**放过悬空对象** —— amend / force-push 甩掉的旧
    #   commit 在本机对象库里还活着，`rev-parse` 照样回成功，可外人 clone 之后算不出来。本条要的是
    #   「外人复算得出」，所以判据换成「解析成完整 SHA 且从任一 ref 可达」。实测凭据：在册的 `6c75ab8`
    #   用 rev-parse 解析得动（6c75ab8cadfdba…，本机悬空），而 `git rev-list --all` 里没有它。
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "--quiet", tok + "^{commit}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return False
    return r.stdout.strip() in _ref_commits()

def _sha7_iter(line):
    """逐枚产出「恰好 7 位十六进制」候选 = (短码, 起点, 终点)。排除口径四条一字未动：
    不挨下划线 · 全十进制不算（GitHub 工单号）· 科学计数法中段不算（右不挨 hex 由 HEX7_RX 的断言负责）。
    ⭐第一百三十刀把它从 `_sha7_in_line` 里抽出来给形态归类复用 —— 抽函数不是重构癖，是要**不允许出现
    两套候选口径**：判红扫一套、归类再扫另一套的话，归类就能靠「少扫一处」把红悄悄吞掉。"""
    for m in HEX7_RX.finditer(line):
        tok, a, b = m.group(0), m.start(), m.end()
        if line[a - 1:a] == "_" or line[b:b + 1] == "_":
            continue
        if not any(c in "abcdef" for c in tok):
            continue
        if line[b:b + 1] in "+-" or re.search(r"\d\.$", line[:a]):
            continue
        yield tok, a, b

def _sha7_in_line(line):
    return [t for t, _a, _b in _sha7_iter(line)]

# ── 形态归类（第一百三十刀 · 上一刀候选④ · ⭐只报不判）───────────────────────────
# 它抓的虫（实测凭据）：第一百二十八刀同族缺陷第十一次 —— 我把 git diff 的 index 行原文抄进台账散文，
#   那一行里的两枚 7 位是 **blob 短码**而不是 commit ⇒ 本条判据（只认 `^{commit}` 且从任一 ref 可达）
#   当然判红。判红本身没错，缺的是另一半：红面上只有一条通用修法（「现算换成可达值」/「三类既成事实才准
#   进豁免册」），而对这一类**两句修法都是错的** —— blob 换不成可达 commit，「抄写方式不当」更不是既成事实。
#   以前「认出它不是 commit + 给出拆开写的修法」只有人在读时才做 ⇒ 本刀把这另一半变成机检。
# 🚨立场（这一段的承重墙，源码写一条、红灯现场印一条）：形态归类**只决定修法那一行怎么说** ——
#   不许改判红条件、不许自动进 `SHA7_EXEMPT`、不许改「候选 / 可达 / 不可达」任何一处计数。
#   理由 = 若形态能免检，谁都能在一枚真抄错的 commit 前面写一句 index 把它洗成合法 ⇒ 这条尺子当场自废。
#   配套取向 = 归类拿不准时一律落到「类 B 散文抄值」走通用修法（宁可让人多查一眼，不放过一枚真错值）。
MORPH_FORMS = [
    ("A1", "git 的 index 行（该行 7 位 = blob 短码）",
     lambda line, a, b: "index " in line[:a]),
    ("A2", "tree/blob 对象行（ls-files -s · ls-tree · cat-file 的输出）",
     lambda line, a, b: bool(re.search(r"\b(?:tree|blob)\s+$", line[:a]))),
    ("A3", "git diff --raw 的冒号七段（mode + 两个 blob 短码）",
     lambda line, a, b: bool(re.match(r"^:\d{6}\s+\d{6}\s", line))),
    ("A4", "两段 hex 用 .. 连写（old..new 这个 diff 签名）",
     lambda line, a, b: bool(re.match(r"^\.\.[0-9a-f]{7}(?![0-9a-f])", line[b:]))
     or bool(re.search(r"[0-9a-f]{7}\.\.$", line[:a]))),
    ("A5", "路径段里（a/ 或 b/ 前缀，或紧挨文件扩展名）",
     lambda line, a, b: line[max(0, a - 2):a] in ("a/", "b/")
     or bool(re.match(r"^\.(?:md|py|txt|sh|cpp|json)\b", line[b:]))),
    ("A6", "hunk 段号行（@@ -N,M +N,M @@）",
     lambda line, a, b: bool(re.match(r"^@@+\s*[-+0-9,]", line))),
]
MORPH_NAME = {c: n for c, n, _f in MORPH_FORMS}

def morph_classify(tok, lines_by_loc):
    """→ (类名, {形态代号: 出处数})。类 A = 该行带 git 元数据形态（多半不是 commit）· 类 B = 散文抄值。
    纯静态只读已在册的行文本，不起子进程 ⇒ 不挤门 ⑤ 用时。出处按 where:line 逐条计数（同一行两处只算一处，
    与上面「同一行两处只算一处出处」同一口径）。"""
    tally = {}
    for loc in sorted(lines_by_loc):
        line = lines_by_loc[loc]
        for code, _name, pred in MORPH_FORMS:
            for t2, a, b in _sha7_iter(line):
                if t2 == tok and pred(line, a, b):
                    tally[code] = tally.get(code, 0) + 1
                    break
    return ("A" if tally else "B"), tally

REMEDY_A = ("      对口修法（类 A）= 这一枚多半**不是 commit 短码**，是 git 原始输出被整段抄进仓的痕迹"
            " ⇒ 修法 = 不抄原文，改成中文叙述（把行号、计数、对象类型拆开写；旧字不删，同一行加括注照登）；"
            "🚨不许进 SHA7_EXEMPT：豁免册只收「历史改写 / 别的仓 / 非 SHA 词」这三类既成事实，"
            "「抄写方式不当」不是既成事实。")
REMEDY_B = ("      对口修法（类 B）= 形态上拿不到任何 git 元数据证据 ⇒ 按下一行通用修法办"
            "（先现算换成可达值；确属那三类既成事实才准进豁免册并写明理由）。")

def sha7_check():
    no_ex = os.environ.get("GV_NO_EXEMPT") == "1"
    hits = {}
    hitlines = {}
    srcs_md = srcs_msg = 0

    def feed(where, text):
        for ln, line in enumerate(text.split("\n"), 1):
            for tok in _sha7_in_line(line):
                loc = f"{where}:{ln}"
                hits.setdefault(tok, set()).add(loc)  # 同一行两处只算一处出处
                # 第一百三十刀：顺手存下行文本，**只给红路的形态归类用**（绿路一行不印 ⇒ 打印面零改）
                hitlines.setdefault(tok, {})[loc] = line

    mds = [f for f in subprocess.run(
        ["git", "-C", str(ROOT), "-c", "core.quotePath=false", "ls-files", "*.md"],
        capture_output=True, text=True).stdout.split("\n") if f.strip()]
    for rel in mds:
        srcs_md += 1
        feed(rel, (ROOT / rel).read_text(encoding="utf-8", errors="replace"))

    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    unpushed = subprocess.run(
        ["git", "-C", str(ROOT), "rev-list", "origin/main..HEAD"],
        capture_output=True, text=True).stdout.split()
    seen, todo = set(), []
    for h in [head] + unpushed:
        if h and h not in seen:
            seen.add(h)
            todo.append(h)
    msg_hits = set()  # 只作旁证：消息面到底有没有候选（0 个也要说清）
    for h in todo:
        srcs_msg += 1
        text = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--pretty=%B", h],
                              capture_output=True, text=True).stdout
        feed(f"commit消息 {h[:7]}", text)
        for ln in text.split("\n"):
            msg_hits.update(_sha7_in_line(ln))

    live_list = {} if no_ex else SHA7_EXEMPT   # 🚨GV_NO_EXEMPT 必须真的清空名单，不许只改打印（第一版就栽在这）
    dead = {t: sorted(v) for t, v in hits.items() if not _sha7_reachable(t)}
    ex = {t: v for t, v in dead.items() if t in live_list}
    bad = {t: v for t, v in dead.items() if t not in live_list}
    print(f"  〔D 段附〕写死 git 短码可达性：扫描集 = 受版本控制 `.md` {srcs_md} 件（含台账，不沿用 D 段 SKIP）"
          f"+ commit 消息 {srcs_msg} 条（HEAD + `origin/main..HEAD`）⇒ 候选（去重）{len(hits)} 个"
          f"（其中来自消息面 {len(msg_hits)} 个）"
          f" · 可达 {len(hits) - len(dead)} · 不可达 {len(dead)}")
    if ex and not no_ex:
        print(f"  〔D 段附〕在册豁免 {len(ex)} 个短码 / {sum(len(v) for v in ex.values())} 处出处（名单随每次运行打印，只解释旧账）:")
        for t in sorted(ex):
            print(f"      · {t} 出处 {len(ex[t])} 处：{SHA7_EXEMPT[t]}")
    if no_ex:
        print("  〔D 段附〕GV_NO_EXEMPT=1 ⇒ 在册名单已清空，本行读数只用于验证红路径（不是日常判据）")
    if bad:
        print(f"  🚨〔D 段附〕不可达**且不在册**的 git 短码 {len(bad)} 个 ⇒ 仓里抄死了一个外人算不出来的 SHA，"
              f"不许 commit / 不许外发:")
        cls = {t: morph_classify(t, hitlines.get(t, {})) for t in bad}
        n_a = sum(1 for t in bad if cls[t][0] == "A")
        print(f"      形态归类（⭐只报不判：判红条件 · 豁免册 · 上面「候选 / 可达 / 不可达」三处计数"
              f" 一字未动，归类只决定下一行怎么说）= 类 A 非 commit 形态 {n_a} 枚"
              f" ｜类 B 散文抄值 {len(bad) - n_a} 枚")
        for t in sorted(bad):
            print(f"      · {t}  {bad[t][:4]}{' …' if len(bad[t]) > 4 else ''}")
            kind, tally = cls[t]
            det = " · ".join(f"{c} {MORPH_NAME[c]} ×{tally[c]}" for c in sorted(tally)) or \
                  "无（六条形态规则一条都没命中 ⇒ 按散文抄值办）"
            print(f"          形态（逐出处计数）= 类 {kind} ｜{det}")
            print(REMEDY_A if kind == "A" else REMEDY_B)
        print("      修法 = 现算把它换成当前可达的那个（旧值不删，只在同一行加括注照登更正）；"
              "🚨若它属于历史改写/别的仓/非 SHA 词这三类既成事实，才准进 SHA7_EXEMPT 并写明理由。")
        return 1
    print("  ✅〔D 段附〕抄死的 git 短码逐条可达（含 commit 消息面）")
    return 0

def main():
    show = "--show-baseline" in sys.argv
    res = scan()
    base = set()
    if BASELINE.is_file():
        base = {l.strip() for l in BASELINE.read_text(encoding="utf-8").split("\n")
                if l.strip() and not l.startswith("#")}
    bad_new, bad_old = [], []
    for key in sorted(res):
        vals = res[key]
        if not vals:
            print(f"  〔D 段〕{key}: 扫描集里零命中 ⇒ 本 key 无从判定（不算红，也不许当绿证据）")
            continue
        top = max(vals.values())
        print(f"  〔D 段〕{key}: 受检件 {len(vals)} 份 ⇒ 读数 {sorted(set(vals.values()))}"
              f" ⇒ 口径下限 = 最大读数 {top}（本段**只报不一致、不裁真值**）")
        for rel in sorted(vals):
            if vals[rel] != top:
                line = f"{key}\t{rel}\t{vals[rel]}\t(现最大 {top})"
                (bad_old if line in base else bad_new).append(line)
    if bad_old:
        print(f"  〔D 段〕baseline 里的旧账 {len(bad_old)} 条（已登记，不算新红）:")
        for l in bad_old:
            print(f"      · {l}")
    if bad_new:
        print(f"  🚨〔D 段〕跨件口径**新增不一致** {len(bad_new)} 条 ⇒ 同仓里同一主张有两个读数，"
              f"不许 commit / 不许外发:")
        for l in bad_new:
            print(f"      · {l}")
        print("      修法 = 把落后那份件的当前值追到现最大（旧字一句不删，只在行尾或单元格末尾加括注）；")
        print("      🚨不许为了过门把它塞进 baseline —— 先给用户看清单。建议写法（人工确认后手工追加）:")
        for l in bad_new:
            print(f"        echo '{l}' >> tools/claims_scope.baseline")
        return 1
    print("  ✅〔D 段〕跨件口径一致（同面各件对同一主张只有一个当前读数）")
    if show:
        print("  （--show-baseline：当前无新增不一致，baseline 无需追加）")
    return 0

if __name__ == "__main__":
    rc_d = main()
    # 第九十六刀附项：写死 git 短码可达性（含 commit 消息面）⇒ 与 D 段合并退出码
    sys.exit(rc_d | sha7_check())
