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
    sys.exit(main())
