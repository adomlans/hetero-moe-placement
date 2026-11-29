#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""口径闸门（本仓自带，可对外复算）。判两件事，任一不符 ⇒ **退出码 1**：

 A. **红线**：本仓**不许**出现「自适应 / 动态放置有效」这类主张。命中**允许**存在，但必须
    落在**否定句**里（同一行含否定标记）；出现一条不带否定的 ⇒ FAIL。
 B. **负结果 scope**：**凡提到动态 / 自适应放置或负结果的交付物件**，都必须**至少一条**把
    结论限定在「四次尝试 / 四次挂账」范围内的句子（中英各按自己语言已定稿的措辞判）。
    没提到该主题的件 = n/a（打印出来，不算失败）。缺一条 ⇒ FAIL
    （防的是「日后被人摘出一句像正面的话」）。

扫描集 = **交付物**，现算不写死：根目录 `README*.md` + `RESUME_onepage*.md` + `writeups/*.md`。
🚨**故意排除** `OPTLOG.md`（工作台账，逐轮留痕里本来就要引用被撤回的措辞）与
   `ATTRIBUTION.md`（它自带这条红线 grep 命令本身，扫它就是自伤）。

用法： python3 tools/gv_claim_check.py
"""
import re, subprocess, sys, pathlib

FILES = [p for p in subprocess.run(['git','ls-files'],capture_output=True,text=True).stdout.split('\n')
         if p.endswith('.md') and (
            re.match(r'^(README(\.en)?\.md|RESUME_onepage(_en)?\.md)$', p) or p.startswith('writeups/'))]

# A 红线：语言 -> 主张形态的正则（**肯定句**才算违规）
RED = {
 'zh': [r'(自适应|动态)放置[^。|]{0,10}(有效|成立|划算|赢了|跑赢|带来收益)',
        r'动态放置[^。|]{0,10}(省|快)[^。|]{0,6}\d'],
 'en': [r'\b(adaptive|dynamic) placement (actually )?(works|pays off?|is effective|wins|outperforms)\b'],
}
# 否定标记：命中行必须至少含一个，否则算「无否定断言」= 违规
NEG = {
 'zh': ['不含','不是','没有','不成立','从未','不许','无 ','并非','未','只报','作废','撤回','挂账','不做','撤销'],
 'en': [r'\bno\b', r'\bnot\b', r'\bnever\b', r'\bneither\b', r'\bfails?\b', r'\bwithout\b',
        r'\bvoid\b', r'\bretract'],
}
# 主题触发词：件里出现了它们，B 就要求该件自带 scope 限定
TRIGGER = {
 'zh': ['动态放置','自适应放置','负结果'],
 'en': [r'\b(adaptive|dynamic) placement\b', r'\bnegative result\b'],
}
# B scope：语言 -> 「负结果只在这四次尝试范围内」的措辞
SCOPE = {   # 只收**已在定稿里出现的措辞**，不收我自己临时编的说法
 'zh': [r'本(仓库|项目)的四次尝试', r'四次跑前写死的判决树',
        r'(四次|四棵)[^。|]{0,10}(挂账|尝试|打脸|判决树)'],
 'en': [r'\bfour (pre-registered|attempts|pre-committed|unsettled|refutations|bookings|trees)\b',
        r'\bfour times\b'],
}

def lang(p): return 'en' if re.search(r'(_en|\.en)\.md$', p) else 'zh'

bad=0; print(f'### 扫描集（现算，{len(FILES)} 件交付物；OPTLOG / ATTRIBUTION 有意排除，见脚本头）')
for p in sorted(FILES): print('  ', p)

print('\n--- A 红线：命中必须全在否定句里 ---')
for p in sorted(FILES):
    L = lang(p); t = pathlib.Path(p).read_text(encoding='utf-8')
    for ln, line in enumerate(t.split('\n'), 1):
        for pat in RED[L]:
            if re.search(pat, line, re.I):
                neg = any((n in line) for n in NEG['zh']) or any(re.search(n, line, re.I) for n in NEG['en'])
                tag = 'OK(否定句)' if neg else '🚨违规(无否定)'
                bad += 0 if neg else 1
                print(f'  {tag} {p}:{ln} :: {line.strip()[:96]}')
print('  红线小计违规 =', bad)

print('\n--- B 负结果 scope：提到该主题的件必须自带限定 ---')
for p in sorted(FILES):
    L = lang(p); t = pathlib.Path(p).read_text(encoding='utf-8')
    trig = sum(t.count(x) for x in TRIGGER['zh']) + sum(len(re.findall(x, t, re.I)) for x in TRIGGER['en'])
    n = sum(len(re.findall(pat, t)) for pat in SCOPE[L])
    if trig == 0:
        print(f'  n/a {p:34s} 未提到动态放置 / 负结果 ⇒ 本判据不适用')
        continue
    bad += (0 if n>=1 else 1)
    print(f'  {"OK " if n>=1 else "🚨缺"} {p:34s} 主题提及 {trig} 处 / scope 措辞 {n} 条（要求 >=1）')
print('\n### 口径断言', 'PASS' if bad==0 else f'FAIL({bad})')
sys.exit(0 if bad==0 else 1)
