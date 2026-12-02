#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""口径闸门（本仓自带，可对外复算）。三段，任一不符 ⇒ **退出码 1**。

 A. **红线**：本仓**不许**出现「自适应 / 动态放置有效」这类主张。命中**允许**存在，但必须
    落在**否定句**里（同一行含否定标记）；出现一条不带否定的 ⇒ FAIL。
    🚨第三十九刀修的门洞：旧版否定标记里有**裸一个「未」字** ⇒ 「未**来**补测即可」把一句原样
    违反红线的主张盖章放行（印 `OK(否定句)`）。现在 ①否定标记一律按正则取词界、`未` 写作
    `未(?!来)`；②新增 **AGGRAVATOR = 「留待将来」类措辞**（未来 / 补测 / 日后 / future work /
    later…）⇒ 命中它就**取消该行的否定资格**：「以后补测」本身就等于承认它有效。
    🚨仍存的边界（登记，不假装已修）：红线是**词形**匹配 ⇒ 没人写过的说法（例如把主张写成
    「换一批常驻专家后 decode 更划算」而完全不用「放置」二字）仍然隐形。这是正则红线的固有上限，
    真正的兜底是 B 段 + 人工审。
 B. **负结果 scope**：**凡提到动态 / 自适应放置或负结果的交付物件**，都必须**至少一条**把
    结论限定在「四次尝试 / 四次挂账」范围内的句子。🚨第三十九刀修的门洞：旧版要求「该文件里
    有 >=1 条 scope 措辞」⇒ 一句 `We re-ran the script four times.` 就能满足（`four times` 不问
    它限定的是什么结论）。现在改成 **同一行内 scope 措辞必须与主题词共现**，并把裸 `four times`
    从措辞表里删掉。
    没提到该主题的件 = n/a（打印出来，不算失败）。缺一条 ⇒ FAIL（防「日后被人摘出一句像正面的话」）。
 C. **计数一致性**（第三十九刀新增 · 治「抄死的数」这条根，已犯三次）：登记表 = 一组**会随下一刀
    变的仓库自身对象计数**（.py 数 / bench 数 / 归档张数 / 引用处数 / commit 条数 / 受版本控制文件数）。
    交付物里任何一行只要写了登记表里的数，就必须 ①**与现场现算值相等** ②同行带**现算锚**
    （`现算` / `为准` / 一条能跑出该数的命令）。①不符 = 该数已经漂了（最坏情况）；②不符 = 抄死。
    两种都 FAIL。扫描集 = 全部受版本控制 .md **减去 `OPTLOG.md`**（逐轮留痕里本来就有当时读数）
    ⇒ 与 A/B 的扫描集**故意不同**：A 段故意不扫 `ATTRIBUTION.md`（它自带红线 grep 命令 = 自伤），
    C 段必须扫它（这轮两处活漂移正是在它里面）。

扫描集 A/B = **交付物**，现算不写死：根目录 `README*.md` + `RESUME_onepage*.md` + `writeups/*.md`。
🚨**故意排除** `OPTLOG.md`（工作台账）与 `ATTRIBUTION.md`（见上）。新建一个根目录 `RESUME.md`
   这类**不在命名规格里**的文件以前会**静默脱检** ⇒ 现在 A/B 段把它当**交付物命名违规**报出来（见 D 读侧）。

用法： python3 tools/gv_claim_check.py
"""
import re, subprocess, sys, pathlib, collections

def git(*a):
    return subprocess.run(['git','-c','core.quotePath=false',*a],capture_output=True,text=True).stdout

TRACKED=[p for p in git('ls-files').split('\n') if p]
# 第六十刀登记：根目录新增交付物 `CHANGELOG.md`（发布记录）⇒ 进 A/B 扫描集，**不是**加豁免。
FILES=[p for p in TRACKED if p.endswith('.md') and (
    re.match(r'^(README(\.en)?\.md|RESUME_onepage(_en)?\.md|CHANGELOG\.md)$',p) or p.startswith('writeups/'))]
# D 读侧：根目录长得像交付物的 .md，却不在命名规格里 ⇒ 静默脱检 = 违规
# 第六十刀改的是**排除条件的来源**：原来靠手写名单，现在先问「它在不在 FILES 里」⇒
# 🚨只收紧不放宽：凡进了 A/B 扫描集的根目录 md 才算有归属；没进的（含 ATTRIBUTION / OPTLOG 那两条有意排除）仍旧报。
ORPHAN=[p for p in TRACKED if re.match(r'^[A-Za-z][A-Za-z0-9_]*\.md$',p)
        and p not in FILES
        and p not in ('README.md','README.en.md','RESUME_onepage.md','RESUME_onepage_en.md','ATTRIBUTION.md','OPTLOG.md')]

# A 红线：语言 -> 主张形态的正则（**肯定句**才算违规）
RED = {
 'zh': [r'(自适应|动态|在线|运行时)放置[^。|]{0,12}(有效|成立|划算|赢了|跑赢|带来收益|省|快|提升)',
        r'动态放置[^。|]{0,10}(省|快)[^。|]{0,6}\d',
        r'(重放置|换放置|迁移放置|动态换)[^。|]{0,12}(有效|成立|划算|省|快|赚|提升)',
        r'放置[^。|]{0,14}(省|快|提升|赚)\s*(?:了)?\s*\d+(?:\.\d+)?\s*(?:%|倍)'],
 'en': [r'\b(adaptive|dynamic) placement (actually )?(works|pays off?|is effective|wins|outperforms)\b',
        r'\b(adaptive|dynamic|online|runtime)[- ]?(re-?)?placement\b[^.]{0,40}\b(effective|works|pays off?|wins|outperforms|saves?|faster|gain[s]?)\b',
        r'\bre-?plac(?:e|ment)\b[^.]{0,40}\b(effective|works|wins|pays off?|saves?|faster)\b',
        r'\bplacement\b[^.]{0,30}\b(saves?|is \d+(?:\.\d+)?% faster|wins|gains? \d)\b'],
}
# 否定标记（一律正则、取词界；🚨别放裸「未」——它会命中「未来」）
NEG = {
 'zh': [r'不含', r'不是', r'没有', r'不成立', r'从未', r'不许', r'并非', r'不作', r'不写', r'不报',
        r'只报', r'作废', r'撤回', r'挂账', r'不做', r'不再', r'未(?!来)', r'一次都没', r'零次',
        r'无\s*(?:主张|有效)', r'不做'],
 'en': [r'\bno\b', r'\bnot\b', r'\bnever\b', r'\bneither\b', r'\bfails?\b', r'\bwithout\b',
        r'\bvoid(ed)?\b', r'\bretract', r'\bunsettled\b', r'\bno\b.{0,20}claim'],
}
# 加重情节：命中 = 该行**失去**否定资格（「留待将来再测」= 承认它有效）
AGG = {
 'zh': [r'未来', r'补测', r'将来', r'日后', r'待测', r'以后', r'还会再'],
 'en': [r'\bfuture work\b', r'\bwill be (measured|tested|re-?measured)\b', r'\bto be (measured|tested)\b',
        r'\b(later|eventually|soon)\b'],
}
TRIGGER = {
 'zh': ['动态放置','自适应放置','负结果'],
 'en': [r'\b(adaptive|dynamic) placement\b', r'\bnegative result\b'],
}
# B scope：必须与主题词**同行共现**
SCOPE = {   # 只收**已在定稿里出现的措辞**，不收我自己临时编的说法
 # 【公开面第四十五刀扩表】旧词表只认「四 / four」⇒ **正文越陈旧反而越绿**（这就是那次「正文口径大面积停在
 #   四次」能活过六道门的根因，同类计数错第五次）。现把「五次挂账 / 五棵判决树 / five unsettled bookings / five
 #   decision trees」一并收进来 —— 收的仍是**定稿里已存在的措辞**：中文见首屏「五棵判决树、五次挂账」那行行尾
 #   追加件与本次追加件，英文见本次英文追加件，没有一条是我临时编的说法。
 # 🚨这是**扩表不是放松**：主题词与 scope 措辞「同行共现」这条判据一个字未动，只是允许限定里写**对的次数**。
 'zh': [r'本(仓库|项目)的四次尝试', r'四次跑前写死的判决树',
        r'(四次|四棵)[^。|]{0,10}(挂账|尝试|打脸|判决树)',
        r'本(仓库|项目)的五次尝试', r'五棵跑前写死的判决树',
        r'(五次|五棵)[^。|]{0,10}(挂账|尝试|打脸|判决树)'],
 'en': [r'\bfour (pre-registered|attempts|pre-committed|unsettled|refutations|bookings|trees)\b',
        r'\bfour (pre-set|kill(ed)?|dead)\b',
        r'\bfive (pre-registered|attempts|pre-committed|unsettled|refutations|bookings|trees)\b',
        r'\bfive (pre-set|kill(ed)?|dead)\b'],
}

def lang(p): return 'en' if re.search(r'(_en|\.en)\.md$', p) else 'zh'

bad=0
print('### 扫描集 A/B（现算，%d 件交付物；OPTLOG / ATTRIBUTION 有意排除，见脚本头）' % len(FILES))
for p in sorted(FILES): print('  ', p)
print('### 根目录 .md 命名规格外的交付物（🚨静默脱检 = 违规）=', ORPHAN or '无')
bad += len(ORPHAN)

print('\n--- A 红线：命中必须全在否定句里（且该行不得有「留待将来」类加重情节）---')
for p in sorted(FILES):
    L = lang(p); t = pathlib.Path(p).read_text(encoding='utf-8')
    for ln, line in enumerate(t.split('\n'), 1):
        for pat in RED[L]:
            if re.search(pat, line, re.I):
                neg = any(re.search(n, line, re.I) for n in NEG[L])
                agg = any(re.search(a, line, re.I) for a in AGG[L])
                if agg and neg: tag='🚨违规(否定被「留待将来」取消)'; v=1
                elif neg:       tag='OK(否定句)'; v=0
                else:           tag='🚨违规(无否定)'; v=1
                bad += v
                print(f'  {tag} {p}:{ln} :: {line.strip()[:96]}')
print('  红线小计违规 =', bad)

print('\n--- B 负结果 scope：主题词与 scope 措辞必须**同行共现** ---')
for p in sorted(FILES):
    L = lang(p); lines = pathlib.Path(p).read_text(encoding='utf-8').split('\n')
    trig = sum(1 for l in lines if any(x in l for x in TRIGGER['zh']) or any(re.search(x,l,re.I) for x in TRIGGER['en']))
    n = sum(1 for l in lines
            if (any(x in l for x in TRIGGER['zh']) or any(re.search(x,l,re.I) for x in TRIGGER['en']))
            and any(re.search(s,l) for s in SCOPE[L]))
    if trig == 0:
        print(f'  n/a {p:34s} 未提到动态放置 / 负结果 ⇒ 本判据不适用'); continue
    bad += (0 if n>=1 else 1)
    print(f'  {"OK " if n>=1 else "🚨缺"} {p:34s} 主题行 {trig} 行 / 同行带 scope 的行 {n} 行（要求 >=1）')

print('\n--- C 计数一致性：登记表里的数必须「= 现场现算」且「同行带现算锚」---')
def n_txt():   return len([p for p in git('ls-files','results').split('\n') if p.endswith('.txt')])
def n_py():    return len([p for p in TRACKED if p.endswith('.py')])
def n_bench(): return len([p for p in TRACKED if p.endswith('.py') and p.startswith('bench_')])
def n_refs():  return len(re.findall('HANDOFF', pathlib.Path('OPTLOG.md').read_text(encoding='utf-8')))
def n_commit():return len(git('rev-list','--count','HEAD').split()) and int(git('rev-list','--count','HEAD').strip())
# 🚨第四十一刀：判据串一律提成常量，因为**打印给外人抄的那条串本身坏过** ——
#   `git ls-files results | grep -c '\.txt$'` 在**默认 core.quotePath** 下把非 ASCII 路径转义成
#   `"results/...txt"` ⇒ 行尾不是 `.txt` ⇒ 现场只回 4（真值 43）= 自描述命令静默说谎。
#   正确口径 = 显式 `-c core.quotePath=false`（与本文件 git() helper 和第 ⑥ 段一致）。
HOW_PY    = "git ls-files '*.py' | wc -l"
HOW_BENCH = "git ls-files '*.py' | grep -c '^bench_'"
HOW_TXT   = "git -c core.quotePath=false ls-files results | grep -c '\\.txt$'"
HOW_REFS  = "grep -o HANDOFF OPTLOG.md | wc -l"
REG = [   # (名字, 文档里的写法, 现算值, 现场怎么算（打出来给外人复算；带现算值的那四条进下面的自检）)
 ('.py 总数',       r'仓库共\s*(\d+)\s*个 \.py',              n_py(),      HOW_PY),
 ('bench_*.py 数',  r'bench_\*\.py[^\d\n]{0,4}(\d+)\s*个',    n_bench(),   HOW_BENCH),
 ('归档判决表张数', r'(\d+)\s*张(?:判决表|归档| \.txt)',        n_txt(),     HOW_TXT),
 ('归档短码个数',   r'(\d+)\s*个短码',                        n_txt(),     "上式逐张取 md5 前 8 ⇒ 数 = 张数"),
 ('HANDOFF 引用处数', r'(\d+)\s*处引用',                      n_refs(),    "grep -o HANDOFF OPTLOG.md | wc -l"),
 ('commit 条数',    r'(\d+)\s*条 commit',                     None,        "git rev-list --count HEAD（🚨会变 ⇒ 只许写判据不许写数）"),
 ('受版本控制文件数', r'受版本控制文件数[^0-9]*(\d+)',           None,        "git ls-files | wc -l（同上）"),
 ('EN 归档判决表张数', r'(\d+)\s+(?:verdict tables?|archived tables?)', n_txt(), "same as 归档判决表张数（EN 面）"),
 ('EN HANDOFF 引用处数', r'(\d+)\s+(?:references|citations)',        None,     "grep -o HANDOFF OPTLOG.md | wc -l（不许写死）"),
]
ANCHOR=re.compile(r'现算|为准|recompute|re-count|git ls-files|grep -[co]|wc -l|rev-list')
CS=[p for p in TRACKED if p.endswith('.md') and p!='OPTLOG.md']
print('  扫描集 = 全部受版本控制 .md 减 OPTLOG.md（%d 件）' % len(CS))
for name, pat, live, how in REG:
    hits=0
    for p in sorted(CS):
        for ln,line in enumerate(pathlib.Path(p).read_text(encoding='utf-8').split('\n'),1):
            m=re.search(pat,line)
            if not m: continue
            hits+=1
            why=[]
            if live is not None and m.group(1)!=str(live): why.append(f'值已漂：文写 {m.group(1)} / 现场 {live}')
            if not ANCHOR.search(line): why.append('无现算锚（抄死）')
            if why:
                bad+=len(why)
                print(f'  🚨 {p}:{ln} [{name}] {" + ".join(why)} :: {line.strip()[:88]}')
    lv = ('=' + str(live)) if live is not None else '不许写死（只许写判据）'
    print('  · %-14s 现场现算 = %s · 命中 %d 行 · 判据 = `%s`' % (name, lv, hits, how))
# 防复发 = 写死成动作：ANCHOR 只判「这行有没有带判据**字样**」，判不出判据本身是坏的
#   ⇒ 每条**印出来的**现场判据必须自己跑出同一个数，否则口径门 FAIL（第四十一刀，台账 §5.2z16）。
SELFCHECK = [('.py 总数', HOW_PY, n_py()), ('bench_*.py 数', HOW_BENCH, n_bench()),
             ('归档判决表张数', HOW_TXT, n_txt()), ('HANDOFF 引用处数', HOW_REFS, n_refs())]
print('\n--- C自检：上面每条**印出来的**现场判据要能自己跑出同一个数（防"自描述命令说谎"）---')
for name, cmd, live in SELFCHECK:
    out = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True).stdout.strip()
    if out != str(live): bad += 1
    print(f'  {"OK " if out == str(live) else "🚨"} {name:14s} 判据自己回 {out!r} · python 现算 {live}  :: {cmd}')
print('  📋边界：`commit 条数` / `受版本控制文件数` 有意**只许写判据不许写数**（每刀都变）⇒ live=None ⇒ 不进自检')

print('\n### 口径断言', 'PASS' if bad==0 else f'FAIL({bad})')
sys.exit(0 if bad==0 else 1)
