#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""结构闸门（本仓自带，可对外复算）。对每个 MD 文件判四件事，任一不符 ⇒ **退出码 1**：

 A. 表格列数：以「表头分隔行」的格数为准，同一张表里每一行（含表头）格数必须相同。
    🚨**代码围栏内部不参与判表**（围栏里的 `|` 是文本不是表格）。
 A2. **围栏必须闭合**（第三十九刀新增）：``` 的行数是奇数 ⇒ 从那一行起**整个文件后续都落在
    围栏内** ⇒ 判表范围被摘空。这条门就是为了让「一行围栏让全篇免检」变成一次**报错**而不是
    一次静默。**不闭合时报错之后仍然继续判后面那些表**（不再掩掉）⇒ 门洞关掉两次。
 A3. **单行伪表**（第三十九刀新增）：一行以 `|` 开头、格数 >=3、但下一行不是分隔行也不是表格行
    ⇒ 它长得像表头却没有分隔行 ⇒ 渲染成一段裸文本，而旧版门只看「连续 >=2 行」⇒ 列数根本没查。
 B. 引用块空行：以 `>` 开头的行（**含 <=3 空格缩进**，CommonMark 里那仍算引用块），其前一行必须是
    **空行 / `>` / 标题行**。CommonMark 不允许引用块打断段落 ⇒ 紧贴正文的 `>` 会原样显示。
    🚨 >=4 空格缩进的 `>` **另外单判**：那已经不在引用块里（要么是整个缩进块=代码，要么是段落的
    惰性续行）⇒ 无论前一行是什么都算违规，因为 `>` 会照字显示。

🚨**本闸门故意不判的事**（登记 = 下面「已知不判」，别把绿灯读成这些也过了）：
  · **格子内容的对齐语义**：`| cat | 0.279ms −34.1% |  |` 是三格、列数合法，但两列内容被揉进了
    一列 ⇒ 门判**格数**不判**每格是什么**。等列数的两格互换同理。（凭据见 OPTLOG §5.2z13）
  · 表格以外的语义、数字对不对、口径对不对 —— 那些是 ②③④⑤ 的事。

用法： python3 tools/gv_md_check.py $(git ls-files '*.md')
"""
import sys, re, unicodedata

SEP=re.compile(r'^\s*\|[\s:|-]+\|\s*$')

def width(s):
    w=0
    for ch in s:
        w+= 2 if unicodedata.east_asian_width(ch) in ('W','F') else 1
    return w

def cells(line):
    s=line.strip()
    if s.startswith('|'): s=s[1:]
    if s.endswith('|'): s=s[:-1]
    return s.replace('\\|','\x00').split('|')

def fence_mask(lines):
    """返回 (每行是否在围栏内, 未闭合围栏的行号或 None)。
    🚨行数 = 奇数 ⇒ 最后一个 ``` 没有配对 ⇒ 它**不算开栏**（把它当普通文本），
    于是「一行未闭合围栏让全篇后续表免检」这个门洞被关掉；同时它自己会被报出来。"""
    inside=False; mask=[]; opens=[]
    for n,l in enumerate(lines):
        if l.startswith('```'):
            opens.append(n+1)
            inside = not inside; mask.append(True); continue
        mask.append(inside)
    if len(opens)%2==1:
        # 奇数道栏 ⇒ 到底哪一道是「开」哪一道是「闭」已经无从判定 ⇒ 整篇**一律按围栏外处理**
        # （宁可多判也不漏判）：未闭合的那一行会被单独报出来，它后面那些表也照判。
        return [False]*len(mask), opens[-1]
    return mask, None

def check(path):
    lines=open(path,encoding='utf-8').read().split('\n')
    inf,unclosed=fence_mask(lines)
    bad=[]; tables=0; nosplit=[]; single=[]; bq=0; empty_cells=0
    i=0
    while i < len(lines):
        l=lines[i]
        if inf[i] or not l.strip().startswith('|'):
            i+=1; continue
        # 一个表格块的起点 = 上一行不是表格行
        prev_tbl = i>0 and (not inf[i-1]) and lines[i-1].strip().startswith('|')
        if prev_tbl:
            i+=1; continue
        if i+1 < len(lines) and (not inf[i+1]) and SEP.match(lines[i+1]):
            sep=cells(lines[i+1])
            if not all(set(c.replace(' ','').replace(':','').replace('\x00',''))<=set('-') or c.replace(' ','')=='' for c in sep):
                i+=1; continue
            tables+=1
            exp=len(sep)
            if len(cells(lines[i]))!=exp: bad.append((i+1,'header',len(cells(lines[i])),exp,lines[i]))
            j=i+2
            while j<len(lines) and (not inf[j]) and lines[j].strip().startswith('|') and not SEP.match(lines[j]):
                n=len(cells(lines[j]))
                if n!=exp: bad.append((j+1,'row',n,exp,lines[j]))
                empty_cells+= sum(1 for c in cells(lines[j]) if c.strip()=='')
                j+=1
            i=j; continue
        # A3 单行伪表：它自己就是一整块，且长得像表头（>=3 个 |）
        nxt=lines[i+1] if i+1<len(lines) else ''
        if len(cells(l))>=3 and not nxt.strip().startswith('|'):
            single.append((i+1, len(cells(l)), l)); i+=1; continue
        # 🚨A 的门洞补法：连续 >=2 行以 `|` 开头、但第二行不是分隔行 ⇒ 这张表的**分隔行丢了**
        j=i+1
        while j<len(lines) and (not inf[j]) and lines[j].strip().startswith('|'): j+=1
        if j>i+1: nosplit.append((i+1, j-i, lines[i]))
        i=j if j>i+1 else i+1
    # B 引用块空行（判据吃前导空白：<=3 空格仍是引用块；>=4 空格单判）
    for k,l in enumerate(lines):
        if inf[k]: continue
        ind=len(l)-len(l.lstrip(' '))
        if ind>=4 and l.lstrip().startswith('>'):
            bq+=1; print(f'  L{k+1} [bq-indent>=4] 四空格以上缩进的 > 不在引用块里（会照字显示） :: {l.strip()[:80]}'); continue
        if l.lstrip().startswith('>') and k>0:
            p=lines[k-1]
            if p.strip() and not p.lstrip().startswith('>') and not p.lstrip().startswith('#'): bq+=1
    print(f'## {path}  表数={tables}  列数不符行数={len(bad)}  疑似缺分隔行={len(nosplit)}  '
          f'单行伪表={len(single)}  引用块缺空行={bq}  围栏未闭合={0 if unclosed is None else 1}  '
          f'(旁证:空单元={empty_cells})')
    if unclosed is not None:
        print(f'  L{unclosed} [fence] ``` 没有配对 ⇒ 旧版从这里起整篇不判表 ⇒ 现在改成报错并继续判后面的表')
    for ln,kind,n,exp,txt in bad:
        print(f'  L{ln} [{kind}] 实际{n}列/期望{exp}列 :: {txt[:110]}')
    for ln,nrows,txt in nosplit:
        print(f'  L{ln} [nosplit] 连续 {nrows} 行以 | 开头但没有分隔行 ⇒ 该表被漏判、列数根本没被查 :: {txt[:110]}')
    for ln,n,txt in single:
        print(f'  L{ln} [single] 单行伪表：{n} 个格但没有分隔行 ⇒ 渲染成裸文本、列数没查 :: {txt[:110]}')
    return len(bad)+len(nosplit)+len(single)+bq+(1 if unclosed is not None else 0)

rc=0
for p in sys.argv[1:]:
    rc += check(p)
print('### 结构断言', 'PASS' if rc==0 else f'FAIL({rc})')
sys.exit(0 if rc==0 else 1)
