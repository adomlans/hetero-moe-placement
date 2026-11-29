#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""结构闸门（本仓自带，可对外复算）。对每个 MD 文件判两件事，任一不符 ⇒ **退出码 1**：

 A. 表格列数：以「表头分隔行」的格数为准，同一张表里每一行（含表头）格数必须相同。
    🚨**代码围栏内部不参与判表**（围栏里的 `|` 是文本不是表格）。
 B. 引用块空行：以 `>` 开头的行，其前一行必须是**空行 / `>` / 标题行**。
    CommonMark **不允许引用块打断段落** ⇒ 紧贴正文的 `>` 会被原样显示、引用块根本没生效。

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
    """返回每行是否在 ``` 围栏内部（围栏行本身也算内部，判表时一并跳过）。"""
    inside=False; mask=[]
    for l in lines:
        if l.startswith('```'):
            inside = not inside; mask.append(True); continue
        mask.append(inside)
    return mask

def check(path):
    lines=open(path,encoding='utf-8').read().split('\n')
    inf=fence_mask(lines)
    bad=[]; tables=0; nosplit=[]; bq=0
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
                j+=1
            i=j; continue
        # 🚨A 的门洞补法：连续 >=2 行以 `|` 开头、但第二行不是分隔行 ⇒ 这张表的**分隔行丢了**
        j=i+1
        while j<len(lines) and (not inf[j]) and lines[j].strip().startswith('|'): j+=1
        if j>i+1: nosplit.append((i+1, j-i, lines[i]))
        i=j if j>i+1 else i+1
    # B 引用块空行
    for k,l in enumerate(lines):
        if l.startswith('>') and k>0:
            p=lines[k-1]
            if p.strip() and not p.startswith('>') and not p.startswith('#'): bq+=1
    print(f'## {path}  表数={tables}  列数不符行数={len(bad)}  疑似缺分隔行={len(nosplit)}  引用块缺空行={bq}')
    for ln,kind,n,exp,txt in bad:
        print(f'  L{ln} [{kind}] 实际{n}列/期望{exp}列 :: {txt[:110]}')
    for ln,nrows,txt in nosplit:
        print(f'  L{ln} [nosplit] 连续 {nrows} 行以 | 开头但没有分隔行 ⇒ 该表被漏判、列数根本没被查 :: {txt[:110]}')
    return len(bad)+len(nosplit)+bq

rc=0
for p in sys.argv[1:]:
    rc += check(p)
print('### 结构断言', 'PASS' if rc==0 else f'FAIL({rc})')
sys.exit(0 if rc==0 else 1)
