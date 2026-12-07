#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""⑤ 口径闸门的 **E 段 = 表 3 印面可复算性对账**（第一百一十四刀，**只报不判**）。

它抓的虫：判决表 `表 3` 的每一行同时印在两处 ——
  · **印面**：表 3 的「单价序 delta 均值」列，**4 位**小数（`%.4f`）；
  · **自检行**：紧跟着的「阶梯自检（目标 A/B）」与「阶梯自检补充（目标 A/B）」两行，
    里面那条 `按 rho 升序的序列`、`逆序对数`、`单调不降 = 是/否`、`首尾差` 全由**程序内部的 6 位**值算出。
⇒ 外人手里只有 4 位印面 ⇒ 他按印面逐格复算出来的逆序对数/判定，**可能与自检行印的不是一回事**
   （4 位下两档变相等 ⇒ 逆序对消失 ⇒ 逆序数只会 ≤ 印面，最坏能把「否」复算成「是」）。
这正是本项目反复复发的同一族缺陷：**打印面精度低于判据内部精度** ⇒ 主张不可由印面复算
（第七十刀 gap 放大、第九十二刀写死跨件字面、② 溯源的同形缺陷，同一类）。

口径（v1）：
  · 只读 `results/` 里受版本控制的 `.txt`（清单走 `git ls-files -z`，与 ①②③⑥ 同一口径）；
  · 表 3 必须先 `split('### 表 3-附')` 截断 ⇒ 附表行首同样形如 `| A(`，不截断会串台；
  · 复算只用印面 4 位：`|delta| < 5e-5` 的档印面本就是 `0.0000` ⇒ 不再二次归零；
    4 位下**相等不算逆序**（严格 `>`），因为印面没有更多信息可用；
  · 剔档（补充行）= 去掉 `rho = 1` 那一档，与印面那句话同一口径；
  · 对账三件事：逆序对数是否逐字同、单调不降判定是否同、首尾差绝对偏差（印面 6 位 vs 印面 4 位复算）。

🚨**只报不判**：本脚本**恒 `exit 0`**，不新增判据、不改绿基线、门数仍是六道。
  为什么不升成判据：库里已实测有「4 位印面复算不出印面那条旗」的格 ⇒ 一旦升成判据，
  已归档件当场全红，而归档件印面**不许追改**（协议 §硬约束）⇒ 那是一条永远修不掉的红灯。
  先只报不判、把数登进台账，是否升成判据由用户裁决。
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROW_RE = re.compile(r"^\|\s*[AB]\(")
SEQ_RE = re.compile(r"按 rho 升序的序列 = (.+?) ⇒")
INV_RE = re.compile(r"逆序对数 (\d+) / 共 (\d+) 对")
FLAG_RE = re.compile(r"单调不降 = ([是否])")
DIFF_RE = re.compile(r"首尾差 = ([+\-][0-9.]+)")


def list_files():
    try:
        out = subprocess.run(["git", "-c", "core.quotePath=false", "ls-files", "-z", "results"],
                             cwd=ROOT, capture_output=True, check=True).stdout
        names = [n.decode("utf-8", "replace") for n in out.split(b"\0") if n]
        names = [n for n in names if n.endswith(".txt")]
        if names:
            return sorted(names), "受版本控制（git ls-files）"
    except Exception:
        pass
    return sorted(str(p.relative_to(ROOT)) for p in (ROOT / "results").glob("*.txt")), "工作树列举（git 不可用时的兜底）"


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


def printed_selfcheck(text, kind, side):
    """kind: '全档' -> 「阶梯自检（目标 X）」 · '剔档' -> 「阶梯自检补充（目标 X）」"""
    key = "阶梯自检补充（目标 %s）" % side if kind == "剔档" else "阶梯自检（目标 %s）" % side
    for ln in text.split("\n"):
        if key in ln:
            m = SEQ_RE.search(ln)
            if not m:
                return None
            seq = [float(x) for x in re.split(r"\s*<\s*", m.group(1).strip())]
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
            return dict(seq=seq, inv=inv, tot=tot, flag=fl, diff=df)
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


def main():
    names, src = list_files()
    print("E 段 = 表 3 印面可复算性对账（第一百一十四刀）· 扫描集口径 = %s · 件数 %d（现算不写死）" % (src, len(names)))
    print("口径：只用印面 4 位列复算逆序对数/判定/首尾差，与自检行印的 6 位内部值对账；4 位下相等不算逆序；剔档 = 去掉 rho=1。")
    print("🚨本段只报不判 ⇒ 恒 exit 0（不升判据的理由见脚本头注释）。")
    hit = []
    n_read = 0
    n_mismatch = 0
    n_flag_flip = 0
    max_dev = 0.0
    max_dev_where = ""
    tot_eq = 0
    tot_lost = 0
    tot_decl = 0
    for rel in names:
        try:
            text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print("  🚨读不到 %s：%s" % (rel, e))
            continue
        if "阶梯自检" not in text:
            continue
        rows = table3_rows(text)
        if not rows:
            print("  🚨%s 有自检行但表 3 没解析出数据行 ⇒ 本件跳过（口径不符，不是判红）" % rel)
            continue
        per = []
        for kind in ("全档", "剔档"):
            for side in ("A", "B"):
                sel = [x for x in sorted(rows, key=lambda x: x[1]) if x[0] == side]
                if kind == "剔档":
                    sel = [x for x in sel if x[1] != 1.0]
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
                r = recompute(vals)
                dev = abs(round(r[3], 6) - pr["diff"])
                if dev > max_dev:
                    max_dev = max_dev if max_dev > dev else dev
                    max_dev_where = "%s %s/%s 印面 %+0.6f vs 4 位复算 %+0.6f" % (Path(rel).name[-24:], kind, side, pr["diff"], r[3])
                # 档对级普查只在「全档」行做（剔档行是全档行的子集，重复计会把同一个虫数两遍）
                hint = ""
                if kind == "全档":
                    eqp, lostp, declp = eaten_pairs(vals, pr["seq"])
                    tot_eq += len(eqp)
                    tot_lost += len(lostp)
                    tot_decl += len(declp)
                    if declp:
                        hint = "（被吃掉的降沿档：" + " ".join(
                            "rho %g→%g 印面 %.6f→%.6f 印面 4 位同为 %.4f" % (rhos[i], rhos[j], pr["seq"][i], pr["seq"][j], vals[i])
                            for (i, j) in declp) + "）"
                same = (r[0] == pr["inv"]) and (r[2] == pr["flag"])
                if not same:
                    n_mismatch += 1
                    if r[2] != pr["flag"]:
                        n_flag_flip += 1
                    per.append("      %s/%s：❌逆序 印面 %d/%d -> 4 位复算 %d/%d ｜判定 印面 %s -> 复算 %s ｜首尾差 印面 %+0.6f -> 复算 %+0.6f（偏差 %.1e）｜4 位同值对 %d"
                               % (kind, side, pr["inv"], pr["tot"], r[0], r[1], pr["flag"], r[2], pr["diff"], r[3], dev, r[4]) + hint)
        if per:
            hit.append(rel)
            print("  ✳ %s" % Path(rel).name)
            for x in per:
                print(x)
    print("── E 段汇总（现算）──")
    print("  对账读数行数 = %d（= 有自检行的件数 × 2 目标 × 2 口径）· 逐件明细见上面 ✳ 段" % n_read)
    print("  4 位印面复算与自检行**不符**的读数行 = %d 行，分布在 %d 件" % (n_mismatch, len(hit)))
    print("  其中判定翻转（印面「否」被 4 位印面复算成「是」）= %d 行 ⇒ 这类是「外人照印面能复算出相反结论」的硬伤" % n_flag_flip)
    print("  档对级普查（只在「全档」行做 ⇒ 剔档行是全档子集不重复计）：4 位相等的档对 = %d，其中自检行 6 位并不相等 = %d，其中 6 位仍是降沿（= 可能被印面精度吃掉的逆序）= %d" % (tot_eq, tot_lost, tot_decl))
    print("  首尾差最大绝对偏差 = %.1e（%s）" % (max_dev, max_dev_where or "无读数"))
    print("  → E 段只报不判 ⇒ 本段不改退出码（恒 0）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
