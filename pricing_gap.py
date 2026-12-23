#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-⑪ · 单价判据的**形式化** + 小规模**精确最优上界**（纯组合件 · 零计时 · 零测量）

## 口径正本（本件不新造判据，只把已有的判据写成可证伪的形式）
抄自 `writeups/paper_short.md` §4 与归档表 `results/2026-11-22_P1-②c_err单价_bs512.txt`（短码 `2e7f1cb2`）的口径行：

* `u_e` = 只把专家 e 放进 CPU 腿（单专家扰动档）时测到的 KL —— 🚨它**已经含**该专家的命中率；
* `kappa_e = u_e / 命中_e` = 与流量无关的专家属性（它只做跨域比较，**不是**任何一种选常驻集的顺序 —— 两处正本都没拿它排序，本件因此不设「kappa 序」，免得打稻草人）；
* 判据 = 在**预算**下选**常驻集**（放在 GPU 上的专家集合），CPU 腿上的专家按单价付 KL。

两条目标函数本件**都算**，因为它们**不同物**（这条差异是盘上两件旧件之间的差异，本件只是把它抓出来登记）：

* **目标 A** = `min Σ_{e∈CPU} u_e` —— 归档表 `2e7f1cb2` 第 17 行的 `M1 单价` 口径；
  那张表旁边的 `3ce6836d` 那 3/3 格（判据选出的常驻集 = 实测最优）就是在 A 的**同尺寸**特例上取得的；
* **目标 B** = `min Σ_{e∈CPU} 命中_e × u_e` —— `writeups/paper_short.md` §4「判据」行的字面写法。

两种预算口径也**都算**：

* **个数预算**（归档装置口径：`gc` = GPU 上专家**个数**；🚨归档装置里八个专家同尺寸 ⇒ 与字节预算等价）；
* **字节预算**（本件新增：`Σ_{e∈GPU} m_e <= M`，且允许专家尺寸异构 —— 这才是「离最优上界多远」这句问话成立的前提）。

形式：`min Σ_{e∈CPU} val_e`  s.t.  `Σ_{e∈GPU} m_e <= M` = **整数背包**；
精确最优 = 背包 DP 精确解 + 小规模**暴力穷举**逐格交叉核对（不同则当场 assert 崩掉，不出表）。

## 本件的边界（照登，不粉饰）
1. 🚨**零计时**：全件不 import `time`、不碰引擎、不碰那把尺子、不读任何 `results/` 原件 ——
   真实例那一格的 `u_e` 与命中率**逐字抄自归档表 `2e7f1cb2` 阶段 1**（原件留在文件里，本件不重跑、不改判、不复验那张表的 3/3）；
2. 读数与机器状态无关：同一 `--seed` 换机器**逐位相同**（种子一律走字符串种子 ⇒ 与 `PYTHONHASHSEED` 无关；本件自己印表体 md5 作押数）；
3. 头行 date / loadavg / python 版本**只是保鲜凭据**，不进表体、不参与 md5；
4. 本件**不产出任何跨机性能收益结论**，也不给任何放置类改动的收益判断 ——
   它只回答一句：「这个判据在它自己的形式下，离同一个形式下的精确最优有多远」。
"""
import argparse
import datetime
import hashlib
import os
import random
import sys

# 纯逻辑核已抽到 src/hetero_moe/pricing.py（逐字搬移、算法零改动）；
# 本文件只保留三张表的打印面与 main。bootstrap 让 `python pricing_gap.py`
# 在仓库根直接照跑（与抽取前用法一致）。
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from hetero_moe.pricing import (  # noqa: E402
    BASE, EPS, N_ORDER, N_RATIO, N_HEAT, N_IDX, ORDER_NAMES, REAL,
    HDR1, RULE1, NOTE1, HDR1B, RULE1B, NOTE1B,
    opt_dp_cost, opt_brute_cost, pack_by_order, orders, make_instance,
    vals_for, nz, quant, scan_cell, fmt1, run_scan, inversions, seq_faces,
)

def run_ladder(E, rho_list, phi, n_inst, seed, kappa_hi, out, ctr):
    """表 3 = rho 阶梯：**E 与 phi 钉死，只动 rho** ⇒ 这一张是「单价序离精确最优的差距随异构度上升」这句话的考核位。
    列口径与表 1 逐字相同（同一份 `scan_cell` + `fmt1`）；单调性与逆序对数在表尾自印，进表体、进押数。"""
    if list(rho_list) != sorted(rho_list):
        raise SystemExit("🚨--rho-ladder 必须升序（单调性考核位的定义域就是升序的 rho）")
    out += ["### 表 3 - rho 阶梯（E=%d 与 phi=%g 钉死 · 只动 rho=%s · 每格 %d 个实例 · 种子 %d · kappa 抽样上界 %g）" % (
        E, phi, ",".join(("%g" % r) for r in rho_list), n_inst, seed, kappa_hi),
            "", HDR1, RULE1, "", NOTE1, ""]
    seq = {obj: [] for obj in ("A", "B")}
    means = {obj: {name: [] for name in ORDER_NAMES} for obj in ("A", "B")}
    # K-4 收口（第九十二刀）：表尾那句「按最大值列读到几个档」原来是**打印面打字写死的跨件字面**（抄的是第八十刀那张归档的读数）
    # ⇒ 换一档 E/phi 它就是错数，而且错在被押数护着的表体里。现在多攒一份内存量，由**本件自己的表 3** 现算。
    # 🚨只新增这一份内存量：表 3 与表 3-附 的**数据列一个字节未动**（同一份 `scan_cell` + `fmt1`，列口径 14 格一字未改）。
    mxs = {obj: [] for obj in ("A", "B")}   # 每档 (单价序 delta 最大, 比值序 delta 最大)，先过 nz ⇒ 与表 3 印面逐字同口径
    for rho in rho_list:
        acc = {}
        res = scan_cell(E, rho, phi, n_inst, seed, kappa_hi, ctr, brute_e_max=E, brute_cap=4096, acc=acc)
        for obj in ("A", "B"):
            seq[obj].append(res[obj][2])          # 第 3 位 = 单价序 delta 均值（未经 nz 的原始值）
            mxs[obj].append((nz(res[obj][4]), nz(res[obj][6])))   # 第 5 / 7 位 = 单价序 / 比值序 delta 最大（= 表 3 印面第 9 / 12 列）
            for name in ORDER_NAMES:              # 附表用：四个序各自的均值（原始值，未过 nz）
                means[obj][name].append(acc[obj][name])
            out.append(fmt1(res[obj], E, rho, phi, n_inst))
    out.append("")
    for obj in ("A", "B"):
        xs = seq[obj]
        fa, va = seq_faces(xs)   # 第一百一十九刀：印面串与反读值同源 ⇒ 逆序对数吃 va 而不是原始 xs
        out.append("> **阶梯自检（目标 %s）**：单价序 delta 均值 按 rho 升序的序列 = %s ⇒ **单调不降 = %s**（逆序对数 %d / 共 %d 对）；"
                   "首尾差 = %+.6f（末减首）。这一行进表体、进押数 ⇒ 主张成不成都是这张表自己印出来的。" % (
                       obj, " < ".join(fa), "是" if inversions(va) == 0 else "否",
                       inversions(va), len(xs) * (len(xs) - 1) // 2, nz(xs[-1] - xs[0])))
        xs = [v for (r, v) in zip(rho_list, seq[obj]) if r != 1.0]
        # K-1 guard（第八十六刀）：剔完 `rho = 1` 若还有档 ⇒ 逐字节走原路径；空列表不再取 `xs[-1]`
        if xs:
            fb, vb = seq_faces(xs)   # 第一百一十九刀：同上，剔档行也吃印面反读值
            out.append("> **阶梯自检补充（目标 %s）**：**剔掉 `rho = 1` 那一档**（同尺寸 ⇒ 预算按个数等价 ⇒ 单价序必然命中精确最优，这一档是平凡档，留着它等于自欺）"
                       "之后按 rho 升序的序列 = %s ⇒ **单调不降 = %s**（逆序对数 %d / 共 %d 对）；首尾差 = %+.6f。" % (
                           obj, " < ".join(fb), "是" if inversions(vb) == 0 else "否",
                           inversions(vb), len(xs) * (len(xs) - 1) // 2, nz(xs[-1] - xs[0])))
        else:
            out.append("> **阶梯自检补充（目标 %s）**：**剔掉 `rho = 1` 那一档**之后**没有档剩下**（本阶梯只给了 `rho = 1` 这一档 ⇒ 剔完是空列表）"
                       "⇒ **单调不降 = 不适用**、**逆序对数 = 不适用**、**首尾差 = 不适用**：空列表的逆序对恒为 0、`xs[-1]` 无定义 ⇒ 拿空列表判「是」就是自欺。"
                       "这一行同样进表体、进押数 ⇒ 「只给平凡档」这条路径由表自己印成「不适用」，既不崩也不是假绿。" % obj)
    # ---- 表 3-附：跨序 delta **均值**对照（第八十一刀补的装置位 · 与表 3 同一批实例 · 进表体、进押数）----
    out += ["", "### 表 3-附 - 跨序 delta 均值对照（与表 3 同一批实例同一份 `scan_cell` · 只补均值不看最大值 · E=%d 与 phi=%g 钉死）" % (E, phi),
            "", HDR1B, RULE1B, "", NOTE1B, ""]
    for ix, rho in enumerate(rho_list):
        for obj in ("A", "B"):
            m = means[obj]
            flags = ["是" if m[N_ORDER][ix] <= m[other][ix] + 1e-9 else "否" for other in (N_RATIO, N_HEAT, N_IDX)]
            # ⭐第一百二十一道出口 A：表 3-附这 4 个 delta 均值列同批提到 6 位 —— 与表 3 同一件之内
            # 必须同一位宽（否则 `face_width` 现算会印出「同件多位宽」⇒ 本刀正是靠它现形）。
            out.append("| {} | {} | {} | {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {} | {} | {} |".format(
                "A(sum u_e)" if obj == "A" else "B(sum hit*u_e)", E, rho, phi, n_inst,
                nz(m[N_ORDER][ix]), nz(m[N_RATIO][ix]), nz(m[N_HEAT][ix]), nz(m[N_IDX][ix]),
                flags[0], flags[1], flags[2]))
    out.append("")
    # ---- 跨口径对照的两个计数：K-4 收口（第九十二刀）起**现算**，判据与表 3-附 的均值判据同一容差 ----
    all_ix = list(range(len(rho_list)))
    keep_ix = [i for i, r in enumerate(rho_list) if r != 1.0]
    maxfull = {o: sum(1 for i in all_ix if mxs[o][i][0] <= mxs[o][i][1] + 1e-9) for o in ("A", "B")}
    maxtrv = {o: sum(1 for i in keep_ix if mxs[o][i][0] <= mxs[o][i][1] + 1e-9) for o in ("A", "B")}

    def frac(o, tab, den):     # 分母由调用方给：全档那一栏 = 全部档数，剔档那一栏 = 剔完剩下的档数
        # 🚨剔完是空列表 ⇒ 不许印 0/0 冒充读数（与第八十六刀 K-1 guard 同一口径）
        return "%d/%d" % (tab[o], den) if den else "不适用（剔完是空列表）"

    for obj in ("A", "B"):
        m = means[obj]
        keep = [i for i, r in enumerate(rho_list) if r != 1.0]
        full = [sum(1 for i in range(len(rho_list)) if m[N_ORDER][i] <= m[o][i] + 1e-9) for o in (N_RATIO, N_HEAT, N_IDX)]
        ntrv = [sum(1 for i in keep if m[N_ORDER][i] <= m[o][i] + 1e-9) for o in (N_RATIO, N_HEAT, N_IDX)]
        out.append("> **跨序均值自检（目标 %s）**：按 **delta 均值** 口径，单价序在全部 %d 档里不劣于 比值序 **%d/%d**、热度序 **%d/%d**、下标序 **%d/%d**；"
                   "剔掉 `rho = 1` 平凡档后 = 比值序 %d/%d、热度序 %d/%d、下标序 %d/%d。"
                   "对照**本件自己的表 3** 按 **最大值** 列同容差现算：比值序 A 侧 %s、B 侧 %s；剔掉 `rho = 1` 平凡档后 A 侧 %s、B 侧 %s。"
                   "（判据 = 单价序 delta 最大 <= 比值序 delta 最大 + 1e-9，值先过 `nz` ⇒ 外人照表 3 印面即可逐格复算，不必知道任何参数）"
                   "⇒ 两个口径会不会给出相反结论、以及这个对照数**本身**，都由这一张表自己印，进表体、进押数。"
                   "第九十二刀起这一句改为现算：旧版印的是打字写死的跨件字面，换一档 E/phi 就是错数 —— 错数已在三张归档件里（两张印错），归档不追改、只在台账照登。" % (
                       obj, len(rho_list), full[0], len(rho_list), full[1], len(rho_list), full[2], len(rho_list),
                       ntrv[0], len(keep), ntrv[1], len(keep), ntrv[2], len(keep),
                       frac("A", maxfull, len(rho_list)), frac("B", maxfull, len(rho_list)),
                       frac("A", maxtrv, len(keep_ix)), frac("B", maxtrv, len(keep_ix))))


def run_real(out, rho_list, phi_list, seed):
    out += ["", "### 表 2 - 真实例那一格（`u_e` 与命中率**逐字抄自归档表 `2e7f1cb2` 阶段 1** · 原件未重跑 · 尺寸变体是合成的）",
            "",
            "| 尺寸口径 | rho | 预算 phi | 目标 | 精确最优(CPU 腿代价) | 全放 CPU 代价 tot | 单价序 delta | 比值序 delta | 热度序 delta | 下标序 delta | 单价序 gap | 单价序常驻集 | 判据是否=最优 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            "",
            "> 读法同表 1：四个 delta 列有界 0~1，`gap` 只作参考（分母趋 0 会放大）。`tot` 一列就是分母，外人可现算绝对超额 = `delta x tot`。",
            "> 尺寸异构那一格 `rho = 16`（重量在 100~1600 之间对数均匀），预算仍取归档装置口径 `phi = 3/8`；",
            "> `phi` 取大取小都可能退化成「常驻个数相同」的同解 —— 那本身就是要登记的事实，不藏。"]
    freq = [f for _, f, _ in REAL]
    ue = [u for _, _, u in REAL]
    for rho in rho_list:
        rng = random.Random("pgreal-%d-%d-%d" % (seed, rho, len(REAL)))
        wts = [BASE if rho == 1 else int(round(BASE * rho ** rng.random())) for _ in REAL]
        for phi in phi_list:
            M = int(round(phi * sum(wts)))
            for obj in ("A", "B"):
                vals = vals_for(obj, freq, ue)
                tot = sum(vals)
                o = opt_dp_cost(vals, wts, M)
                b = opt_brute_cost(vals, wts, M)
                assert abs(b - o) < 1e-9 * max(1.0, abs(o)), ("DP/暴力不一致(real)", rho, phi, obj, b, o)
                cells, chosen, gap_unit = [], "", 1.0
                for (name, order) in orders(vals, freq, wts):
                    g = pack_by_order(wts, M, order)
                    c = tot - sum(vals[i] for i in g)
                    cells.append(nz((c - o) / tot) if abs(tot) > EPS else 0.0)
                    if name == N_ORDER:
                        chosen = ",".join(str(REAL[i][0]) for i in sorted(g))
                        gap_unit = c / o if o > EPS else 1.0
                out.append("| {} | {} | {} | {} | {:.4e} | {:.4e} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {} |".format(
                    "同尺寸(归档口径)" if rho == 1 else "异构(合成尺寸)", rho, phi,
                    "A(sum u_e)" if obj == "A" else "B(sum hit*u_e)", o, tot,
                    cells[0], cells[1], cells[2], cells[3], gap_unit,
                    "{" + chosen + "}", "是" if cells[0] <= 1e-9 else "否"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2].strip())
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--n", type=int, default=120, help="每格实例数（默认 120）")
    ap.add_argument("--kappa-hi", type=float, default=64.0, help="单专家 KL 属性的抽样上界")
    ap.add_argument("--out", default="", help="可选：把表体另存一份")
    ap.add_argument("--only", default="all", choices=["all", "scan", "real", "ladder"],
                    help="印哪几张表：默认 all = 表 1 + 表 2（与已归档那一轮逐字节相同）；ladder = 只印表 3")
    ap.add_argument("--rho-ladder", default="",
                    help="表 3 的 rho 阶梯 = 逗号分隔的升序列表（如 1,1.5,2,3,4,6,8,12,16）；留空 = 不印表 3")
    ap.add_argument("--lad-e", type=int, default=8,
                    help="表 3 钉死的专家数 E（默认 8 = 归档装置的八个专家口径）")
    ap.add_argument("--lad-phi", type=float, default=0.35,
                    help="表 3 钉死的常驻预算 phi（默认 0.35）")

    a = ap.parse_args()
    lad = [float(x) for x in a.rho_ladder.split(",")] if a.rho_ladder else []
    if lad != sorted(lad):
        raise SystemExit("🚨--rho-ladder 必须是升序列表（单调性考核位的定义域就是升序的 rho）")

    la = open("/proc/loadavg").read().split()
    print("# P2-⑪ 单价判据形式化 + 精确最优上界 | 头行: date=%s loadavg=%s/%s/%s python=%s seed=%d n=%d kappa_hi=%g" % (
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), la[0], la[1], la[2],
        sys.version.split()[0], a.seed, a.n, a.kappa_hi))
    print("# 入库门槛：头行 loadavg 第一个数 < 0.8（本件是纯组合 => 绝对值与抢核无关，头行只作保鲜凭据，不进表体不算 md5）")
    if lad and a.only in ("all", "ladder"):
        print("# 表 3 考核位口径（头行凭据：不进表体、不算 md5）only=%s rho_ladder=%s lad_E=%d lad_phi=%g n=%d" % (
            a.only, a.rho_ladder, a.lad_e, a.lad_phi, a.n))
    out = []
    ctr = {"brute": 0}
    if a.only in ("all", "scan"):
        run_scan([8, 10, 12], [1, 4, 16], [0.35, 0.60], a.n, a.seed, a.kappa_hi, out, ctr)
    if a.only in ("all", "real"):
        run_real(out, [1, 16], [0.375, 0.55], a.seed)
    if lad and a.only in ("all", "ladder"):
        run_ladder(a.lad_e, lad, a.lad_phi, a.n, a.seed, a.kappa_hi, out, ctr)
    body = "\n".join(out)
    print(body)
    print("\n自检：DP 精确解 vs 暴力穷举 交叉核对格数 = %d（逐格 abs 差 < 1e-9*max(1,|opt|)，不同则上面早已 assert 崩掉）" % ctr["brute"])
    print("表体 md5（押数，现算）= %s" % hashlib.md5(body.encode("utf-8")).hexdigest())
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(body + "\n")


if __name__ == "__main__":
    main()
