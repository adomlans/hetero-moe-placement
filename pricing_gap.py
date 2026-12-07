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
import itertools
import math
import random
import sys

BASE = 100          # 同尺寸专家的基准重量（组合学单位，不是字节）
EPS = 1e-12
# 四条启发式：都是「按某个序往 GPU 里塞，装不下就跳过继续」。下标序 = 评审要的最朴素连续分块。
N_ORDER = "单价序(目标值降序)"
N_RATIO = "价值/尺寸比序"
N_HEAT = "热度序(命中率降序)"
N_IDX = "下标序(朴素连续分块)"
ORDER_NAMES = (N_ORDER, N_RATIO, N_HEAT, N_IDX)


# ---------- 精确最优（两条路，互为体检；都返回「CPU 腿最小代价」同一口径） ----------
def opt_dp_cost(vals, wts, cap):
    """整数背包精确解：max Σ_{e∈GPU} val_e s.t. Σ_{e∈GPU} w_e <= cap ⇒ 返回 tot - 最优常驻价值。"""
    if cap < 0:
        return float("inf")
    tot = sum(vals)
    g = 0
    for w in wts:
        g = math.gcd(g, w)
    if g > 1:                                    # 整数容量下整体约 gcd 不改变可行集
        wts = [w // g for w in wts]
        cap //= g
    dp = [0.0] * (cap + 1)                       # dp[c] = 容量不超过 c 时能常驻的最大价值
    for i, v in enumerate(vals):
        w = wts[i]
        if w > cap:
            continue
        for c in range(cap, w - 1, -1):          # 0/1 背包：逆序扫，每件最多用一次
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
    return tot - dp[cap]


def opt_brute_cost(vals, wts, cap):
    """暴力穷举（只用于 E 很小的一格交叉核对）。"""
    tot = sum(vals)
    best = None
    for r in range(len(vals) + 1):
        for gpu in itertools.combinations(range(len(vals)), r):
            if sum(wts[i] for i in gpu) <= cap:
                c = tot - sum(vals[i] for i in gpu)
                if best is None or c < best:
                    best = c
    return tot if best is None else best


# ---------- 四条启发式 ----------
def pack_by_order(wts, cap, order):
    left, gpu = cap, []
    for i in order:
        if wts[i] <= left:
            left -= wts[i]
            gpu.append(i)
    return gpu


def orders(vals, freq, wts):
    n = len(vals)
    return [(N_ORDER, sorted(range(n), key=lambda i: -vals[i])),
            (N_RATIO, sorted(range(n), key=lambda i: -(vals[i] / max(wts[i], 1)))),
            (N_HEAT, sorted(range(n), key=lambda i: -freq[i])),
            (N_IDX, list(range(n)))]


# ---------- 实例生成（本件自己钉死种子；不读任何尺子） ----------
def make_instance(rng, E, rho, kappa_hi):
    """返回 (wts, freq, u)。u_e = 命中_e × kappa_e —— 保持「`u_e` 已含流量」这条正本口径。"""
    wts = [BASE if rho == 1 else int(round(BASE * rho ** rng.random())) for _ in range(E)]
    raw = [1.0 / (i + rng.random() * 3.0) for i in range(E)]
    tot_w = sum(raw)
    freq = [r / tot_w for r in raw]
    # 🚨必须 shuffle：不排的话 freq 随下标单调降 ⇒「热度序」与「下标序」是同一个序，两列 baseline 变一列（第七十刀自查抓到）
    rng.shuffle(freq)
    kap = [rng.uniform(1.0, kappa_hi) for _ in range(E)]
    return wts, freq, [f * k for f, k in zip(freq, kap)]


def vals_for(obj, freq, u):
    """目标 A 的每专家代价 = u_e；目标 B = 命中_e × u_e。两者不同物。"""
    return list(u) if obj == "A" else [f * x for f, x in zip(freq, u)]


# ---------- 真实例：逐字抄自归档表 2e7f1cb2 阶段 1（命中% 已 /100；原件未重跑） ----------
# 阶段 1 命中% = [42.3, 13.2, 17.7, 6.8, 1.4, 12.6, 6.0, 0.1]（原表印到 0.1% => 相加 = 100.1 而非 100.0，
# 这是原表的显示精度，本件不做归一化 —— 两目标都是齐次函数，比值型读数不受整体缩放影响）。
# 交叉核对（本件零读 results/，故只登记在此）：下面八个 u_e 之和 = 5.8122e-05
#   = 归档表 results/2026-11-22_P1-②c_err单价_bs512.txt 第 82 行自己印的 "Sigma u_e=5.8122e-05"
#   => 本件那张逐字抄录的表与本仓归档件在最后一位小数上对得上（复算命令见 OPTLOG 本节）。
# 归档装置口径 gc = 3（GPU 常驻 3 个 / 共 8 个）=> 本件真实例取预算 phi = 3/8 = 0.375 复现它。
REAL = [(0, 0.423, 1.8054e-05),
        (1, 0.132, 3.1517e-06),
        (2, 0.177, 2.7506e-05),
        (3, 0.068, 3.9594e-06),
        (4, 0.014, 7.9542e-08),
        (5, 0.126, 2.4294e-06),
        (6, 0.060, 2.5952e-06),
        (7, 0.001, 3.4673e-07)]

HDR1 = ("| 目标 | E | rho(尺寸跨度底数) | 预算 phi | 实例数 | 精确最优占全 CPU 比 均值 | "
        "**单价序 delta 均值** | delta p95 | delta 最大 | 单价序=最优 占比 | 比值序 delta 最大 | 热度序 delta 最大 | 下标序 delta 最大 | 单价序 gap 均值 |")
RULE1 = "|" + "---|" * 14
NOTE1 = ("> 读法：**主口径 `delta = (启发式 CPU 腿代价 - 精确最优 CPU 腿代价) / 全放 CPU 代价`，有界在 0~1**"
         "（0 = 判据恰好选出精确最优；0.05 = 比最优多付全 CPU 代价的 5%）。"
         "末列 `gap = 启发式/最优` 只作参考：精确最优趋 0 时 gap 会放大到不可读（第七十刀自查抓过：同一批实例里下标序的 gap 最大能冲到 1e10 量级，"
         "而同一实例的 delta 只有千分之几）=> 一切结论只看 delta。|delta| < 5e-5（含浮点求和顺序造成的极小负值）先归 0 再印，打印面不许出现 -0.0000。")


HDR1B = ("| 目标 | E | rho(尺寸跨度底数) | 预算 phi | 实例数 | 单价序 delta 均值 | 比值序 delta 均值 | "
         "热度序 delta 均值 | 下标序 delta 均值 | 单价序不劣于比值序 | 单价序不劣于热度序 | 单价序不劣于下标序 |")
RULE1B = "|" + "---|" * 12
NOTE1B = ("> 读法：**这张附表只补一件事 —— 把「另外三个序在表 3 里只印了最大值」那处装置局限补成均值口径**（第八十一刀）。"
          "同一批实例、同一份 `scan_cell` ⇒ 与表 3 逐格同源：单价序那一列与表 3 的「单价序 delta 均值」列逐字相同，外人可逐格对账。"
          "「不劣」的口径 = `单价序均值 <= 该序均值 + 1e-9`（容差 = 浮点求和顺序量级，与表 2 的「判据是否=最优」同一口径）。")


def nz(x):
    """delta 归零窗：绝对值 < 5e-5 的（含浮点求和顺序造成的极小负值 / 负零）一律归 0，免得打印面出现 -0.0000。
    ⭐第一百二十一道：印面位宽由 4 位提到 6 位 ⇒ 旧句「delta 只印 4 位小数」照登于此不再成立（归零阈本身没动）。"""
    return 0.0 if abs(x) < 5e-5 else x


def quant(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


# ---------- 一个扫描格的公共算法（表 1 与表 3 共用同一份代码 ⇒ 两张表口径逐字同源） ----------
def scan_cell(E, rho, phi, n_inst, seed, kappa_hi, ctr, brute_e_max=10, brute_cap=120, acc=None):
    """跑 n_inst 个合成实例，返回 {目标: 一行} —— 列口径 = HDR1（14 格），表 1 / 表 3 共用。
    （第八十一刀加了一个**可选出参** `acc`：传 dict 时顺手回填「四个序各自的 delta 均值」，只给表 3 附表用 ⇒ HDR1 的 14 列口径一字未动，表 1 / 表 2 不传 `acc` 故打印面逐字节不变。）
    `brute_e_max` / `brute_cap` 只影响「DP 精确解 vs 暴力穷举」的交叉核对格数（打印在自检行，不进表体）。"""
    d = {obj: {name: [] for name in ORDER_NAMES} for obj in ("A", "B")}
    gp = {obj: [] for obj in ("A", "B")}
    exact_frac = {obj: 0.0 for obj in ("A", "B")}
    hit_opt = {obj: 0 for obj in ("A", "B")}
    for k in range(n_inst):
        rng = random.Random("pgscan-%d-%d-%d-%.3f-%d" % (seed, E, rho, phi, k))
        wts, freq, u = make_instance(rng, E, rho, kappa_hi)
        M = int(round(phi * sum(wts)))
        for obj in ("A", "B"):
            vals = vals_for(obj, freq, u)
            tot = sum(vals)
            o = opt_dp_cost(vals, wts, M)
            if E <= brute_e_max and ctr["brute"] < brute_cap:      # 交叉核对：DP 精确解 vs 暴力穷举
                b = opt_brute_cost(vals, wts, M)
                assert abs(b - o) < 1e-9 * max(1.0, abs(o)), ("DP/暴力不一致", E, rho, phi, k, obj, b, o)
                ctr["brute"] += 1
            scale = tot if abs(tot) > EPS else 1.0
            exact_frac[obj] += o / scale
            for (name, order) in orders(vals, freq, wts):
                g = pack_by_order(wts, M, order)
                c = tot - sum(vals[i] for i in g)
                d[obj][name].append((c - o) / scale)
                if name == N_ORDER:
                    gp[obj].append(c / o if o > EPS else 1.0)
                    if (c - o) / scale <= 1e-9:
                        hit_opt[obj] += 1
    res = {}
    for obj in ("A", "B"):
        res[obj] = (obj, exact_frac[obj] / n_inst,
                    sum(d[obj][N_ORDER]) / n_inst, quant(d[obj][N_ORDER], 0.95), max(d[obj][N_ORDER]),
                    hit_opt[obj] / n_inst, max(d[obj][N_RATIO]), max(d[obj][N_HEAT]), max(d[obj][N_IDX]),
                    sum(gp[obj]) / n_inst)
        if acc is not None:      # 🚨只在传了 acc 时回填：不进 res、不进 fmt1 ⇒ 已有三张表的字节零变化
            acc[obj] = {name: sum(d[obj][name]) / n_inst for name in ORDER_NAMES}
    return res


def fmt1(res, E, rho, phi, n_inst):
    """把 scan_cell 的结果印成 HDR1 那一行（打印面唯一的 nz / 格式化位置）。"""
    obj, ex, d_mean, d_p95, d_max, hit, r_max, h_max, i_max, gap_mean = res
    # ⭐第一百二十一道出口 A（用户裁决 = 先 A 后 B）：表 3 这 8 个数列印面 4 位 -> 6 位。
    # 为什么提：表 3 的 delta 列是「外人手里唯一的凭据」，而自检行的逆序对数/判定由内部 6 位值算出
    #   ⇒ 打印面精度低于判据内部精度 ⇒ 外人照印面能把「否」复算成「是」（第 114 刀实测 6 行翻面）。
    #   提到 6 位 = 与自检行同一位宽 ⇒ 一件之内不再有两套精度，这一整类虫此后无法产生。
    # 🚨代价照登：此后同点位复跑印不出与归档件逐字相同的押数（4 位存量 / 6 位增量两代并存，归档件不追改）。
    # 🚨只改打印位宽：nz 归零阈 5e-5、判据、比较容差 1e-9、抽样种子一概未动（表 2 的 4 位不在本刀范围，见 OPTLOG 边界条）。
    return ("| {} | {} | {} | {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.0%} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
        "A(sum u_e)" if obj == "A" else "B(sum hit*u_e)", E, rho, phi, n_inst, ex,
        nz(d_mean), nz(d_p95), nz(d_max), hit, nz(r_max), nz(h_max), nz(i_max), gap_mean))


def run_scan(E_list, rho_list, phi_list, n_inst, seed, kappa_hi, out, ctr):
    out += ["### 表 1 - 合成实例扫描（每格 %d 个实例 · 种子 %d · kappa 抽样上界 %g）" % (n_inst, seed, kappa_hi),
            "", HDR1, RULE1, "", NOTE1, ""]
    for E in E_list:
        for rho in rho_list:
            for phi in phi_list:
                res = scan_cell(E, rho, phi, n_inst, seed, kappa_hi, ctr)
                for obj in ("A", "B"):
                    out.append(fmt1(res[obj], E, rho, phi, n_inst))


def inversions(xs):
    """逆序对数：度量「序列离单调不降有多远」，0 = 单调不降。"""
    return sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] < xs[i] - 1e-15)


def seq_faces(xs):
    """第一百一十九刀（用户裁决走「对已归档件零漂的替代改法」）：**印面即口径**。
    自检行先按印面（同一句 `nz` 再取 `6` 位）落一份字符串，逆序对数与单调判定一律吃这份字符串反读回来的值
    ⇒ 印出去的逆序对数**由构造**就是外人照同一串印面能复算出来的那个数，不再依赖「原始 float 上恰好没有降沿」。
    🚨只喂这一份反读值，不改 `nz`、不改打印精度、不改首尾差口径、不改表 3 与表 3-附 的任何一列。"""
    faces = ["%.6f" % nz(v) for v in xs]
    return faces, [float(s) for s in faces]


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
