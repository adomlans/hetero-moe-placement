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


def nz(x):
    """delta 只印 4 位小数：绝对值 < 5e-5 的（含浮点求和顺序造成的极小负值 / 负零）一律归 0，免得打印面出现 -0.0000。"""
    return 0.0 if abs(x) < 5e-5 else x


def quant(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def run_scan(E_list, rho_list, phi_list, n_inst, seed, kappa_hi, out, ctr):
    out += ["### 表 1 - 合成实例扫描（每格 %d 个实例 · 种子 %d · kappa 抽样上界 %g）" % (n_inst, seed, kappa_hi),
            "", HDR1, RULE1, "", NOTE1, ""]
    for E in E_list:
        for rho in rho_list:
            for phi in phi_list:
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
                        if E <= 10 and ctr["brute"] < 120:      # 交叉核对：DP 精确解 vs 暴力穷举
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
                for obj in ("A", "B"):
                    row = ("A(sum u_e)" if obj == "A" else "B(sum hit*u_e)", E, rho, phi, n_inst,
                           exact_frac[obj] / n_inst,
                           nz(sum(d[obj][N_ORDER]) / n_inst), nz(quant(d[obj][N_ORDER], 0.95)), nz(max(d[obj][N_ORDER])),
                           hit_opt[obj] / n_inst, nz(max(d[obj][N_RATIO])), nz(max(d[obj][N_HEAT])), nz(max(d[obj][N_IDX])),
                           sum(gp[obj]) / n_inst)
                    out.append("| {} | {} | {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.0%} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(*row))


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
    a = ap.parse_args()

    la = open("/proc/loadavg").read().split()
    print("# P2-⑪ 单价判据形式化 + 精确最优上界 | 头行: date=%s loadavg=%s/%s/%s python=%s seed=%d n=%d kappa_hi=%g" % (
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), la[0], la[1], la[2],
        sys.version.split()[0], a.seed, a.n, a.kappa_hi))
    print("# 入库门槛：头行 loadavg 第一个数 < 0.8（本件是纯组合 => 绝对值与抢核无关，头行只作保鲜凭据，不进表体不算 md5）")
    out = []
    ctr = {"brute": 0}
    run_scan([8, 10, 12], [1, 4, 16], [0.35, 0.60], a.n, a.seed, a.kappa_hi, out, ctr)
    run_real(out, [1, 16], [0.375, 0.55], a.seed)
    body = "\n".join(out)
    print(body)
    print("\n自检：DP 精确解 vs 暴力穷举 交叉核对格数 = %d（逐格 abs 差 < 1e-9*max(1,|opt|)，不同则上面早已 assert 崩掉）" % ctr["brute"])
    print("表体 md5（押数，现算）= %s" % hashlib.md5(body.encode("utf-8")).hexdigest())
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(body + "\n")


if __name__ == "__main__":
    main()
