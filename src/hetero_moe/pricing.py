# SPDX-License-Identifier: MIT
"""纯逻辑核：单价判据的精确最优 / 四条启发式序 / 合成实例 / 扫描格算法。

本文件由 `pricing_gap.py` **逐字抽取**（2026-12-23 · 阶段 B 第 2 组），
算法与口径一字未改；`pricing_gap.py` 改为从本模块导入后只保留
`run_ladder` / `run_real` / `main`（打印面与押数口径在原文件；`run_scan` 同为纯函数一并抽出）。
抽取后已用同参（`--only scan/all --n 5 --seed 1`）复跑比对：表体 md5 与抽取前逐字相同。
纯标准库（itertools / math / random），CPU 可测，零 GPU、零权重。
"""
import itertools
import math
import random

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


