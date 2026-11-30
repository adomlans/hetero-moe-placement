#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""§5.2i附6 B6 同实例开关配对轮(r6)的 K⁗ 组合器: 读 NP 个进程 dump => 跨进程求值 K⁗ 树 => 印落点。

【这个文件是什么 / 不是什么】
  是: 把【进程】当独立重复层, 对各进程内已经算好的标量做跨进程聚合(中位/几何/多数决), 然后按
      跑前写死的 K⁗ 判据(a⁗~g⁗ + 三条问句)印落点 + 事前预测兑现/打脸 + 判据外预测(B6 真正产出)。
  不是: 裁判。同实例配对/★2/门槛/底_pair⁗/滞后⁗/σ_T 全部由 bench_driftonoff.analyze() 在【各进程内】算,
      本文件只吃它 dump 出来的标量 => 「不碰裁判」这条硬约束在这里同样守得住。
  🚨 判据数值与问句 = bench_driftonoff.py docstring 的 K⁗ 段(跑前写死), 跑完不许改:
      TARGET=5.0 / T_LO=0.60 / N_MIN=45 / NP_MIN=4 / TAX_MIN / BIM_THR / SPACING=0.022 / 主尺 RULER。

【遮蔽纪律(先例 = combine_drifttrack 的修⑱)】前置 a⁗~g⁗ 任一红 => 问句表(决策/发、T、延迟、净收益)
  只印表头 + ██, 三条问句不参与求值, 落点只能是 M0⁗。理由: 让「前置没过就不许读问句」落到代码层,
  而不是只写在注释里 —— r1~r5 四棵树全部被自己的打印消耗过, 这个错误不重犯第三次。

【判据外预测为什么单独印】B6 的真正科学产出不是落点, 是这条可证伪断言:
  配对单位换成同实例之后, 跨进程 T 的离散应当从 r5 的 std 0.080 / 极差 0.520~0.741 塌下来
  (出处 1f69a7cb)。塌不下来 = r5 的「每实例一次性偏移」归因错了(或另有未登记的偏移源)
  => 那条改判本身要重开。这条预测不在 K⁗ 判据里, 不许拿它当落点用。
"""
import os, sys, json, glob, math, statistics

W = 158
R5 = dict(std=0.080, lo=0.520, hi=0.741, med=0.5783, src="1f69a7cb")   # r5 实底(抄自归档, 不是调出来的)


def geo(v):
    v = [float(q) for q in v if q == q and q > 0]
    return math.exp(sum(math.log(q) for q in v) / len(v)) if v else float("nan")


def med(v):
    v = [float(q) for q in v if q == q]
    return statistics.median(v) if v else float("nan")


def mean(v):
    v = [float(q) for q in v if q == q]
    return sum(v) / len(v) if v else float("nan")


def rng(v):
    v = [float(q) for q in v if q == q]
    return f"[{min(v):.4f}~{max(v):.4f}]" if v else "[nan]"


def rngp(v):
    v = [float(q) for q in v if q == q]
    return f"[{min(v):.2f}~{max(v):.2f}]" if v else "[无进程读数]"


def rngi(v):
    v = [int(q) for q in v if q == q]
    return f"[{min(v)}~{max(v)}]" if v else "[nan]"


def f2(x, w=7, d=2):
    return f"{x:{w}.{d}f}" if x == x else " " * (w - 3) + "nan"


def mk4(x):
    return f"{x:.4f}" if x == x else "  ██  "


def star_key(inst, b):
    """dump 里 STAR2 的键是 str(元组) + '|' + 块号, 这里还原成 {实例: [逐块 bool]}。"""
    return inst, b


def parse_star(sd):
    out = {}
    for k, v in sd.items():
        left, _, b = k.rpartition("|")
        try:
            inst = eval(left, {"__builtins__": {}}, {})[0]
        except Exception:
            continue
        out.setdefault(inst, []).append((int(b), bool(v)))
    return {a: [v for _b, v in sorted(rows)] for a, rows in out.items()}


args = [a for a in sys.argv[1:]] or ["/tmp/don_r6"]
paths = []
for a in args:
    paths += sorted(glob.glob(os.path.join(a, "*.json"))) if os.path.isdir(a) else [a]
P = []
for p in paths:
    with open(p, encoding="utf-8") as fh:
        P.append((os.path.basename(p), json.load(fh)))

print("=" * W)
print("§5.2i附6 B6 同实例开关配对轮 K⁗ 组合器(判据跑前写死在 bench_driftonoff.py docstring,"
      " 跑完不许改) —— 求值序 M0⁗ -> K1⁗ -> K2⁗ -> K3⁗")
print("=" * W)
if not P:
    print(f"🚨 没读到任何 dump JSON(参数={args}) => K⁗ 无法求值, 本刀作废")
    sys.exit(2)

H = P[0][1]["head"]
INSTS = list(H["INST_SPEC"].keys())
NBLK = int(H["NBLK"]); BLK = int(H["BLK"])
TARGET = float(H["TARGET"]); T_LO = float(H["T_LO"]); N_MIN = int(H["N_MIN"])
NP_MIN = int(H["NP_MIN"]); TAX_MIN = float(H["TAX_MIN"]); SPACING = float(H["SPACING"])
PRED = H.get("PREDICT5", "K2")
CTLK = {a: "ctl" for a in INSTS}; TSTK = {a: "tst" for a in INSTS}
NP = len(P)
M = [d["main"] for _, d in P]; G = [d["gates"] for _, d in P]; ALT = [d["alt"] for _, d in P]
CKEYS = ("TARGET", "T_LO", "N_MIN", "NP_MIN", "TAX_MIN", "BIM_THR", "RULER", "BLK", "NBLK",
         "BS", "GC", "POOL", "ROUNDS", "WARM_ENG", "EQSWAP", "SPACING", "ONCE_MS",
         "INST_SPEC", "order_A", "order_C", "FAV")
diff = [d["proc"] for _n, d in P if {k: d["head"].get(k) for k in CKEYS} != {k: H.get(k) for k in CKEYS}]

print(f"      读到 NP={NP} 个进程 dump(NP_MIN={NP_MIN}) | 主尺={H['RULER']} | 装置 {len(INSTS)} 实例 x 2 腿"
      f" x {NBLK} 块 x {BLK} 帧 | 判据 TARGET={TARGET}% T_LO={T_LO} N_MIN={N_MIN} NP_MIN={NP_MIN}"
      f" TAX_MIN={TAX_MIN}% SPACING={SPACING}")
print(f"      🚨 每格发数仍 = ROUNDS={H['ROUNDS']} => 本刀【不是】第五次加发数; 换的是【配对单位】"
      f"(跨实例 -> 同实例 关腿/开腿) + 计时窗外等量重挂 {H['EQSWAP']} 次/腿")
if diff:
    print(f"      🚨 这些进程的装置参数与第一个不一致(装置被中途改过?): {diff}")
print(f"      🚨 四棵已消耗的树(r1 c299b2b9 / r3 96ecadf1 / r4 48499173 / r5 1f69a7cb)在跨进程层"
      f"【不重算也不复读】=> 唯一新落点 = 下面这棵 K⁗")

# ---------------------------------------------------------------- 逐进程一览
print(f"\n{'进程':<7}{'bseed':>6}  {'建臂序(只随机这个)':<20}{'n':>4}{'底_pair⁗%':>10}{'滞后⁗%':>9}"
      f"{'门槛⁗%':>9}{'σ_T':>8}{'闸门':>6}{'P1★2':>7}{'Q1★2':>7}{'头载':>12}{'尾载':>8}{'墙钟s':>7}{'RSS':>7}")
for i, (_n, d) in enumerate(P):
    m = M[i]; g = G[i]; s2 = parse_star(m["STAR2"])
    print(f"{d['proc']:<7}{(d.get('bseed') or '-')!s:>6}  {','.join(d['build_order']):<20}"
          f"{m['nn']:>4}{f2(m['bp4'], 10)}{f2(m['lag4'], 9)}{f2(m['thr'], 9)}{f2(m['sigmaT'], 8)}"
          f"{('全绿' if g['ok'] else '有红'):>6}"
          f"{sum(s2.get('P1', [])):>4}/{NBLK} {sum(s2.get('Q1', [])):>3}/{NBLK}"
          f"{str(d['head'].get('machine', '').split('loadavg=')[-1].split()[0] if 'loadavg=' in str(d['head'].get('machine', '')) else '?'):>12}"
          f"{d['loadavg_end']:>8}{d['wall_s']:>7.0f}{d['rss_mb']:>7.0f}")

bp = [m["bp4"] for m in M]; lag = [m["lag4"] for m in M]; nn = [int(m["nn"]) for m in M]
mbp, mlag = med(bp), med(lag)
_fs = [v for v in (mbp, mlag) if v == v]
thr4 = max((2.0 * max(_fs)) if _fs else 0.0, TAX_MIN)
sgt = [m["sigmaT"] for m in M]
print(f"\n  跨进程 底_pair⁗ = {rngp(bp)} 中位 {mbp:.2f}%   滞后⁗ = {rngp(lag)} 中位 {mlag:.2f}%"
      f"   => 门槛⁗ = max(2xmax(中位底,中位滞后), TAX_MIN={TAX_MIN}%) = {thr4:.1f}%   每进程 n={rngi(nn)}")
print(f"  跨进程 σ_T = {rng(sgt)} 中位 {med(sgt):.4f}   判定点间距 SPACING = {SPACING}"
      f"   => σ_T/间距 = {med(sgt) / SPACING:.2f}x   (r5 的对照 = 3.9x, 出处 §5.2i附4)")

MASKP = [False]     # 前置结果回填处: 配对表在打印时要知道 MASK(见下方「前置求值」)
# ---------------------------------------------------------------- 跨进程配对(同格几何均值)
XP = {a: [geo([m["PAL"][a][k] for m in M]) for k in range(NBLK)] for a in INSTS}


def print_pairing():
    """配对表: S1/P1/Q1 是 c⁗/d⁗/e⁗ 的原料(必须可见才可审计); D1 是问句分子(前置红 => 遮蔽)。"""
    print(f"\n  跨进程同实例配对(同一格各进程配对的几何均值; Δ% = 开腿相对关腿) 主尺={H['RULER']}"
          + ("   🚨 MASK: D1 行 = 问句分子原料 => 已遮蔽" if MASKP[0] else ""))
    print("  " + f"{'实例(关腿/开腿)':<20}" + "".join(f"{'blk' + str(k):>18}" for k in range(NBLK)))
    for a in INSTS:
        lab = a + "(静/" + str(H["INST_SPEC"][a][1]) + ")"
        if MASKP[0] and a == "D1":
            print(f"  {lab:<20}" + "".join(f"{'██':>17}" for k in range(NBLK)))
            continue
        print(f"  {lab:<20}"
              + "".join(f"{XP[a][k]:>10.4f}({100 * (XP[a][k] - 1):+6.2f}%)" for k in range(NBLK)))
    print("  🚨 S1 两腿同配置同成员 = 新的底(装置重复性); P1 = 正对照(已知放置税); Q1 = 上限锚; D1 = 问句分子")



def _maj(a, k=None):
    """多少进程在【自己进程内】判该实例(块)过 ★2; k=None 时要求逐块全过。"""
    c = 0
    for m in M:
        s2 = parse_star(m["STAR2"]).get(a, [])
        pl = m["PAL"].get(a, [])
        if k is None:
            ok = len(s2) == NBLK and all(s2)
        else:
            ok = bool(k < len(s2) and s2[k] and k < len(pl) and pl[k] < 1.0)
        c += 1 if ok else 0
    return c


M_maj = math.ceil(2 * NP / 3)
tops = [g["tops"] for g in G]
# ---------------------------------------------------------------- 前置 a⁗~g⁗(跨进程)
PRE = {}
PRE["a⁗ 每进程闸门全绿"] = all(g["ok"] for g in G)
PRE["b⁗ 块间上帝成员两两不同"] = (all(g["blocks_diff"] for g in G)
                              and len({tuple(tuple(t) for t in tp) for tp in tops}) == 1)
PRE["c⁗ 底_pair⁗ 跨进程中位<=TARGET"] = (NP >= NP_MIN and all(v >= N_MIN for v in nn)
                                     and mbp == mbp and mbp <= TARGET)
PRE["d⁗ 正对照 P1 每块过★2且超门槛"] = ("P1" in XP and all(
    abs(XP["P1"][k] - 1) * 100 > thr4 and _maj("P1", k) >= M_maj for k in range(NBLK)))
PRE["e⁗ 上限锚 Q1 至少一块<1且过★2"] = ("Q1" in XP and any(
    XP["Q1"][k] < 1.0 and abs(XP["Q1"][k] - 1) * 100 > thr4 and _maj("Q1", k) >= M_maj
    for k in range(NBLK)))
PRE["f⁗ 滞后⁗ 跨进程中位<=TARGET"] = (mlag == mlag and mlag <= TARGET)
PRE["g⁗ σ_T<=SPACING"] = (med(sgt) == med(sgt) and med(sgt) <= SPACING)
MASK = not all(PRE.values())
print("\n  前置求值(跨进程; 任一红 => 问句不许读也不许被印出来):")
for q, v in PRE.items():
    print(f"    {q:<34} {'✅' if v else '🚨 红'}")
print(f"    多数决门槛 = ceil(2*NP/3) = {M_maj}; 闸门全绿进程 {sum(1 for g in G if g['ok'])}/{NP};"
      f" P1 逐块多数 {_maj('P1')} , Q1 逐块多数 {[ _maj('Q1', k) for k in range(NBLK)]}")
MASKP[0] = MASK
print_pairing()

# ---------------------------------------------------------------- 问句表(前置红 => 遮蔽)
print("\n" + "=" * W)
print("问句表 = 同一句 T = (1 − GAIN_D1) / (1 − GAIN_Q1), 分子分母【都】换成同实例配对"
      " | 🚨 前置任一红 => 本表只印表头 + ██(先例 = 修⑱)")
print("=" * W)
GD = [m["GAIN"]["D1"] for m in M]; GQ = [m["GAIN"]["Q1"] for m in M]
GP = [m["GAIN"]["P1"] for m in M]; GS = [m["GAIN"]["S1"] for m in M]
TT = [m["T"] for m in M]; TF = [m["T_F"] for m in M]; TR = [m["T_R"] for m in M]
TS = [m["T_SHIFT"] for m in M]; SIGA = [m["sigma_gain"] for m in M]
DECD = [m["DEC"]["D1|tst"] for m in M]
print("  " + f"{'进程':<7}{'GAIN_D1':>10}{'GAIN_Q1':>10}{'GAIN_P1':>10}{'GAIN_S1(底)':>12}"
      f"{'T':>9}{'T正序':>9}{'T反序':>9}{'|T移|':>8}{'D1决策/腿':>11}{'σ_T':>9}")
for i, (_n, d) in enumerate(P):
    if MASK:
        print("  " + f"{d['proc']:<7}{'██':>10}{'██':>10}{GP[i]:>10.4f}{GS[i]:>12.4f}"
              + f"{'██':>9}{'██':>9}{'██':>9}{'██':>8}{'██':>11}{sgt[i]:>9.4f}")
    else:
        print("  " + f"{d['proc']:<7}{GD[i]:>10.4f}{GQ[i]:>10.4f}{GP[i]:>10.4f}{GS[i]:>12.4f}"
              + f"{TT[i]:>9.4f}{TF[i]:>9.4f}{TR[i]:>9.4f}{abs(TS[i]):>8.4f}"
              + f"{DECD[i]:>11.2f}{sgt[i]:>9.4f}")
Tmed = med(TT)
T_from_med = (1.0 - med(GD)) / (1.0 - med(GQ)) if med(GQ) != 1.0 else float("nan")
if not MASK:
    print(f"  跨进程: GAIN_D1 中位 {med(GD):.4f} GAIN_Q1 中位 {med(GQ):.4f}"
          f" => 中位口径 A: T 的中位 = {Tmed:.4f}   口径 B: 由中位 GAIN 反推 = {T_from_med:.4f}"
          f"   分界 T_LO = {T_LO}")
    print(f"  正/反序 T 之差(跨进程中位): |{med(TF):.4f} − {med(TR):.4f}| = {abs(med(TF) - med(TR)):.4f}"
          f"   判定点间距一半 = {SPACING / 2:.3f}")
else:
    print("  🚨 MASK = True => 已遮蔽 = GAIN_D1/GAIN_Q1/T/T正序/T反序/|T移|/D1决策/腿"
          " (问句的输入与输出); 可见 = GAIN_P1(d⁗ 原料)/GAIN_S1(底原料)/σ_T(g⁗ 原料);"
          " T 中位与问句求值【不参与】=> 落点只能是 M0⁗")

# ---------------------------------------------------------------- K⁗ 落点
def _k123():
    if DECD and mean(DECD) < 1.0:
        return "K3⁗", ("同实例配对下 D1(开腿)跨进程平均决策/腿 = %.2f < 1 => 块内真漂移下开腿从不开火"
                       " => 「自适应」主张作废, 全部旧证据重登记为「开局一次性放置」" % mean(DECD))
    if Tmed == Tmed and Tmed >= T_LO:
        return "K1⁗", (f"开火且 T = {Tmed:.4f} >= T_LO={T_LO} => 「自适应真能追块内漂移、吃到上限的 >= 6 成」"
                       f"第一次【可记账】—— 🚨 只限「人造漂移 + 这台机」, 真语料已被 B2/路 C 判死")
    return "K2⁗", (f"开火但 T = {Tmed:.4f} < T_LO={T_LO} => 会开火追不上"
                   f" => 判据参数[cooldown/max_swaps/window/BLK]要重标定, 那是另一刀")


if MASK:
    bad = [q for q, v in PRE.items() if not v]
    V, why = "M0⁗", "前置不过 => 挂账【第五次】, 三条问句不许读(问句未参与求值): " + " ; ".join(bad)
else:
    V, why = _k123()
# 代价① 的降级条款: 表 4/表 5 换算出的 T 偏移超过判定点间距一半 => K1⁗ 降级为带偏差读
plr = [m["PLR_MAX"] for m in M]; posmax = [m["POSMAX"] for m in M]
dev = max([v / 200.0 for v in plr if v == v] or [0.0])
if V == "K1⁗" and dev > SPACING / 2:
    V += "(带偏差读)"
print("\n  => 落点: " + V + "    理由: " + why)
if dev > SPACING / 2:
    print(f"     🚨 代价① 触发: 表 4 滞后直接读数最大 |Δ| 跨进程 = {med(plr):.2f}%"
          f" => 折到 T 的偏移 = {dev:.4f} > 间距一半 {SPACING / 2:.3f}"
          f" => 落 K1⁗ 必须降级为「带偏差读」(偏差方向有利于假阳)")
else:
    print(f"     代价① 未触发: 表 4 最大 |Δ| 跨进程 = {med(plr):.2f}% => 折到 T 偏移 {dev:.4f}"
          f" <= 间距一半 {SPACING / 2:.3f} => 滞后不改变落点方向")
print(f"     事前预测(跑前写死) = {PRED}⁗(机制账: r5 中位口径反推 T_true ≈ 0.565 / T 中位 0.578,"
      f" 两个中位口径都在 T_LO=0.60 之下 => 押「干净配对测出的 T 落在 0.55~0.59, 判得动, 落 K2⁗」)"
      f" => " + ("【兑现】" if V.replace("⁗", "").replace("(带偏差读)", "") == PRED else "【打脸 —— 打脸本身就是读数, 不许改预测】"))

# ---------------------------------------------------------------- 判据外预测(B6 真正的科学产出)
print("\n" + "=" * W)
print("判据外预测【不在 K⁗ 判据里, 不许当落点用】= 配对单位换成同实例后, 跨进程 T 的离散该从 r5 塌下来")
print("=" * W)
std_T = statistics.stdev(TT) if len(TT) > 1 else float("nan")
if MASK:
    print("  🚨 MASK = True => 本条的输入(T 的逐进程值)属于被遮蔽的问句口径 => 一个数都不印,"
          " 本条判「未求值」, 既不算成立也不算否定")
else:
    print(f"  本刀(NP={NP}): T 中位 {Tmed:.4f} 标准差 {std_T:.4f} 极差 {rng(TT)}")
    print(f"  r5 基线(出处 {R5['src']}): 中位 {R5['med']} 标准差 {R5['std']} 极差 [{R5['lo']:.3f}~{R5['hi']:.3f}]")
    r = std_T / R5["std"] if std_T == std_T else float("nan")
    print(f"  => 比值 std/std_r5 = {r:.2f}x   " + (
        "塌了(std 至少减半)=> 支持「偏移属于实例、同实例配对能买断它」" if r < 0.5 else
        "没塌(std >= 一半)=> 🚨 r5 的「每实例一次性偏移」归因错了或另有未登记偏移源"
        " => 那条改判本身要重开(诚实登记, 不许改口)")
          + "   注: 本条不在 K⁗ 判据里, 不许当落点用")

# ---------------------------------------------------------------- 旁证: 表4/表5 跨进程 + 闸门明细
print("\n" + "=" * W)
print("旁证(不进判据) = ① 等量重挂实付 ② 表 4 滞后直接读数跨进程 ③ 表 5 位次残余 ④ oracle 命中率")
print("=" * W)
print("  ① 等量重挂(计时窗外, 每腿该付 " + str(H["EQSWAP"]) + " 次): " + "  ".join(
    f"{d['proc']}[" + ",".join(f"{a}={g['pre_swaps'][a]}" for a in INSTS) + "]" for d, g in
    [(x[1], x[1]["gates"]) for x in P]))
print(f"  ② 表 4 最大 |Δ| 跨进程 = {med(plr):.2f}% 极差 {rngp(plr)}"
      f"   表 5 最大 |位次差| 跨进程 = {med(posmax):.2f}% 极差 {rngp(posmax)}")
print("  ③ oracle 腿逐块末态==上帝成员(n/总帧): " + "  ".join(
    f"{d['proc']}[" + " ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(d["gates"]["ontop"].items()))
    + "]" for _n, d in P))
print("  ④ 空对照腿的净收益中位(ms/发, 只作显影): " + "  ".join(
    f"{d['proc']}:S1={d['main']['NETS']['S1']:+.2f}" for _n, d in P))
print("""
K⁗ 判读提示(跑前写死, 逐条核):
  ① 底_pair⁗ 绿【只】等于「同实例可重复」, 不等于「跨实例可比」—— 这是 B6 买的东西本身(代价②),
     不许写成「尺子磨干净了」; r1~r5 那条「跨实例不可比」的结论【不因此撤回】。
  ② 闸门⑦ 换口径 = 「关腿策略决策数 = 0」, 物理 flip 逐腿等量由⑧ 管(代价③); 旧口径在有等量重挂的
     装置上永不成立, 这条改动本身要在台账登记, 不许写成「一直如此」。
  ③ 落 K1⁗ 也只允许写「在人造漂移(BLK=24 + CRAFTED 挑行)+ 这台机上」: 真语料已被 B2/路 C 判死
     (§5.2i附5 / §5.2z10), 落 K2⁗/K3⁗ 同样不许对真语料许诺。
  ④ 🚨 不许第七次动尺子、不许第五次加发数、不许下调 TARGET/T_LO/N_MIN/NP_MIN/TAX_MIN/BIM_THR/SPACING、
     不许改 ★/★2 口径、旧表一张不动; 落 M0⁗ = 挂账【第五次】=> 桌上只剩 B3(等第二台物理机器)。
  ⑤ 净收益/回本帧数仍只作旁证(修⑩/修⑪ 单位口径不变, 主尺=sum => 一格 ms/块);
     swapper 默认仍 "sync", thr_rel=0.05 未动, 裁判(real_smollm 的 KL/top-1 路)一个字未碰。""")
