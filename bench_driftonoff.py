#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""§5.2i附6 B6 同实例开关配对轮(r6) —— 配对单位从【跨实例】换成【同一台引擎内 关/开 两腿】

【这轮说明啥】
  用户点头 B6 = 第六次动尺子。r1~r5 五轮四次挂账的唯一死因 = 配对分母 A1 与被测臂 H1 是【两台不同引擎】,
  每台在「建成那一刻」抽到一个一次性偏移(σ_inst≈1.6%, 最差格逐进程极差 4.73~7.42%), 而问句读的是
  `1 − GAIN`(只有 0.15)⇒ 一次除法把 3.8% 的实例离散放大成 20.7%(`48499173`/`1f69a7cb` 实底)
  ⇒ 判定点间距 0.022 需要 5.8 倍于它的误差带才敢落笔。§5.2i附4 已把「买复制层」离线核算判死
  (判得动要 k≈47 = 329 实例 = RSS 57.9GB = 物理不可能)。B6 = 台账里登记的、目前已知**唯一**能买断
  这条误差带的改法: 同一台引擎在一轮内跑两条腿, `dyn.pol.enabled` 分别 False/True
  ⇒ 实例偏移在配对里被**约掉**(不是缩小)。

【唯一自变量】= 配对单位: 跨实例(臂/A1) -> 同实例(同引擎 关腿/开腿)。
  🚨 其余与 r5(`1f69a7cb`)逐字同: 同一 readme 挑行池(POOL=4096) / 同一个 FAV=[None, order_A[GC], order_A[GC+1]]
  / BS=512 / BLK=24 / NBLK=3 / WARM_ENG=12 / WINDOW=16 CHECK=8 WARM=16 / 主尺 RULER=sum(块和) / ROUNDS=48
  / TARGET=5.0 T_LO=0.60 N_MIN=45 NP_MIN=4 TAX_MIN=2.0 BIM_THR=8.0 一字不动 / swapper 默认仍 "sync"。

【四个实例 x 每轮两腿 = 8 腿/轮】(r5 是 7 台常驻 x 1 腿 = 7 腿/轮; 🚨 每格发数仍 = ROUNDS = 48, 不是第五次加发数)
  S1 空对照⁗   腿1 静_A / 腿2 静_A(同配置同成员)  => 读「同实例 静-静」= **装置重复性** = 新的底
  D1 问句分子   腿1 静_A / 腿2 同策略开火(hyst_1x = r1~r5 的 H1 档) => GAIN_D1 = 开/关
  Q1 问句分母   腿1 静_A(不强制) / 腿2 oracle 逐块 force_to(零反应延迟, 付同一笔 flip) => GAIN_Q1 = 神/平
  P1 正对照     腿1 静_A / 腿2 静_C(同实例换成员) => 已知真实效应(放置税), 证明新配对看得见真效应
  => 问句仍是 r1~r5 那一句: `T = (1 − GAIN_D1) / (1 − GAIN_Q1)`; 分子分母**都**换成同实例配对
     (分母若仍跨实例, 分母照带实例偏移, B5 的除法放大原样复活)。

【写在前面的三笔代价(跑前就认)】
  ① 迁移滞后: 开腿把成员搬走之后, 同实例的关腿跑在「刚被迁移过的引擎」上。本刀不只靠正反序对称化,
     而是加一道**等量重挂**: 每腿计时窗外都付**恰好 2*GC 次真 flip**(先把 GPU 上 GC 个常驻槽整体赶出去,
     再整体拉回本腿起跑成员) => 两腿起点的手续逐次相同。存在性证明写在 `pre_shot()` 里; 等量性进闸门⑧。
     残余滞后由闸门 f⁗(正反序之差)与表 4(直接读数: 关腿按「上一腿是否开腿」分组)两道盯。
     🚨 已知偏差方向: 关腿若被滞后拖慢 => 开/关比值偏低 => **T 偏高 => 假阳方向有利于「自适应有效」**。
        所以 f⁗/表4 任一读数换算出的 T 偏移超过判定点间距一半(0.011)时, K1⁗ 落点必须降级为「带偏差读」。
  ② 空对照组换了定义: 旧 底_pair 读【两台同配置实例】之差 = 实例偏移; 新 底_pair⁗ 读【同一台实例两腿】
     = 装置重复性。它绿**不再**等于「跨实例可比」, 只等于「同实例可重复」—— 这是 B6 买的东西本身,
     不许写成「尺子磨干净了」。
  ③ 闸门⑦ 被迫换口径: 旧口径「空对照组物理零迁移」在有等量重挂的装置上永远不成立;
     新口径 = 「关腿的**策略决策**迁移数 = 0」(物理 flip 全在计时窗外且逐腿等量, 由闸门⑧ 单独管)。

【K⁗ 树 = 本轮唯一新落点(跑前写死, 跑完不许改)】求值序 M0⁗ -> K1⁗ -> K2⁗ -> K3⁗
  前置(任一红 => 落 M0⁗ = 挂账【第五次】, 三条问句不许读也不许被印出来; 先例 = 修⑱):
    a⁗ 每进程闸门全绿(①③⑥+⑥'追加判据/GR/⑦新口径/⑧等量重挂/OCK/②)
    b⁗ 每进程块间上帝成员两两不同
    c⁗ 同实例空对照 底_pair⁗ 跨进程中位 <= TARGET=5.0% 且 每进程 n>=N_MIN=45 且 NP>=NP_MIN=4
    d⁗ 同实例正对照 P1(C序/A序)每块过 ★2 且 |Δ%| > 门槛⁗ = max(2xmax(底_pair⁗,滞后⁗), TAX_MIN)
    e⁗ 同实例上限锚 Q1(神/平)至少一块配对 < 1 且过 ★2
    f⁗ 迁移滞后对称性: 同实例配对的正序轮/反序轮之差(滞后⁗)跨进程中位 <= TARGET=5.0%
    g⁗ 分辨率(本轮新立, = §5.2i附4 那条「跑表之前先算误差带 / 判定点间距」的机器化):
       由**本刀自己的逐轮配对离散**按 delta 法算出的 σ_T <= SPACING = 0.022
       (0.022 = T_LO 0.60 − r5 实测跨进程 T 中位 0.5783, 出处 `1f69a7cb`; 抄自归档, 不是调出来的)
  问句(只在 a⁗~g⁗ 全绿时求值):
    K1⁗  D1 决策/腿 >= 1 且 T >= T_LO=0.60 => 「自适应真能追块内漂移、吃到上限的 >= 6 成」第一次**可记账**
    K2⁗  D1 开火但 T < 0.60 => 会开火追不上 => 判据参数[cooldown/max_swaps/window/BLK]要重标定, 那是另一刀
    K3⁗  D1 决策 = 0 => 「自适应」主张作废, 全部旧证据重登记为「开局一次性放置」

【事前预测(跑前写死, 不许跑后挑)】= **K2⁗**
  机制账(全部只用已入库数字): r5 五进程 GAIN 逐进程 H1=[0.8556/0.7792/0.8485/0.8465/0.8160]
  O1=[0.7490/0.7018/0.7087/0.7347/0.7285]。实例偏移是**乘性**的, 中位对乘性噪声不变(median(cX)=c·median X)
  ⇒ 用【中位数】反推真值最稳: G_D=0.8465 => 1−G_D=0.1535, G_Q=0.7285 => 1−G_Q=0.2715
  ⇒ T_true ≈ **0.565**; 直接对 T 取中位 = 0.578; 两个中位口径都在 T_LO=0.60 之下。
  均值口径给 0.620(比值含 1/(1−G_Q) 的凸性 => E[T] 系统性偏高)⇒ 它才是可疑的那一个。
  ⇒ 押「干净配对测出的 T 落在 0.55~0.59, 判得动, 落 K2⁗」。
  竞争假设(必须列全): K1⁗【中位口径被 r5 那五法的实例偏移歪打正着, 真 T 在均值口径那侧 => 0.62】;
    M0⁗【c⁗/f⁗/g⁗ 任一红: 等量重挂本身把重复性抬高 / 滞后不对称 / σ_T 买不到 0.022】= 挂账第五次;
    以及「配对是干净的但 T 恰好贴近 0.60」—— g⁗ 已把它量在明处, 不许落完点再改口径。
  🚨 本轮额外押一条**判据外**的可证伪预测(B6 真正的科学产出): 跨进程 T 的离散应当从 r5 的
    标准差 0.080 / 极差 0.520~0.741 **塌到 ~1/√(48) 量级**; 塌不下来 = r5 的「每实例一次性偏移」归因错了
    (或另有未登记的偏移源), 那条改判本身要重开。

【禁线(全部有效)】不许第五次加发数 / 不许下调 TARGET=5.0, T_LO=0.60, N_MIN=45, NP_MIN=4, TAX_MIN, BIM_THR /
  thr_rel=0.05 不动 / 旧表一张不动 / 不碰裁判(real_smollm 的 KL/top-1 路一个字不碰)/ `swapper` 默认仍 "sync" /
  🚨 问句只在**装置人造漂移**(BLK=24 + CRAFTED 挑行)下成立: 上限锚本属 synthetic, 真语料已被 B2/路 C
  判死(§5.2i附5 / §5.2z10)⇒ 落 K1⁗ 也只允许写「在人造漂移 + 这台机上」, 不许对真语料许诺。
【交付边界】产出: ①块画像 ②逐轮逐腿配对表 ③底/门槛/误差带核算 ④问句表(GAIN/T/决策/flip/反应延迟)
  ⑤滞后直接读数 ⑥K⁗ 落点 + 事前预测兑现或打脸 + 跨进程组合器(combine_driftonoff.py)。
  模型自跑的冒烟一律标「不进记录」; 判决表由用户自跑并贴全文。
"""
import os, sys, time, math, random, statistics, torch
sys.path.insert(0, '.'); sys.setswitchinterval(1e-5)
import hetero_moe_int8 as H
import real_smollm as R
# 🚨 分簇/统计的尺子复用 乙-1c 那一份 => 本刀切出来的簇与已入库表是同一刀
from bench_pairtax import stat, bimodal, TAX_MIN, BIM_THR
from dyn_placement import (DynPlacer, counts_from_engine, slot_counts, policy_from_name,
                           POLICY_PRESETS)

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, K, MODE = 42, 2, "L2_零CUDA+pinned"
LAYERS = tuple(int(v) for v in os.environ.get("LAYERS", "0,4,8,12,16,20,24,28").split(","))
GATE = os.environ.get("GATE", "embed")
CAP_LAYER = int(os.environ.get("CAP_LAYER", 8))
N_CHARS = int(os.environ.get("N_CHARS", 24000))
BS = int(os.environ.get("BS", 512))
GC = int(os.environ.get("GC", 3))
DTYPE = os.environ.get("DTYPE", "fp32").strip()
POOL = int(os.environ.get("POOL", 4096))
BLK = int(os.environ.get("BLK", 24))
WARM_ENG = int(os.environ.get("WARM_ENG", 12))
WINDOW = int(os.environ.get("WINDOW", 16))
CHECK = int(os.environ.get("CHECK", 8))
WARM = int(os.environ.get("WARM", 16))
E = len(LAYERS)
FULL = dict(gpu_impl="cat", graph_scope="full", n_threads=6, tok_block=8,
            pre_impl="fused", l2_stream="single", cpu_sched=1, d2h_wait="main")
ROUNDS = int(os.environ.get("ROUNDS", 48))
WARM_ROUNDS = int(os.environ.get("WARM_ROUNDS", 1))
TARGET = float(os.environ.get("TARGET", 5.0))     # c⁗/f⁗: 同实例底与滞后的上限(未动)
T_LO = float(os.environ.get("T_LO", "0.60"))      # 问句分界(未动)
N_MIN = int(os.environ.get("N_MIN", 45))          # 每格最少配对数(未动)
NP_MIN = int(os.environ.get("NP_MIN", 4))         # 最少进程数(未动)
ONCE_MS = float(os.environ.get("ONCE_MS", "19.9"))    # 22ff0967 一次性价签 sync = 4.89 帧
P_MS = float(os.environ.get("P_MS", "4.6"))            # 22ff0967 稳态惩罚 ms/帧
SPACING = float(os.environ.get("SPACING", "0.022"))   # g⁗: 判定点间距, 抄 1f69a7cb (0.60-0.5783)
RULER = os.environ.get("RULER", "sum")
assert RULER in ("sum", "p50"), "RULER 只能是 sum 或 p50"
SUM_RULER = RULER == "sum"
ALT_RULER = "p50" if SUM_RULER else "sum"
BUILD_SEED = os.environ.get("BUILD_SEED", "").strip()
PROCID = os.environ.get("PROCID", "").strip()
DUMP = os.environ.get("DUMP", "").strip()
PREDICT5 = os.environ.get("PREDICT5", "K2")            # K⁗ 事前预测(跑前写死, 见 docstring)
EQSWAP = 2 * GC          # 每腿计时窗外的等量重挂次数(闸门⑧ 逐腿核这个数)

# 实例 -> (策略名, 建臂起跑序, 身份)。腿(leg)在同实例内切换 成员/开关/强制 —— 这就是 B6 的全部
INST_SPEC = {"S1": ("static_A", "A", "null"), "D1": ("hyst_1x", "A", "dyn"),
             "Q1": ("static_A", "A", "oracle"), "P1": ("static_A", "A", "pos")}
INSTS = [a.strip() for a in os.environ.get("INSTS", "S1,D1,Q1,P1").split(",") if a.strip()]
assert set(INSTS) <= set(INST_SPEC) and {"S1", "D1", "Q1", "P1"} == set(INSTS), "B6 装置必须四实例齐"
# 腿 -> dict(mode, start_tag): mode off=策略挂 False / dyn=开火 / orc=逐块 force_to; start_tag 缺省 = 实例起跑序
LEG_SPEC = {"S1": [("ctl", dict(mode="off", lab="静a")), ("tst", dict(mode="off", lab="静b"))],
            "D1": [("ctl", dict(mode="off", lab="静")), ("tst", dict(mode="dyn", lab="动"))],
            "Q1": [("ctl", dict(mode="off", lab="平")), ("tst", dict(mode="orc", lab="神"))],
            "P1": [("ctl", dict(mode="off", lab="A序", start="A")),
                   ("tst", dict(mode="off", lab="C序", start="C"))]}


def _load():
    prev = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"          # 🚨 这台机器 DNS->127.0.0.1, 强制离线
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        snap = R.snapshot()
        tok = AutoTokenizer.from_pretrained(snap)
        mdl = AutoModelForCausalLM.from_pretrained(snap)
        mdl.eval().to(torch.float32)
        for p in mdl.parameters():
            p.requires_grad_(False)
        return mdl, tok
    finally:
        if prev is not None:
            os.environ["HF_HUB_OFFLINE"] = prev
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)


def rss_mb():
    for ln in open("/proc/self/status"):
        if ln.startswith("VmRSS:"):
            return int(ln.split()[1]) / 1024.0
    return float("nan")


t_load = time.perf_counter()
_MSTATE = H.machine_state()
print(f"[机器状态] {_MSTATE}")
_PROC0 = (time.strftime("%Y-%m-%d %H:%M:%S"), open("/proc/loadavg").read().split()[0])
_SD = R.state_dict()
R.state_dict = lambda: _SD
dims = R.dims(_SD)
D, N, NL = dims["D"], dims["N"], dims["layers"]
MODEL, TOK = _load()
torch.manual_seed(SEED)


def capture_from(ids):
    box = {}

    def _h(_m, inp, _o):
        box["x"] = inp[0].detach()

    hk = MODEL.model.layers[CAP_LAYER].mlp.register_forward_hook(_h)
    try:
        with torch.no_grad():
            MODEL(ids)
    finally:
        hk.remove()
    return box["x"][0].float().contiguous()


def perm_src(order):
    base = R.real_src(LAYERS, gate_mode=GATE)
    return dict(experts=[base["experts"][i] for i in order],
                gate_w=base["gate_w"][list(order)].contiguous(),
                gate_b=base["gate_b"].clone(),
                note=base["note"] + f" perm={list(order)}")


def hits_of(gate_w, rows):
    W = gate_w.float()
    cnt = torch.zeros(E)
    for i in range(0, rows.shape[0], 64):
        sc = rows[i:i + 64] @ W.t()
        cnt += torch.bincount(sc.topk(K, dim=1).indices.flatten(), minlength=E).cpu()
    return cnt


def pct(c):
    return [round(float(v) / float(sum(c)) * 100, 1) for v in (c.tolist() if hasattr(c, "tolist") else c)]


BASE = R.real_src(LAYERS, gate_mode=GATE)


def mk(gc, order, dt=DTYPE):
    """建引擎 + 上 GPU + 暖一次缓存(与 bench_dynpair/drifttrack 逐字同 => 闸门②/⑥ 才与归档同源)。"""
    torch.manual_seed(SEED)
    m = H.HeteroMoE(D, E, N, gpu_expert_count=gc, top_k=K, expert_kind="swiglu",
                    real_src=perm_src(order), cpu_delay_ms=0.0, gpu_dtype=dt, **FULL).cuda()
    m(torch.zeros(1, D, device="cuda"), async_mode=True, mode=MODE)
    return m


def fwd(m, x):
    with torch.no_grad():
        return m(x, async_mode=True, mode=MODE)


def timed(m, x, n=1):
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = fwd(m, x)
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return out, y


def phase_ids(name, kth, rows=None):
    rows = BS if rows is None else int(rows)
    txt = (R.real_text(N_CHARS) if name == "readme"
           else open(os.path.join(HERE, name), encoding="utf-8", errors="ignore").read()[:N_CHARS])
    ids = TOK(txt, return_tensors="pt").input_ids
    lo = kth * BS
    assert ids.shape[1] >= lo + rows, f"语料 {name} 只有 {ids.shape[1]} token, 取不出第 {kth} 段 {rows} 行"
    return ids[:, lo:lo + rows], len(txt), ids.shape[1]


def route_eid(m, x, order):
    ts, ti = m.route(x)
    return ts, ti, torch.tensor(list(order))[ti.detach().cpu().long()]


# ---------------------------------------------------------------- 命中画像 -> A序/C序(与 r5 逐字同)
XREAL, _d = R.capture(layer=CAP_LAYER, bs=BS, n_chars=N_CHARS)
cnt_e = hits_of(BASE["gate_w"], XREAL)
order_A = torch.argsort(cnt_e, descending=True).tolist()
order_C = torch.argsort(cnt_e).tolist()
FAVRAW = os.environ.get("FAV", "").strip()
FAV = ([None] + [int(v) for v in FAVRAW.split(",") if v.strip()]) if FAVRAW else \
      [None, int(order_A[GC]), int(order_A[GC + 1])]
NBLK = len(FAV)
NF = NBLK * BLK


# ---------------------------------------------------------------- 4 实例: 一次建齐, 全程常驻, 一次都不 del
BUILD_ORDER = list(INSTS)
BUILD_SEED_I = int(BUILD_SEED) if BUILD_SEED else None
if BUILD_SEED_I is not None:
    random.Random(BUILD_SEED_I).shuffle(BUILD_ORDER)
    _pos = lambda q: f"{BUILD_ORDER.index(q) + 1}/{len(BUILD_ORDER)} "
else:
    _pos = lambda q: ""
print(f"[建臂序] {'未随机(固定序 ' + ','.join(BUILD_ORDER) + ')' if BUILD_SEED_I is None else ','.join(BUILD_ORDER)}"
      f" | 进程={PROCID or '-'} BUILD_SEED={BUILD_SEED or '-'} | 🚨 只随机建臂/分配顺序:"
      f" 轮内实例序/腿序由轮次奇偶定死、mk() 里 torch.manual_seed({SEED}) 逐字未动 => 权重与 r1~r5 全同")
print(f"[B6 装置] {len(INSTS)} 台实例 x 2 腿 = {2 * len(INSTS)} 腿/轮 (r5 = 7 台 x 1 腿);"
      f" 每格发数仍 = ROUNDS = {ROUNDS} => 🚨 没有第五次加发数, 改的只有【配对单位】")
ENG = {}
for a in BUILD_ORDER:
    pol_name, st_tag, kind = INST_SPEC[a]
    start = order_A if st_tag == "A" else order_C
    t0 = time.perf_counter()
    m = mk(GC, start, DTYPE)
    dyn = DynPlacer(m, BASE["experts"], GC, policy=policy_from_name(pol_name, GC),
                    window=WINDOW, check_every=CHECK, warm=WARM, order=start)
    dyn.sw.src_gate = BASE["gate_w"]      # 🚨 挂不上 = 闸门⑥ 不核门控行
    ENG[a] = dict(m=m, dyn=dyn, pol=pol_name, kind=kind, start=list(start), gk0=None, orc=[],
                  pre=[], pre_us=0.0, pre_last=(0, 0.0),
                  enabled=bool(POLICY_PRESETS.get(pol_name, {}).get("enabled", True)),
                  build_s=time.perf_counter() - t0)
    print(f"  [建臂 {_pos(a)}{a:<3}] {pol_name:<9} {kind:<6} 起跑={'A序' if st_tag == 'A' else 'C序'} "
          f"enabled(建)={ENG[a]['enabled']} {ENG[a]['build_s']:.1f}s | RSS={rss_mb():.0f}MB "
          f"显存={torch.cuda.memory_allocated() / 1024 ** 2:.0f}MB")

LEGDICT = {(a, lk): dict(sp) for a in INSTS for lk, sp in LEG_SPEC[a]}
LEGORDER = {(a, lk): list((order_C if sp.get("start", "A") == "C" else order_A)[:GC])
            for a in INSTS for lk, sp in LEG_SPEC[a]}
KEYS = [(a, lk) for a in INSTS for lk, _ in LEG_SPEC[a]]
CTL = {a: LEG_SPEC[a][0][0] for a in INSTS}
TST = {a: LEG_SPEC[a][1][0] for a in INSTS}
print("[腿] " + " | ".join(f"{a}: " + " vs ".join(f"{lk}={LEGDICT[(a, lk)]['lab']}" for lk, _ in LEG_SPEC[a])
                           for a in INSTS))


# ---------------------------------------------------------------- 块: 让 GPU 最优成员在段内真的移动(r5 同一把尺)
def blk_pick(router, order, favor, rows):
    """从池子里挑 rows 行: favor=None => 池子最前 rows 行(= r2/r3 的 readme 段同一批挑行);
    否则挑「命中 favor 最多」的 rows 行并把行序还原(与 bench_dynpair.drift_ids 同一把尺)。"""
    if favor is None:
        return torch.arange(rows)
    _ts, _ti, eid = route_eid(router, XP, order)
    eid = eid.reshape(-1, K)
    score = (eid == int(favor)).sum(1).float()
    try:
        sel = torch.argsort(-score, stable=True)[:rows]
    except TypeError:
        sel = torch.argsort(-score)[:rows]
    return sel.sort().values


ids_pool, nch_pool, ntok_pool = phase_ids("readme", 0, POOL)
XP = capture_from(ids_pool).cuda()
BLKS = []
for b, fav in enumerate(FAV):
    sel = blk_pick(ENG["S1"]["m"], order_A, fav, BS)
    ids = ids_pool[:, sel]
    x = capture_from(ids).cuda()
    c = hits_of(BASE["gate_w"], x.cpu().float())          # 🚨 真值直方图: 只吃 gate_w, 与放置无关
    top = torch.argsort(c, descending=True).tolist()[:GC]
    BLKS.append(dict(tag=f"blk{b}", favor=(None if fav is None else int(fav)), ids=ids, x=x,
                     cnt=c, top=top, nsel=int(ids.shape[1]),
                     fav_share=(float(c[int(fav)]) / float(c.sum()) if fav is not None else float("nan"))))
del XP
torch.cuda.empty_cache()

# 闸门【route 放置无关性】: 用 S1 挑行, 就必须现场证明 route 的 eid 直方图与放置无关(四台各自的建臂序)
GR = []
for b, B in enumerate(BLKS):
    seen = {}
    for a in INSTS:
        _ts, _ti, eid = route_eid(ENG[a]["m"], B["x"], ENG[a]["start"])
        seen[a] = torch.bincount(eid.reshape(-1), minlength=E)
    ks = list(seen)
    for i, a in enumerate(ks):
        for c in ks[i + 1:]:
            GR.append((b, f"{a}/{c}", int(torch.equal(seen[a], seen[c]))))

print(f"\n[真源] D={D} N={N} 层数={NL} | 取 {list(LAYERS)} 层 MLP 当 {E} 个专家 top_k={K}"
      f" | 路由={GATE} | GC={GC} BS={BS} dtype={DTYPE} | 建模+建臂 {time.perf_counter() - t_load:.0f}s")
print(f"[序] A序={order_A}(GPU 成员={order_A[:GC]}) C序={order_C}(GPU 成员={order_C[:GC]})")
print(f"[段] {NBLK} 块 x {BLK} 帧 = {NF} 帧/腿, 段前暖机 {WARM_ENG} 帧 | dyn: 窗口{WINDOW}"
      f" 暖机{WARM} 每{CHECK}帧一决策 cooldown=16 max_swaps=1")
print(f"[池] readme 前 {POOL} 行(全文 {ntok_pool} token) 当挑行池; 捧的人 FAV={FAV}")
for b, B in enumerate(BLKS):
    cov = 100.0 * sum(float(B["cnt"][e]) for e in B["top"]) / float(B["cnt"].sum())
    wrongA = [e for e in order_A[:GC] if e not in B["top"]]
    wrongC = [e for e in order_C[:GC] if e not in B["top"]]
    print(f"   · {B['tag']} 捧={str(B['favor']):<5} 占比="
          + (f"{100 * B['fav_share']:.1f}%" if B["favor"] is not None else "  - ")
          + f" 命中%={pct(B['cnt'])} 上帝成员={B['top']}(覆盖{cov:.1f}%)"
          + f" A序成员错在={wrongA} C序成员错在={wrongC}")
print(f"[常驻] RSS={rss_mb():.0f}MB 显存={torch.cuda.memory_allocated() / 1024 ** 2:.0f}MB"
      f"({len(INSTS)} 台常驻; r5 是 7 台 => 🚨 本刀实例数【下降】不是上升)")


# ---------------------------------------------------------------- 计时窗外的起跑线重置 = B6 的心脏
def force_to(st, top):
    """Q1 开腿探针强制: 把 GPU 成员换成 top(集合)。付的是与 dyn 同一笔 flip(sync 生产路),
    同一个 sw.total_us, 也在计时窗外 —— 它买到的是【零反应延迟】, 不是白送迁移。(r5 原文)"""
    dyn = st["dyn"]
    cur = list(dyn.sw.slot2eid)
    miss = [s for s in range(GC) if cur[s] not in top]
    want = [e for e in top if e not in cur[:GC]]
    done = []
    for s, eid in zip(miss, want):
        j = next(q for q in range(len(cur)) if cur[q] == eid)
        rec = dyn.sw.swap(s, j)
        cur = list(dyn.sw.slot2eid)
        done.append(rec)
    st["orc"] += done
    return done


def evict_all(dyn, tgt):
    """【等量重挂 · 第一步】把 GPU 上 GC 个常驻槽【整体赶出去】: 逐槽与「非驻留槽里的非目标」对调。
    存在性证明(写在这里是为了跑前就能被驳回): 记 m = 当前驻留的目标数; 非驻留槽共 E-GC=5 个,
    其中驻留的目标占 m 个的反面 => 非驻留槽里的非目标数 = 5-(GC-m) = 2+m >= 2。
    每步从非驻留侧拿走一个非目标、放回一个驻留内容 => 该数只在「顶出目标」那一步 -1,
    而顶出目标的总次数 <= m <= GC => 全程该数 >= 2 > 0 => 每一步 next() 必取得到。"""
    cur, n = list(dyn.sw.slot2eid), 0
    for i in range(GC):
        j = next(q for q in range(GC, len(cur)) if cur[q] not in tgt)
        dyn.sw.swap(i, j)
        cur = list(dyn.sw.slot2eid)
        n += 1
    assert not (set(int(e) for e in cur[:GC]) & set(int(e) for e in tgt)), \
        f"等量重挂第一步没把目标全赶出 GPU: {cur[:GC]} vs 目标 {tgt}"
    return n


def align_back(dyn, tgt):
    """【等量重挂 · 第二步】把 GPU 的 GC 个槽拉回本腿起跑成员 = r5 reset_state 的对齐循环原文。
    此刻 GPU 上零个目标 => 该循环恰好跑 GC 轮, 每轮摆正一个槽 => 与第一步合起来 = 2*GC 次真 flip。"""
    n, cur = 0, list(dyn.sw.slot2eid)
    for _ in range(2 * len(tgt)):                      # 有界: 每轮至少摆正一个槽
        bad = next((q for q in range(GC) if cur[q] != tgt[q]), None)
        if bad is None:
            break
        want = tgt[bad]
        q = next((k for k in range(GC, len(cur)) if cur[k] == want), None)
        if q is None:                                  # want 还在别的 GPU 槽 => 先顶到 CPU
            r = next(k for k in range(GC) if cur[k] == want)
            junk = next(k for k in range(GC, len(cur)) if cur[k] not in tgt)
            dyn.sw.swap(r, junk)
            cur = list(dyn.sw.slot2eid)
            q = next((k for k in range(GC, len(cur)) if cur[k] == want), None)
        dyn.sw.swap(bad, q)
        cur = list(dyn.sw.slot2eid)
        n += 1
    assert [int(e) for e in dyn.sw.slot2eid[:GC]] == [int(e) for e in tgt], \
        f"重挂没把成员摆回起跑序: {list(dyn.sw.slot2eid[:GC])} != {tgt}"
    return n



# ---------------------------------------------------------------- 闸门⑥ 红项取证(只读, 不改判据/不改生产代码)
G6D = []                                   # [(arm, leg, blk, tag, item, 双读相同, 现等于哪个专家, 期望eid, fp32侧对否, 50ms后仍同)]
_KEY = {"cpu_int8": "g", "up_int8": "u", "down_int8": "d",
        "cpu_experts_t": "g", "cpu_up_t": "u", "cpu_down_t": "d"}


def _buf_of(m, nm, jc):
    return {"cpu_int8": m.cpu_experts_q_s8[jc], "up_int8": m.cpu_up_q[jc], "down_int8": m.cpu_down_q[jc],
            "cpu_experts_t": m.cpu_experts_t[jc], "cpu_up_t": m.cpu_up_t[jc],
            "cpu_down_t": m.cpu_down_t[jc]}.get(nm)


def diag_red(dyn, red, k, tag):
    """红格取证三问: ①这块字节此刻稳不稳(连读两次之间有没有人在写)
                    ②它现在等于【哪个专家】的量化值(= 上一任住客? 还是谁也匹配不上的半成品)
                    ③它的 fp32 兄弟此刻对不对(fp32 对而 int8 错 = 只有量化副本脱同)
       只读 + sleep, 不写任何缓冲, 不参与判分。"""
    m = dyn.m
    for it in red:
        if "[" not in it or "eid" not in it:
            continue
        nm, rest = it.split("[", 1)
        jc, eid = int(rest.split("]")[0]), int(it.split("eid")[1])
        buf = _buf_of(m, nm, jc)
        if buf is None or nm not in _KEY:                    # GPU 侧/_scale/_wcat 等这里不查
            continue
        key = _KEY[nm]
        w = dyn.sw.src[eid][key].t()                       # 记账说这一行【应该】是谁
        if nm.endswith("_int8"):
            _sc = max((w.abs().max() / 127.0).item(), 1e-8)
            exp = (w / _sc).round().clamp(-127, 127).to(torch.int8)
        else:
            exp = w
        nd = int((buf != exp).sum())                       # 红的那一刻: 差几个字节
        xr = []
        if nd and nd <= 4:
            ne = torch.nonzero((buf != exp)).flatten()[:4]
            for ix in ne.tolist():
                xr.append((ix, int(buf.flatten()[ix]) ^ int(exp.flatten()[ix])))
        r1 = buf.clone()
        time.sleep(0.002)
        r2 = buf.clone()
        stable = bool(torch.equal(r1, r2))
        ident = -1
        if nm.endswith("_int8"):
            for e in range(E):
                w = dyn.sw.src[e][key].t()
                sc = max((w.abs().max() / 127.0).item(), 1e-8)
                if torch.equal(r1, (w / sc).round().clamp(-127, 127).to(torch.int8)):
                    ident = e
                    break
        else:
            for e in range(E):
                if torch.equal(r1, dyn.sw.src[e][key].t()):
                    ident = e
                    break
        fp = {"cpu_int8": m.cpu_experts_t[jc], "up_int8": m.cpu_up_t[jc],
              "down_int8": m.cpu_down_t[jc]}.get(nm)
        fp_ok = None if fp is None else bool(torch.equal(fp, dyn.sw.src[eid][key].t()))
        time.sleep(0.05)
        later = bool(torch.equal(buf.clone(), r1))
        G6D.append((k[0], k[1], tag, it, stable, ident, eid, fp_ok, later, nd, xr))


def pre_shot(k, tag):
    """每腿【计时窗外】的起跑线重置 = 装置钱, 不是被测策略的钱。三件事, 逐腿完全相同:
      ① 起跑成员 = 本腿起跑序(空对照组成立的前提: 每腿起点逐字同);
      ② 等量重挂 = 恰好 2*GC 次真 flip(先整体赶出再整体拉回) => 两腿起点付的手续逐次相同;
      ③ 策略态复位(滑窗/冷却/禁令/历史, 🚨保留 n_obs: 生产里引擎早跑热了, 不该每发重付冷启动)。
    🚨 迁移滞后残余不在这里消除 —— 它由闸门 f⁗(正反序配对差) 与表 4(关腿按上一腿分组) 两道读数。"""
    a, lk = k
    st, leg, dyn = ENG[a], LEGDICT[k], ENG[a]["dyn"]
    tgt = LEGORDER[k]
    us0 = dyn.sw.total_us
    dyn.pol.enabled = (leg["mode"] == "dyn")     # 🚨 逐腿重挂: 关腿一旦被点亮就是对照组污染
    n = evict_all(dyn, tgt) + align_back(dyn, tgt)
    if st["kind"] == "dyn":
        dyn.win.reset()
        dyn.pol.last_frame = -10 ** 9
        dyn.pol.banned = {}
        dyn.pol.hist.clear()
    st["pre"] += [n]
    st["pre_us"] += dyn.sw.total_us - us0
    st["pre_last"] = (n, (dyn.sw.total_us - us0) / 1e3)
    return n


# ---------------------------------------------------------------- 一发 = 一台实例的一条腿把多块段跑一遍
LATSU = {k: [[] for _ in range(NBLK)] for k in KEYS}      # 主尺 RULER=sum: 每块块和 ms/块, 逐轮
LATP50 = {k: [[] for _ in range(NBLK)] for k in KEYS}     # 旁证尺 ALT_RULER=p50, 只复读不决定落点
NSW = {k: [[] for _ in range(NBLK)] for k in KEYS}        # 该块该腿 dyn 策略决策次数
SWM = {k: [[] for _ in range(NBLK)] for k in KEYS}        # 该块该腿 flip ms(块窗内)
MEM = {k: [[] for _ in range(NBLK)] for k in KEYS}        # 该块该腿末态 GPU 成员
DLY = {k: [[] for _ in range(NBLK)] for k in KEYS}        # 该块该腿反应延迟(帧; BLK+1 = 未到位)
FLIP = {k: [] for k in KEYS}                              # 每腿 flip 总 ms(块窗内)
PREVLAP = {k: [[] for _ in range(NBLK)] for k in KEYS}     # 表 4: 逐块记「本腿开跑前同实例上一腿是否开腿」(与 LATSU 同形)
G1, G3, G6, G2, G7, G8, OCK, OCKM = [], [], [], [], [], [], [], []
TAGS, POS, ROUND_TAG = [], {}, []
fm = lambda ms: "[" + ",".join(str(int(e)) for e in ms) + "]"
LASTLEG = {a: None for a in INSTS}                        # 表 4 用: 每台实例上一条腿的 mode


def shot(k, tag, keep):
    """一条腿 = 暖机 -> 图身份 -> 【计时窗外起跑线重置】-> 逐块(BLK 帧计时 + 策略步进 + 成员采样)。
    结构与 r5 shot() 逐字同, 只多两件事: 腿参数 k=(实例,腿) 与 表 4 的 prev_open 采样。"""
    a, lk = k
    st, leg, dyn, m = ENG[a], LEGDICT[k], ENG[a]["dyn"], ENG[a]["m"]
    prev_open = 0 if LASTLEG[a] in (None, "off") else 1      # 表 4: 本腿前面那条腿开过火吗
    for _ in range(WARM_ENG):
        fwd(m, BLKS[0]["x"])
    torch.cuda.synchronize()
    gk = (id(m._g_pre), id(m._g_hot), m._gkey, tuple(m._wver or ()))
    if st["gk0"] is None:
        st["gk0"] = gk
    G3.append((a, lk, tag, gk == st["gk0"]))
    npre = pre_shot(k, tag)
    G8.append((a, lk, tag, int(npre == EQSWAP), int(npre)))
    f_us0, orc0, d0 = dyn.sw.total_us, len(st["orc"]), dyn.pol.n_swap
    out = []
    for b, B in enumerate(BLKS):
        s_n, s_us, s_rs = dyn.pol.n_swap, dyn.sw.total_us, len(dyn.pol.reasons)
        if leg["mode"] == "orc":
            force_to(st, B["top"])
        states = [list(dyn.sw.slot2eid[:GC])]                 # 块边界上的成员态(计时窗外, 免费)
        ss = []
        for f in range(BLK):
            s, _y = timed(m, B["x"], 1)
            ss.extend(s)
            if f == 0:                                         # 块首帧兼计数器闸门(与 r5 同一发法)
                c = counts_from_engine(m, E)
                _ts, ti = m.route(B["x"])
                G1.append((a, lk, b, tag, int(torch.equal(c, slot_counts(ti.detach().cpu(), E))),
                           int(c.sum())))
                dyn.step(b * BLK + f, b, counts=c)
            else:
                dyn.step(b * BLK + f, b)
            states.append(list(dyn.sw.slot2eid[:GC]))           # 🚨 迁移在计时窗口【外】
        top = set(int(e) for e in B["top"])
        hit = next((i for i, s_ in enumerate(states) if set(int(e) for e in s_) == top), BLK + 1)
        b1 = dyn.sw.check_content()
        b2 = dyn.sw.check_content() if b1 else []              # ⑥' 红则立刻复跑: 分硬红/单比特瞬态
        # 🚨 取证(不改正本判据, 只加诊断): 红项若形如 "fp32 转置缓冲对 / 它的 int8 副本不对"
        #    = 字节还在路上的签名(_cp 的 D2H 与 _requant 的读之间没有同步点)。B6 每腿多付
        #    2*GC 次真 flip => 每格前的同步点比 r5 密得多, 这条更值得钉死。
        #    第三次延迟采样 = 强制 sync + 跑两发再查, 只登记不判分。
        if b1:
            diag_red(dyn, b1, k, tag)
        b3 = []
        if b2:
            torch.cuda.synchronize()
            fwd(m, BLKS[b]["x"]); fwd(m, BLKS[b]["x"])
            torch.cuda.synchronize()
            b3 = dyn.sw.check_content()
        G6.append((a, lk, b, tag, b1, not b2, len(b2), b3))
        memb = list(dyn.sw.hot_members())
        bsum, p50 = sum(ss), statistics.median(ss)
        nsw = dyn.pol.n_swap - s_n
        sms = (dyn.sw.total_us - s_us) / 1e3
        dec = [" ".join(r.split()[:2]) for r in dyn.pol.reasons[s_rs:]]
        out.append((bsum, p50, memb, nsw, sms, dec, hit))
        if keep:
            LATSU[k][b].append(bsum); LATP50[k][b].append(p50)
            NSW[k][b].append(nsw); SWM[k][b].append(sms)
            MEM[k][b].append(memb); DLY[k][b].append(hit)
            PREVLAP[k][b].append(prev_open)
        if leg["mode"] == "orc":
            OCKM.append((a, lk, tag, b, int(set(int(e) for e in memb) == top)))
    dpol = int(dyn.pol.n_swap - d0)
    G7.append((a, lk, tag, leg["mode"], dpol, 1 if (leg["mode"] != "off" or dpol == 0) else 0))
    if keep:
        FLIP[k].append((dyn.sw.total_us - f_us0) / 1e3)
    if leg["mode"] == "orc":
        OCK.append((a, lk, tag, len(st["orc"]) - orc0))
    LASTLEG[a] = leg["mode"]
    return out


def run_round(r, keep):
    """轮次奇偶同时决定【实例序】与【实例内腿序】= 位次效应对称化(f⁗ 与表 5 都靠它)。"""
    fwdp = r % 2 == 0
    seq = list(INSTS) if fwdp else list(reversed(INSTS))
    legs = [CTL[a] for a in seq] if fwdp else [TST[a] for a in seq]
    legs2 = [TST[a] for a in seq] if fwdp else [CTL[a] for a in seq]
    order_tag = "fwd" if fwdp else "rev"
    tag = f"#{r}{'正' if fwdp else '反'}{'表' if keep else '暖'}"
    if keep:
        TAGS.append(order_tag)
    t0, got = time.perf_counter(), {}
    for gpos, (a, l1, l2) in enumerate(zip(seq, legs, legs2)):
        for lk in (l1, l2):
            got[(a, lk)] = shot((a, lk), tag, keep)
            if keep:
                for b in range(NBLK):
                    POS.setdefault((a, lk, b), []).append((gpos * 2 + (0 if lk == l1 else 1),
                                                           got[(a, lk)][b][0], order_tag))
    for a in seq:
        c_, t_ = got[(a, CTL[a])], got[(a, TST[a])]
        rat = [100.0 * (t_[b][0] / c_[b][0] - 1.0) for b in range(NBLK)]
        decs = [d for b in range(NBLK) for d in t_[b][5]]
        print(f"  [{tag} {a:<3}] {LEGDICT[(a, CTL[a])]['lab']:<3} "
              + "/".join(f"{c_[b][0]:7.3f}" for b in range(NBLK))
              + f" 迁" + "/".join(str(c_[b][3]) for b in range(NBLK))
              + f" mem关 " + "/".join(fm(c_[b][2]) for b in range(NBLK)))
        print(f"  [{tag} {a:<3}] {LEGDICT[(a, TST[a])]['lab']:<3} "
              + "/".join(f"{t_[b][0]:7.3f}" for b in range(NBLK))
              + " | 配 " + "/".join(f"{v:+6.2f}%" for v in rat)
              + f" 迁" + "/".join(str(t_[b][3]) for b in range(NBLK))
              + f" mem开 " + "/".join(fm(t_[b][2]) for b in range(NBLK))
              + f" 反" + "/".join(f"{t_[b][6]:>{2 if BLK < 10 else 3}}" for b in range(NBLK))
              + " 翻" + "/".join(f"{t_[b][4]:.1f}" for b in range(NBLK)) + "ms"
              + f" | 重挂 {ENG[a]['pre_last'][0]}次/{ENG[a]['pre_last'][1]:.1f}ms"
              + (" | " + ";".join(decs) if decs else ""))
    print(f"  [{tag}] {(time.perf_counter() - t0):.0f}s | RSS={rss_mb():.0f}MB "
          f"loadavg={open('/proc/loadavg').read().split()[0]}")


for r in range(WARM_ROUNDS):
    print(f"\n---- 暖轮 {r}(不进表; 只为了让 CUDA 图/分配器/滑窗进入稳态) ----")
    run_round(r, False)
for r in range(WARM_ROUNDS, WARM_ROUNDS + ROUNDS):
    print(f"\n---- 第 {r} 轮({'正序 实例' + ','.join(INSTS) + ' 腿关->开' if r % 2 == 0 else '反序 实例' + ','.join(reversed(INSTS)) + ' 腿开->关'}, 进表) ----")
    run_round(r, True)

# ---------------------------------------------------------------- 闸门② 末态 slot2eid 重建引擎逐位同
for a in INSTS:
    dyn, m = ENG[a]["dyn"], ENG[a]["m"]
    if not dyn.sw.n_swap:
        continue                                   # 没迁移过 = 没资格(不是跳过)
    last_order = list(dyn.sw.slot2eid)
    m2 = mk(GC, last_order, DTYPE)
    for _ in range(WARM_ENG):
        fwd(m2, BLKS[-1]["x"])
    yb = fwd(m2, BLKS[-1]["x"]).float().cpu().clone()
    ya = fwd(m, BLKS[-1]["x"]).float().cpu().clone()
    G2.append((a, last_order, int(torch.equal(ya, yb)), (ya - yb).abs().max().item()))
    del m2, ya, yb
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- 闸门求值(与 r5 同口径, ⑦/⑧ 换成本刀新口径)
def _gate(name, rows, ok, note=""):
    bad = [r for r in rows if not ok(r)]
    mark = "OK" if not bad and rows else ("🚨" if bad else "没资格")
    print(f"  {name:<32} {len(rows) - len(bad)}/{len(rows)} {mark}"
          + (f" —— 不符 {bad[:5]}" if bad else "") + (f"  [{note}]" if note else ""))
    return not bad and bool(rows)


GT = {}
GT["①"] = _gate("闸门① 计数器==route 逐位", G1, lambda r: r[4] == 1 and r[5] > 0,
                 "每块块首帧兼核, 逐腿逐实例")
GT["③"] = _gate("闸门③ 图不重录", G3, lambda r: r[3],
                "id(_g_pre)/id(_g_hot)/_gkey/_wver 全程不变(同一台实例跑两腿 => 这条更吃紧)")
TR6 = [r for r in G6 if r[4]]
TR_SOFT = [r for r in TR6 if r[5]]
TR_HARD = [r for r in TR6 if not r[5]]
TR_DLYG = [r for r in TR_HARD if not r[7]]        # 硬红但延迟复跑变绿 = 在路上的字节, 不是真脱同
TR_DLYR = [r for r in TR_HARD if r[7]]            # 延迟复跑仍红 = 真脱同(装置 bug, 必须修才许跑正式轮)
_INT8ONLY = [r for r in TR6 if r[4] and all("_int8[" in q for q in r[4])]
_SCALERED = [r for r in TR6 if r[4] and any("_scale[" in q for q in r[4])]
_FP32RED = [r for r in TR6 if r[4] and any(("_int8" not in q and "_scale" not in q) for q in r[4])]
GT["⑥"] = _gate("闸门⑥ slot2eid==内容[⑥' 连查]", G6, lambda r: r[5],
                "每块末核一次 + 红则立刻复跑; 谓词只查硬红, 瞬态走追加判据 账在下一行")
print(f"  ⑥' 复跑账(照抄修⑰): 共查 {len(G6)} 格, 首查红 {len(TR6)} => 硬红 {len(TR_HARD)} {TR_HARD[:2]} "
      f"| 瞬态(复跑即绿) {len(TR_SOFT)} {TR_SOFT[:2]} | 追加判据 瞬态 <= 2 格 | 密度 {len(TR_SOFT)}/{len(G6)}")
print(f"  ⑥'' 延迟采样取证[只登记不判分]: 硬红里「sync+两发后自愈」{len(TR_DLYG)} 格 / 「仍红」{len(TR_DLYR)} 格"
      f"  => {'全部自愈 = 在路上的字节(读侧竞态), 不是记账脱同' if TR_HARD and not TR_DLYR else ('有真脱同 => 装置 bug, 正式轮不许跑' if TR_DLYR else '本轮无硬红, 这条没有读数')}")
if G6D:
    _unst = [d for d in G6D if not d[4]]
    _other = [d for d in G6D if d[5] >= 0 and d[5] != d[6]]
    _none = [d for d in G6D if d[5] < 0]
    _one = [d for d in G6D if d[9] == 1]
    _b5 = [d for d in G6D if d[9] == 1 and d[10] and d[10][0][1] == 0x20]
    print(f"  ⑥\'\'\' 取证(只读): 共 {len(G6D)} 个红格 => 连读两次【不等】(=有人正在写) {len(_unst)} 个 | "
          f"等于【别的专家】{len(_other)} 个 | 谁也匹配不上 {len(_none)} 个 | 隔 50ms 内容不动 "
          f"{sum(1 for d in G6D if d[8])} 个 | 【只差 1 字节】{len(_one)} 个 | 其中翻在 bit5(0x20) {len(_b5)} 个")
    for d in G6D[:8]:
        print(f"      {d[0]}/{d[1]} {d[2]} {d[3]}: 差{d[9]}字节{d[10]} 双读相同={d[4]} "
              f"现等于专家{d[5]}(记账应为{d[6]}) fp32兄弟对={d[7]} 50ms后仍同={d[8]}")
if TR6:
    print(f"       红项形态分账: 只 _int8 副本 {len(_INT8ONLY)} / 含 _scale {len(_SCALERED)} / "
          f"含 fp32 或 GPU 侧 {len(_FP32RED)}   => 只 _int8 = 「fp32 对但 int8 副本算早了」的签名")
if len(TR_SOFT) > 2:
    GT["⑥"] = False
    print("  🚨 闸门⑥ 追加判据红: 单比特瞬态 > 2 格 => 本机判决不可信, ⑥ 按红处理(挂账方向)")
GT["GR"] = _gate("闸门 route 放置无关性", GR, lambda r: r[2] == 1,
                 "四台实例各自建臂序, 同块 eid 直方图逐位同 => 用 S1 挑块行合法")
GT["⑦"] = _gate("闸门⑦ 关腿策略零决策[新口径]", G7, lambda r: r[5] == 1,
                "🚨 B6 改口径: 物理 flip 每腿都有(等量重挂, 由⑧管), 这里只判【关腿的策略决策迁移数 = 0】")
print("  ⑦ 逐腿决策账(全轮累计): " + " | ".join(
    f"{a}/{lk}({LEGDICT[(a, lk)]['lab']})={sum(r[4] for r in G7 if r[0] == a and r[1] == lk)}"
    for (a, lk) in KEYS))
GT["⑧"] = _gate(f"闸门⑧ 等量重挂 == {EQSWAP} 次/腿", G8, lambda r: r[3] == 1,
                 f"每腿计时窗外 = 先整体赶出 GC 槽再拉回起跑成员 = 2*GC={EQSWAP} 次真 flip, 逐腿相同")
OCK2 = [(r[0], r[1], r[3], r[4]) for r in OCKM]
GT["OCK"] = _gate("闸门 OCK 开腿逐块放对", OCK2, lambda r: r[3] == 1,
                  "只有 Q1 的 orc 腿必须逐块末态 == 上帝成员(上限锚点真锚住了); 其余腿的命中率见下一行")
_ONTOP = {}
for (a, lk) in KEYS:
    if LEGDICT[(a, lk)]["mode"] == "orc":
        continue
    tot = on = 0
    for b in range(NBLK):
        _t = set(int(e) for e in BLKS[b]["top"])
        for mm in MEM[(a, lk)][b]:
            tot += 1
            on += int(set(int(e) for e in mm) == _t)
    _ONTOP[f"{a}/{lk}"] = (on, tot)
print(f"  OCK 对照(非 orc 腿碰巧在上帝成员上的比例, 只作旁证): "
      + " ".join(f"{q}={v[0]}/{v[1]}" for q, v in _ONTOP.items()))
if G2:
    GT["②"] = _gate("闸门② 末态重建逐位", G2, lambda r: r[2] == 1,
                    "按运行时 slot2eid 重造引擎再对输出(四台都被等量重挂迁移过 => 都有资格)")
else:
    GT["②"] = False
    print("  闸门② 末态重建逐位                0/0 没资格 —— 本轮【没有任何实例迁移过】, 不是跳过")
GATES_OK = all(GT.values())
BLOCKS_DIFF = int(len({tuple(BLKS[b]["top"]) for b in range(NBLK)}) == NBLK)   # 前置 b⁗ 的原料
TOPS = [list(BLKS[b]["top"]) for b in range(NBLK)]
print(f"  块间上帝成员两两不同 = {'是' if BLOCKS_DIFF else '🚨否'} {TOPS}")


# ---------------------------------------------------------------- 配对数学: 【同一台实例 同一轮 同一块】开腿/关腿
ALL_IDX = list(range(len(TAGS)))
FWD = [n for n, t in enumerate(TAGS) if t == "fwd"]
REV = [n for n, t in enumerate(TAGS) if t == "rev"]
MS_PER_UNIT = "ms/块" if SUM_RULER else "ms/帧"
TO_FRAME = 1 if SUM_RULER else BLK


def geo(v):
    return math.exp(sum(math.log(float(x)) for x in v) / len(v))


def _geo(v):
    v = [q for q in v if q == q]
    return geo(v) if v else float("nan")


def _g(xs):
    xs = list(xs)
    return geo(xs) if xs else float("nan")


def split2(v):
    """双峰格的【成员划分】: 与 bench_pairtax.bimodal 同一把尺(最大相邻间隔, 两侧各 >=2 发,
    间隔 > BIM_THR), 但返回两簇的下标而不是簇心 => ★2 才能对每簇单独算配对。(r5 原文)"""
    sv = [round(float(t), 3) for t in v]
    order = sorted(range(len(sv)), key=lambda k: sv[k])
    sv = [sv[k] for k in order]
    if len(sv) < 6 or sv[0] <= 0:
        return None
    cand = [k for k in range(len(sv) - 1) if 2 <= k + 1 <= len(sv) - 2]
    if not cand:
        return None
    k = max(cand, key=lambda q: sv[q + 1] / sv[q])
    if (sv[k + 1] / sv[k] - 1) * 100 <= BIM_THR:
        return None
    return [order[:k + 1], order[k + 1:]]


def analyze(SRC):
    """一把尺的逐轮数据 -> 同实例配对全套。纯函数: 两把尺各算一份, 落点只认主尺 RULER。
    配对 = 【同一台实例 同一轮 同一块】的 开腿/关腿 比值: 先逐轮配对, 再跨轮/跨块取几何。
    🚨 与 r5 唯一的差别 = 分母从「另一台实例 A1」换成「同一台实例的关腿」=> 实例偏移被约掉。"""
    def cell(k, idx):
        a, lk = k
        c_, t_ = SRC[(a, CTL[a])], SRC[(a, TST[a])]
        return [geo([t_[b][q] / c_[b][q] for q in idx]) if idx else float("nan")
                for b in range(NBLK)]

    PAL = {a: cell((a, TST[a]), ALL_IDX) for a in INSTS}
    PFW = {a: cell((a, TST[a]), FWD) for a in INSTS}
    PRV = {a: cell((a, TST[a]), REV) for a in INSTS}
    RAT = {}
    for (a, lk) in KEYS:
        for b in range(NBLK):
            c_, t_ = SRC[(a, CTL[a])][b], SRC[(a, lk)][b]
            nq = min(len(c_), len(t_))
            RAT[((a, lk), b)] = [float(t_[q]) / float(c_[q]) for q in range(nq)]
    BAD = {kk: v for kk, v in ((kk, bimodal(v)) for kk, v in RAT.items() if len(v) >= 6) if v}
    CLU = {}
    for kk in BAD:
        _sp = split2(RAT[kk])
        if _sp:
            _v = RAT[kk]
            CLU[kk] = [("低", len(_sp[0]), _g(_v[q] for q in _sp[0])),
                       ("高", len(_sp[1]), _g(_v[q] for q in _sp[1]))]
    # 两条新底(都读【同实例】): 底_pair⁗ = 同实例 静-静 重复性; 滞后⁗ = 同实例配对的正序轮/反序轮之差
    底_pair = max([abs(PAL["S1"][b] - 1) * 100 for b in range(NBLK)])
    lag = [abs(PFW[a][b] / PRV[a][b] - 1) * 100 for a in INSTS for b in range(NBLK)
           if PFW[a][b] == PFW[a][b] and PRV[a][b] == PRV[a][b] and PRV[a][b] > 0]
    滞后 = max(lag) if lag else float("nan")
    thr = max(2.0 * max([q for q in (底_pair, 滞后) if q == q] or [0.0]), TAX_MIN)
    STAR2 = {}
    for a in INSTS:
        for b in range(NBLK):
            kk, v = (a, TST[a]), RAT[((a, TST[a]), b)]
            if len(v) < 6:
                STAR2[(kk, b)] = False
            elif (kk, b) not in BAD:
                STAR2[(kk, b)] = abs(PAL[a][b] - 1) * 100 > thr
            else:
                _cl = CLU.get((kk, b), [])
                STAR2[(kk, b)] = (len(_cl) == 2
                                  and all(c == c and abs(c - 1.0) * 100 > thr for _, _, c in _cl)
                                  and len({1 if c > 1 else -1 for _, _, c in _cl}) == 1)
    GAIN = {a: _geo([PAL[a][b] for b in range(NBLK)]) for a in INSTS}
    GFW = {a: _geo([PFW[a][b] for b in range(NBLK)]) for a in INSTS}
    GRV = {a: _geo([PRV[a][b] for b in range(NBLK)]) for a in INSTS}
    # 误差带原料: 每格【逐轮 log 比值】的均值标准误 = 该格几何均值的相对 σ(同实例配对的离散)
    rel, relcell = {}, {}
    for a in INSTS:
        cs = []
        for b in range(NBLK):
            lr = [math.log(float(t)) for t in RAT[((a, TST[a]), b)]]
            if len(lr) >= 3:
                cs.append(statistics.stdev(lr) / math.sqrt(len(lr)))
        relcell[a] = cs
        rel[a] = max(cs) if cs else float("nan")
    nn = min([len(SRC[kk][0]) for kk in KEYS if SRC[kk][0]] or [0])
    return dict(PAL=PAL, PFW=PFW, PRV=PRV, RAT=RAT, BAD=BAD, CLU=CLU, STAR2=STAR2,
                底_pair=底_pair, 滞后=滞后, thr=thr, GAIN=GAIN, GFW=GFW, GRV=GRV,
                rel=rel, relcell=relcell, nn=nn)


def tt(G):
    """同实例配对后的问句 T = (1 - GAIN_D1)/(1 - GAIN_Q1), 分子分母【都】是同实例配对。"""
    gd, gq = G["GAIN"].get("D1", float("nan")), G["GAIN"].get("Q1", float("nan"))
    return ((1.0 - gd) / (1.0 - gq) if gq == gq and abs(1.0 - gq) > 1e-9 else float("nan")), gd, gq


def sigT(G):
    """delta 法把每格的逐轮离散传到 T 上(保守: 跨块不再除以 sqrt(n块), 直接取跨块最大相对 σ)。"""
    gd, gq = G["GAIN"]["D1"], G["GAIN"]["Q1"]
    rd, rq = G["rel"]["D1"], G["rel"]["Q1"]
    dq, dden = abs(1.0 - gq), abs(1.0 - gq) ** 2
    sgd, sgq = gd * rd, gq * rq
    if dq < 1e-9:
        return float("nan"), (sgd, sgq), (rd, rq)
    return math.sqrt((sgd / dq) ** 2 + ((1.0 - gd) * sgq / (dden + 1e-12)) ** 2), (sgd, sgq), (rd, rq)


MAIN = analyze(LATSU)      # 主尺 RULER=sum(块和) => 唯一能决定落点的一把
ALT = analyze(LATP50)      # 旁证尺 ALT_RULER=p50 => 只印两把底, 不许用它落点
globals().update(MAIN)
T, GAIN_D1, GAIN_Q1 = tt(MAIN)
T_F = ((1.0 - MAIN["GFW"]["D1"]) / (1.0 - MAIN["GFW"]["Q1"])
       if abs(1.0 - MAIN["GFW"]["Q1"]) > 1e-9 else float("nan"))
T_R = ((1.0 - MAIN["GRV"]["D1"]) / (1.0 - MAIN["GRV"]["Q1"])
       if abs(1.0 - MAIN["GRV"]["Q1"]) > 1e-9 else float("nan"))
T_SHIFT = abs(T_F - T_R)
SIG_T, SIG_GAIN, REL_MAX = sigT(MAIN)
SIG_T_ALT, _, _ = sigT(ALT)
nR = {k: len(LATSU[k][0]) for k in KEYS}
DTOT = {k: sum(sum(x) for x in NSW[k]) for k in KEYS}
DEC = {k: (DTOT[k] / nR[k] if nR[k] else 0.0) for k in KEYS}
FLPM = {k: (statistics.median(FLIP[k]) if FLIP[k] else 0.0) for k in KEYS}
PRE_US = {a: (statistics.median([q for q in ENG[a]["pre"]]) if ENG[a]["pre"] else 0.0) for a in INSTS}
PRE_MS = {a: ENG[a]["pre_us"] / 1e3 / max(1, len(ENG[a]["pre"])) for a in INSTS}   # 每腿均下的装置钱 ms
DLB = {k: [d for b in range(1, NBLK) for d in DLY[k][b]] for k in KEYS}
UNH = {k: sum(1 for d in DLB[k] if d > BLK) for k in KEYS}
# 净收益: 逐轮先做同实例差(关-开), 再跨轮取中位 -> ms/发 与 ms/帧 -> 引 22ff0967 的一次性价签回本帧数
NETS = {}
for a in INSTS:
    d0 = [[LATSU[(a, CTL[a])][b][q] - LATSU[(a, TST[a])][b][q] for q in range(nR[(a, CTL[a])])]
           for b in range(NBLK)]
    per_shot = [sum(d0[b][q] for b in range(NBLK)) for q in range(nR[(a, CTL[a])])]
    NETS[a] = statistics.median(per_shot) if per_shot else float("nan")
NETF = {a: (NETS[a] / (BLK * NBLK) if NETS[a] == NETS[a] else float("nan")) for a in INSTS}
PAYBACK = {a: (ONCE_MS / NETF[a] if NETF[a] == NETF[a] and NETF[a] > 0 else float("inf")) for a in INSTS}
# ---------------------------------------------------------------- 表 1 逐实例逐块配对(同实例 开腿/关腿)
print("\n" + "=" * 158)
print(f"表 1 配对 = 【同一台实例 同一轮 同一块】开腿/关腿, 先逐轮配对再跨轮取几何 | 主尺 RULER={RULER}"
      f"({MS_PER_UNIT}) 旁证尺 {ALT_RULER} | 门槛⁗={thr:.1f}%(=max(2xmax(底_pair⁗,滞后⁗), TAX_MIN={TAX_MIN}%))"
      f" | ★2=过门槛且非双峰/双峰两簇同向")
print("=" * 158)
print(f"{'实例/腿':<12}{'块':>3}{'发':>4}{'关腿中位':>10}{'开腿中位':>10}{'σ%':>6}{'配对(全)':>10}"
      f"{'配对(正)':>10}{'配对(反)':>10}{'Δ%':>8}{'决策/腿':>9}{'flip ms':>9}{'延迟':>6}"
      f"{'末态关':>10}{'末态开':>10}  判读")
for a in INSTS:
    kc, kt = (a, CTL[a]), (a, TST[a])
    lab = f"{a} {LEGDICT[kc]['lab']}/{LEGDICT[kt]['lab']}"
    for b in range(NBLK):
        vc, vt = LATSU[kc][b], LATSU[kt][b]
        if not vc or not vt:
            continue
        _, sd, _ = stat(vt)
        star = STAR2[((a, TST[a]), b)]
        cl = CLU.get(((a, TST[a]), b))
        bd = BAD.get(((a, TST[a]), b))
        tag = "★2过门槛" if star else ("✗双峰未同向" if bd else "带内")
        if cl:
            tag += " |两簇Δ=" + "/".join(f"{cn}{cc}发{100 * (cr - 1):+.1f}%" for cn, cc, cr in cl)
        print(f"{lab:<12}{b:>3}{len(vc):>4}{statistics.median(vc):>10.3f}{statistics.median(vt):>10.3f}"
              f"{sd:>6.1f}{PAL[a][b]:>10.4f}{PFW[a][b]:>10.4f}{PRV[a][b]:>10.4f}"
              f"{100 * (PAL[a][b] - 1):>+8.2f}{DEC[kt]:>9.2f}{FLPM[kt]:>9.1f}"
              f"{statistics.median(DLY[kt][b]):>6.0f}{fm(MEM[kc][b][-1]):>10}{fm(MEM[kt][b][-1]):>10}  {tag}")
# ---------------------------------------------------------------- 表 2 底 + 门槛 + 误差带核算(g⁗ 的原料)
print("\n" + "=" * 158)
print("表 2 两条新底 + 误差带核算 —— 🚨 空对照组换了定义: 旧 底_pair 读【两台同配置实例】= 实例偏移;"
      " 新 底_pair⁗ 读【同一台实例两腿】= 装置重复性")
print("=" * 158)
print(f"  底_pair⁗(S1 静b/静a, 各块取最大) = {底_pair:.2f}%   门槛 TARGET={TARGET}%   "
      f"每格发数 n={nn}   => c⁗ {'绿' if (底_pair <= TARGET and nn >= N_MIN) else '🚨红'}")
print(f"  滞后⁗(配对的正序轮/反序轮之差, 四实例各块取最大) = {滞后:.2f}%   正序轮{len(FWD)} 反序轮{len(REV)}"
      f"   => f⁗ {'绿' if (滞后 == 滞后 and 滞后 <= TARGET) else '🚨红'}")
print(f"  门槛⁗ = {thr:.1f}%   |  旁证尺 {ALT_RULER}: 底_pair⁗={ALT['底_pair']:.2f}% 滞后⁗={ALT['滞后']:.2f}%"
      f" 门槛={ALT['thr']:.1f}% (只复读, 落点只认主尺)")
print("  每格逐轮相对 σ(= 同实例配对的离散, 几何均值标准误):")
for a in INSTS:
    print(f"    {a:<3} 跨块最大 relσ = {rel[a] * 100:5.2f}%   逐块 = "
          + "/".join(f"{q * 100:.2f}%" for q in relcell[a])
          + ("   <- 装置重复性地板(S1)" if a == "S1" else ""))
print(f"  误差带核算(delta 法, 保守: 跨块取最大不除 sqrt(块数)):")
print(f"    σ_GAIN_D1 = {SIG_GAIN[0] * 100:.2f}% (GAIN_D1={GAIN_D1:.4f})   "
      f"σ_GAIN_Q1 = {SIG_GAIN[1] * 100:.2f}% (GAIN_Q1={GAIN_Q1:.4f})")
print(f"    => σ_T = {SIG_T:.4f}   判定点间距 SPACING = {SPACING}(=0.60-0.5783, 抄 1f69a7cb)"
      f"   σ_T/间距 = {SIG_T / SPACING:.2f}x   => g⁗ {'绿' if (SIG_T == SIG_T and SIG_T <= SPACING) else '🚨红'}"
      f"   [旁证尺 σ_T={SIG_T_ALT:.4f}]")
print(f"    r5 同位置读数是 3.9x(§5.2i附4 判死「买复制层」的那条) => 本行就是 B6 买到的东西的价签")
# ---------------------------------------------------------------- 表 3 问句(前置红 => 遮蔽, 先例 = 修⑱)
PRE = {}
PRE["a⁗"] = bool(GATES_OK)
PRE["b⁗"] = bool(BLOCKS_DIFF)
PRE["c⁗"] = bool(底_pair <= TARGET and nn >= N_MIN)
K_P1, K_Q1 = ("P1", TST["P1"]), ("Q1", TST["Q1"])
PRE["d⁗"] = bool(all(STAR2[(K_P1, b)] and abs(PAL["P1"][b] - 1) * 100 > thr for b in range(NBLK)))
PRE["e⁗"] = bool(any(PAL["Q1"][b] < 1 and STAR2[(K_Q1, b)] for b in range(NBLK)))
PRE["f⁗"] = bool(滞后 == 滞后 and 滞后 <= TARGET)
PRE["g⁗"] = bool(SIG_T == SIG_T and SIG_T <= SPACING)
MASK = not all(PRE.values())
mk_ = lambda x, f="{:.4f}": ("██遮蔽" if MASK else f.format(x))
print("\n" + "=" * 158)
print("表 3 问句(唯一被允许的问法): T = (1 − GAIN_D1)/(1 − GAIN_Q1), 分子分母【都是】同实例配对"
      " | 问的是「相对上帝锚点吃掉了多少」, 不是「谁快」")
print("=" * 158)
print("  前置: " + "  ".join(f"{q}={'✅' if v else '🚨红'}" for q, v in PRE.items())
      + ("   => 前置红 => 下表数值一律遮蔽, 问句不许读(先例 = combine_drifttrack 修⑱)" if MASK else ""))
print(f"  GAIN_D1(动/静) = {mk_(GAIN_D1)}   GAIN_Q1(神/平) = {mk_(GAIN_Q1)}   T = {mk_(T)}")
print(f"  T 分序对照: 正序轮 T = {mk_(T_F)}  反序轮 T = {mk_(T_R)}  |差| = {mk_(T_SHIFT)}"
      f"   (判定点间距一半 = {SPACING / 2:.3f})")
print(f"  逐块 T = " + " ".join(mk_((1.0 - PAL['D1'][b]) / (1.0 - PAL['Q1'][b]) if abs(1 - PAL['Q1'][b]) > 1e-9 else float('nan'), "{:.3f}") for b in range(NBLK)))
for a in INSTS:
    kt = (a, TST[a])
    print(f"  {a:<3} {LEGDICT[kt]['lab']:<3} 决策/腿={DEC[kt]:.2f} 总决策={DTOT[kt]}"
          f" flip中位={FLPM[kt]:.1f}ms 延迟中位={statistics.median(DLB[kt]) if DLB[kt] else float('nan'):.0f}"
          f" 未到位={UNH[kt]} 净收益中位={mk_(NETS[a], '{:.3f}')}{MS_PER_UNIT}/发"
          f" = {mk_(NETF[a], '{:.4f}')}ms/帧 回本={mk_(PAYBACK[a], '{:.1f}')}帧"
          f"(引 22ff0967: sync 一次性 = {ONCE_MS}ms = 4.89 帧)")
print(f"  等量重挂(装置钱, 计时窗外): " + " ".join(
    f"{a}={PRE_US[a]:.0f}次/{PRE_MS[a]:.1f}ms/腿" for a in INSTS))
# ---------------------------------------------------------------- 表 4 滞后直接读数(旁证): 关腿按「上一腿开过火吗」分组
print("\n" + "=" * 158)
print("表 4 迁移滞后【直接读数】(旁证, 不参与落点) = 同一台实例的腿按「本腿开跑前上一条腿是否开腿」分组"
      " | 轮次奇偶让两组各占一半 => 这是代价① 的显影, 不是它的消除")
print("=" * 158)
PLR = {}
for (a, lk) in KEYS:
    lab = f"{a}/{LEGDICT[(a, lk)]['lab']}"
    for b in range(NBLK):
        v, laps = LATSU[(a, lk)][b], PREVLAP[(a, lk)][b]
        assert len(v) == len(laps), f"表 4 索引错位 {lab} blk{b}: {len(v)} vs {len(laps)}"
        g0 = [v[q] for q in range(len(v)) if laps[q] == 0]
        g1 = [v[q] for q in range(len(v)) if laps[q] == 1]
        if len(g0) < 3 or len(g1) < 3:
            continue
        d = (statistics.median(g1) / statistics.median(g0) - 1.0) * 100
        PLR[f"{lab}/b{b}"] = (len(g0), len(g1), statistics.median(g0), statistics.median(g1), d)
        print(f"  {lab:<10} blk{b} 上一腿关 n={len(g0):>3} 中位={statistics.median(g0):7.3f}"
                  f" | 上一腿开 n={len(g1):>3} 中位={statistics.median(g1):7.3f}  Δ={d:+6.2f}%")
PLR_MAX = max((abs(v[4]) for v in PLR.values()), default=float("nan"))
print(f"  最大 |Δ| = {PLR_MAX:.2f}%(全腿)  |  按 2 的反对称性折到 T 上的粗估偏移 = {PLR_MAX / 2.0:.2f}%"
      f"   判定点间距一半 = {100 * SPACING / 2:.2f}%  => 🚨 超过一半就必须把 K1⁗ 降级为「带偏差读」")
# ---------------------------------------------------------------- 表 5 位次诊断(旁证): 一轮内第几条腿
print("\n" + "=" * 158)
print(f"表 5 位次诊断(旁证) = 每条腿的值按「本条腿在一轮内排第几条」分前后半取几何"
      f" | 轮次奇偶同时翻转【实例序】与【腿序】=> 位次应当被对称化, 残余就是装置的钱")
print("=" * 158)
POSR, POSMAX = {}, 0.0
for (a, lk) in KEYS:
    for b in range(NBLK):
        rows = POS.get((a, lk, b), [])
        lo = [v for (gp, v, _t) in rows if gp < len(INSTS)]
        hi = [v for (gp, v, _t) in rows if gp >= len(INSTS)]
        if len(lo) >= 3 and len(hi) >= 3:
            d = (_geo(lo) / _geo(hi) - 1.0) * 100
            POSR[f"{a}/{lk}/b{b}"] = d
            POSMAX = max(POSMAX, abs(d))
print("  前后半位次差%: " + " ".join(f"{q}={v:+.2f}" for q, v in sorted(POSR.items()))
      + f"\n  最大 |位次差| = {POSMAX:.2f}%  (格数={len(POSR)})")
# ---------------------------------------------------------------- K⁗ 落点(单进程只作旁证; 唯一新落点 = 组合器)
DEC_D1 = DEC[("D1", TST["D1"])]
if MASK:
    LAND = "M0⁗"
elif DEC_D1 < 1.0:
    LAND = "K3⁗"
elif T == T and T >= T_LO:
    LAND = "K1⁗"
else:
    LAND = "K2⁗"
HITP = (LAND == PREDICT5)
print("\n" + "=" * 158)
print(f"K⁗ 树落点(本进程 = 旁证; 🚨 唯一新落点 = combine_driftonoff.py 按 NP>={NP_MIN} 个进程跨进程中位求值的 K⁗ 树)")
print("=" * 158)
print("  前置: " + "  ".join(f"{q}={'✅' if v else '🚨'}" for q, v in PRE.items())
      + f"   => {'全绿, 问句可读' if not MASK else '有红 => 问句不许读'}")
print(f"  问句求值: D1 决策/腿 = {DEC_D1:.2f}(>=1 才算开火)   T = {mk_(T)}(分界 T_LO={T_LO})")
print(f"  本进程落点 = {LAND}   事前预测 PREDICT5 = {PREDICT5}⁗ => "
      + ("【兑现】" if HITP else "【打脸 —— 打脸本身就是读数, 不许改预测】"))
print("  判读提示(跑前写死, 逐条核):")
print(f"    ① 底_pair⁗ 绿【只】等于「同实例可重复」, 不等于「跨实例可比」—— 这是 B6 买的东西本身,"
      f" 不许写成「尺子磨干净了」(代价②)")
print(f"    ② 表 4/表 5 换算出的 T 偏移 = {max(PLR_MAX / 200.0, 0.0):.4f}"
      f"{' > ' + str(SPACING / 2) + ' => 🚨 K1⁗ 必须降级为带偏差读(偏差方向有利于假阳)' if max(PLR_MAX / 200.0, 0.0) > SPACING / 2 else ' <= ' + str(SPACING / 2) + ' => 滞后不改变落点方向'}")
print(f"    ③ 闸门⑦ 换口径 = 「关腿策略决策数 = 0」(物理 flip 逐腿等量由⑧ 管, 每腿 {EQSWAP} 次);"
      f" 旧口径「空对照物理零迁移」在有等量重挂的装置上永不成立(代价③)")
print(f"    ④ 落 K1⁗ 也只允许写「在人造漂移 + 这台机上」: 真语料已被 B2/路 C 判死(§5.2i附5 / §5.2z10)")
print(f"    ⑤ 判据外预测(B6 真正的科学产出, 由组合器核): 跨进程 T 的离散应从 r5 的 std 0.080 /"
      f" 极差 0.520~0.741 塌下来; 塌不下来 = r5 的「每实例一次性偏移」归因错了")
# ---------------------------------------------------------------- dump
if DUMP:
    import json

    def _lst(d):
        return {("|".join(map(str, k)) if isinstance(k, tuple) else str(k)): v for k, v in d.items()}
    json.dump(dict(
        ver="B6-driftonoff-r6", proc=PROCID or "-", seed=SEED, bseed=BUILD_SEED or "-",
        build_order=BUILD_ORDER,
        head=dict(TARGET=TARGET, T_LO=T_LO, N_MIN=N_MIN, NP_MIN=NP_MIN, TAX_MIN=TAX_MIN,
                  BIM_THR=BIM_THR, RULER=RULER, ALT_RULER=ALT_RULER, BLK=BLK, BS=BS, GC=GC,
                  NBLK=NBLK, POOL=POOL, WARM_ENG=WARM_ENG, ROUNDS=ROUNDS, EQSWAP=EQSWAP,
                  SPACING=SPACING, ONCE_MS=ONCE_MS, PREDICT5=PREDICT5,
                  INST_SPEC={k: list(v) for k, v in INST_SPEC.items()},
                  order_A=order_A, order_C=order_C, FAV=[None if f is None else int(f) for f in FAV],
                  machine=_MSTATE),
        gates=dict(ok=GATES_OK, gt=GT, blocks_diff=BLOCKS_DIFF, tops=TOPS,
                   n1=len(G1), n3=len(G3), n6=len(G6), n6soft=len(TR_SOFT), n6hard=len(TR_HARD),
                   n7=len(G7), n8=len(G8), dec_by_leg=_lst(DEC), flip_by_leg=_lst(FLPM),
                   pre_swaps={a: PRE_US[a] for a in INSTS}, pre_ms={a: PRE_MS[a] for a in INSTS},
                   ontop=_ONTOP, g2=[[q[0], int(q[2])] for q in G2]),
        main=dict(bp4=底_pair, lag4=滞后, thr=thr, nn=nn, rel=_lst(rel), relcell=_lst(relcell),
                  sigmaT=SIG_T, sigmaT_alt=SIG_T_ALT, sigma_gain=list(SIG_GAIN),
                  PAL={a: PAL[a] for a in INSTS}, PFW={a: PFW[a] for a in INSTS},
                  PRV={a: PRV[a] for a in INSTS}, STAR2=_lst(STAR2),
                  CLU=_lst({k: [(c[0], c[1], c[2]) for c in v] for k, v in CLU.items()}),
                  nbad=len(BAD), GAIN=MAIN["GAIN"], GFW=MAIN["GFW"], GRV=MAIN["GRV"],
                  T=T, T_F=T_F, T_R=T_R, T_SHIFT=T_SHIFT, PRE=PRE, MASK=MASK,
                  DEC=_lst(DEC), FLPM=_lst(FLPM), NETS=NETS, NETF=NETF, PAYBACK=PAYBACK,
                  DLBmed={("|".join(map(str, k))): (statistics.median(v) if v else None)
                          for k, v in DLB.items()}, UNH=_lst(UNH),
                  PLR=PLR, PLR_MAX=PLR_MAX, POSR=POSR, POSMAX=POSMAX, LAND=LAND, HITP=HITP),
        alt=dict(bp4=ALT["底_pair"], lag4=ALT["滞后"], thr=ALT["thr"], sigmaT=SIG_T_ALT,
                 GAIN=ALT["GAIN"], T=tt(ALT)[0]),
        wall_s=time.perf_counter() - t_load, rss_mb=rss_mb(),
        loadavg_end=open("/proc/loadavg").read().split()[0]),
        open(DUMP, "w"), indent=1, sort_keys=True, default=str)
    print(f"[dump] {DUMP}")
print(f"\n[进程结束] {PROCID or '-'} wall={time.perf_counter() - t_load:.0f}s RSS={rss_mb():.0f}MB "
      f"loadavg={open('/proc/loadavg').read().split()[0]}")
