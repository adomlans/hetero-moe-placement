# SPDX-License-Identifier: MIT
"""真 MoE 上 ``u_e`` 验证的正式跑批脚本（docs/PROTOCOL.md 预注册口径）。

三个阶段，各自独立进程、各自落盘，互不复用中间推理：

1. ``calibrate`` —— 全 1024 格 ``u_e`` 标定（W256、seg0 前 256 个 token、
   单格 int8 per-row 对称量化扰动，KL = KL(基线 ‖ 只扰此格)）。
   支持 ``--resume`` 续跑。口径逐字照 D1-③（``route143.py`` 的 t1）。
2. ``layerkl`` —— 三策略（``u`` / ``heat`` / ``idx``）分层 KL：每层单独
   把该层非常驻专家扰动、其余层全常驻，一次前向得该层 KL；预算
   ``phi=0.25`` ⇒ 每层常驻 16 个。跑完按 PROTOCOL 第 6 节出口判定
   并落 ``adjudication.json``。
3. ``latency`` —— decode-only 描述性腿：prompt 0（仅以 BOS 起步）、
   gen 128、贪心解码；每策略先 1 个预热进程（``--warmup``，不计入），
   再 3 个独立进程（``--seed`` 1/2/3）。``adjudicate-latency`` 汇总中位。
   延迟与显存只描述、不进判据。

装置纪律（与探针 / D1-③ 同源）：tok_sha 与 D1-③ 归档值不符即停；
基线复跑非逐位相同或 KL 非 0 即停；恢复后基线非逐位相同即停；
命中=0 的格 ``u`` 非 0 即停。扰动前先 clone 再写回，绝不写 mmap 页。

边界（写死）：本脚本跑的是 CPU 上的扰动档模型（与 D1-③ 同源的质量
量），不是真实 GPU/CPU 异构部署；延迟腿不含 PCIe 传输与真实搬运
耗时，显存读数以 CUDA 已分配量为准（CPU 载入时为 0，另报 RSS）。
判据残余情形：前置已过但支持与否证标准均未触发时，出口写
「判据未触发」，不并入「口径不成立」（后者只用于前置未过）。

纯逻辑函数（``order_for`` / ``resident_sets`` / ``adjudicate``）不依赖
torch，可在 tests/ 里 CPU 测；torch 只在各阶段函数内导入。

运行示例（由用户自跑并贴全文，输出默认落仓外 ``~/.local/share/gv_k/
protocol/run1``，不进仓库）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python \
        scripts/run_protocol.py calibrate --resume
    /home/adomlans/miniconda3/envs/dl_lab/bin/python \
        scripts/run_protocol.py layerkl --calibration <标定 jsonl>
    bash scripts/run_protocol_latency.sh
"""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time

FUSED_RE = re.compile(
    r"^(?:model\.)?model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
WANT_TOK_SHA = "82e5898f1a2c"
WIN = 256
PHI = 0.25
GEN = 128
STRATEGIES = ("u", "heat", "idx")
DEFAULT_OUT = os.path.expanduser("~/.local/share/gv_k/protocol/run1")


# ---------- 纯逻辑（零 torch，tests/ 可测） ----------

def order_for(strategy, u_row, hit_row):
    """单层专家序：u 序与热度序均降序、平局按下标升序；下标序 = 原序。"""
    if strategy == "u":
        return sorted(range(len(u_row)), key=lambda e: (-u_row[e], e))
    if strategy == "heat":
        return sorted(range(len(hit_row)), key=lambda e: (-hit_row[e], e))
    if strategy == "idx":
        return list(range(len(u_row)))
    raise ValueError("未知策略 %r" % (strategy,))


def resident_sets(U, H, keep):
    """``U``/``H`` 为 ``[L][E]`` 的 ``u`` 与命中数表。

    返回 ``{策略: [[每层常驻专家下标], ...]}``：每层取该序前 ``keep``
    个（全部专家同尺寸，个数预算与字节预算等价，见 PROTOCOL 第 3 节）。
    """
    if len(U) != len(H) or any(len(U[l]) != len(H[l]) for l in range(len(U))):
        raise ValueError("U 与 H 的形状不一致")
    out = {}
    for s in STRATEGIES:
        out[s] = [order_for(s, U[l], H[l])[:keep] for l in range(len(U))]
    return out


def _rel_lower(a, b):
    """``a`` 相对 ``b`` 低的比例；``b`` 为 0 时按 0 计（不可分）。"""
    return (b - a) / b if b > 0 else 0.0


def _beats_count(winner, losers, per_layer, indiff):
    """``winner`` 严格低于全部 ``losers`` 的层数（差 > indiff 才算严格）。"""
    n = 0
    for l in range(len(per_layer[winner])):
        if all(per_layer[other][l] - per_layer[winner][l] > indiff
               for other in losers):
            n += 1
    return n


def adjudicate(per_layer, indiff=1e-9, rel_thresh=0.05, min_layers=12):
    """PROTOCOL 第 6 节出口判定（前置已过的前提下）。

    ``per_layer`` = ``{策略: [16 个分层 KL]}``。支持：``u`` 序均值相对
    热度序与下标序均低 >= ``rel_thresh`` 且 >= ``min_layers`` 层严格
    低于两者；否证：任一对照满足同标准反超 ``u`` 序；其余写
    「判据未触发」（前置已过，见模块头边界说明）。
    """
    if set(per_layer) != set(STRATEGIES):
        raise ValueError("per_layer 必须恰含 %s" % (list(STRATEGIES),))
    lens = {len(v) for v in per_layer.values()}
    if len(lens) != 1 or 0 in lens:
        raise ValueError("各策略分层 KL 长度须一致且非空")
    means = {s: sum(per_layer[s]) / len(per_layer[s]) for s in STRATEGIES}
    others = {"u": ["heat", "idx"], "heat": ["u", "idx"], "idx": ["u", "heat"]}
    support = all(_rel_lower(means["u"], means[o]) >= rel_thresh
                  for o in others["u"]) \
        and _beats_count("u", others["u"], per_layer, indiff) >= min_layers
    refutes = {}
    for c in ("heat", "idx"):
        refutes[c] = all(_rel_lower(means[c], means[o]) >= rel_thresh
                         for o in others[c]) \
            and _beats_count(c, others[c], per_layer, indiff) >= min_layers
    if support:
        verdict = "支持 u_e"
    elif any(refutes.values()):
        verdict = "否证"
    else:
        verdict = "判据未触发（前置已过 · 残余情形）"
    return {
        "means": means,
        "rel_lower_vs": {s: {o: _rel_lower(means[s], means[o])
                             for o in others[s]} for s in STRATEGIES},
        "strictly_lower_layers": {s: _beats_count(s, others[s], per_layer, indiff)
                                  for s in STRATEGIES},
        "support_criteria_met": bool(support),
        "refute_criteria_met": refutes,
        "verdict": verdict,
    }


# ---------- 装置工具 ----------

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception:
        return "?"


def peak_rss_kb():
    try:
        with open("/proc/%d/status" % os.getpid(), encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1])
    except Exception:
        pass
    return None


def loadavg1():
    try:
        with open("/proc/loadavg", encoding="utf-8") as f:
            return float(f.read().split()[0])
    except Exception:
        return None


def self_sha12():
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:12]


def jsonl_read(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue  # 半路崩掉的截断尾行 ⇒ 忽略，续跑时重跑这一格
            if d.get("_meta"):
                continue
            rows.append(d)
    return rows


def qdq_int8_per_row(w):
    """int8 对称 per-output-channel 量化再反量化（进 bf16 出 bf16）。"""
    import torch
    wf = w.detach().float()
    scale = wf.abs().amax(dim=1, keepdim=True) / 127.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(wf / scale), -127.0, 127.0)
    return (q * scale).to(w.dtype)


def build_expert_map(named):
    """``named`` 为 ``dict(model.named_parameters())``；返回 ``{层: [(名, 角色)]}``。"""
    by_layer = {}
    for name, p in named.items():
        m = FUSED_RE.match(name)
        if not m:
            continue
        by_layer.setdefault(int(m.group(1)), []).append((name, m.group(2)))
    out = {}
    for l in sorted(by_layer):
        roles = sorted(r for _n, r in by_layer[l])
        if roles != ["down_proj", "gate_up_proj"]:
            raise RuntimeError("层 %d 融合专家参数 = %s（正本要求恰好两个）" % (l, roles))
        out[l] = sorted(by_layer[l], key=lambda t: t[1])
    return out


def perturb_experts(named, emap, layer, expert_ids, keep=None):
    """把 ``layer`` 的 ``expert_ids`` 各做 int8 qdq；``keep`` 非空则先存原行。"""
    for e in expert_ids:
        for n, _r in emap[layer]:
            if keep is not None:
                keep.append((n, int(e), named[n].data[e].clone()))
            named[n].data[e] = qdq_int8_per_row(named[n].data[e])


def restore_in(named, keep):
    for n, e, w in keep:
        named[n].data[e] = w


def load_model(a, torch, transformers):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = json.load(open(os.path.join(a.dir, "config.json"), encoding="utf-8"))
    _ek = "num_experts" if "num_experts" in cfg else "num_local_experts"
    L, E, KK = int(cfg["num_hidden_layers"]), int(cfg[_ek]), int(cfg["num_experts_per_tok"])
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.dir, dtype=torch.bfloat16, attn_implementation=a.attn,
        low_cpu_mem_usage=True, local_files_only=True)
    model.eval()
    named = dict(model.named_parameters())
    emap = build_expert_map(named)
    if len(emap) != L:
        raise RuntimeError("融合专家层数 %d 与 config 层数 %d 不符" % (len(emap), L))
    print("载入用时 %.1fs 参数量 %.3f B L=%d E=%d top_k=%d 峰值 RSS=%s KB"
          % (time.time() - t0, sum(p.numel() for p in model.parameters()) / 1e9,
             L, E, KK, peak_rss_kb()))
    return tok, model, named, emap, L, E, KK


def load_seg0(a, tok):
    segs = json.load(open(os.path.join(a.trace, "segments.json"), encoding="utf-8"))
    seg = [s for s in segs["segments"] if s["idx"] == 0][0]
    ids_all = tok(open(os.path.join(a.trace, seg["file"]), encoding="utf-8").read(),
                  add_special_tokens=False)["input_ids"]
    ids = ids_all[:WIN]
    tok_sha = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()[:12]
    print("seg0 全段 token=%d 本件用前 %d 个 tok_sha=%s" % (len(ids_all), len(ids), tok_sha))
    if tok_sha != WANT_TOK_SHA:
        sys.stderr.write("🚨tok_sha 与 D1-③ 归档值 %s 不符 ⇒ 停\n" % WANT_TOK_SHA)
        return None, 2
    return ids, 0


def fwd_logits(model, x, torch):
    with torch.no_grad():
        out = model(input_ids=x, use_cache=False)
    return out.logits[0].float().clone()


def fwd_with_router(model, x, torch, L, E, KK):
    """返回 (logits, 命中数表 [L][E])；router 顶-k 口径照 route143.py。"""
    with torch.no_grad():
        out = model(input_ids=x, use_cache=False, output_router_logits=True)
    lg = out.logits[0].float().clone()
    cnt = [[0] * E for _ in range(L)]
    for l in range(L):
        probs = torch.nn.functional.softmax(out.router_logits[l].to(torch.float32), dim=-1)
        idx = torch.topk(probs, KK, dim=-1).indices
        for row in idx.tolist():
            for e in row:
                cnt[l][e] += 1
    del out
    return lg, cnt


def kl_mean(lp, lq, torch):
    P, Q = torch.log_softmax(lp, -1), torch.log_softmax(lq, -1)
    return float((P.exp() * (P - Q)).sum(-1).mean())


def baseline_twice(model, x, torch, L, E, KK, want_router=True):
    """基线两次前向 + G1 自检（逐位相同且 KL 恰 0）。失败返回 (None, rc)。"""
    t0 = time.time(); lg0, cnt = fwd_with_router(model, x, torch, L, E, KK) if want_router \
        else (fwd_logits(model, x, torch), None)
    t_base = time.time() - t0
    t0 = time.time(); lg0b, _ = fwd_with_router(model, x, torch, L, E, KK) if want_router \
        else (fwd_logits(model, x, torch), None)
    t_base2 = time.time() - t0
    g1_same = bool(torch.equal(lg0, lg0b))
    g1_kl = kl_mean(lg0b, lg0, torch)
    print("基线 1 次=%.1fs 复跑=%.1fs 逐位相同=%s 复跑 KL=%.3e" % (t_base, t_base2, g1_same, g1_kl))
    if not (g1_same and g1_kl == 0.0):
        sys.stderr.write("🚨G1 前置红：基线复跑非逐位相同或 KL 非 0 ⇒ rc=7\n")
        return None, 7, None
    return (lg0, cnt, (t_base, t_base2)), 0, None


def check_loadavg(a, smoke):
    v = loadavg1()
    print("loadavg 起=%s" % v)
    if v is not None and v >= 0.8 and not smoke and not a.force:
        sys.stderr.write("🚨前置②未过：开跑时 loadavg=%.2f >= 0.8 ⇒ 等机器安静后重跑（冒烟档可用 --max-units 绕过）\n" % v)
        return 8
    return 0


# ---------- 阶段 1：标定 ----------

def phase_calibrate(a):
    import torch
    import transformers
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    rc = check_loadavg(a, smoke=bool(a.max_units))
    if rc:
        return rc
    print("host=%s user=%s now=%s torch=%s transformers=%s threads=%d attn=%s"
          % (sh("hostname"), os.environ.get("USER"), time.strftime("%Y-%m-%d %H:%M:%S"),
             torch.__version__, transformers.__version__, a.threads, a.attn))
    if not os.path.exists(os.path.join(a.dir, "config.json")):
        sys.stderr.write("🚨缺模型目录 %s ⇒ rc=6\n" % a.dir); return 6
    tok, model, named, emap, L, E, KK = load_model(a, torch, transformers)
    ids, rc = load_seg0(a, tok)
    if rc:
        return rc
    x = torch.tensor([ids], dtype=torch.long)
    got, rc, _ = baseline_twice(model, x, torch, L, E, KK)
    if rc:
        return rc
    lg0, cnt, (t_base, _t2) = got
    units = [(l, e) for l in range(L) for e in range(E)]
    if a.max_units:
        units = units[:a.max_units]
        print("🚨冒烟档 --max-units %d ⇒ 只验通路，**不进记录**" % a.max_units)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "calibration_w256.jsonl")
    if os.path.exists(path) and not a.resume:
        sys.stderr.write("🚨已有标定件 %s，要续跑请加 --resume ⇒ rc=2\n" % path); return 2
    if a.resume and not os.path.exists(path):
        sys.stderr.write("🚨--resume 指到的件不存在 ⇒ rc=6\n"); return 6
    have = {}
    for d in jsonl_read(path):
        have[(int(d["l"]), int(d["e"]))] = d
    is_new = not os.path.exists(path)
    fw = open(path, "a", encoding="utf-8")
    if is_new:
        fw.write(json.dumps({"_meta": dict(
            phase="calibrate", win=WIN, seg=0, tok_sha=WANT_TOK_SHA, threads=a.threads,
            L=L, E=E, top_k=KK, model_dir=a.dir, trace=a.trace,
            started=time.strftime("%F %T"), script_sha12=self_sha12(),
            smoke=bool(a.max_units))}, ensure_ascii=False) + "\n")
        fw.flush()
    todo = [u for u in units if u not in have]
    print("续跑：件内已有 %d 格 ⇒ 本拍要跑 %d 格（基线 %.1fs ⇒ 预计约 %.1f min）"
          % (len(have), len(todo), t_base, len(todo) * t_base / 60.0))
    t_all = time.time()
    for i, (l, e) in enumerate(todo, 1):
        keep = []
        perturb_experts(named, emap, l, [e], keep)
        lgq = fwd_logits(model, x, torch)
        restore_in(named, keep)
        u = kl_mean(lg0, lgq, torch)
        fw.write(json.dumps({"l": l, "e": e, "hit": int(cnt[l][e]), "u": u},
                            ensure_ascii=False) + "\n")
        fw.flush()
        el = time.time() - t_all
        print("  [%d/%d] (l=%d,e=%d) 命中=%d u=%.6e 累计 %.1fmin 预计还剩 %.1fmin loadavg=%s"
              % (i, len(todo), l, e, int(cnt[l][e]), u, el / 60.0,
                 (len(todo) - i) * el / max(i, 1) / 60.0, loadavg1()))
    fw.close()
    lg3 = fwd_logits(model, x, torch)
    g3 = bool(torch.equal(lg3, lg0))
    print("G3 恢复校验：末格还原后再跑基线 ⇒ 逐位相同=%s" % g3)
    rows = jsonl_read(path)
    bad = [d for d in rows if int(d["hit"]) == 0 and float(d["u"]) != 0.0]
    print("命中=0 的格 %d 个，其中 u 非 0 的 %d 个（须为 0）"
          % (len([d for d in rows if int(d["hit"]) == 0]), len(bad)))
    checks = dict(phase="calibrate", win=WIN, tok_sha=WANT_TOK_SHA, threads=a.threads,
                  L=L, E=E, top_k=KK, n_units=len(units), smoke=bool(a.max_units),
                  n_rows=len(rows), g1_bitwise=True, g1_kl=0.0, g3_bitwise=g3,
                  zero_hit_u_nonzero=len(bad), script_sha12=self_sha12(),
                  loadavg_start=loadavg1(), loadavg_end=loadavg1())
    with open(os.path.join(a.out, "checks_calibration_w256.json"), "w", encoding="utf-8") as fh:
        json.dump(checks, fh, ensure_ascii=False, indent=1)
    print("落盘：%s（%d 行）｜总用时 %.1f min" % (path, len(rows), (time.time() - t_all) / 60.0))
    if bad:
        sys.stderr.write("🚨命中=0 但 u 非 0 ⇒ rc=7\n"); return 7
    if not g3:
        sys.stderr.write("🚨G3 前置红：权重没能退回基线 ⇒ rc=7\n"); return 7
    return 0


# ---------- 阶段 2：分层 KL + 判据 ----------

def load_calibration(path, L, E):
    rows = jsonl_read(path)
    U = [[None] * E for _ in range(L)]
    H = [[None] * E for _ in range(L)]
    for d in rows:
        U[int(d["l"])][int(d["e"])] = float(d["u"])
        H[int(d["l"])][int(d["e"])] = int(d["hit"])
    return rows, U, H


def phase_layerkl(a):
    import torch
    import transformers
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    smoke = bool(a.max_units or a.layers)
    rc = check_loadavg(a, smoke=smoke)
    if rc:
        return rc
    print("host=%s user=%s now=%s torch=%s transformers=%s threads=%d attn=%s"
          % (sh("hostname"), os.environ.get("USER"), time.strftime("%Y-%m-%d %H:%M:%S"),
             torch.__version__, transformers.__version__, a.threads, a.attn))
    if not os.path.exists(a.calibration):
        sys.stderr.write("🚨缺标定件 %s ⇒ rc=6\n" % a.calibration); return 6
    tok, model, named, emap, L, E, KK = load_model(a, torch, transformers)
    if int(round(PHI * E)) != 16:
        sys.stderr.write("🚨phi=%.2f 对 E=%d 给出常驻数 %d（协议钉死 16）⇒ rc=2\n"
                         % (PHI, E, int(round(PHI * E)))); return 2
    ids, rc = load_seg0(a, tok)
    if rc:
        return rc
    x = torch.tensor([ids], dtype=torch.long)
    got, rc, _ = baseline_twice(model, x, torch, L, E, KK, want_router=False)
    if rc:
        return rc
    lg0, _cnt, _tb = got
    rows, U, H = load_calibration(a.calibration, L, E)
    layers = [int(v) for v in a.layers.split(",")] if a.layers else list(range(L))
    if not smoke and len(rows) != L * E:
        sys.stderr.write("🚨标定件只有 %d 行（应为 %d）⇒ 不许在缺格的价表上跑分层 KL，rc=6\n"
                         % (len(rows), L * E)); return 6
    for l in layers:
        if any(U[l][e] is None for e in range(E)):
            sys.stderr.write("🚨标定件缺层 %d 的格 ⇒ rc=6\n" % l); return 6
    sets = resident_sets(U, H, 16)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "layerkl_w256.jsonl")
    fw = open(path, "w", encoding="utf-8")
    fw.write(json.dumps({"_meta": dict(
        phase="layerkl", win=WIN, seg=0, tok_sha=WANT_TOK_SHA, threads=a.threads,
        L=L, E=E, top_k=KK, phi=PHI, keep=16, layers=layers, smoke=smoke,
        calibration=os.path.abspath(a.calibration), calibration_rows=len(rows),
        started=time.strftime("%F %T"), script_sha12=self_sha12())}, ensure_ascii=False) + "\n")
    fw.flush()
    per_layer = {s: [None] * L for s in STRATEGIES}
    t_all = time.time()
    for s in STRATEGIES:
        for l in layers:
            keep = []
            perturb_experts(named, emap, l, [e for e in range(E) if e not in sets[s][l]], keep)
            lgq = fwd_logits(model, x, torch)
            restore_in(named, keep)
            kl = kl_mean(lg0, lgq, torch)
            per_layer[s][l] = kl
            rec = {"strategy": s, "l": l, "keep": sets[s][l], "kl": kl}
            fw.write(json.dumps(rec, ensure_ascii=False) + "\n"); fw.flush()
            print("  %s l=%d 常驻=%s KL=%.6e 累计 %.1fmin"
                  % (s, l, sets[s][l][:6], kl, (time.time() - t_all) / 60.0))
    fw.close()
    if not smoke:
        adj = adjudicate({s: per_layer[s] for s in STRATEGIES})
        pre = {"calibration_complete": len(rows) == L * E,
               "loadavg_start_lt_0_8": True, "baseline_finite": True,
               "same_conditions": True}
        adj["preconditions"] = pre
        adj["loadavg_end"] = loadavg1()
        adj["script_sha12"] = self_sha12()
        with open(os.path.join(a.out, "adjudication.json"), "w", encoding="utf-8") as fh:
            json.dump(adj, fh, ensure_ascii=False, indent=1)
        print("分层 KL 均值：%s" % adj["means"])
        print("出口：%s" % adj["verdict"])
    else:
        print("🚨冒烟档：只验通路，不做判据（--layers/--max-units 已启用）")
    return 0


# ---------- 阶段 3：延迟（描述性） ----------

def phase_latency(a):
    import torch
    import transformers
    if a.gen != GEN:
        sys.stderr.write("🚨--gen 必须为 %d（协议冻结）⇒ rc=2\n" % GEN); return 2
    if a.prompt_tokens != 0:
        sys.stderr.write("🚨--prompt-tokens 必须为 0（协议冻结）⇒ rc=2\n"); return 2
    if not os.path.exists(a.calibration):
        sys.stderr.write("🚨缺标定件 %s ⇒ rc=6\n" % a.calibration); return 6
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    torch.manual_seed(a.seed)
    print("host=%s user=%s now=%s strategy=%s seed=%d warmup=%s"
          % (sh("hostname"), os.environ.get("USER"), time.strftime("%Y-%m-%d %H:%M:%S"),
             a.strategy, a.seed, bool(a.warmup)))
    tok, model, named, emap, L, E, KK = load_model(a, torch, transformers)
    if int(round(PHI * E)) != 16:
        sys.stderr.write("🚨phi=%.2f 对 E=%d 给出常驻数 %d（协议钉死 16）⇒ rc=2\n"
                         % (PHI, E, int(round(PHI * E)))); return 2
    _rows, U, H = load_calibration(a.calibration, L, E)
    sets = resident_sets(U, H, 16)
    for l in range(L):
        perturb_experts(named, emap, l, [e for e in range(E) if e not in sets[a.strategy][l]])
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    print("已扰动非常驻专家（%d 层 × %d 个）· 起步 token=BOS(%s) · 贪心解码 %d 个"
          % (L, E - 16, bos, a.gen))
    x = torch.tensor([[bos]], dtype=torch.long)
    past = None
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(a.gen):
            out = model(input_ids=x, past_key_values=past, use_cache=True)
            x = torch.tensor([[int(out.logits[0, -1].argmax().item())]], dtype=torch.long)
            past = out.past_key_values
    elapsed = time.perf_counter() - t0
    cuda_alloc = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    cuda_max = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    os.makedirs(a.out, exist_ok=True)
    rec = {"phase": "latency", "strategy": a.strategy, "seed": a.seed,
           "warmup": bool(a.warmup), "prompt_tokens": 0, "gen_tokens": a.gen,
           "elapsed_s": elapsed, "tokens_per_s": a.gen / elapsed if elapsed else None,
           "cuda_memory_allocated": cuda_alloc, "cuda_max_memory_allocated": cuda_max,
           "peak_rss_kb": peak_rss_kb(), "loadavg_start": loadavg1(),
           "loadavg_end": loadavg1(), "script_sha12": self_sha12(),
           "started": time.strftime("%F %T"), "note": "CPU 扰动档描述性腿，不含传输耗时"}
    fname = ("latency_%s_warmup.json" % a.strategy) if a.warmup else \
            ("latency_%s_seed%d.json" % (a.strategy, a.seed))
    with open(os.path.join(a.out, fname), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    print("用时 %.1fs ⇒ %.3f token/s ｜CUDA 已分配 %d B 峰值 %d B ｜峰值 RSS=%s KB ｜已落盘 %s"
          % (elapsed, rec["tokens_per_s"] or 0.0, cuda_alloc, cuda_max, rec["peak_rss_kb"], fname))
    if a.warmup:
        print("预热进程（不计入中位）")
    return 0


def phase_adjudicate_latency(a):
    summary = {}
    for s in STRATEGIES:
        reps, missing = [], []
        for seed in (1, 2, 3):
            p = os.path.join(a.out, "latency_%s_seed%d.json" % (s, seed))
            if os.path.exists(p):
                reps.append(json.load(open(p, encoding="utf-8")))
            else:
                missing.append(p)
        wp = os.path.join(a.out, "latency_%s_warmup.json" % s)
        if missing or not os.path.exists(wp):
            sys.stderr.write("🚨%s 缺件：%s%s ⇒ rc=6\n" % (s, missing,
                        "" if os.path.exists(wp) else " + 预热件 %s" % wp)); return 6
        warm = json.load(open(wp, encoding="utf-8"))
        summary[s] = {
            "median_elapsed_s": statistics.median([r["elapsed_s"] for r in reps]),
            "median_tokens_per_s": statistics.median([r["tokens_per_s"] for r in reps]),
            "steady_state_cuda_allocated": warm["cuda_memory_allocated"],
            "steady_state_peak_rss_kb": warm["peak_rss_kb"],
            "seeds": [r["seed"] for r in reps],
        }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "latency_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    for s in STRATEGIES:
        print("%s 中位用时 %.1fs（%.3f token/s）｜稳态 CUDA 已分配 %d B ｜峰值 RSS=%s KB"
              % (s, summary[s]["median_elapsed_s"], summary[s]["median_tokens_per_s"],
                 summary[s]["steady_state_cuda_allocated"], summary[s]["steady_state_peak_rss_kb"]))
    print("（延迟与显存为描述性指标，不进 PROTOCOL 第 6 节判据）")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["calibrate", "layerkl", "latency", "adjudicate-latency"])
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true", help="忽略 loadavg 前置（仅冒烟/调试用）")
    ap.add_argument("--max-units", type=int, default=0, help="冒烟截断（只验通路，不进记录）")
    ap.add_argument("--calibration", default="")
    ap.add_argument("--layers", default="", help="layerkl 冒烟：只跑这些层")
    ap.add_argument("--strategy", default="", choices=["", "u", "heat", "idx"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--gen", type=int, default=GEN)
    ap.add_argument("--prompt-tokens", type=int, default=0)
    a = ap.parse_args()
    if a.phase == "calibrate":
        return phase_calibrate(a)
    if a.phase == "layerkl":
        return phase_layerkl(a)
    if a.phase == "latency":
        if not a.strategy:
            sys.stderr.write("🚨latency 需要 --strategy ∈ {u,heat,idx} ⇒ rc=2\n"); return 2
        return phase_latency(a)
    return phase_adjudicate_latency(a)


if __name__ == "__main__":
    sys.exit(main())
