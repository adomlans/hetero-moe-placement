# SPDX-License-Identifier: MIT
"""H1（按层选序）正式跑批脚本（docs/H1_PROTOCOL_DRAFT.md · 已批准冻结）。

三臂（u 全局 / 热度全局 / 混合）× 16 层分层 KL，操作化与 run1
``layerkl`` 相同（每层单独扰动非常驻专家、其余层全常驻，一次前向），
唯一差别：评价窗口为 seg1 前 256 个 token（``tok_sha=159884e866e8``），
keep 集直接复用仓外 run1 ``layerkl_w256.jsonl`` 落盘清单，混合集逐层
取 W256 中 KL 更低者（u 选 {0, 4, 6, 8, 10, 13, 14, 15}、热度选
{1, 2, 3, 5, 7, 9, 11, 12}）。判据按分歧层重新定义：混合均值严格
低于两全局均值且两组分歧层各 ≥6/8 严格更低。无 % 门槛、无显著性
检验。出口未触发时只写「H1 判据未触发」，不写「已否证」。

双测守卫（2026-12-25 诊断后补 · 判据与 keep 集未动）：长跑中偶发
单格前向污染（见 docs/H1_RESULT.md §7），故每格扰动→前向→恢复后
逐位验恢复，再独立重测一次，KL 不一致即重试（最多 3 次），仍不
一致则 rc=9 停——不许带病落盘。

复用 ``scripts/run_protocol.py`` 的载入 / 扰动 / 基线 / KL 逻辑；
本文件只做 seg1 加载、keep 集组装与 H1 判据。纯逻辑函数零 torch，
可在 tests/ 里测。输出默认落仓外 ``~/.local/share/gv_k/protocol/h1``，
不进仓库；正式判决表须由用户自跑。

运行示例（用户自跑并贴全文）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h1.py
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_protocol as rp  # noqa: E402

WIN = 256
PHI = 0.25
KEEP = 16
SEG = 1
WANT_TOK_SHA = "159884e866e8"
INDIFF = 1e-9
MIN_DISAGREE_BEATS = 6
# 冻结的混合集选序（草案 §3）；build_arms 会从 layerkl KL 现算并与此逐层核对。
U_WIN_LAYERS = frozenset((0, 4, 6, 8, 10, 13, 14, 15))
HEAT_WIN_LAYERS = frozenset((1, 2, 3, 5, 7, 9, 11, 12))
DEFAULT_OUT = os.path.expanduser("~/.local/share/gv_k/protocol/h1")
DEFAULT_LAYERKL = os.path.expanduser(
    "~/.local/share/gv_k/protocol/run1/layerkl_w256.jsonl")


# ---------- 纯逻辑（零 torch，tests/ 可测） ----------

def _index_layerkl(rows, L, E):
    """把 layerkl jsonl 行索引成 {策略: {层: (keep, kl)}} 并校验完整性。"""
    by = {}
    for r in rows:
        if "_meta" in r or "strategy" not in r:
            continue
        by.setdefault(r["strategy"], {})[int(r["l"])] = (list(r["keep"]), float(r["kl"]))
    if not {"u", "heat"} <= set(by):
        raise ValueError("layerkl 必须含 u 与 heat 两策略，实际为 %s" % sorted(by))
    for s, per in by.items():
        if sorted(per) != list(range(L)):
            raise ValueError("策略 %s 的层不完整：%s" % (s, sorted(per)))
        for l, (keep, kl) in per.items():
            if len(keep) != KEEP or len(set(keep)) != KEEP or any(
                    not isinstance(e, int) or e < 0 or e >= E for e in keep):
                raise ValueError("策略 %s 层 %d 的 keep 清单不合格：%s" % (s, l, keep))
            if not (kl == kl and kl != float("inf")):  # 拒 NaN / inf
                raise ValueError("策略 %s 层 %d 的 kl 非有限数" % (s, l))
    return by


def build_arms(rows, L, E):
    """返回 {u, heat, hybrid} 各 16 层 keep 清单；混合集从 W256 KL 现算。

    选序规则：逐层取 KL 更低者，``|ΔKL| <= INDIFF`` 视为不可分（沿用
    run1 §6，本数据无平局）。现算结果须与冻结的 U_WIN_LAYERS /
    HEAT_WIN_LAYERS 逐层一致，否则抛错——防止误用别的标定件。
    """
    by = _index_layerkl(rows, L, E)
    hybrid = []
    for l in range(L):
        u_kl, h_kl = by["u"][l][1], by["heat"][l][1]
        if abs(u_kl - h_kl) <= INDIFF:
            raise ValueError("层 %d u 与 heat 的 KL 不可分（|Δ|=%.3e），冻结规则无此情形"
                             % (l, abs(u_kl - h_kl)))
        pick = "u" if u_kl < h_kl else "heat"
        if (pick == "u") != (l in U_WIN_LAYERS):
            raise ValueError("层 %d 现算胜者为 %s，与冻结选序不符 ⇒ 停" % (l, pick))
        hybrid.append(list(by[pick][l][0]))
    return {"u": [list(by["u"][l][0]) for l in range(L)],
            "heat": [list(by["heat"][l][0]) for l in range(L)],
            "hybrid": hybrid}


def _strictly_lower_count(winner, loser, per_layer, layers):
    return sum(1 for l in layers
               if per_layer[loser][l] - per_layer[winner][l] > INDIFF)


def adjudicate_h1(per_layer, indiff=INDIFF, min_beats=MIN_DISAGREE_BEATS):
    """草案 §5 判据（前置已过的前提下）。``per_layer`` = {u, heat, hybrid}。

    支持 ⟺ 混合均值严格低于两全局均值（差 > indiff）且在对 u 的分歧层
    （热度选的 8 层）与对热度的分歧层（u 选的 8 层）上各 ≥ ``min_beats``
    层严格更低；否则出口「H1 判据未触发」。
    """
    if set(per_layer) != {"u", "heat", "hybrid"}:
        raise ValueError("per_layer 必须恰含 u/heat/hybrid")
    lens = {len(v) for v in per_layer.values()}
    if len(lens) != 1 or 0 in lens:
        raise ValueError("各臂分层 KL 长度须一致且非空")
    means = {s: sum(v) / len(v) for s, v in per_layer.items()}
    vs_u = _strictly_lower_count("hybrid", "u", per_layer, sorted(HEAT_WIN_LAYERS))
    vs_heat = _strictly_lower_count("hybrid", "heat", per_layer, sorted(U_WIN_LAYERS))
    met = (means["u"] - means["hybrid"] > indiff
           and means["heat"] - means["hybrid"] > indiff
           and vs_u >= min_beats and vs_heat >= min_beats)
    return {
        "means": means,
        "disagreement_beats_vs_u": vs_u,
        "disagreement_beats_vs_heat": vs_heat,
        "min_beats_required": min_beats,
        "criteria_met": bool(met),
        "verdict": ("H1 判据触发（新窗口 seg1/W256）" if met else "H1 判据未触发"),
    }


def self_sha12():
    """本脚本（run_h1.py）自身的 sha256 前 12 位——勿用 rp.self_sha12()，
    那读的是 run_protocol.py 的哈希。"""
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:12]


# ---------- 装置 ----------

def load_seg1(a, tok):
    segs = json.load(open(os.path.join(a.trace, "segments.json"), encoding="utf-8"))
    seg = [s for s in segs["segments"] if s["idx"] == SEG][0]
    ids_all = tok(open(os.path.join(a.trace, seg["file"]), encoding="utf-8").read(),
                  add_special_tokens=False)["input_ids"]
    ids = ids_all[:WIN]
    tok_sha = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()[:12]
    print("seg%d 全段 token=%d 本件用前 %d 个 tok_sha=%s"
          % (SEG, len(ids_all), len(ids), tok_sha))
    if tok_sha != WANT_TOK_SHA:
        sys.stderr.write("🚨tok_sha 与冻结值 %s 不符 ⇒ 停\n" % WANT_TOK_SHA)
        return None, 2
    return ids, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--layerkl", default=DEFAULT_LAYERKL)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--layers", default="", help="冒烟：只跑这些层，不做判据")
    ap.add_argument("--force", action="store_true", help="忽略 loadavg 前置（仅冒烟/调试）")
    a = ap.parse_args()
    import torch
    import transformers
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    smoke = bool(a.layers)
    rc = rp.check_loadavg(a, smoke=smoke)
    if rc:
        return rc
    print("host=%s user=%s now=%s torch=%s transformers=%s threads=%d attn=%s"
          % (rp.sh("hostname"), os.environ.get("USER"), time.strftime("%Y-%m-%d %H:%M:%S"),
             torch.__version__, transformers.__version__, a.threads, a.attn))
    if not os.path.exists(a.layerkl):
        sys.stderr.write("🚨缺 layerkl 件 %s ⇒ rc=6\n" % a.layerkl); return 6
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    if int(round(PHI * E)) != KEEP:
        sys.stderr.write("🚨phi=%.2f 对 E=%d 给出常驻数 %d（协议钉死 16）⇒ rc=2\n"
                         % (PHI, E, int(round(PHI * E)))); return 2
    ids, rc = load_seg1(a, tok)
    if rc:
        return rc
    x = torch.tensor([ids], dtype=torch.long)
    got, rc, _ = rp.baseline_twice(model, x, torch, L, E, KK, want_router=False)
    if rc:
        return rc
    lg0, _cnt, _tb = got
    try:
        arms = build_arms(rp.jsonl_read(a.layerkl), L, E)
    except ValueError as exc:
        sys.stderr.write("🚨keep 集组装失败：%s ⇒ rc=6\n" % exc); return 6
    layers = [int(v) for v in a.layers.split(",")] if a.layers else list(range(L))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "layerkl_h1_seg1_w256.jsonl")
    fw = open(path, "w", encoding="utf-8")
    fw.write(json.dumps({"_meta": dict(
        phase="h1", seg=SEG, win=WIN, tok_sha=WANT_TOK_SHA, threads=a.threads,
        L=L, E=E, top_k=KK, phi=PHI, keep=KEEP, layers=layers, smoke=smoke,
        layerkl=os.path.abspath(a.layerkl),
        u_win_layers=sorted(U_WIN_LAYERS), heat_win_layers=sorted(HEAT_WIN_LAYERS),
        indiff=INDIFF, min_beats_required=MIN_DISAGREE_BEATS,
        started=time.strftime("%F %T"), script_sha12=self_sha12())},
        ensure_ascii=False) + "\n")
    fw.flush()
    per_layer = {s: [None] * L for s in ("u", "heat", "hybrid")}
    retries = 0
    t_all = time.time()
    for s in ("u", "heat", "hybrid"):
        for l in layers:
            non_keep = [e for e in range(E) if e not in arms[s][l]]
            kls = []
            for attempt in range(3):
                keep = []
                rp.perturb_experts(named, emap, l, non_keep, keep)
                kl = rp.kl_mean(lg0, rp.fwd_logits(model, x, torch), torch)
                rp.restore_in(named, keep)
                if not all(torch.equal(named[n].data[e], w) for n, e, w in keep):
                    sys.stderr.write("🚨%s l=%d 第 %d 次恢复后逐位校验失败 ⇒ rc=9\n"
                                     % (s, l, attempt + 1)); fw.close(); return 9
                kls.append(kl)
                if len(kls) >= 2 and kls[-1] == kls[0]:
                    break
            else:
                sys.stderr.write("🚨%s l=%d 双测 3 次 KL 仍不一致 %s ⇒ rc=9\n"
                                 % (s, l, ["%.9e" % v for v in kls])); fw.close(); return 9
            retries += len(kls) - 2
            if len(kls) > 2:
                print("  ⚠%s l=%d 双测不一致，已重测 %d 次后一致（KL=%.9e）"
                      % (s, l, len(kls) - 2, kls[0]))
            kl = kls[0]
            per_layer[s][l] = kl
            rec = {"strategy": s, "l": l, "keep": arms[s][l], "kl": kl}
            fw.write(json.dumps(rec, ensure_ascii=False) + "\n"); fw.flush()
            print("  %s l=%d 常驻=%s KL=%.6e 累计 %.1fmin"
                  % (s, l, arms[s][l][:6], kl, (time.time() - t_all) / 60.0))
    fw.close()
    if not smoke:
        adj = adjudicate_h1(per_layer)
        adj["preconditions"] = {
            "keep_sets_complete": True, "loadavg_start_lt_0_8": True,
            "baseline_finite": True, "same_conditions": True}
        adj["loadavg_end"] = rp.loadavg1()
        adj["script_sha12"] = self_sha12()
        adj["layerkl_source"] = os.path.abspath(a.layerkl)
        with open(os.path.join(a.out, "adjudication_h1.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(adj, fh, ensure_ascii=False, indent=1)
        adj["double_check_retries"] = retries
        print("双测重测次数：%d（每格须两次独立扰动 KL 逐位一致才落盘）" % retries)
        print("分层 KL 均值：%s" % adj["means"])
        print("分歧层严格更低：vs u %d/8 · vs heat %d/8（门槛 %d/8）"
              % (adj["disagreement_beats_vs_u"], adj["disagreement_beats_vs_heat"],
                 MIN_DISAGREE_BEATS))
        print("出口：%s" % adj["verdict"])
    else:
        print("🚨冒烟档：只验通路，不做判据（--layers 已启用）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
