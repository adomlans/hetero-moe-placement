# SPDX-License-Identifier: MIT
"""H3（预算敏感性）分层 KL 脚本（docs/H3_PROTOCOL.md · 已冻结）。

复用 run1 标定件，``keep`` ∈ {8, 24, 32}（phi ∈ {0.125, 0.375, 0.5}）
各跑一遍三策略分层 KL；操作化与 run1 ``layerkl`` 相同，另带 H1
诊断后的双测守卫（每格两次独立扰动 KL 逐位一致才落盘）。判据为
诊断性：只报均值、方向与两两严格更低层数，不设门槛，不写
「已否证 / 已支持」。``keep=16`` 不重跑，以 run1 §8 为锚点。

运行示例（用户自跑并贴全文，每点一个进程）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h3_phi.py --keep 8
    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h3_phi.py --keep 24
    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h3_phi.py --keep 32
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
SEG = 0
WANT_TOK_SHA = "82e5898f1a2c"
INDIFF = 1e-9
STRATEGIES = ("u", "heat", "idx")
ALLOWED_KEEPS = (8, 24, 32)  # phi = keep / 64 = 0.125 / 0.375 / 0.5
DEFAULT_OUT = os.path.expanduser("~/.local/share/gv_k/protocol/h3")
DEFAULT_CALIBRATION = os.path.expanduser(
    "~/.local/share/gv_k/protocol/run1/calibration_w256.jsonl")


def phi_for_keep(keep, E):
    return keep / float(E)


def _beats(a, b, per_layer, indiff):
    """``a`` 严格低于 ``b`` 的层数（差 > indiff 才算）。"""
    return sum(1 for x, y in zip(per_layer[a], per_layer[b]) if y - x > indiff)


def adjudicate_phi(per_layer, keep, E, indiff=INDIFF):
    """H3 诊断性出口（docs/H3_PROTOCOL.md §3）。无门槛、不判支持/否证。"""
    if set(per_layer) != set(STRATEGIES):
        raise ValueError("per_layer 必须恰含 %s" % (list(STRATEGIES),))
    lens = {len(v) for v in per_layer.values()}
    if len(lens) != 1 or 0 in lens:
        raise ValueError("各策略分层 KL 长度须一致且非空")
    means = {s: sum(per_layer[s]) / len(per_layer[s]) for s in STRATEGIES}
    du = means["u"] - means["heat"]
    if du > indiff:
        direction = "heat_lower"
    elif -du > indiff:
        direction = "u_lower"
    else:
        direction = "indistinguishable"
    return {
        "keep": keep,
        "phi": phi_for_keep(keep, E),
        "means": means,
        "rel_lower_heat_vs_u": (means["u"] - means["heat"]) / means["u"]
        if means["u"] > 0 else 0.0,
        "rel_lower_u_vs_heat": (means["heat"] - means["u"]) / means["heat"]
        if means["heat"] > 0 else 0.0,
        "direction_u_vs_heat": direction,
        "pairwise_strictly_lower": {
            "%s_vs_%s" % (a, b): _beats(a, b, per_layer, indiff)
            for a in STRATEGIES for b in STRATEGIES if a != b},
        "verdict": "H3 诊断：方向 %s（诊断性，不进判据）" % direction,
    }


def self_sha12():
    """本脚本自身的 sha256 前 12 位——勿用 rp.self_sha12()。"""
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:12]


def _accepted_value(kls):
    """双测守卫采信值（纯逻辑）：任一 KL 值出现 ≥2 次即采信该值，否则 None。

    多数表决：污染是单次前向偶发偏差，两次污染逐位撞到同一 KL
    值的概率可忽略，故任一位置的重复都足以采信——覆盖 [A, B, B]、
    [A, B, A]、[A, A, B] 三种单次污染形态；三次各不相同不采信。
    """
    for v in kls:
        if kls.count(v) >= 2:
            return v
    return None


def _accepts(kls):
    """双测守卫是否采信（纯逻辑）：见 _accepted_value。"""
    return _accepted_value(kls) is not None


def _measure_cell(rp_mod, torch, named, emap, model, x, lg0, layer, non_keep):
    """双测守卫：最多 3 次独立扰动，任一 KL 值出现两次即采信。

    返回 (kl, extra_attempts)（extra = 采信时尝试次数 - 2）；
    恢复不逐位或 3 次仍无重复值抛 RuntimeError。
    """
    kls = []
    for attempt in range(3):
        keep = []
        rp_mod.perturb_experts(named, emap, layer, non_keep, keep)
        kl = rp_mod.kl_mean(lg0, rp_mod.fwd_logits(model, x, torch), torch)
        rp_mod.restore_in(named, keep)
        if not all(torch.equal(named[n].data[e], w) for n, e, w in keep):
            raise RuntimeError("l=%d 第 %d 次恢复后逐位校验失败" % (layer, attempt + 1))
        kls.append(kl)
        val = _accepted_value(kls)
        if val is not None:
            return val, len(kls) - 2
    raise RuntimeError("l=%d 双测 3 次 KL 仍不一致：%s"
                       % (layer, ["%.9e" % v for v in kls]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    ap.add_argument("--keep", type=int, required=True,
                    help="常驻数 ∈ {8, 24, 32}（phi 0.125/0.375/0.5）")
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
    if a.keep not in ALLOWED_KEEPS:
        sys.stderr.write("🚨--keep 必须 ∈ %s（冻结预算点），实际 %d ⇒ rc=2\n"
                         % (list(ALLOWED_KEEPS), a.keep)); return 2
    rc = rp.check_loadavg(a, smoke=smoke)
    if rc:
        return rc
    print("host=%s user=%s now=%s torch=%s transformers=%s threads=%d attn=%s"
          % (rp.sh("hostname"), os.environ.get("USER"), time.strftime("%Y-%m-%d %H:%M:%S"),
             torch.__version__, transformers.__version__, a.threads, a.attn))
    if not os.path.exists(a.calibration):
        sys.stderr.write("🚨缺标定件 %s ⇒ rc=6\n" % a.calibration); return 6
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    ids, rc = rp.load_seg0(a, tok)
    if rc:
        return rc
    x = torch.tensor([ids], dtype=torch.long)
    got, rc, _ = rp.baseline_twice(model, x, torch, L, E, KK, want_router=False)
    if rc:
        return rc
    lg0, _cnt, _tb = got
    rows, U, H = rp.load_calibration(a.calibration, L, E)
    if not smoke and len(rows) != L * E:
        sys.stderr.write("🚨标定件只有 %d 行（应为 %d）⇒ rc=6\n" % (len(rows), L * E))
        return 6
    layers = [int(v) for v in a.layers.split(",")] if a.layers else list(range(L))
    for l in layers:
        if any(U[l][e] is None for e in range(E)):
            sys.stderr.write("🚨标定件缺层 %d 的格 ⇒ rc=6\n" % l); return 6
    sets = rp.resident_sets(U, H, a.keep)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "layerkl_h3_keep%d.jsonl" % a.keep)
    fw = open(path, "w", encoding="utf-8")
    fw.write(json.dumps({"_meta": dict(
        phase="h3", seg=SEG, win=WIN, tok_sha=WANT_TOK_SHA, threads=a.threads,
        L=L, E=E, top_k=KK, phi=phi_for_keep(a.keep, E), keep=a.keep,
        layers=layers, smoke=smoke, calibration=os.path.abspath(a.calibration),
        calibration_rows=len(rows), started=time.strftime("%F %T"),
        script_sha12=self_sha12())}, ensure_ascii=False) + "\n")
    fw.flush()
    per_layer = {s: [None] * L for s in STRATEGIES}
    retries = 0
    t_all = time.time()
    for s in STRATEGIES:
        for l in layers:
            non_keep = [e for e in range(E) if e not in sets[s][l]]
            try:
                kl, extra = _measure_cell(rp, torch, named, emap, model, x, lg0, l, non_keep)
            except RuntimeError as exc:
                sys.stderr.write("🚨%s %s ⇒ rc=9\n" % (s, exc)); fw.close(); return 9
            retries += extra
            if extra:
                print("  ⚠%s l=%d 双测不一致，已重测 %d 次后一致（KL=%.9e）"
                      % (s, l, extra, kl))
            per_layer[s][l] = kl
            fw.write(json.dumps({"strategy": s, "l": l, "keep": sets[s][l], "kl": kl},
                                ensure_ascii=False) + "\n"); fw.flush()
            print("  %s l=%d keep=%d KL=%.6e 累计 %.1fmin"
                  % (s, l, a.keep, kl, (time.time() - t_all) / 60.0))
    fw.close()
    if not smoke:
        adj = adjudicate_phi(per_layer, a.keep, E)
        adj["preconditions"] = {"calibration_complete": len(rows) == L * E,
                                "loadavg_start_lt_0_8": True, "baseline_finite": True,
                                "same_conditions": True}
        adj["double_check_retries"] = retries
        adj["loadavg_end"] = rp.loadavg1()
        adj["script_sha12"] = self_sha12()
        adj["calibration_source"] = os.path.abspath(a.calibration)
        with open(os.path.join(a.out, "adjudication_h3_keep%d.json" % a.keep), "w",
                  encoding="utf-8") as fh:
            json.dump(adj, fh, ensure_ascii=False, indent=1)
        print("双测重测次数：%d" % retries)
        print("分层 KL 均值：%s" % adj["means"])
        print("方向（u vs heat）：%s" % adj["direction_u_vs_heat"])
        print("出口：%s" % adj["verdict"])
    else:
        print("🚨冒烟档：只验通路，不做判据（--layers 已启用）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
