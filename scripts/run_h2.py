# SPDX-License-Identifier: MIT
"""H2（窗口与语料敏感性）两阶段脚本（docs/H2_PROTOCOL.md · 已冻结）。

``calibrate`` 在 seg1 前 256 个 token（``tok_sha=159884e866e8``）
上重新标定 1024 格（支持 ``--resume``）；``layerkl`` 以 seg1
自己的标定做 keep=16 三策略分层 KL，带双测守卫。判据为诊断性：
只报均值、方向与 seg0 的一致性，不设门槛，不写「已否证 /
已支持」。操作化复用 ``run_protocol``，双测守卫复用
``run_h3_phi._measure_cell``。

运行示例（用户自跑并贴全文，标定约 2.5 小时，可中断续跑）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h2.py calibrate --resume
    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h2.py layerkl
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_protocol as rp  # noqa: E402
import run_h3_phi as h3  # noqa: E402  双测守卫 _measure_cell 复用

WIN = 256
SEG = 1
WANT_TOK_SHA = "159884e866e8"
KEEP = 16
INDIFF = 1e-9
STRATEGIES = ("u", "heat", "idx")
# seg0 参考方向（run1 §8：热度序均值 0.0025414411302335793
# 低于 u_e 序均值 0.0027196223762757654）。只作方向对照，不作门槛。
SEG0_HEAT_LOWER = True
DEFAULT_OUT = os.path.expanduser("~/.local/share/gv_k/protocol/h2")
DEFAULT_CALIBRATION = os.path.join(DEFAULT_OUT, "calibration_seg1_w256.jsonl")


def adjudicate_h2(per_layer, indiff=INDIFF):
    """H2 诊断性出口（docs/H2_PROTOCOL.md §3）。无门槛、不判支持/否证。"""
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
    consistent = (direction == "heat_lower") if SEG0_HEAT_LOWER \
        else (direction == "u_lower")
    return {
        "seg": SEG, "win": WIN, "keep": KEEP, "phi": KEEP / 64.0,
        "means": means,
        "rel_lower_heat_vs_u": (means["u"] - means["heat"]) / means["u"]
        if means["u"] > 0 else 0.0,
        "direction_u_vs_heat": direction,
        "direction_consistent_with_seg0": bool(consistent),
        "pairwise_strictly_lower": {
            "%s_vs_%s" % (a, b): h3._beats(a, b, per_layer, indiff)
            for a in STRATEGIES for b in STRATEGIES if a != b},
        "verdict": "H2 诊断：方向与 seg0 %s（诊断性，不进判据）"
                   % ("一致" if consistent else "不一致"),
    }


def self_sha12():
    """本脚本自身的 sha256 前 12 位——勿用 rp.self_sha12()。"""
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:12]


def load_seg(a, tok, seg_idx, want_sha):
    segs = json.load(open(os.path.join(a.trace, "segments.json"), encoding="utf-8"))
    seg = [s for s in segs["segments"] if s["idx"] == seg_idx][0]
    ids_all = tok(open(os.path.join(a.trace, seg["file"]), encoding="utf-8").read(),
                  add_special_tokens=False)["input_ids"]
    ids = ids_all[:WIN]
    tok_sha = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()[:12]
    print("seg%d 全段 token=%d 本件用前 %d 个 tok_sha=%s"
          % (seg_idx, len(ids_all), len(ids), tok_sha))
    if tok_sha != want_sha:
        sys.stderr.write("🚨tok_sha 与冻结值 %s 不符 ⇒ 停\n" % want_sha)
        return None, 2
    return ids, 0


def phase_calibrate(a):
    import torch
    import transformers
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    rc = rp.check_loadavg(a, smoke=bool(a.max_units))
    if rc:
        return rc
    print("host=%s user=%s now=%s torch=%s transformers=%s threads=%d attn=%s"
          % (rp.sh("hostname"), os.environ.get("USER"), time.strftime("%Y-%m-%d %H:%M:%S"),
             torch.__version__, transformers.__version__, a.threads, a.attn))
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    ids, rc = load_seg(a, tok, SEG, WANT_TOK_SHA)
    if rc:
        return rc
    x = torch.tensor([ids], dtype=torch.long)
    got, rc, _ = rp.baseline_twice(model, x, torch, L, E, KK)
    if rc:
        return rc
    lg0, cnt, (t_base, _t2) = got
    units = [(l, e) for l in range(L) for e in range(E)]
    if a.max_units:
        units = units[:a.max_units]
        print("🚨冒烟档 --max-units %d ⇒ 只验通路，**不进记录**" % a.max_units)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "calibration_seg1_w256.jsonl")
    if os.path.exists(path) and not a.resume:
        sys.stderr.write("🚨已有标定件 %s，要续跑请加 --resume ⇒ rc=2\n" % path)
        return 2
    have = {}
    for d in rp.jsonl_read(path):
        have[(int(d["l"]), int(d["e"]))] = d
    is_new = not os.path.exists(path)
    fw = open(path, "a", encoding="utf-8")
    if is_new:
        fw.write(json.dumps({"_meta": dict(
            phase="h2-calibrate", win=WIN, seg=SEG, tok_sha=WANT_TOK_SHA,
            threads=a.threads, L=L, E=E, top_k=KK, model_dir=a.dir,
            trace=a.trace, started=time.strftime("%F %T"),
            script_sha12=self_sha12(), smoke=bool(a.max_units))},
            ensure_ascii=False) + "\n")
        fw.flush()
    todo = [u for u in units if u not in have]
    print("续跑：件内已有 %d 格 ⇒ 本拍要跑 %d 格（基线 %.1fs ⇒ 预计约 %.1f min）"
          % (len(have), len(todo), t_base, len(todo) * t_base / 60.0))
    t_all = time.time()
    for i, (l, e) in enumerate(todo, 1):
        keep = []
        rp.perturb_experts(named, emap, l, [e], keep)
        lgq = rp.fwd_logits(model, x, torch)
        rp.restore_in(named, keep)
        u = rp.kl_mean(lg0, lgq, torch)
        fw.write(json.dumps({"l": l, "e": e, "hit": int(cnt[l][e]), "u": u},
                            ensure_ascii=False) + "\n")
        fw.flush()
        el = time.time() - t_all
        print("  [%d/%d] (l=%d,e=%d) 命中=%d u=%.6e 累计 %.1fmin 预计还剩 %.1fmin loadavg=%s"
              % (i, len(todo), l, e, int(cnt[l][e]), u, el / 60.0,
                 (len(todo) - i) * el / max(i, 1) / 60.0, rp.loadavg1()))
    fw.close()
    lg3 = rp.fwd_logits(model, x, torch)
    g3 = bool(torch.equal(lg3, lg0))
    print("G3 恢复校验：末格还原后再跑基线 ⇒ 逐位相同=%s" % g3)
    rows = rp.jsonl_read(path)
    bad = [d for d in rows if int(d["hit"]) == 0 and float(d["u"]) != 0.0]
    print("命中=0 的格 %d 个，其中 u 非 0 的 %d 个（须为 0）"
          % (len([d for d in rows if int(d["hit"]) == 0]), len(bad)))
    checks = dict(phase="h2-calibrate", win=WIN, seg=SEG, tok_sha=WANT_TOK_SHA,
                  threads=a.threads, L=L, E=E, top_k=KK, n_units=len(units),
                  smoke=bool(a.max_units), n_rows=len(rows), g1_bitwise=True,
                  g1_kl=0.0, g3_bitwise=g3, zero_hit_u_nonzero=len(bad),
                  script_sha12=self_sha12(), loadavg_start=rp.loadavg1(),
                  loadavg_end=rp.loadavg1())
    with open(os.path.join(a.out, "checks_calibration_seg1_w256.json"), "w",
              encoding="utf-8") as fh:
        json.dump(checks, fh, ensure_ascii=False, indent=1)
    print("落盘：%s（%d 行）｜总用时 %.1f min" % (path, len(rows), (time.time() - t_all) / 60.0))
    if bad:
        sys.stderr.write("🚨命中=0 但 u 非 0 ⇒ rc=7\n"); return 7
    if not g3:
        sys.stderr.write("🚨G3 前置红：权重没能退回基线 ⇒ rc=7\n"); return 7
    return 0


def phase_layerkl(a):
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
    if not os.path.exists(a.calibration):
        sys.stderr.write("🚨缺标定件 %s ⇒ rc=6\n" % a.calibration); return 6
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    ids, rc = load_seg(a, tok, SEG, WANT_TOK_SHA)
    if rc:
        return rc
    x = torch.tensor([ids], dtype=torch.long)
    got, rc, _ = rp.baseline_twice(model, x, torch, L, E, KK, want_router=False)
    if rc:
        return rc
    lg0, _cnt, _tb = got
    rows, U, H = rp.load_calibration(a.calibration, L, E)
    layers = [int(v) for v in a.layers.split(",")] if a.layers else list(range(L))
    if not smoke and len(rows) != L * E:
        sys.stderr.write("🚨标定件只有 %d 行（应为 %d）⇒ rc=6\n" % (len(rows), L * E))
        return 6
    for l in layers:
        if any(U[l][e] is None for e in range(E)):
            sys.stderr.write("🚨标定件缺层 %d 的格 ⇒ rc=6\n" % l); return 6
    sets = rp.resident_sets(U, H, KEEP)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "layerkl_h2_seg1_w256.jsonl")
    fw = open(path, "w", encoding="utf-8")
    fw.write(json.dumps({"_meta": dict(
        phase="h2-layerkl", seg=SEG, win=WIN, tok_sha=WANT_TOK_SHA,
        threads=a.threads, L=L, E=E, top_k=KK, phi=KEEP / float(E), keep=KEEP,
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
                kl, extra = h3._measure_cell(rp, torch, named, emap, model, x, lg0, l, non_keep)
            except RuntimeError as exc:
                sys.stderr.write("🚨%s %s ⇒ rc=9\n" % (s, exc)); fw.close(); return 9
            retries += extra
            if extra:
                print("  ⚠%s l=%d 双测不一致，已重测 %d 次后一致（KL=%.9e)"
                      % (s, l, extra, kl))
            per_layer[s][l] = kl
            fw.write(json.dumps({"strategy": s, "l": l, "keep": sets[s][l], "kl": kl},
                                ensure_ascii=False) + "\n"); fw.flush()
            print("  %s l=%d 常驻=%s KL=%.6e 累计 %.1fmin"
                  % (s, l, sets[s][l][:6], kl, (time.time() - t_all) / 60.0))
    fw.close()
    if not smoke:
        adj = adjudicate_h2(per_layer)
        adj["preconditions"] = {"calibration_complete": len(rows) == L * E,
                                "loadavg_start_lt_0_8": True, "baseline_finite": True,
                                "same_conditions": True}
        adj["double_check_retries"] = retries
        adj["loadavg_end"] = rp.loadavg1()
        adj["script_sha12"] = self_sha12()
        adj["calibration_source"] = os.path.abspath(a.calibration)
        with open(os.path.join(a.out, "adjudication_h2.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(adj, fh, ensure_ascii=False, indent=1)
        print("双测重测次数：%d" % retries)
        print("分层 KL 均值：%s" % adj["means"])
        print("出口：%s" % adj["verdict"])
    else:
        print("🚨冒烟档：只验通路，不做判据（--layers 已启用）")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["calibrate", "layerkl"])
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--force", action="store_true", help="忽略 loadavg 前置（仅冒烟/调试）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-units", type=int, default=0, help="标定冒烟截断（只验通路，不进记录）")
    ap.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    ap.add_argument("--layers", default="", help="layerkl 冒烟：只跑这些层")
    a = ap.parse_args()
    if a.phase == "calibrate":
        return phase_calibrate(a)
    return phase_layerkl(a)


if __name__ == "__main__":
    sys.exit(main())
