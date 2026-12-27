# SPDX-License-Identifier: MIT
"""H4 正式跑脚本（冻结协议 `docs/H4_PREREG_DRAFT.md` · 冻结于 ad2ca16）。

逐条对齐冻结协议：

1. 存储：复用 `scripts/pilot_h4_hetero.py` 的 `place_hetero`
   （逐专家连续张量，commit `83c6b4d` 修复保留，不退回堆叠视图）；
2. 区组随机化：区组 = 同一 keep 档下三策略各 1 个独立进程的
   时间批次，共 9 个区组；区组内与区组间顺序用
   ORDER_SEED = 20261227 随机化（见 `build_schedule`）；
3. 每臂 9 个独立进程，预热 1 遍（gen=128，不计入记录），
   计时 decode 128 token；输入唯一 seg0/W256（tok_sha
   `82e5898f1a2c`，`rp.load_seg0` 强校验）；
4. per-token 延迟落 token 级原始样本（两级 bootstrap 需要）；
5. decode 阶段逐层未命中计数为描述性伴随指标（不进判据）；
6. 分析：两级 bootstrap（B=10,000、BOOTSTRAP_SEED=20261227、
   先重采样 9 个区组、再在区组内重采样 128 个 token、相对差
   按区组配对），同时输出仅 token 级 CI 作对照；主判据以两级
   CI 为准；出口按协议 §7：支持 / 否证 / 判据未触发；
7. 版本锁定：torch 2.15.0+cu132、CUDA 13.2、驱动 580.196.07、
   threads=12、attn=eager，漂移即停（rc=5）；
8. 原始件落仓外 `~/.local/share/gv_k/protocol/h4_latency/`，
   不进仓库。

用法（先看随机化顺序，不加载模型）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h4_latency.py --schedule

单臂单进程（按 --schedule 的顺序逐个运行）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h4_latency.py --strategy u --keep 16 --block 0

全部跑完后汇总与判据分析：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_h4_latency.py --analyze
"""
import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_protocol as rp  # noqa: E402
import pilot_h4_hetero as ph  # noqa: E402

WIN = ph.WIN
GEN = ph.GEN
STRATEGIES = ph.STRATEGIES
ALLOWED_KEEPS = ph.ALLOWED_KEEPS
DEFAULT_OUT = os.path.expanduser("~/.local/share/gv_k/protocol/h4_latency")
DEFAULT_CALIBRATION = os.path.expanduser(
    "~/.local/share/gv_k/protocol/run1/calibration_w256.jsonl")
ORDER_SEED = 20261227
BOOTSTRAP_SEED = 20261227
BOOTSTRAP_B = 10000
N_BLOCKS = 9
ANCHOR_KEEP = 16
THRESHOLD = 0.05
LOCK = {"torch": "2.15.0+cu132", "cuda": "13.2", "driver": "580.196.07",
        "threads": 12, "attn": "eager"}


# ---------- 纯逻辑（零 torch，tests/ 可测） ----------

def build_schedule(n_blocks=N_BLOCKS, strategies=STRATEGIES, keeps=ALLOWED_KEEPS,
                   seed=ORDER_SEED):
    """按冻结协议 §6 生成随机化运行顺序（确定性）。

    每个 keep 档：区组下标先随机化，再对每个区组内的三策略
    顺序随机化。返回 [{"keep": k, "block": b, "strategy": s}, ...]。
    """
    rng = random.Random(seed)
    schedule = []
    for keep in keeps:
        blocks = list(range(n_blocks))
        rng.shuffle(blocks)
        for b in blocks:
            order = list(strategies)
            rng.shuffle(order)
            for s in order:
                schedule.append({"keep": keep, "block": b, "strategy": s})
    return schedule


def check_version_lock(torch_version, cuda_version, driver_version, threads, attn):
    """版本锁定核对；返回不符项列表（空列表 = 符合）。"""
    bad = []
    if torch_version != LOCK["torch"]:
        bad.append("torch %s != %s" % (torch_version, LOCK["torch"]))
    if cuda_version != LOCK["cuda"]:
        bad.append("cuda %s != %s" % (cuda_version, LOCK["cuda"]))
    if driver_version != LOCK["driver"]:
        bad.append("driver %s != %s" % (driver_version, LOCK["driver"]))
    if threads != LOCK["threads"]:
        bad.append("threads %s != %s" % (threads, LOCK["threads"]))
    if attn != LOCK["attn"]:
        bad.append("attn %s != %s" % (attn, LOCK["attn"]))
    return bad


def driver_version():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _median_of_resample(rng, blocks, idxs):
    pooled = []
    for i in idxs:
        toks = blocks[i]
        pooled.extend(rng.choice(toks) for _ in range(len(toks)))
    return statistics.median(pooled)


def two_level_bootstrap_ci(blocks, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """两级 bootstrap 中位数的 95% CI。

    blocks：每区组一个 per-token 延迟列表（9 个区组 × 128 个 token）。
    第一级对区组以放回重采样（抽 n_blocks 次），第二级在每个被
    抽中的区组内以放回重采样 len(tokens) 次。返回 (point, lo, hi)。
    """
    if not blocks:
        return None, None, None
    rng = random.Random(seed)
    n = len(blocks)
    meds = []
    for _ in range(B):
        idxs = [rng.randrange(n) for _ in range(n)]
        meds.append(_median_of_resample(rng, blocks, idxs))
    point = statistics.median([t for blk in blocks for t in blk])
    s = sorted(meds)
    return point, _percentile(s, 0.025), _percentile(s, 0.975)


def token_only_bootstrap_ci(blocks, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """仅 token 级单级 bootstrap CI（敏感性对照，不作判据）。"""
    if not blocks:
        return None, None, None
    all_toks = [t for blk in blocks for t in blk]
    rng = random.Random(seed)
    meds = [statistics.median(rng.choice(all_toks) for _ in range(len(all_toks)))
            for _ in range(B)]
    s = sorted(meds)
    return statistics.median(all_toks), _percentile(s, 0.025), _percentile(s, 0.975)


def paired_rel_diff_ci(blocks_a, blocks_b, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """按区组配对的相对差 (median_a - median_b) / median_b 的 95% CI。

    每轮先抽一组区组下标（放回），两臂用同一组下标。
    返回 (point, lo, hi)；point 用全体 token 的中位数差。
    """
    if not blocks_a or not blocks_b or len(blocks_a) != len(blocks_b):
        return None, None, None
    rng = random.Random(seed)
    n = len(blocks_a)
    diffs = []
    for _ in range(B):
        idxs = [rng.randrange(n) for _ in range(n)]
        ma = _median_of_resample(rng, blocks_a, idxs)
        mb = _median_of_resample(rng, blocks_b, idxs)
        diffs.append((ma - mb) / mb)
    ma = statistics.median([t for blk in blocks_a for t in blk])
    mb = statistics.median([t for blk in blocks_b for t in blk])
    s = sorted(diffs)
    return (ma - mb) / mb, _percentile(s, 0.025), _percentile(s, 0.975)


def decide_anchor(u_med, heat_med, idx_med, u_heat, u_idx, heat_u, idx_u, threshold=THRESHOLD):
    """协议 §7 锚点 keep=16 出口判定（纯逻辑）。

    u_heat / u_idx：(point, lo, hi) = (median_u - median_x) / median_x；
    heat_u / idx_u：(median_x - median_u) / median_u。
    支持：u 严格低于两者、相对差 ≥ 阈值、两条 CI 上界 < 0。
    否证：任一对照策略满足对称条件。否则判据未触发。
    """
    def support(mine, other, diff):
        return mine < other and diff[0] <= -threshold and diff[2] < 0
    if support(u_med, heat_med, u_heat) and support(u_med, idx_med, u_idx):
        return "支持"
    if support(heat_med, u_med, heat_u) or support(idx_med, u_med, idx_u):
        return "否证"
    return "判据未触发（PROTOCOL §6）"


def self_sha12():
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


# ---------- 单臂单进程（torch） ----------

def run_one(a):
    import torch
    import transformers
    bad = check_version_lock(torch.__version__, torch.version.cuda,
                             driver_version(), a.threads, a.attn)
    if bad:
        sys.stderr.write("🚨版本锁定不符：%s ⇒ rc=5\n" % "；".join(bad)); return 5
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    torch.manual_seed(a.block)
    print("H4 正式跑（冻结协议）strategy=%s keep=%d block=%d torch=%s cuda=%s"
          % (a.strategy, a.keep, a.block, torch.__version__, torch.version.cuda))
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    ids, rc = rp.load_seg0(a, tok)
    if rc:
        return rc
    _rows, U, H = rp.load_calibration(a.calibration, L, E)
    sets = rp.resident_sets(U, H, a.keep)
    state = ph.place_hetero(model, sets, a.strategy, torch)  # 逐专家连续张量
    model.eval()
    gpu_start = ph.gpu_clocks()
    state.reset()
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        model(input_ids=x, use_cache=False)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    total_hits = WIN * L * KK
    prefill = {"elapsed_s": prefill_s, "misses": state.misses, "total_hits": total_hits,
               "miss_rate": ph.miss_rate(state.misses, total_hits),
               "transfer_bytes": state.transfer_bytes, "transfer_s": state.transfer_s,
               "per_layer_misses": {l: state.per_layer_misses.count(l) for l in range(L)}}
    ph.decode_loop(model, torch, GEN, timed=False)  # 预热 1 遍，不计入记录
    print("预热 decode 完成（不计入记录）")
    state.reset()
    steps = ph.decode_loop(model, torch, GEN, timed=True)
    d_total = ph.decode_total_hits(GEN, L, KK)
    decode_miss = {"misses": state.misses, "total_hits": d_total,
                   "miss_rate": ph.miss_rate(state.misses, d_total),
                   "transfer_bytes": state.transfer_bytes, "transfer_s": state.transfer_s,
                   "per_layer_misses": {l: state.per_layer_misses.count(l) for l in range(L)}}
    elapsed = sum(steps)
    summ = ph.summarize(steps)
    os.makedirs(a.out, exist_ok=True)
    rec = {"phase": "h4_latency", "pilot_only": False, "strategy": a.strategy,
           "keep": a.keep, "block": a.block, "seg": 0,
           "tok_sha": hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()[:12],
           "gen": GEN, "warmup": 1, "L": L, "E": E, "top_k": KK,
           "prefill": prefill, "prefill_miss_rate": prefill["miss_rate"],
           "prefill_transfer_bytes": prefill["transfer_bytes"],
           "prefill_transfer_s": prefill["transfer_s"],
           "decode": decode_miss, "decode_miss_rate": decode_miss["miss_rate"],
           "decode_misses": state.misses, "decode_total_hits": d_total,
           "decode_transfer_bytes": state.transfer_bytes,
           "decode_transfer_s": state.transfer_s,
           "decode_elapsed_s": elapsed, "per_token_latency_s": steps,
           "decode_median_s": summ["median"], "decode_iqr_s": (summ["q3"] - summ["q1"]) if summ["q1"] is not None else None,
           "tokens_per_s": GEN / elapsed if elapsed else None,
           "cuda_max_memory_allocated": int(torch.cuda.max_memory_allocated()),
           "peak_rss_kb": rp.peak_rss_kb(), "gpu_clocks_start": gpu_start,
           "gpu_clocks_end": ph.gpu_clocks(), "threads": a.threads, "attn": a.attn,
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "driver": driver_version(), "order_seed": ORDER_SEED,
           "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_B": BOOTSTRAP_B,
           "script_sha12": self_sha12(), "started": time.strftime("%F %T"),
           "note": "正式跑（冻结协议）；decode 未命中率为描述性伴随指标，不进判据"}
    fname = "latency_seg0_%s_keep%d_block%d.json" % (a.strategy, a.keep, a.block)
    with open(os.path.join(a.out, fname), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    print("prefill 未命中率 %.4f ｜decode %.3fs 中位 %.4fs/token decode 未命中率 %.4f ｜峰值 GPU %d B RSS %s KB ｜已落盘 %s"
          % (prefill["miss_rate"], elapsed, summ["median"] or 0.0,
             decode_miss["miss_rate"], rec["cuda_max_memory_allocated"],
             rec["peak_rss_kb"], fname))
    return 0


# ---------- 分析 ----------

def _blocks_for(recs, keep, strategy):
    blocks = {}
    for r in recs:
        if r["keep"] == keep and r["strategy"] == strategy and r["phase"] == "h4_latency":
            blocks[r["block"]] = r["per_token_latency_s"]
    return [blocks[b] for b in sorted(blocks)]


def run_analyze(a):
    recs = []
    if not os.path.isdir(a.out):
        sys.stderr.write("🚨%s 不存在 ⇒ rc=6\n" % a.out); return 6
    for fn in sorted(os.listdir(a.out)):
        if fn.startswith("latency_") and fn.endswith(".json"):
            recs.append(json.load(open(os.path.join(a.out, fn), encoding="utf-8")))
    if not recs:
        sys.stderr.write("🚨%s 无正式跑记录 ⇒ rc=6\n" % a.out); return 6
    report = {"protocol": "H4 冻结协议（ad2ca16）", "B": BOOTSTRAP_B,
              "bootstrap_seed": BOOTSTRAP_SEED, "order_seed": ORDER_SEED,
              "n_blocks": N_BLOCKS, "anchor_keep": ANCHOR_KEEP, "threshold": THRESHOLD,
              "arms": {}}
    for keep in ALLOWED_KEEPS:
        arm = {}
        for s in STRATEGIES:
            blocks = _blocks_for(recs, keep, s)
            miss = [r["decode_miss_rate"] for r in recs
                    if r["keep"] == keep and r["strategy"] == s]
            arm[s] = {"blocks": len(blocks),
                      "two_level_ci": two_level_bootstrap_ci(blocks),
                      "token_only_ci": token_only_bootstrap_ci(blocks),
                      "decode_miss_rate_median": statistics.median(miss) if miss else None}
        report["arms"]["keep%d" % keep] = arm
    u = report["arms"]["keep%d" % ANCHOR_KEEP]
    verdict = None
    if all(u[s]["blocks"] == N_BLOCKS for s in STRATEGIES):
        ub = _blocks_for(recs, ANCHOR_KEEP, "u")
        hb = _blocks_for(recs, ANCHOR_KEEP, "heat")
        ib = _blocks_for(recs, ANCHOR_KEEP, "idx")
        u_heat = paired_rel_diff_ci(ub, hb)
        u_idx = paired_rel_diff_ci(ub, ib)
        heat_u = paired_rel_diff_ci(hb, ub)
        idx_u = paired_rel_diff_ci(ib, ub)
        verdict = decide_anchor(u["u"]["two_level_ci"][0], u["heat"]["two_level_ci"][0],
                                u["idx"]["two_level_ci"][0], u_heat, u_idx, heat_u, idx_u)
        report["anchor"] = {"u_heat_rel_diff_ci": u_heat, "u_idx_rel_diff_ci": u_idx,
                            "heat_u_rel_diff_ci": heat_u, "idx_u_rel_diff_ci": idx_u,
                            "verdict": verdict}
    else:
        report["anchor"] = {"verdict": None, "note": "锚点 keep=16 未集齐 9 个区组 × 3 策略"}
    out_path = os.path.join(a.out, "latency_analysis.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    for k, arm in report["arms"].items():
        for s, v in arm.items():
            print("%s/%s: 区组 %d 中位 %s 两级 CI %s ｜仅 token 级 CI %s ｜decode 未命中率中位 %s"
                  % (k, s, v["blocks"], v["two_level_ci"][0], v["two_level_ci"][1:],
                     v["token_only_ci"][1:], v["decode_miss_rate_median"]))
    print("锚点 keep=%d 裁决：%s" % (ANCHOR_KEEP, report["anchor"].get("verdict")))
    print("已落盘 %s" % out_path)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    ap.add_argument("--strategy", choices=STRATEGIES, default="u")
    ap.add_argument("--keep", type=int, default=ANCHOR_KEEP)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--threads", type=int, default=LOCK["threads"])
    ap.add_argument("--attn", default=LOCK["attn"])
    ap.add_argument("--schedule", action="store_true", help="只打印随机化顺序，不加载模型")
    ap.add_argument("--analyze", action="store_true", help="汇总 out/ 下记录并做两级 bootstrap 判据分析")
    a = ap.parse_args()
    if a.schedule:
        print(json.dumps(build_schedule(), ensure_ascii=False, indent=1))
        return 0
    if a.analyze:
        return run_analyze(a)
    if a.keep not in ALLOWED_KEEPS:
        sys.stderr.write("🚨--keep 必须 ∈ %s，实际 %d ⇒ rc=2\n" % (list(ALLOWED_KEEPS), a.keep)); return 2
    if not (0 <= a.block < N_BLOCKS):
        sys.stderr.write("🚨--block 必须 ∈ [0, %d)，实际 %d ⇒ rc=2\n" % (N_BLOCKS, a.block)); return 2
    if not os.path.exists(a.calibration):
        sys.stderr.write("🚨缺标定件 %s ⇒ rc=6\n" % a.calibration); return 6
    return run_one(a)


if __name__ == "__main__":
    sys.exit(main())
