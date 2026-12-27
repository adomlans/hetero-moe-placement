# SPDX-License-Identifier: MIT
"""H4 pilot：真实异构 decode 探针（pilot-only · 非判据数据）。

按 `docs/H4_PREREG_DRAFT.md` 裁决 ⑤ 只测四件事：每 token 延迟方差
σ、三策略未命中率 δ 量级、W256 激活/KV 占用、本机 RAM 峰值。
常驻专家驻 GPU、未命中专家从 CPU 母本拷入 GPU scratch 计算
（静态常驻，隔离「排序」单一变量）。pilot 数据只用于定正式
实验的重复次数 n 与资源估算，不进判据、不写 `docs/CLAIMS.md`。

运行示例（每臂独立进程，至少 5–10 次）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/pilot_h4_hetero.py --strategy u --keep 16 --rep 0
    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/pilot_h4_hetero.py --aggregate

原始件落仓外 `~/.local/share/gv_k/protocol/h4_pilot/`，不进仓库；
汇总由 `--aggregate` 写 `pilot_summary.json`。
"""
import argparse
import hashlib
import subprocess
import json
import os
import statistics
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_protocol as rp  # noqa: E402

WIN = 256
GEN = 128
STRATEGIES = ("u", "heat", "idx")
ALLOWED_KEEPS = (8, 16, 24, 32)
DEFAULT_OUT = os.path.expanduser("~/.local/share/gv_k/protocol/h4_pilot")
DEFAULT_CALIBRATION = os.path.expanduser(
    "~/.local/share/gv_k/protocol/run1/calibration_w256.jsonl")
GATE_UP_BYTES = 8388608
DOWN_BYTES = 4194304
PER_EXPERT_BYTES = GATE_UP_BYTES + DOWN_BYTES


# ---------- 纯逻辑（零 torch，tests/ 可测） ----------

def position_map(keep_ids):
    """常驻专家下标 -> GPU 副本位置。"""
    return {e: i for i, e in enumerate(keep_ids)}


def miss_rate(misses, total_hits):
    return (misses / total_hits) if total_hits else 0.0


def decode_total_hits(gen, L, KK):
    """decode 阶段总命中事件数：gen 个 token × L 层 × 每 token top_k 个专家。"""
    return gen * L * KK


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def summarize(values):
    """中位与 IQR（Q1/Q3 线性插值）。"""
    s = sorted(values)
    return {"n": len(s), "median": statistics.median(s) if s else None,
            "q1": _percentile(s, 0.25), "q3": _percentile(s, 0.75)}


def aggregate(records):
    """按 (seg, strategy, keep) 汇总 pilot 单跑记录。"""
    groups = {}
    for r in records:
        if r.get("phase") != "h4_pilot":
            continue
        key = (r["seg"], r["strategy"], r["keep"])
        groups.setdefault(key, []).append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        seg, strategy, keep = key
        per_run_median = [r["decode_median_s"] for r in rs]
        out["%s/%s/keep%d" % (seg, strategy, keep)] = {
            "runs": len(rs),
            "decode_median_s_across_runs": summarize(per_run_median),
            "decode_elapsed_s_across_runs": summarize([r["decode_elapsed_s"] for r in rs]),
            "prefill_miss_rate_median": statistics.median([r["prefill_miss_rate"] for r in rs]),
            "prefill_transfer_bytes_median": statistics.median([r["prefill_transfer_bytes"] for r in rs]),
            "prefill_transfer_s_median": statistics.median([r["prefill_transfer_s"] for r in rs]),
            "cuda_max_memory_allocated_median": statistics.median([r["cuda_max_memory_allocated"] for r in rs]),
            "peak_rss_kb_median": statistics.median([r["peak_rss_kb"] for r in rs]),
        }
    return out


def self_sha12():
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


def gpu_clocks():
    """诊断用 GPU 时钟/温度/功耗快照；nvidia-smi 不可用时返回 None。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        parts = [x.strip() for x in out.stdout.strip().split(",")]
        if len(parts) != 5:
            return None
        return {"clocks_sm_mhz": parts[0], "clocks_mem_mhz": parts[1],
                "temperature_c": parts[2], "power_draw_w": parts[3],
                "throttle_reasons_active": parts[4]}
    except Exception:
        return None


def load_seg(a, tok, idx):
    """取 segments.json 第 idx 段前 WIN 个 token；seg0 沿用 rp.load_seg0 强校验。"""
    if idx == 0:
        return rp.load_seg0(a, tok)
    segs = json.load(open(os.path.join(a.trace, "segments.json"), encoding="utf-8"))
    seg = [s for s in segs["segments"] if s["idx"] == idx][0]
    ids_all = tok(open(os.path.join(a.trace, seg["file"]), encoding="utf-8").read(),
                  add_special_tokens=False)["input_ids"]
    ids = ids_all[:WIN]
    sha = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()[:12]
    print("seg%d 全段 token=%d 本件用前 %d 个 tok_sha=%s" % (idx, len(ids_all), len(ids), sha))
    return ids, 0


# ---------- 异构放置（torch） ----------

class HeteroState:
    def __init__(self, torch):
        self.torch = torch
        self.resident_pos = {}      # layer -> {expert: 0}（仅作常驻判据）
        self.gpu_gate = {}          # layer -> {expert: 逐专家连续 GPU 副本}
        self.gpu_down = {}          # layer -> {expert: 逐专家连续 GPU 副本}
        self.scratch_gate = None    # [2I, H] GPU 复用缓冲
        self.scratch_down = None    # [H, I] GPU 复用缓冲
        self.reset()

    def reset(self):
        self.misses = 0
        self.transfer_bytes = 0
        self.transfer_s = 0.0
        self.per_layer_misses = []

    def _resolve(self, layer, which, expert):
        torch = self.torch
        if expert in self.resident_pos[layer]:
            return (self.gpu_gate[layer] if which == "gate" else self.gpu_down[layer])[expert]
        master = self._master[layer][which]
        scratch = self.scratch_gate if which == "gate" else self.scratch_down
        t0 = time.perf_counter()
        scratch.copy_(master[expert], non_blocking=False)
        torch.cuda.synchronize()
        self.transfer_s += time.perf_counter() - t0
        self.transfer_bytes += GATE_UP_BYTES if which == "gate" else DOWN_BYTES
        return scratch


def place_hetero(model, sets, strategy, torch):
    """非专家参数与常驻专家上 GPU，专家母本留 CPU；逐层替换 experts.forward。"""
    import torch.nn.functional as F
    from transformers.models.olmoe.modeling_olmoe import ACT2FN

    state = HeteroState(torch)
    for name, param in model.named_parameters():
        if ".mlp.experts." not in name:
            param.data = param.data.to("cuda")
    for _name, buf in model.named_buffers():
        buf.data = buf.data.to("cuda")
    state._master = {}
    for l, layer in enumerate(model.model.layers):
        experts = layer.mlp.experts
        keep_ids = sets[strategy][l]
        state.resident_pos[l] = position_map(keep_ids)
        # 逐专家连续张量：堆叠下标取视图为非连续张量，疑似触发内部连续化
        # 拷贝使常驻路径变慢（见 docs/H4_PILOT_RESULT.md §3），故逐个 clone
        state.gpu_gate[l] = {e: experts.gate_up_proj[e].detach().clone().cuda().contiguous()
                             for e in keep_ids}
        state.gpu_down[l] = {e: experts.down_proj[e].detach().clone().cuda().contiguous()
                             for e in keep_ids}
        state._master[l] = {"gate": experts.gate_up_proj.detach(),
                            "down": experts.down_proj.detach()}
        if state.scratch_gate is None:
            state.scratch_gate = torch.empty_like(next(iter(state.gpu_gate[l].values()))).cuda()
            state.scratch_down = torch.empty_like(next(iter(state.gpu_down[l].values()))).cuda()

        def make_forward(layer_idx, experts_mod, state):
            def hetero_forward(self, hidden_states, top_k_index, top_k_weights):
                final = torch.zeros_like(hidden_states)
                with torch.no_grad():
                    mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
                    mask = mask.permute(2, 1, 0)
                    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
                for expert_idx in hit:
                    e = int(expert_idx[0])
                    if e == self.num_experts:
                        continue
                    top_k_pos, token_idx = torch.where(mask[e])
                    if e not in state.resident_pos[layer_idx]:
                        # 未命中按命中事件计数（搬运按唯一专家一次计，见 _resolve）
                        state.misses += int(token_idx.numel())
                        state.per_layer_misses.extend([layer_idx] * int(token_idx.numel()))
                    cur = hidden_states[token_idx]
                    gate, up = F.linear(cur, state._resolve(layer_idx, "gate", e)).chunk(2, dim=-1)
                    cur = self.act_fn(gate) * up
                    cur = F.linear(cur, state._resolve(layer_idx, "down", e))
                    cur = cur * top_k_weights[token_idx, top_k_pos, None]
                    final.index_add_(0, token_idx, cur.to(final.dtype))
                return final
            return hetero_forward

        experts.forward = types.MethodType(make_forward(l, experts, state), experts)
    return state


def decode_loop(model, torch, gen, timed):
    bos = model.generation_config.bos_token_id if hasattr(model, "generation_config") else None
    if bos is None:
        bos = 1
    x = torch.tensor([[bos]], dtype=torch.long, device="cuda")
    past = None
    steps = []
    with torch.no_grad():
        for _ in range(gen):
            if timed:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            out = model(input_ids=x, past_key_values=past, use_cache=True)
            if timed:
                torch.cuda.synchronize()
                steps.append(time.perf_counter() - t0)
            x = torch.tensor([[int(out.logits[0, -1].argmax().item())]],
                             dtype=torch.long, device="cuda")
            past = out.past_key_values
    return steps


def run_one(a):
    import torch
    import transformers
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    torch.manual_seed(a.rep)
    print("pilot-only（非判据数据）strategy=%s keep=%d rep=%d seg=%d torch=%s cuda=%s"
          % (a.strategy, a.keep, a.rep, a.seg, torch.__version__, torch.version.cuda))
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    ids, rc = load_seg(a, tok, a.seg)
    if rc:
        return rc
    _rows, U, H = rp.load_calibration(a.calibration, L, E)
    sets = rp.resident_sets(U, H, a.keep)
    state = place_hetero(model, sets, a.strategy, torch)
    model.eval()
    gpu_start = gpu_clocks()
    # (a) prefill：数未命中率与搬运代价
    state.reset()
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        model(input_ids=x, use_cache=False)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    total_hits = WIN * L * KK
    per_layer = {}
    for l in range(L):
        per_layer[l] = state.per_layer_misses.count(l)
    prefill = {"elapsed_s": prefill_s, "misses": state.misses, "total_hits": total_hits,
               "miss_rate": miss_rate(state.misses, total_hits),
               "transfer_bytes": state.transfer_bytes, "transfer_s": state.transfer_s,
               "per_layer_misses": per_layer}
    # (b) decode：可选预热（不计）+ 计时一遍；计时段单独清零计数，
    #     使 decode 未命中率与 decode 延迟同进程、同段可比（pilot-only）
    if a.warmup:
        decode_loop(model, torch, a.gen, timed=False)
        print("预热 decode 完成（不计入记录）")
    state.reset()
    steps = decode_loop(model, torch, a.gen, timed=True)
    d_total = decode_total_hits(a.gen, L, KK)
    d_per_layer = {l: state.per_layer_misses.count(l) for l in range(L)}
    decode_miss = {"misses": state.misses, "total_hits": d_total,
                   "miss_rate": miss_rate(state.misses, d_total),
                   "transfer_bytes": state.transfer_bytes,
                   "transfer_s": state.transfer_s,
                   "per_layer_misses": d_per_layer}
    elapsed = sum(steps)
    summ = summarize(steps)
    os.makedirs(a.out, exist_ok=True)
    rec = {"phase": "h4_pilot", "pilot_only": True, "strategy": a.strategy, "keep": a.keep,
           "rep": a.rep, "seg": a.seg, "tok_sha": hashlib.sha256(
               ",".join(str(i) for i in ids).encode()).hexdigest()[:12],
           "gen": a.gen, "warmup": bool(a.warmup), "L": L, "E": E, "top_k": KK,
           "prefill": prefill, "prefill_miss_rate": prefill["miss_rate"],
           "prefill_transfer_bytes": prefill["transfer_bytes"],
           "prefill_transfer_s": prefill["transfer_s"],
           "decode": decode_miss, "decode_miss_rate": decode_miss["miss_rate"],
           "decode_misses": state.misses, "decode_total_hits": d_total,
           "decode_transfer_bytes": state.transfer_bytes,
           "decode_transfer_s": state.transfer_s,
           "decode_elapsed_s": elapsed, "per_token_latency_s": steps,
           "decode_median_s": summ["median"], "decode_iqr_s": (summ["q3"] - summ["q1"]) if summ["q1"] is not None else None,
           "tokens_per_s": a.gen / elapsed if elapsed else None,
           "cuda_max_memory_allocated": int(torch.cuda.max_memory_allocated()),
           "peak_rss_kb": rp.peak_rss_kb(), "gpu_clocks_start": gpu_start,
           "gpu_clocks_end": gpu_clocks(), "threads": a.threads, "attn": a.attn,
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "script_sha12": self_sha12(), "started": time.strftime("%F %T"),
           "note": "pilot-only，非判据数据；只用于定重复次数 n 与资源估算"}
    fname = "pilot_seg%d_%s_keep%d_rep%d.json" % (a.seg, a.strategy, a.keep, a.rep)
    with open(os.path.join(a.out, fname), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    print("prefill 未命中率 %.4f（%d/%d）搬运 %d B / %.3fs ｜decode %.3fs 中位 %.4fs/token decode 未命中率 %.4f（%d/%d）搬运 %d B / %.3fs ｜峰值 GPU %d B RSS %s KB ｜已落盘 %s"
          % (prefill["miss_rate"], prefill["misses"], total_hits, prefill["transfer_bytes"],
             prefill["transfer_s"], elapsed, summ["median"] or 0.0,
             decode_miss["miss_rate"], decode_miss["misses"], d_total,
             decode_miss["transfer_bytes"], decode_miss["transfer_s"],
             rec["cuda_max_memory_allocated"], rec["peak_rss_kb"], fname))
    return 0


def run_aggregate(a):
    recs = []
    for fn in sorted(os.listdir(a.out)):
        if fn.startswith("pilot_seg") and fn.endswith(".json"):
            recs.append(json.load(open(os.path.join(a.out, fn), encoding="utf-8")))
    if not recs:
        sys.stderr.write("🚨%s 无 pilot 单跑记录 ⇒ rc=6\n" % a.out); return 6
    agg = aggregate(recs)
    with open(os.path.join(a.out, "pilot_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(agg, fh, ensure_ascii=False, indent=1)
    for k, v in agg.items():
        print("%s: runs=%d decode 中位 %.4fs/token（跨跑中位）IQR %.4f–%.4f ｜prefill 未命中率 %.4f ｜峰值 GPU %d B"
              % (k, v["runs"], v["decode_median_s_across_runs"]["median"],
                 v["decode_median_s_across_runs"]["q1"], v["decode_median_s_across_runs"]["q3"],
                 v["prefill_miss_rate_median"], v["cuda_max_memory_allocated_median"]))
    print("已落盘 pilot_summary.json（pilot-only，非判据数据）")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    ap.add_argument("--strategy", choices=STRATEGIES, default="u")
    ap.add_argument("--keep", type=int, default=16)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--seg", type=int, default=0, help="0 主口径；1 仅 pilot 描述性未命中率检查")
    ap.add_argument("--gen", type=int, default=GEN)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--aggregate", action="store_true", help="汇总 out/ 下单跑记录并退出")
    a = ap.parse_args()
    a.warmup = not a.no_warmup
    if a.aggregate:
        return run_aggregate(a)
    if a.keep not in ALLOWED_KEEPS:
        sys.stderr.write("🚨--keep 必须 ∈ %s，实际 %d ⇒ rc=2\n" % (list(ALLOWED_KEEPS), a.keep)); return 2
    if a.seg not in (0, 1):
        sys.stderr.write("🚨--seg 必须 ∈ {0, 1}，实际 %d ⇒ rc=2\n" % a.seg); return 2
    if not os.path.exists(a.calibration):
        sys.stderr.write("🚨缺标定件 %s ⇒ rc=6\n" % a.calibration); return 6
    return run_one(a)


if __name__ == "__main__":
    sys.exit(main())
