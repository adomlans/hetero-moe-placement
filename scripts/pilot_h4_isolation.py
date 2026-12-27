# SPDX-License-Identifier: MIT
"""H4 pilot 隔离验证（pilot-only · 非判据数据）。

导师裁决附加条件：修复存储后先做单层单专家隔离，确认常驻路径
（逐专家连续张量）确实比未命中路径（CPU 母本拷入 GPU scratch）
快，且方向与未命中率一致；不进判据、不写 `docs/CLAIMS.md`。

本脚本只取 layer 0 的一个专家（默认 expert 0），用固定种子的
随机 hidden（batch=8）交错计时三条路径：
  resident  逐专家连续 GPU 张量（修复后口径）
  stacked   3D 堆叠张量下标取视图（修复前口径）
  miss      CPU 母本 copy_ 入 scratch 后计算（未命中口径）
每轮轮换执行顺序以削弱热漂移偏置；warmup 后取中位并核对
三条路径输出逐位一致（同权重、同 hidden）。

原始件落仓外 `~/.local/share/gv_k/protocol/h4_pilot/`，不进仓库。
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_protocol as rp  # noqa: E402
import pilot_h4_hetero as ph  # noqa: E402

DEFAULT_OUT = os.path.expanduser("~/.local/share/gv_k/protocol/h4_pilot")


def ratio(num, den):
    """num / den；den 为 0 时返回 None（纯逻辑，tests/ 可测）。"""
    return (num / den) if den else None


def expert_compute(torch, F, hidden, gate, down):
    gate_out, up = F.linear(hidden, gate).chunk(2, dim=-1)
    cur = F.silu(gate_out) * up
    return F.linear(cur, down)


def run_one(a):
    import torch
    import torch.nn.functional as F
    import transformers
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    torch.manual_seed(20261227)
    print("pilot-only（非判据数据）隔离验证 layer=%d expert=%d keep=%d batch=%d rounds=%d"
          % (a.layer, a.expert, a.keep, a.batch, a.rounds))
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    if not (0 <= a.layer < L and 0 <= a.expert < E):
        sys.stderr.write("🚨layer/expert 越界 ⇒ rc=2\n"); return 2
    experts = model.model.layers[a.layer].mlp.experts
    keep_ids = list(range(a.keep))  # 堆叠视图只作对照，取前 keep 个
    if a.expert not in keep_ids:
        keep_ids = [a.expert] + [e for e in range(a.keep) if e != a.expert]
    pos = keep_ids.index(a.expert)
    # 三条路径的权重来源
    resident_gate = experts.gate_up_proj[a.expert].detach().clone().cuda().contiguous()
    resident_down = experts.down_proj[a.expert].detach().clone().cuda().contiguous()
    stacked_gate = torch.stack([experts.gate_up_proj[e].detach().clone() for e in keep_ids]).cuda()
    stacked_down = torch.stack([experts.down_proj[e].detach().clone() for e in keep_ids]).cuda()
    master_gate = experts.gate_up_proj.detach()  # CPU 母本
    master_down = experts.down_proj.detach()
    scratch_gate = torch.empty_like(resident_gate).cuda()
    scratch_down = torch.empty_like(resident_down).cuda()
    H = resident_gate.shape[1]
    hidden = (torch.randn(a.batch, H, device="cuda") * 0.1).to(torch.bfloat16)
    print("权重形状 gate=%s down=%s hidden=%s resident.is_contiguous=%s stacked[pos].is_contiguous=%s"
          % (tuple(resident_gate.shape), tuple(resident_down.shape), tuple(hidden.shape),
             resident_gate.is_contiguous(), stacked_gate[pos].is_contiguous()))

    def run_path(name):
        if name == "resident":
            return expert_compute(torch, F, hidden, resident_gate, resident_down)
        if name == "stacked":
            return expert_compute(torch, F, hidden, stacked_gate[pos], stacked_down[pos])
        # miss：先拷入 scratch，再计算（与 HeteroState._resolve 同口径）
        scratch_gate.copy_(master_gate[a.expert], non_blocking=False)
        scratch_down.copy_(master_down[a.expert], non_blocking=False)
        torch.cuda.synchronize()
        return expert_compute(torch, F, hidden, scratch_gate, scratch_down)

    # 输出一致性核对（同权重同 hidden，三条路径应逐位相同）
    with torch.no_grad():
        outs = {name: run_path(name) for name in ("resident", "stacked", "miss")}
    torch.cuda.synchronize()
    agree = all(torch.equal(outs["resident"], outs[k]) for k in ("stacked", "miss"))
    print("三路径输出逐位一致：%s" % agree)

    times = {"resident": [], "stacked": [], "miss": []}
    with torch.no_grad():
        for _ in range(5):  # 预热（不计）
            for name in times:
                run_path(name)
        torch.cuda.synchronize()
        for r in range(a.rounds):
            order = ["resident", "miss", "stacked"]
            order = order[r % 3:] + order[:r % 3]  # 每轮轮换起始点
            for name in order:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                run_path(name)
                torch.cuda.synchronize()
                times[name].append(time.perf_counter() - t0)
    med = {k: ph.summarize(v)["median"] for k, v in times.items()}
    rec = {"phase": "h4_pilot_isolation", "pilot_only": True,
           "layer": a.layer, "expert": a.expert, "keep": a.keep, "batch": a.batch,
           "rounds": a.rounds, "outputs_identical": bool(agree),
           "median_s": med, "summaries": {k: ph.summarize(v) for k, v in times.items()},
           "ratio_miss_over_resident": ratio(med["miss"], med["resident"]),
           "ratio_stacked_over_resident": ratio(med["stacked"], med["resident"]),
           "gpu_clocks_start": ph.gpu_clocks(), "gpu_clocks_end": ph.gpu_clocks(),
           "peak_rss_kb": rp.peak_rss_kb(),
           "script_sha12": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:12],
           "note": "pilot-only，非判据数据；只验证常驻 vs 未命中路径方向"}
    os.makedirs(a.out, exist_ok=True)
    fname = "isolation_layer%d_exp%d.json" % (a.layer, a.expert)
    with open(os.path.join(a.out, fname), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1)
    print("中位 s：resident=%.6f stacked=%.6f miss=%.6f ｜ miss/resident=%.3f stacked/resident=%.3f ｜已落盘 %s"
          % (med["resident"], med["stacked"], med["miss"],
             rec["ratio_miss_over_resident"] or 0, rec["ratio_stacked_over_resident"] or 0, fname))
    return 0 if agree else 3


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--expert", type=int, default=0)
    ap.add_argument("--keep", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--attn", default="eager")
    a = ap.parse_args()
    return run_one(a)


if __name__ == "__main__":
    sys.exit(main())
