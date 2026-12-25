# SPDX-License-Identifier: MIT
"""H4 搬运代价探针（docs/H4_PROTOCOL.md · 已冻结）。

只回答两个前置事实：① 全模型 / 常驻集（keep 个专家/层）放不
放得下 GPU；② 单个专家 CPU↔GPU 搬运的中位代价（预热 2 次、
正式 5 次取中位，synchronize 围栏）。**不是端到端延迟判决**，
不比较三策略；「每 token 全部未命中」的时间只是按实测 GB/s
推算的下界。模型 CPU 载入、只把探针张量拷上 GPU。

运行示例（用户自跑并贴全文）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/probe_h4_transfer.py
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_protocol as rp  # noqa: E402

WARMUP = 2
REPS = 5
KEEPS = (8, 16, 24, 32)
DEFAULT_OUT = os.path.expanduser("~/.local/share/gv_k/protocol/h4")


# ---------- 纯逻辑（零 torch，tests/ 可测） ----------

def tensor_bytes(shape, itemsize):
    n = 1
    for d in shape:
        n *= int(d)
    return n * int(itemsize)


def expert_bytes(role_shapes):
    """``role_shapes`` = {角色: (shape, itemsize)}，返回单专家总字节。"""
    return sum(tensor_bytes(s, it) for s, it in role_shapes.values())


def resident_bytes(L, keep, per_expert_bytes):
    return int(L) * int(keep) * int(per_expert_bytes)


def worst_case_bytes_per_token(L, top_k, per_expert_bytes):
    """每 token 每层 top_k 个专家全部未命中时的搬运字节上界。"""
    return int(L) * int(top_k) * int(per_expert_bytes)


def time_lower_bound_seconds(nbytes, gbps):
    return nbytes / (float(gbps) * 1e9) if gbps > 0 else float("nan")


def feasibility(total_bytes, gpu_free_bytes, resident_by_keep):
    return {
        "full_model_fits_gpu": bool(total_bytes <= gpu_free_bytes),
        "resident_set_fits_gpu": {
            str(k): bool(v <= gpu_free_bytes) for k, v in resident_by_keep.items()},
    }


def self_sha12():
    """本脚本自身的 sha256 前 12 位——勿用 rp.self_sha12()。"""
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:12]


# ---------- 探针 ----------

def _time_transfer(fn):
    """预热 WARMUP 次，正式 REPS 次取中位秒数（fn 自带 synchronize）。"""
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--force", action="store_true", help="忽略 loadavg 前置（仅冒烟/调试）")
    a = ap.parse_args()
    import torch
    import transformers
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    rc = rp.check_loadavg(a, smoke=False)
    if rc:
        return rc
    if not torch.cuda.is_available():
        sys.stderr.write("🚨无 CUDA ⇒ 探针无对象，rc=6\n"); return 6
    print("host=%s user=%s now=%s torch=%s transformers=%s threads=%d attn=%s"
          % (rp.sh("hostname"), os.environ.get("USER"), time.strftime("%Y-%m-%d %H:%M:%S"),
             torch.__version__, transformers.__version__, a.threads, a.attn))
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    # 专家同形核对：第 0 层与第 15 层各角色形状须一致。
    def _shapes(layer):
        return {role: (list(named[n].data[0].shape),
                       named[n].data[0].element_size()) for n, role in emap[layer]}
    s0, s_last = _shapes(0), _shapes(L - 1)
    if s0 != s_last:
        sys.stderr.write("🚨专家形状层间不一致：l=0 %s vs l=%d %s ⇒ rc=7\n"
                         % (s0, L - 1, s_last)); return 7
    per_role = {}
    for n, role in emap[0]:
        w = named[n].data[0]
        per_role[role] = {"shape": list(w.shape), "dtype": str(w.dtype),
                          "bytes": tensor_bytes(w.shape, w.element_size())}
    one_expert = expert_bytes({r: (v["shape"], named[n].data[0].element_size())
                               for (n, r), v in zip(emap[0], per_role.values())})
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    props = torch.cuda.get_device_properties(0)
    gpu_total, gpu_free = props.total_memory, torch.cuda.mem_get_info()[0]
    print("单专家：%s 合计 %d B" % ({r: v["bytes"] for r, v in per_role.items()}, one_expert))
    print("全模型参数字节：%d B ｜ GPU 总量 %d B 空闲 %d B" % (total_bytes, gpu_total, gpu_free))
    # 搬运计时：每角色单张量 H2D / D2H。
    timings = {}
    for n, role in emap[0]:
        w = named[n].data[0].contiguous()
        h2d = _time_transfer(lambda w=w: (w.cuda(non_blocking=False),
                                         torch.cuda.synchronize()))
        gpu_w = w.cuda(non_blocking=False)
        d2h = _time_transfer(lambda gpu_w=gpu_w: (gpu_w.to('cpu', non_blocking=False),
                                                 torch.cuda.synchronize()))
        del gpu_w
        torch.cuda.empty_cache()
        b = per_role[role]["bytes"]
        timings[role] = {"h2d_s": h2d, "d2h_s": d2h,
                         "h2d_gbps": b / h2d / 1e9, "d2h_gbps": b / d2h / 1e9}
        print("  %s：H2D %.4fs（%.2f GB/s）· D2H %.4fs（%.2f GB/s）"
              % (role, h2d, timings[role]["h2d_gbps"], d2h, timings[role]["d2h_gbps"]))
    expert_h2d_s = sum(v["h2d_s"] for v in timings.values())
    resident = {k: resident_bytes(L, k, one_expert) for k in KEEPS}
    feas = feasibility(total_bytes, gpu_free, resident)
    wc_bytes = worst_case_bytes_per_token(L, KK, one_expert)
    gbps = sum(v["bytes"] for v in per_role.values()) / expert_h2d_s / 1e9 \
        if expert_h2d_s > 0 else float("nan")
    result = {
        "phase": "h4-probe", "started": time.strftime("%F %T"),
        "L": L, "E": E, "top_k": KK, "warmup": WARMUP, "reps": REPS,
        "expert_roles": per_role, "per_expert_bytes": one_expert,
        "model_param_bytes": total_bytes,
        "gpu": {"name": props.name, "total_bytes": gpu_total, "free_bytes": gpu_free},
        "timings": timings, "expert_h2d_s_median_sum": expert_h2d_s,
        "expert_h2d_gbps": gbps,
        "resident_bytes_by_keep": resident,
        "feasibility": feas,
        "worst_case_bytes_per_token_all_miss": wc_bytes,
        "worst_case_time_lower_bound_s": time_lower_bound_seconds(wc_bytes, gbps),
        "script_sha12": self_sha12(),
    }
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "probe_h4_transfer.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print("可行性：全模型放得下 GPU=%s ｜ 常驻集 %s"
          % (feas["full_model_fits_gpu"], feas["resident_set_fits_gpu"]))
    print("每 token 全部未命中搬运字节上界：%d B（按实测 %.2f GB/s 推算时间下界 %.4fs，非实测）"
          % (wc_bytes, gbps, result["worst_case_time_lower_bound_s"]))
    print("落盘：%s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
