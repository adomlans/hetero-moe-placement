# SPDX-License-Identifier: MIT
"""单层实测探针：回填 docs/PROTOCOL.md 第 5 节的运行时间估算。

口径逐字照 D1-③（`~/.local/share/gv_k/k143/route143.py`）：
模型 `~/models/olmoe-hf-instruct`、bf16、attn=eager、seg0 前
256 个 token 的 W256 档；`u_e` 的单格扰动 = 把该专家的融合
参数行切片做 int8 per-row 对称量化再反量化（先 clone 再写回）；
KL = 基线 logits 与扰动 logits 的分布 KL。

本探针只量一格：载入用时、基线前向 ×2、扰动一格的量化 +
前向用时、恢复后复核 KL。由它折算 1024 格标定的耗时，
回填协议粗估（4–6 小时）。探针本身不进判决记录：正式标定
与三策略对照由用户按冻结协议另行跑批。

纪律：tok_sha 与 D1-③ 归档值 `82e5898f1a2c` 不符即停；
恢复后 KL 非零即停。模型自跑只作烟雾验证，不进记录。

运行（由用户自跑并贴全文）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python \
        scripts/probe_protocol_timing.py
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

FUSED_RE = re.compile(
    r"^(?:model\.)?model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
WANT_TOK_SHA = "82e5898f1a2c"


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception:
        return "?"


def loadavg():
    return sh("awk '{print $1\" \"$2\" \"$3}' /proc/loadavg")


def peak_rss_kb():
    with open("/proc/%d/status" % os.getpid(), encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("VmHWM:"):
                return ln.split()[1]
    return "?"


def qdq_int8_per_row(w):
    """int8 对称 per-output-channel 量化再反量化（进 bf16 出 bf16）。"""
    import torch
    wf = w.detach().float()
    scale = wf.abs().amax(dim=1, keepdim=True) / 127.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(wf / scale), -127.0, 127.0)
    return (q * scale).to(w.dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--expert", type=int, default=0)
    ap.add_argument("--win", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(a.threads)
    print("host=%s user=%s now=%s" % (sh("hostname"), os.environ.get("USER"),
                                     time.strftime("%Y-%m-%d %H:%M:%S")))
    print("loadavg 起=%s 内存可用=%s GiB" % (
        loadavg(),
        sh("awk '/^MemAvailable/{printf \"%.1f\", $2/1048576}' /proc/meminfo")))
    print("torch=%s transformers=%s threads=%d attn=eager win=%d"
          % (torch.__version__, transformers.__version__, a.threads, a.win))

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.dir, dtype=torch.bfloat16, attn_implementation="eager",
        low_cpu_mem_usage=True, local_files_only=True)
    model.eval()
    print("载入用时 %.1fs 参数量 %.3f B 峰值 RSS=%s KB"
          % (time.time() - t0, sum(p.numel() for p in model.parameters()) / 1e9,
             peak_rss_kb()))

    segs = json.load(open(os.path.join(a.trace, "segments.json"), encoding="utf-8"))
    seg = [s for s in segs["segments"] if s["idx"] == 0][0]
    ids_all = tok(open(os.path.join(a.trace, seg["file"]), encoding="utf-8").read(),
                  add_special_tokens=False)["input_ids"]
    ids = ids_all[:a.win]
    tok_sha = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()[:12]
    print("seg0 全段 token=%d 本件用前 %d 个 tok_sha=%s" % (len(ids_all), len(ids), tok_sha))
    if tok_sha != WANT_TOK_SHA:
        sys.stderr.write("🚨tok_sha 与 D1-③ 归档值 %s 不符 ⇒ 停\n" % WANT_TOK_SHA)
        return 2
    x = torch.tensor([ids], dtype=torch.long)

    def fwd():
        with torch.no_grad():
            out = model(input_ids=x, use_cache=False)
        return out.logits[0].float().clone()

    def kl(lp, lq):
        P, Q = torch.log_softmax(lp, -1), torch.log_softmax(lq, -1)
        return float((P.exp() * (P - Q)).sum(-1).mean())

    t0 = time.time(); lg0 = fwd(); t_base = time.time() - t0
    t0 = time.time(); lg0b = fwd(); t_base2 = time.time() - t0
    print("基线前向 1 次=%.1fs 复跑=%.1fs 复跑 KL=%.3e 逐位相同=%s"
          % (t_base, t_base2, kl(lg0b, lg0), bool(torch.equal(lg0, lg0b))))

    named = dict(model.named_parameters())
    tgt = []
    for name, p in named.items():
        m = FUSED_RE.match(name)
        if m and int(m.group(1)) == a.layer:
            tgt.append(name)
    if sorted(tgt) != ["model.layers.%d.mlp.experts.down_proj" % a.layer,
                       "model.layers.%d.mlp.experts.gate_up_proj" % a.layer]:
        sys.stderr.write("🚨层 %d 融合参数口径不符：%s ⇒ 停\n" % (a.layer, tgt))
        return 2
    saved = {n: named[n].data[a.expert].clone() for n in tgt}
    t0 = time.time()
    for n in tgt:
        named[n].data[a.expert] = qdq_int8_per_row(named[n].data[a.expert])
    t_q = time.time() - t0
    t0 = time.time(); lgq = fwd(); t_f = time.time() - t0
    print("扰动层 %d 专家 %d：量化=%.2fs 前向=%.1fs KL=%.6e"
          % (a.layer, a.expert, t_q, t_f, kl(lg0, lgq)))
    for n in tgt:
        named[n].data[a.expert] = saved[n]
    lg_r = fwd()
    print("恢复后 KL=%.3e（须为 0）" % kl(lg0, lg_r))
    if kl(lg0, lg_r) != 0.0:
        sys.stderr.write("🚨恢复后 KL 非零 ⇒ 装置问题，停\n")
        return 3

    cell = t_q + t_f
    print("单格标定耗时（量化+前向）=%.1fs ⇒ 1024 格粗折算 %.1f 小时"
          % (cell, cell * 1024 / 3600.0))
    print("loadavg 收=%s 峰值 RSS=%s KB" % (loadavg(), peak_rss_kb()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
