# SPDX-License-Identifier: MIT
"""扰动前向不可复现诊断（不进任何判据记录 · 只查根因）。

H1 两次正式跑 48 格中 3 格 KL 不同（见 docs/H1_RESULT.md §4）。本脚本
在一个进程内对单个冻结格（默认 u 臂 l=5，keep 取自 run1 layerkl
落盘件）重复「扰动 → 前向 → 恢复」若干次，回答三问：

1. 同一扰动状态下两次前向的 logits 是否逐位相同（前向本身是否确定）；
2. 每次扰动后恢复的权重是否与扰动前逐位相同（恢复是否有残留）；
3. 同一格重复若干次的 KL 是否全等（若前两问都过而 KL 仍变 ⇒
   扰动/量化环节或线程 GEMM 的问题）。

用法（用户自跑；threads=12 与 threads=1 各跑一次对比）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/diag_repro.py \
        --strategy u --layer 5 --reps 8 --threads 12
"""
import argparse
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_protocol as rp  # noqa: E402
import run_h1  # noqa: E402


def layer_snapshot(named, emap, layer):
    """该层全部专家参数的逐位快照：{参数名: [每专家行 clone]}。"""
    return {n: [named[n].data[e].clone() for e in range(named[n].data.shape[0])]
            for n, _r in emap[layer]}


def snapshot_ok(named, emap, layer, snap):
    for n, _r in emap[layer]:
        for e in range(named[n].data.shape[0]):
            if not torch_equal(named[n].data[e], snap[n][e]):
                return False
    return True


def torch_equal(a, b):
    import torch
    return bool(torch.equal(a, b))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=os.path.expanduser("~/models/olmoe-hf-instruct"))
    ap.add_argument("--trace", default=os.path.expanduser("~/models/trace"))
    ap.add_argument("--layerkl", default=run_h1.DEFAULT_LAYERKL)
    ap.add_argument("--strategy", default="u", choices=["u", "heat"])
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--seq", default="",
                    help="顺序模式：逗号分隔 strategy:layer（如 u:0,u:1,u:5），"
                         "每格扰动一次并打印 KL；不启用时跑单格重复模式")
    a = ap.parse_args()
    import torch
    import transformers
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    print("host=%s now=%s torch=%s threads=%d strategy=%s layer=%d reps=%d"
          % (rp.sh("hostname"), time.strftime("%Y-%m-%d %H:%M:%S"),
             torch.__version__, a.threads, a.strategy, a.layer, a.reps))
    tok, model, named, emap, L, E, KK = rp.load_model(a, torch, transformers)
    ids, rc = run_h1.load_seg1(a, tok)
    if rc:
        return rc
    x = torch.tensor([ids], dtype=torch.long)
    got, rc, _ = rp.baseline_twice(model, x, torch, L, E, KK, want_router=False)
    if rc:
        return rc
    lg0, _cnt, _tb = got
    try:
        arms = run_h1.build_arms(rp.jsonl_read(a.layerkl), L, E)
    except ValueError as exc:
        sys.stderr.write("🚨keep 集组装失败：%s ⇒ rc=6\n" % exc); return 6
    keep_ids = arms[a.strategy][a.layer]
    non_keep = [e for e in range(E) if e not in keep_ids]
    print("格：strategy=%s l=%d keep=%s（前 6）扰动 %d 个专家"
          % (a.strategy, a.layer, keep_ids[:6], len(non_keep)))
    if a.seq:
        cells = []
        for tok_s in a.seq.split(","):
            st, ls = tok_s.split(":")
            cells.append((st, int(ls)))
        # 哨兵快照：每层 gate_up/down 的专家 0、1 行（廉价的跨层污染探针）
        sentinel = {}
        for l in range(L):
            for n, _r in emap[l]:
                sentinel[(n, 0)] = named[n].data[0].clone()
                sentinel[(n, 1)] = named[n].data[1].clone()
        for si, (st, l) in enumerate(cells):
            keep_ids = arms[st][l]
            non_keep = [e for e in range(E) if e not in keep_ids]
            keep = []
            rp.perturb_experts(named, emap, l, non_keep, keep)
            kl = rp.kl_mean(lg0, rp.fwd_logits(model, x, torch), torch)
            rp.restore_in(named, keep)
            sent_ok = all(torch_equal(named[n].data[e], v)
                          for (n, e), v in sentinel.items())
            print("  seq %d %s l=%d KL=%.9e 哨兵逐位相同=%s"
                  % (si, st, l, kl, sent_ok))
        print("顺序模式结束（不进判据记录）")
        return 0
    snap = layer_snapshot(named, emap, a.layer)
    print("扰动前快照：恢复校验基准已存（层 %d）" % a.layer)
    kls = []
    for i in range(a.reps):
        keep = []
        rp.perturb_experts(named, emap, a.layer, non_keep, keep)
        lgq1 = rp.fwd_logits(model, x, torch)
        lgq2 = rp.fwd_logits(model, x, torch)  # 同状态第二次前向
        same_state = torch_equal(lgq1, lgq2)
        kl = rp.kl_mean(lg0, lgq1, torch)
        rp.restore_in(named, keep)
        restored = snapshot_ok(named, emap, a.layer, snap)
        kls.append(kl)
        print("  rep %d: KL=%.9e 同状态两次前向逐位相同=%s 恢复后逐位相同=%s"
              % (i, kl, same_state, restored))
    print("KL 全等=%s（%d 次）" % (len(set(kls)) == 1, a.reps))
    if len(set(kls)) > 1:
        print("KL 取值：%s" % ["%.9e" % v for v in kls])
    print("诊断结束（不进判据记录）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
