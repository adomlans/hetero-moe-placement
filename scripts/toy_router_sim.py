# SPDX-License-Identifier: MIT
"""toy router 模拟：CPU-only、纯标准库，不读权重、不跑真模型。

用途：给三种人造 router 分布（集中 / 均匀 / 长尾）各算一组
``u_e`` 序、热度序、下标序在同一常驻预算下的 KL 代理指标，
供人工直观对照三种排序口径的差别。

口径（与 ``src/hetero_moe/pricing.py`` 一致，只做代理复现）：
``u_e = 命中_e × kappa_e``；常驻预算固定 ``resident`` 个专家，
KL 代理 = 未常驻（CPU 腿）专家的 ``u_e`` 之和。

边界（写死在代码里，不许越界读）：
- 命中分布与 ``kappa_e`` 全部由种子生成的合成数，不是真 router
  的读数；本脚本不输出任何结论，跑出的数字由人工另行记录。
- 代理指标不是 KL 本身：没有模型、没有 logits、没有 int8 误差
  实测；换种子、换分布、换预算，数字都会变。
- 均匀分布下热度序与下标序的差别只来自平局打破顺序，属构造
  产物，不得读成任何排序优劣。

运行示例::

    python3 scripts/toy_router_sim.py
    python3 scripts/toy_router_sim.py --experts 8 --resident 3 --seeds 3 --seed-base 1
"""

import argparse
import math
import random


def make_hits(kind, n, rng):
    """生成归一化命中分布；专家下标先洗牌，使下标序 ≠ 热度序。"""
    if kind == "concentrated":
        raw = [math.exp(-i / 1.2) for i in range(n)]
    elif kind == "uniform":
        raw = [1.0] * n
    elif kind == "longtail":
        raw = [1.0 / (i + 1) for i in range(n)]
    else:  # pragma: no cover - argparse choices 已限定
        raise ValueError(kind)
    rng.shuffle(raw)
    total = sum(raw)
    return [r / total for r in raw]


def kl_proxy(hits, kappa, order, resident):
    """KL 代理：未常驻专家的 u_e 之和（u_e = 命中 × kappa）。"""
    resident_set = set(order[:resident])
    return sum(h * k for i, (h, k) in enumerate(zip(hits, kappa))
               if i not in resident_set)


def run_one(kind, n, resident, seed):
    rng = random.Random(seed)
    hits = make_hits(kind, n, rng)
    kappa = [rng.uniform(1.0, 8.0) for _ in range(n)]
    u = [h * k for h, k in zip(hits, kappa)]
    orders = {
        "u_e 序": sorted(range(n), key=lambda i: -u[i]),
        "热度序": sorted(range(n), key=lambda i: -hits[i]),
        "下标序": list(range(n)),
    }
    return {name: kl_proxy(hits, kappa, order, resident)
            for name, order in orders.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--resident", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-base", type=int, default=1)
    args = parser.parse_args()
    if not 0 < args.resident < args.experts:
        parser.error("--resident 须满足 0 < resident < experts")
    print(f"toy router 模拟（代理指标，非真 KL）"
          f" experts={args.experts} resident={args.resident}")
    for kind in ("concentrated", "uniform", "longtail"):
        print(f"\n[{kind}]")
        for s in range(args.seeds):
            seed = args.seed_base + s
            res = run_one(kind, args.experts, args.resident, seed)
            cells = "  ".join(f"{name}={value:.6f}"
                              for name, value in res.items())
            print(f"  seed={seed}  {cells}")


if __name__ == "__main__":
    main()
