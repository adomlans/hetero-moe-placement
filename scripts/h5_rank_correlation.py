# SPDX-License-Identifier: MIT
"""H5 诊断分析：`u` 排序与命中率排序的相关性是否随层变化。

只读仓外 run1 标定件 `calibration_w256.jsonl`（每行 l/e/hit/u），
不载入模型、不重跑任何阶段。post-mortem H5 的问题是描述性的：
逐层比较「按 `u` 降序」与「按命中率降序」的排序是否系统地
随层深变化，以及 top-16 常驻集重叠度是否随之变化。

口径（分析前定死，不看结果挑指标）：

- 逐层（16 层 × 64 专家）报：Spearman rho（平均秩 Pearson）、
  Kendall tau-b、原始值 Pearson r、top-16 重叠数
  （`u` 降序 vs 命中降序， ties 一律按专家下标 e 升序打破）、
  零命中专家数、命中最大值。
- 深度趋势：跨 16 层把层号 l 与 rho / tau-b / 重叠数各做一次
  Spearman 相关；另报前半（l<8）与后半（l>=8）中位数。
- 敏感性一：把 2 个负 `u`（浮点舍入噪声量级）截为 0 重算 rho，
  报逐层最大变化量。
- 敏感性二：只在命中 > 0 的专家上重算 rho / tau-b 并报深度趋势。
  零命中格的 `u` 全部为精确 0（35/35），深层零命中多会让底部
  并列秩机械地抬高相关性，此敏感性检查区分「真收敛」与
  「并列假象」。
- 不做显著性检验、不设门槛、不下判决：单窗口（W256 / seg0）
  的同一样本描述，相关性与 keep 集同源（in-sample），不外推。

运行（只读数据，确定性复算）：

    /home/adomlans/miniconda3/envs/dl_lab/bin/python \
        scripts/h5_rank_correlation.py \
        [--calibration ~/.local/share/gv_k/protocol/run1/calibration_w256.jsonl] \
        [--out h5_rank_correlation.json]

默认只打印逐层表与趋势摘要；给了 --out 则另写 JSON。
"""

import argparse
import hashlib
import json
from pathlib import Path

KEEP = 16  # phi=0.25 x 64 专家，与协议同预算
DEFAULT_CAL = Path.home() / ".local/share/gv_k/protocol/run1/calibration_w256.jsonl"


def ranks_average(values):
    """平均秩（1 起），ties 取平均秩。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else float("nan")


def spearman(xs, ys):
    return pearson(ranks_average(xs), ranks_average(ys))


def kendall_tau_b(xs, ys):
    """tau-b：ties 在分母里按 tie 对数修正。"""
    n = len(xs)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    denom = ((conc + disc + tx) * (conc + disc + ty)) ** 0.5
    return (conc - disc) / denom if denom > 0 else float("nan")


def top_k(experts, values, k=KEEP):
    """按 values 降序取前 k 个专家，下标 e 升序打破 ties。"""
    return set(sorted(zip(experts, values), key=lambda t: (-t[1], t[0]))[:k][i][0]
               for i in range(k))


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", default=str(DEFAULT_CAL))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    path = Path(args.calibration)
    rows = [json.loads(line) for line in path.read_text().splitlines()
            if line.strip() and "_meta" not in line]
    by_layer = {}
    for r in rows:
        by_layer.setdefault(r["l"], []).append(r)

    per_layer = []
    for l in sorted(by_layer):
        cells = sorted(by_layer[l], key=lambda r: r["e"])
        assert len(cells) == 64, f"layer {l}: {len(cells)} cells, expected 64"
        experts = [c["e"] for c in cells]
        us = [c["u"] for c in cells]
        hits = [c["hit"] for c in cells]
        per_layer.append({
            "l": l,
            "spearman": spearman(us, hits),
            "kendall_tau_b": kendall_tau_b(us, hits),
            "pearson": pearson(us, hits),
            "top16_overlap": len(top_k(experts, us) & top_k(experts, hits)),
            "zero_hit": sum(1 for h in hits if h == 0),
            "hit_max": max(hits),
            "spearman_u_clipped": spearman([max(u, 0.0) for u in us], hits),
            "spearman_hit_positive": spearman(
                [u for u, h in zip(us, hits) if h > 0],
                [h for h in hits if h > 0]),
        })

    layers = [d["l"] for d in per_layer]
    trend = {}
    for key in ("spearman", "kendall_tau_b", "top16_overlap", "spearman_hit_positive"):
        vals = [d[key] for d in per_layer]
        trend[key] = {
            "spearman_with_layer": spearman(layers, vals),
            "median_shallow_l0_7": median(vals[:8]),
            "median_deep_l8_15": median(vals[8:]),
        }
    sens = max(abs(d["spearman"] - d["spearman_u_clipped"]) for d in per_layer)

    print("| 层 | Spearman rho | Kendall tau-b | Pearson r | top-16 重叠 | 零命中 | 命中最大 |")
    print("|---|---|---|---|---|---|---|")
    for d in per_layer:
        print(f"| {d['l']} | {d['spearman']:.4f} | {d['kendall_tau_b']:.4f} | "
              f"{d['pearson']:.4f} | {d['top16_overlap']} | {d['zero_hit']} | {d['hit_max']} |")
    print()
    for key, t in trend.items():
        print(f"{key}: 与层号 Spearman = {t['spearman_with_layer']:.4f}；"
              f"前半中位数 {t['median_shallow_l0_7']:.4f}，后半中位数 {t['median_deep_l8_15']:.4f}")
    print(f"敏感性一：负 u 截为 0 后 Spearman 逐层最大变化 = {sens:.6f}")
    print(f"敏感性二（仅命中 > 0）：与层号 Spearman = "
          f"{trend['spearman_hit_positive']['spearman_with_layer']:.4f}")

    if args.out:
        payload = {
            "source": str(path),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "script": "scripts/h5_rank_correlation.py",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "keep": KEEP,
            "per_layer": per_layer,
            "trend": trend,
            "sensitivity_max_abs_spearman_change": sens,
        }
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
        print(f"已写 {args.out}")


if __name__ == "__main__":
    main()
