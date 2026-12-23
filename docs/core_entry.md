# 核心入口（`src/hetero_moe/pricing.py`）

纯逻辑核：单价判据的精确最优、四条启发式序、合成实例与扫描格算法。
由 `pricing_gap.py` 逐字抽取（阶段 B 第 2 组），算法与口径一字未改；
纯标准库，CPU 可测，零 GPU、零权重。仓库暂无打包配置（无 `pyproject.toml`），
导入时用 `PYTHONPATH=src`。

## 入口函数

| 函数 | 作用 |
|---|---|
| `opt_dp_cost(vals, wts, cap)` | 整数背包精确解：容量约束下常驻价值最大化的剩余代价 |
| `opt_brute_cost(vals, wts, cap)` | 暴力穷举，只用于小规模格与 DP 互检 |
| `orders(vals, freq, wts)` | 生成四条启发式序：单价序、价值/尺寸比序、热度序、下标序 |
| `pack_by_order(wts, cap, order)` | 按给定序往 GPU 里塞，装不下就跳过继续 |
| `make_instance(rng, E, rho, kappa_hi)` | 合成实例生成，返回重量、命中率与单价 `u_e` |
| `run_scan(...)` | 扫描格算法（`pricing_gap.py --only scan` 的计算部分） |

## 最小调用示例

```python
from hetero_moe.pricing import opt_dp_cost, opt_brute_cost, pack_by_order, orders

vals = [5.0, 3.0, 4.0]          # 目标值（单价口径）
wts = [100, 100, 100]           # 重量（组合学单位，不是字节）
freq = [0.5, 0.3, 0.2]          # 命中率

print(opt_dp_cost(vals, wts, 200))      # 3.0
print(opt_brute_cost(vals, wts, 200))   # 3.0（与 DP 互检）
for name, order in orders(vals, freq, wts):
    print(name, "->", pack_by_order(wts, 200, order))
```

实测输出（本机 dl_lab 解释器，`PYTHONPATH=src`）：

```text
dp   = 3.0
brute= 3.0
单价序(目标值降序) -> [0, 2]
价值/尺寸比序 -> [0, 2]
热度序(命中率降序) -> [0, 1]
下标序(朴素连续分块) -> [0, 1]
```

## 历史对照脚本说明

- `pricing_gap.py`：薄入口，只保留打印面与押数口径（`run_ladder` /
  `run_real` / `main`），计算部分从 `src/hetero_moe/pricing.py` 导入。
  `bash reproduce.sh` 跑的就是它的 `--only scan` 合成档。
- `bench_*.py` 与 `run_all.sh`：历史判决装置，多数需要 GPU 与本地权重缓存，
  **未做薄调用重构**（风险高，待单独裁决）。它们的口径与硬约束见
  `README.md` 复现一节；运行结果一律进 `results/`，只读不改。
- `tests/test_pricing.py`：只测纯逻辑核，不依赖 GPU。
