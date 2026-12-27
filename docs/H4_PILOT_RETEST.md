<!-- SPDX-License-Identifier: MIT -->

# H4 pilot 修复后重测（pilot-only · 非判据数据 · 不下结论）

> **pilot-only，非判据数据**：本文件只记录存储修复后的隔离验证与
> keep=16 重测，用于定正式实验的重复次数 n 与资源估算；不进正式
> 判据、不写 `docs/CLAIMS.md`、不比较三策略优劣。
>
> 目的：验证「常驻路径确实比未命中路径快」这一方向，排除首轮
> pilot（`docs/H4_PILOT_RESULT.md` §3）延迟排序与未命中率排序相反
> 的实现伪影嫌疑；随后以修复版脚本重测 keep=16 的 σ/CV 与双峰诊断。
> 适用范围：layer 0 单专家隔离验证；seg0/W256、keep=16、三策略、
> 每臂 5 个独立进程。
> 不做什么：不冻结协议；不跑正式实验；不据重测排序写任何主张；
> 不用重测数据定阈值方向。

修复 commit：`83c6b4d`（常驻专家改为逐专家连续张量 + 每跑记录
GPU 时钟/温度/功耗）。隔离验证脚本：`scripts/pilot_h4_isolation.py`；
原始件仓外 `~/.local/share/gv_k/protocol/h4_pilot/`，不进仓库。

## 1. 隔离验证：单层单专家，常驻 vs 未命中

取 layer 0、expert 0（keep=16 堆叠对照取前 16 个专家，expert 0 在
位置 0），固定种子 `20261227` 的随机 hidden（batch=8，bf16），
三条路径交错计时（30 轮，每轮轮换起始顺序，warmup 5 遍不计，
逐次 `cuda.synchronize()` 计时）。原始件：
`isolation_layer0_exp0.json`（script_sha12 `60e7ff149a1a`）。

| 路径 | 定义 | 中位 s | 比常驻 |
|---|---|---|---|
| resident | 逐专家连续 GPU 张量 | 0.00009794 | 1.000 |
| stacked | 3D 堆叠张量下标取视图（修复前口径） | 0.00010585 | 1.081 |
| miss | CPU 母本 `copy_` 入 scratch 后计算 | 0.00222764 | 22.746 |

- 三路径输出逐位一致（同权重、同 hidden）：`True`。
- 权重形状：gate `(2048, 2048)`、down `(2048, 1024)`；`resident`
  与 `stacked[pos]` 均报告 `is_contiguous=True`。
- GPU 快照：起止均为 sm 1777 MHz、显存 7301 MHz、36°C、节流
  `0x0000000000000000`。

**判读（只描述）**：常驻路径确实比未命中路径快约 22.7 倍，方向
与「未命中率越低越快」一致，隔离验证通过。但首轮假说「堆叠下标
取非连续视图触发内部连续化拷贝」**不成立**：堆叠视图实测连续，
只慢 8.1%，不足以单独解释首轮 pilot 延迟排序与未命中率排序的
反转；该反转的成因仍未查明（运行顺序/热漂移未排除）。因此修复
的价值是把常驻路径改为逐专家连续张量并消除 8.1% 的堆叠开销，
而非已证实的伪影根除；keep=16 重测（§2）须以时钟/温度记录
复核排序是否回归与未命中率一致。

## 2. keep=16 重测（修复版脚本）

待执行：三策略 × keep=16 × 5 个独立进程，seg0/W256，修复版
`scripts/pilot_h4_hetero.py`（commit `83c6b4d`），按 rep 主循环
交错策略顺序（`r=0..4` 内 u/heat/idx），每跑记录
`gpu_clocks_start`/`gpu_clocks_end`。结果（修复前后排序对比、
重测 σ/CV、双峰诊断、`n_power_after_fix` 现算）见重测 commit
追加于此。

## 证据来源

- 隔离验证原始件：`~/.local/share/gv_k/protocol/h4_pilot/isolation_layer0_exp0.json`。
- 首轮 pilot 对照：`docs/H4_PILOT_RESULT.md` §1/§3（commit `24bd939`）。
- 修复：commit `83c6b4d`；脚本 `scripts/pilot_h4_hetero.py`。

## 未决 TODO

- [ ] keep=16 重测 15 个单跑并追加 §2（时钟/温度、双峰诊断、`n_power_after_fix`）。
- [ ] 首轮排序反转成因未查明：若重测排序仍与未命中率不一致，须另行诊断，不猜测。

## 需导师确认项

- [ ] 重测完成后：`n = max(5, n_power_after_fix)` 的最终值与是否冻结 H4 协议。
