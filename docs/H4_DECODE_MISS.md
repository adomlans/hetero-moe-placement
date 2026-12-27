<!-- SPDX-License-Identifier: MIT -->

# H4 pilot：decode 阶段未命中计数（pilot-only · 非判据数据 · 不下结论）

> **pilot-only，非判据数据**：本文件只记录 decode 阶段未命中率
> 与延迟的同进程对照，用于解释 `docs/H4_PILOT_RETEST.md` §2 的
> 排序反转；不进正式判据、不写 `docs/CLAIMS.md`、不比较三策略
> 优劣。
>
> 目的：补上首轮与重测 pilot 的测量缺口——原脚本只在 prefill
> 统计未命中率，decode 阶段未统计；验证「prefill 未命中率排序
> 与 decode 延迟排序相反」是否源于 prefill（W256 语料）与
> decode（BOS 贪心生成）的路由分布不同。
> 适用范围：seg0/W256、keep=16、三策略、每臂 5 个独立进程，
> 计时 decode 段单独清零计数（脚本 commit `91f42d8`）。
> 不做什么：不冻结协议；不跑正式实验；不据本批排序写任何主张；
> 不用本批数据定阈值方向。

原始件仓外 `~/.local/share/gv_k/protocol/h4_pilot/decode_miss/`
（15 个单跑 JSON），不进仓库；下表由原始件现算。

## 1. decode 未命中率 vs prefill 未命中率 vs decode 延迟

decode 未命中率跨 5 个 rep **完全一致**（CV 0.00%：同种子贪心
生成、路由序列确定）；prefill 未命中率与首轮/重测同口径。
decode 搬运时长为计时 decode 段内 `copy_` + 同步累计。

| 策略 | prefill 未命中率中位 | decode 未命中率中位 | decode 中位 s/token | CV | decode 搬运时长中位 s |
|---|---|---|---|---|---|
| u | 0.4930 | 0.8226 | 0.3443 | 3.26% | 34.17 |
| heat | 0.3455 | 0.8690 | 0.3580 | 3.61% | 36.03 |
| idx | 0.7395 | 0.7583 | 0.3154 | 3.59% | 31.25 |

逐 rep decode 未命中率：u 全 0.8226、heat 全 0.8690、
idx 全 0.7583（各 5/5 一致）。逐 rep decode 中位 s/token：
u 0.3430, 0.3392, 0.3452, 0.3443, 0.3678；heat 0.3580, 0.3572,
0.3572, 0.3795, 0.3835；idx 0.3139, 0.3126, 0.3154, 0.3352, 0.3348。

## 2. 排序对照与反转归因

- **prefill 未命中率排序**：heat（0.3455）< u（0.4930）< idx
  （0.7395）。
- **decode 未命中率排序**：idx（0.7583）< u（0.8226）< heat
  （0.8690）——与 prefill **恰好相反**。
- **decode 延迟排序**：idx（0.3154）< u（0.3443）< heat
  （0.3580）——与 **decode 未命中率排序完全一致**，与 decode
  搬运时长排序（idx 31.25 < u 34.17 < heat 36.03 s）也一致。
- 三策略 decode 未命中率均高于各自 prefill 未命中率
  （u +0.3296、heat +0.5235、idx +0.0188）。

**归因（已由本批数据支持的描述，非主张）**：排序反转的成因
是 prefill 与 decode 的路由分布不同——prefill 未命中率不能
外推到 decode。decode 阶段未命中率排序与延迟排序一致，
「常驻路径快于未命中路径」的隔离验证方向（commit `5eb1e9f`，
22.7 倍）在端到端 decode 中得到同向印证；堆叠视图假说
（§1 of `H4_PILOT_RETEST.md`）与「搬运成本结构」假说不再
需要：decode 未命中计数本身已解释反转。decode 未命中率
是描述性伴随指标，不进入判据（导师裁决 (a)）。

## 3. σ 与 n 的复核输入（不锁死）

本批 σ（5 个逐 rep 中位数的标准差）对应的均值型近似
`n ≈ 2(1.96+0.84)²·σ²/Δ²`（Δ = 5% × 中位）：u n_power 6.82、
heat 8.58、idx 8.45。对比重测批（`H4_PILOT_RETEST.md` §2：
CV 0.40–1.19%，n_power 均 <1）：**两批 σ 不一致**——本批
rep3/rep4 三策略同步偏慢（环境漂移特征），decode 未命中率
不受影响（仍确定）。故 `n = max(5, n_power)` 在本批口径下
给出 9/臂、在重测批口径下给出 5/臂；n 的最终值须由导师
在两批 σ 差异复核后确认，本文件不锁死 5/臂。

## 证据来源

- 本批原始件：`~/.local/share/gv_k/protocol/h4_pilot/decode_miss/`
  （15 个单跑 JSON，脚本 commit `91f42d8`）。
- 重测对照：`docs/H4_PILOT_RETEST.md` §2（commit `99695b8`）。
- 隔离验证：`docs/H4_PILOT_RETEST.md` §1（commit `5eb1e9f`）。

## 未决 TODO

- [ ] n 最终值：两批 σ 差异（CV ~1% vs ~3.5%）复核后由导师确认；草案 §6 已标注「5/臂为下限已定、最终待复核」。
- [ ] 冻结前置清单（导师裁决 (b)）：decode 未命中已补并解释反转；其余三项（n 最终值、草案无 TODO 残留、待复核项关闭）未闭环前不冻结。

## 需导师确认项

- [ ] n 最终值（5/臂下限 vs 本批现算 9/臂）与是否冻结 H4 协议。
