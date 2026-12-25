<!-- SPDX-License-Identifier: MIT -->

# H2 预注册：窗口与语料敏感性（seg1 重新标定 + 分层 KL · 冻结）

状态：**已冻结（2026-12-25）**。本文件在任何正式跑之前写定；
正式跑由本人自跑并贴全文，原始件落仓外
`~/.local/share/gv_k/protocol/h2/`，不进仓库。本轮只诊断，
不写新主张。

## 1. 假设（来自 `docs/POSTMORTEM_RUN1.md` §5）

run1 的全部读数只来自 seg0 前 256 个 token（中文散文）。
换一段语料（seg1 英文散文）后，`u_e` 与热度序的均值差方向
是否稳定？

## 2. 冻结口径

- 模型、扰动、双测守卫与 run1 / H3 完全相同：OLMoE-1B-7B-0924-Instruct
  （revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`），bf16，
  int8 per-row 对称 qdq；每格两次独立扰动 KL 逐位一致才落盘
  （不一致重试最多 3 次，仍不一致 `rc=9` 停）；开跑
  `loadavg < 0.8`，基线复跑逐位相同且复跑 KL=0。
- 输入：seg1（`seg1_en_prose.txt`，英文散文，全段 1750 个 token）
  前 256 个 token，`tok_sha=159884e866e8`（与 H1 同一窗口校验值，
  现算不符即停）。
- **标定在 seg1 上重新做**：1024 格全扫，`hit` 按 seg1 基线路由
  现算，`u` 按 seg1 扰动 KL 现算。注意与 H1 的区别：H1 的 keep
  集来自 seg0 标定（只换评价窗口），H2 的 `u` 序与热度序都由
  seg1 自己的标定导出。
- 分层 KL：keep=16（`phi=0.25`，与 run1 同预算点以便对照），
  三策略（`u` / `heat` / `idx`）同输入、每层单独扰动非常驻专家。
- 标定支持 `--resume` 续跑；`--max-units` / `--layers` 冒烟档
  只验通路、不做判据。标定末尾做 G3 恢复校验与命中=0 的格
  `u` 须为 0 检查（同 run1）。

## 3. 判据（诊断性 · 无门槛）

本轮**不设支持 / 否证门槛**，不复用 run1 §6 的 5% / 12 层标准
（那是 seg0 / `phi=0.25` 的冻结标准，搬到 seg1 即事后选标准）。
只报告：三策略 16 层均值、`heat` 相对 `u` 的方向、两两严格更低
层数，并与 seg0 方向对照：seg0 上热度序均值低于 `u_e` 序均值，
seg1 上同向记「方向与 seg0 一致」，反向或不可分记「不一致」。
出口措辞只允许写「H2 诊断：方向与 seg0 一致 / 不一致
（诊断性）」；**不得**据此写「已否证」或「已支持」。

## 4. 交付物

- 脚本：`scripts/run_h2.py`（`calibrate` / `layerkl` 两阶段）。
- 仓外落盘：`calibration_seg1_w256.jsonl`、
  `checks_calibration_seg1_w256.json`、`layerkl_h2_seg1_w256.jsonl`、
  `adjudication_h2.json`。
- 结果回填：`docs/H2_RESULT.md`（待正式跑后写，数字现算自仓外件）。
