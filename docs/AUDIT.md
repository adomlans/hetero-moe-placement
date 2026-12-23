# 阶段 A 只读审计记录（AUDIT）

审计日期：2026-12-23（阶段 B 开工前快照）。本文件只记录审计时查到的事实
与处置，不新增结论；阶段 B 的改动以各组提交为准。本文件写就时仓内
不存在 `AUDIT.md`，审计结论原先只在对话中，本件是事后存档。

## 审计方法

只读：`git status`、`find` / `rg` 查目录与 import、读 `LICENSE` 与
`README.md`。审计期间未改动任何文件。

## 目录与入口（审计时快照）

- 受控文件数审计时现算为 187（判据：`git ls-files | wc -l`）；阶段 B
  之后已增，现状一律现算，不抄本件数字。
- `results/` 审计时为 100 件，其中 `.txt` 现算 94 件（判据：
  `git -c core.quotePath=false ls-files results | grep -c '\.txt$'`）。
  阶段 B 全程未触碰，复核时仍为同一数。
- 标签：`v0.1.0`、`v0.2.0`、`v0.3.0`。
- 可执行入口：`run_all.sh`（多数档需 GPU 与本地权重缓存）、
  `pricing_gap.py`（标准库 only 合成档）、`tools/run_gates.sh`
  （六道闸门，除 ④ 需 Pillow 外纯标准库）。

## 缺失文件（审计时）与阶段 B 处置

| 缺失项 | 审计时状态 | 阶段 B 处置 |
|---|---|---|
| `requirements.txt` / `pyproject.toml` | 无 | 第 1、2 组补 `requirements.txt`（CPU）与 `requirements-gpu.txt`（GPU 档）；版本后按用户裁决钉为本机 dl_lab 实测值 |
| `tests/` | 无 | 第 2 组补 `tests/`（纯逻辑核，pytest 实测通过） |
| `.github/`（CI 与模板） | 无 | 第 4 组补 `ci.yml` 与 issue/PR 模板 |
| `reproduce.sh` | 无 | 第 1 组补（CPU 合成档 `pricing_gap --only scan`） |
| `Makefile` | 无 | 未补：入口已由 `reproduce.sh` 与 `run_all.sh` 覆盖，未引入 |
| `CONTRIBUTING.md` | 无 | 第 4 组补 `docs/CONTRIBUTING.md`（放 `docs/` 以避开闸门 ⑤ 根目录命名规格） |

## 依赖 import 清单（审计时）

第三方 import：`torch`、`transformers`、`triton`、`safetensors`、`PIL`。
`numpy` 审计时未检出 import；阶段 B 收尾复核：全仓 `import numpy`
命中 0 处，`tensor.numpy()` 是 torch 方法，非直接依赖 ⇒ 该 TODO 已销账。
审计时仓内无任何版本钉死，全部版本结论标「未验证」；阶段 B 第 2 组
按用户裁决钉为本机实测版本，外部机器仍未验证。

## 许可证一致性风险（审计时）

- 根 `LICENSE` = MIT，署名 2020 Varuna Jayasiri（labml 上游）。
- 审计时全仓 `.py` / `.sh` 无 SPDX 头；阶段 B 起新增文件加头，存量
  批量补头按用户裁决暂缓。
- `upstream/llama-cpp-moe-offload/` 审计时许可归属未确认；阶段 B
  收尾复核：该目录只有本项目自写脚本、不含 llama.cpp 源码，已补
  目录说明与 SPDX 头，归属风险解除。

## 只读文件（审计结论，阶段 B 全程遵守）

- `results/` 全部归档件。
- `OPTLOG.md`（逐刀日志正本）、`writeups/`、`CHANGELOG.md`、
  `RESUME_onepage*`。
- `README.md` / `README.en.md` 的负结果、口径边界与「未考核」表述。
- `tools/` 闸门脚本（改判据等于改判决）。

## 最小可复现路径（审计建议）

`pricing_gap.py --only scan`：标准库 only、零权重、零 GPU、读数与
机器无关。阶段 B 第 1 组据此建成 `reproduce.sh`；GPU / 真权重档
不在最小路径内，硬约束见 `README.md` 复现一节。

## 审计时其他记录

- 审计时 `pytest` 未安装；阶段 B 第 2 组由用户裁决直接安装后使用。
- 逐刀日志在 `OPTLOG.md`，不在 `README.md`；阶段 B 第 3 组据此以
  `docs/RESEARCH_LOG.md` 做索引，不复制全文。
