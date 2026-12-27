<!-- SPDX-License-Identifier: MIT -->

# 投稿准备清单（arXiv / workshop）

> 目的：把 H4 否证证据包整理成可投稿的产出清单，避免投稿时临时拼凑；本文件不编造任何截止日期，凡未核实项一律标 TODO。
> 适用范围：`docs/RESEARCH_REPORT_H4.md`（中文底稿）与 `writeups/paper_short.md` / `paper_short_en.md`（§4.8 已含 run1/H4 双主结果）；artifact 为本仓库 `main` 分支（冻结协议 `ad2ca16`、正式跑脚本 `scripts/run_h4_latency.py`、结果 `docs/H4_LATENCY_RESULT.md`）。
> 不做什么：不代替投稿、不保证录用；不把下标序胜出写成正面主张；不为赶 deadline 追加实验或放宽任何判据。

## 1. 底稿状态

- 中文研究报告：`docs/RESEARCH_REPORT_H4.md`（已落盘，闸门全绿）。
- 英文版研究报告：`docs/RESEARCH_REPORT_H4_en.md`（已落盘，1:1 对译中文正本，闸门 ②③ 过）。
- 英文小论文：`writeups/paper_short_en.md` §4.8 已含 run1/H1/H2/H3 + H4 双主结果，与中文正本 `writeups/paper_short.md` 逐字对译；§9/§9.1 冻结快照未动。
- 状态索引：`docs/CLAIMS.md`（run1 判据未触发（PROTOCOL §6）；端到端已否证（H4 预注册））。

## 2. 投稿前待办（全部 TODO，须人工确认）

- [ ] TODO：选定目标（arXiv 先行 / 具体 workshop / 二者并行），到**官网**核实截止日期、页数限制、匿名要求、格式模板——本文件不预填任何日期。
- [x] 英文版研究报告：已落盘 `docs/RESEARCH_REPORT_H4_en.md`，数字逐字照抄中文正本，闸门 ②溯源与 ③对齐已过。
- [ ] TODO：标题与摘要定稿：核心句为「在 OLMoE-1B-7B / RTX 3060 / 静态常驻口径下，按 `u_e` 排常驻集在端到端延迟上被下标序否证；KL 代理指标上的残余与延迟否证方向一致，构成跨口径负向证据包」。
- [ ] TODO：artifact 链接与复现命令核对：`bash reproduce.sh`（CPU 最小复现）、`python -m pytest`、`bash tools/run_gates.sh` 全量六道；H4 原始件在仓外，投稿时说明原始件路径与 `latency_analysis.json` 为数字来源。
- [ ] TODO：投稿后若被要求补充实验，一律先回导师讨论是否新预注册；本轮数据不得用于定新阈值。

## 3. 投稿叙事红线

- 否证只写在冻结协议 §7 触发的口径内；「判据未触发（PROTOCOL §6）」与「残余情形（事后归类，非协议出口）」不得混用。
- 下标序胜出机制未排除，只写威胁清单条目，不写成新发现。
- H3 keep=32 翻转仍暂缓，不进投稿主张。

## 证据来源

- `docs/RESEARCH_REPORT_H4.md`、`docs/RESEARCH_REPORT_H4_en.md`（commit `be742e4`）、`docs/H4_LATENCY_RESULT.md`（commit `159f983`）、`docs/CLAIMS.md`（commit `af23eb1`）、`writeups/paper_short_en.md` §4.8（commit `fa401d5`）。

## 未决 TODO

- 上述 §2 剩余待办（英文版研究报告已完成）；其中截止日期、页数、匿名要求须到目标官网现查。

## 需导师确认项

- 投稿目标的优先级；是否先 arXiv + artifact 先行。
