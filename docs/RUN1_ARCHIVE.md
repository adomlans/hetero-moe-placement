<!-- SPDX-License-Identifier: MIT -->

# run1 原始件 manifest（P1–P6 首轮正式跑批）

本文件只登记仓外原始件的清单与校验和，**原始件本身不进仓库**。
汇总读数与判据出口见 `docs/PROTOCOL.md` §8（commit `d530b81`）；
本文件不新增任何数字口径，表中大小与 sha256 由脚本从
`~/.local/share/gv_k/protocol/run1/` 现场现算（2026-12-25 核对）。

## 文件清单（17 件）

| 文件 | 大小 (B) | 修改时间 | sha256 |
|---|---|---|---|
| `adjudication.json` | 788 | 2026-12-25 08:10 | `5d50626f8b7b8404859b8db2c0b77e5aeb72f65db004c3926999dda61a785860` |
| `calibration_w256.jsonl` | 57830 | 2026-12-25 00:18 | `bbb6849b962cdc7231b807753fa4a38aed0cb23ae6e3760de7c486419ccd41c5` |
| `checks_calibration_w256.json` | 329 | 2026-12-25 00:18 | `29befd98b57855b115c79b62d7f55e42d1762ed023db3ba25a599b8357b2f75a` |
| `latency_heat_seed1.json` | 448 | 2026-12-25 12:23 | `a58a71da05d6a64fa15289caa2d0fb47f8eb447040d11dbddeff8f2ac2241912` |
| `latency_heat_seed2.json` | 449 | 2026-12-25 12:24 | `bcf841839d8d0b6caee35bd8f71bf1dccf523c1f14e3af48d36a69cfac58b9a1` |
| `latency_heat_seed3.json` | 448 | 2026-12-25 12:25 | `8cec557a0ca24e3b102a57d7b5d7a42b0bcb623553470990dd041dd886ff7690` |
| `latency_heat_warmup.json` | 446 | 2026-12-25 12:23 | `a13626891bc383b55760396f72f7d091faaf2db50e011315ba8d925714eee54d` |
| `latency_idx_seed1.json` | 447 | 2026-12-25 12:26 | `a41b3d06c50d151c53cef39e58fc7235a4010dcd1523352dda6d8a80b0918185` |
| `latency_idx_seed2.json` | 445 | 2026-12-25 12:27 | `297b9b01fc5beb11e113a1ad0dd01e355cdd446217dbcc7d9ebd7c514f210e36` |
| `latency_idx_seed3.json` | 448 | 2026-12-25 12:28 | `9298c736e7a1360561e291c66e4f456d419add2057053a935eb12879086ced54` |
| `latency_idx_warmup.json` | 446 | 2026-12-25 12:26 | `8cc804ddb7fc01946903e1f647d949abed1dc88c92d38fc72bef9892e9066b3f` |
| `latency_summary.json` | 632 | 2026-12-25 12:28 | `e93d7222d83ed1bee304882f29afbdf0ecd473814228cb6c6a266cdffb8ec808` |
| `latency_u_seed1.json` | 442 | 2026-12-25 12:20 | `127a8f3beae61d58e5ee2eb0c357ef6e76d3fa3f1841f5dd5858263e12ca4ab0` |
| `latency_u_seed2.json` | 445 | 2026-12-25 12:21 | `a850e306723c62a0c7822078b08e7f99aea3c6ddc92e1ac303f55cae57a4e302` |
| `latency_u_seed3.json` | 444 | 2026-12-25 12:22 | `dd932a043cf9ae495cf48e87c4f23112662b5a3162ee00cd4c681615cdd913a5` |
| `latency_u_warmup.json` | 442 | 2026-12-25 12:19 | `75cd43e9c0467f37769027a900cb9b9d65f24624b941a6cb6c597806cbf756aa` |
| `layerkl_w256.jsonl` | 6447 | 2026-12-25 08:10 | `52ba1b79798265c173b483db6fea4ccc564d3886704d42627498381a1342dd13` |

## 生成命令（用户自跑）

```bash
# 标定：2026-12-24 21:50 起，148.0 min，1024 格
/home/adomlans/miniconda3/envs/dl_lab/bin/python \
  scripts/run_protocol.py calibrate --resume
# 分层 KL + 判据：2026-12-25 08:02 起，48 次前向
/home/adomlans/miniconda3/envs/dl_lab/bin/python scripts/run_protocol.py layerkl \
  --calibration ~/.local/share/gv_k/protocol/run1/calibration_w256.jsonl
# 延迟腿：2026-12-25 12:19 起，每策略预热 1 + seed 1/2/3 独立进程
bash scripts/run_protocol_latency.sh
```

脚本：`scripts/run_protocol.py`，全部原始件内 `script_sha12`
均为 `f42b5f3fc50d`（与 `2ffc7ab` 版脚本 sha256 前 12 位一致，
现 HEAD `c9e9845` 时核对）；延迟驱动 `scripts/run_protocol_latency.sh`。

## 环境

- 主机：`adomlans-System-Product-Name`，用户 `adomlans`；
  i5-10400（6 核）+ RTX 3060（12 GiB）+ DDR4（协议 §5 锁定口径）。
- 软件：torch 2.15.0+cu132、transformers 5.22.1、threads=12、
  attn=eager；Python 解释器 `/home/adomlans/miniconda3/envs/dl_lab/bin/python`。
- 模型：`allenai/OLMoE-1B-7B-0924-Instruct`，revision
  `7f1c97f440f06ce36705e4f2b843edb5925f4498`，bf16，
  L=16、E=64、top_k=8，参数量 6.919 B。
- 输入：seg0 前 256 个 token，tok_sha `82e5898f1a2c`（W256 档）。
- 延迟腿为纯 CPU 扰动档：`cuda_memory_allocated` 与
  `cuda_max_memory_allocated` 均为 0 B；稳态峰值 RSS 见
  `latency_summary.json`（u 26,756,516 KB、heat 26,757,188 KB、
  idx 26,756,724 KB）。标定载入峰值 RSS 26,488,020 KB。
- 校验：标定 `checks_calibration_w256.json` 记 n_rows=1024、
  g1_bitwise=true、g1_kl=0.0、g3_bitwise=true、
  zero_hit_u_nonzero=0（命中=0 的格 35 个）；分层 KL 件
  `_meta` 记 phi=0.25、keep=16。注意：`checks_*` 与延迟件内的
  `loadavg_start`/`loadavg_end` 为收尾时现取（两值相同），开跑
  前置 loadavg 见用户自跑贴回（标定 0.69、分层 KL 0.18，均 < 0.8）。
