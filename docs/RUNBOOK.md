# 真 MoE 验证：你只需跑的命令

这是给执行人（adomlans）的大白话手册。协议见 `docs/PROTOCOL.md`，
判据一律以协议为准；本手册只讲顺序和命令，不写结论。

## 你要做的只有三步

每步跑完，把**全部输出**贴回给协作模型检查，不要改任何文件。
输出默认落仓外 `~/.local/share/gv_k/protocol/run1/`，不进仓库。

## 第一步：标定（约 2.5 小时，可断点续跑）

先确认机器安静：

```bash
uptime
```

最前面的数字小于 0.8 后，粘贴：

```bash
/home/adomlans/miniconda3/envs/dl_lab/bin/python \
  scripts/run_protocol.py calibrate --resume
```

中途断了就再跑一次同一条命令（`--resume` 会跳过已完成的格）。

## 第二步：分层 KL 与判据（约数分钟）

```bash
/home/adomlans/miniconda3/envs/dl_lab/bin/python \
  scripts/run_protocol.py layerkl \
  --calibration ~/.local/share/gv_k/protocol/run1/calibration_w256.jsonl
```

跑完会写 `adjudication.json` 并打印出口（支持 / 否证 / 判据未触发
/ 挂账），把全文贴回来。

## 第三步：延迟腿（约 1 小时，每策略 4 个独立进程）

```bash
bash scripts/run_protocol_latency.sh
```

它自动做：每策略 1 个预热进程（不计入）+ 3 个 seed 进程，
最后汇总中位。把全文贴回来。

## 注意事项

- 三步都用上面写死的 python 路径，不要用 `python` 或 `python3`。
- 任何一步报错就停下，把报错全文贴回来，不要反复重跑。
- 延迟腿测的是 CPU 上的扰动档模型耗时，不含真实搬运；结果
  只做描述，不进判据（协议第 4、6 节）。
- 不要手动编辑 `~/.local/share/gv_k/protocol/run1/` 里的输出文件。
