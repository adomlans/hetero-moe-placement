# 参与贡献（CONTRIBUTING）

## 硬约束（先读）

- 不修改、不删除 `results/` 下任何归档件，不改写 `OPTLOG.md` 的历史读数，
  不删除或弱化 `README.md` / `writeups/` 里的负结果、口径边界与「未考核」表述。
- 不编造实验结果、性能数字或版本验证结论；无法验证的内容标
  `TODO: 人工确认` 或「未在本机验证」。
- 不声称测试或 CI 通过，除非实际运行并贴出输出。
- 文档与提交信息用简体中文；「刀」编号研究日志只搬移与索引，不改写。

## 提交前自检

```bash
bash tools/run_gates.sh 1 2 3 5   # 贴总退出码；④⑥ 未跑请明说，不构成六道全绿声明
python -m pytest -q
bash reproduce.sh                  # 仅 CPU 合成档；GPU 档未在本脚本复现
```

## SPDX 头

新增的 `.py` / `.sh` 文件第一行加：

```text
# SPDX-License-Identifier: MIT
```

`.yml` 用同款注释头，`.md` 模板可用 HTML 注释头。许可证与根 `LICENSE`
（MIT）保持一致；不确定归属时停下问，不要猜。

现状登记（阶段 A 审计结论）：既有代码文件大多还没有 SPDX 头；本组只给
新增文件加头，不做存量批量补头——存量补头会动到大量历史文件，待单独裁决。

检查方法（只报不判）：

```bash
grep -rL 'SPDX-License-Identifier' --include='*.py' --include='*.sh' .
```

## CI

`.github/workflows/ci.yml` 只跑 CPU 部分：安装 `requirements.txt`、
`pytest`、`bash reproduce.sh`。GPU / 真权重档不在 CI 内。
该工作流只在本机静态写就，**未在 GitHub Actions 上实跑验证**；首次运行
结果以 Actions 页面为准，不要把它读成已通过。

## 依赖

- CPU 复现与测试：`requirements.txt`（版本为本机实际使用版本）。
- GPU / 真权重档：`requirements-gpu.txt`，外部机器未验证，装前人工确认
  CUDA 与权重口径。
