# upstream/llama-cpp-moe-offload

本目录的脚本均为本项目自写的测量脚本，**不含 llama.cpp 源码**。
被测的 llama.cpp 二进制在仓外自行编译，运行时通过 `BIN=` 传入；
权重文件同样在仓外，通过 `GG=` 传入。

- `bench_moe_offload.sh`：外部基线计时（`--n-cpu-moe` 逐档测 pp / tg）。
- `env_fp.sh`：环境指纹采集（只读）。
- `repro_compile_pathology.sh`：编译异常复现脚本。
- `ISSUE.md`：相关问题记录。

本目录脚本与仓库其余代码同属根 `LICENSE`（MIT）下的本项目工作。
