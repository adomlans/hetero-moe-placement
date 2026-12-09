# llama.cpp `1579b02545274244eb159d204218d8dfab37baf0` 在本机编译时的两个负载相关失效 ＋ `-ncmoe` 的表达能力边界

> 这份文件是现象记录与最小复现，不是评测结论，也不是需求单。四条现象彼此独立，能单独复现哪一条就只看那一条。
> 本目录只做测量与复现，不含任何「谁更好 / 谁更优」的表述。全部读数为一台机器一次窗口的实测，未经第二台机器复现。

## 0 清单

| # | 现象 | 类别 | 本机复现率 | 最小复现入口 |
|---|---|---|---|---|
| A | 高并发编译期 gcc 内部错误（`during GIMPLE pass: evrp`，编译器自己段错误） | 编译期 | 8 路并发：287 个 TU 失败 18 个；1 路串行：17 个 TU 失败 0 个；单飞同一 TU 三次全过 ⇒ 0/3 | §2 ＋ `repro_compile_pathology.sh MODE=ice` |
| B | 单个 CUDA TU 的 `cicc` 零进展挂死（约 9.8 小时 CPU 时间、累计写出的字节数恒为 0） | 编译期 | 1 次，之后未复现第 2 次 | §3 ＋ `repro_compile_pathology.sh MODE=hang` |
| C | 同一个编译命令连编两次的 `.o` 不逐字相同 | 构建可复现性 | 2/2 次不同 | §4 |
| D | `-ncmoe` 只能按「前 N **层**」把 MoE 权重放主机，表达不了「某层里按 expert 索引选出的常驻专家子集」 | 功能表达能力 | 静态事实（读该 commit 源码即得，无需跑） | §5 |

## 1 环境与构建命令（全部现采；`env_fp.sh` 可整段重放）

```
机器   Intel(R) Core(TM) i5-10400 CPU @ 2.90GHz，逻辑核 12 / 物理核 6，31.1G 内存
GPU    NVIDIA GeForce RTX 3060 12G，driver 580.196.07
内核   6.8.0-149-generic，x86_64
工具链 gcc 11.4.0 · cmake 3.22.1 · nvcc Build cuda_13.3.r13.3/compiler.38244171_0（CUDA 13.3）
governor powersave（未改 performance）
```

```
tarball   llamacpp-1579b02545274244eb159d204218d8dfab37baf0.tar.gz
          sha256 = 4dbb399c78926173db017bf6305c2293193d6701def327ecb886790ec8016862
cmake -S llama.cpp-1579b02545274244eb159d204218d8dfab37baf0 -B build \
      -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DLLAMA_BUILD_COMMIT=1579b02545274244eb159d204218d8dfab37baf0
cmake --build build -j 10
```

- 源码树里没有 `.git`（GitHub tarball）⇒ `--version` 只会印注入的那一条：
  `version: 1.1.1-dev (build 0, commit 1579b02545274244eb159d204218d8dfab37baf0) built with GNU 11.4.0 for Linux x86_64`
- ⚠️**本机这一侧的一处不确定性，先自曝**：`CUDAToolkit_ROOT` 指向的 CUDA 13.3 不是官方 runfile 安装，
  而是把 pip 轮子里的散装文件拼出来的 toolkit 根（`bin/nvcc` 与 `lib/libcublasLt.so*` 是软链到 python 包目录）。
  所以现象 A/B 有可能是「nvcc/头文件/运行库三者不同源」造成的，**不能只归给 llama.cpp**；
  要判这一条需要一台装官方 toolkit 的机器，本机判不了。

## 2 现象 A · 高并发编译期 gcc 内部错误

日志原文（一次 `-j 10` 构建，日志第 85 行起）：

```
/tmp/tmpxft_00002394_00000000-6_fattn-tile-instance-f16-f16-dkq80-dv80.cudafe1.stub.c:241:27:
  internal compiler error: 段错误
during GIMPLE pass: "evrp"
...
Please submit a full bug report, with preprocessed source (by using a bug-tracking tool).
See /usr/share/doc/gcc-11/README.Bugs for instructions.
make[2]: *** [src/CMakeFiles/llama.dir/build.make:1840：...] Error 1
```

同一份日志里两类失效分开计数（口径：stderr 里出现 `internal compiler error` 记 ICE，出现 `Segmentation fault` 且无 ICE 记 SEGV）：

| 跑法 | 待编 TU 数 | 失败 TU 数 | 其中 gcc ICE | cicc SEGV | 崩在纯 C++（非 CUDA）TU |
|---|---|---|---|---|---|
| 8 路并发（`-j 8`） | 287 | 18 | 12 | 5 | 12 |
| 1 路串行 | 17 | 0 | 0 | 0 | 0 |

对照与已试层次：

- 崩的 TU 里有 12 个是**纯 C++**（不经 nvcc）⇒ 现象落在 gcc 侧，不在 CUDA 前端侧。
- 单独把那次崩掉的 TU 空载重跑三次：全部通过（20970 / 21310 / 21381 ms，当时 loadavg 首数 1.50 / 1.79 / 1.98）⇒ **0/3 复现**。
- 换回串行整建：通过。⇒ 现象与并发负载相关，与 TU 身份不相关。
- 没做的：没减化出独立 preprocessed 输入，没上 `-fno-` 系列开关二分，没换 gcc 版本（本机只有 11.4.0），没有第二台机器。

## 3 现象 B · `cicc` 零进展挂死

一次并发构建里 `mmq-instance-q8_0.cu` 这一条 TU 迟迟不落 `.o`，于是直接取它 `cicc` 进程的 `/proc` 计数。两个时刻各取一次：

```
取证时刻        pid     state  utime(ticks)  stime  wchar  rchar      read_bytes  write_bytes
07:28:02        8263    R      3526870       159    0      4953087    0           0
07:42:51        8263    R      （同一进程，继续增长）                 0           0
```

- `utime` 3526870 ticks ÷ 100 = **35268 s ≈ 9.8 小时** CPU 时间；`state=R`（在跑，不是在等 IO）；
  `wchar=0` 且 `write_bytes=0` ⇒ 这 9.8 小时**没有写出过一个字节**；`read_bytes=0` ⇒ 也不在读块设备。
- 判读口径写死在这里：`R` ＋ CPU 时间持续涨 ＋ 写计数恒 0 ＋ 无任何产出 ⇒ 只能读成「零进展」，读不出「慢但在推进」。
- 之后杀掉该进程、把并发降到 1 路串行重编这一 TU ⇒ 通过。⇒ 与现象 A 同向（并发相关），但这是**单次观察**，未复现第 2 次。
- 没做的：没有 `perf`／`strace` 附加（见 §6：本机未特权），没拿到 `cicc` 的中间产物，没试 `-Xcicc -O1` 之类的开关。

## 4 现象 C · `.o` 不可逐字复现

- 同一条编译命令（同一 `compile_commands.json` 条目）连编两次，产物 sha256 不同。
- 差异定位：只出现在 `.rela.*` 重定位段与 `.shstrtab`；**内容段 21/21 逐字节相同**。
- 根因：`nvcc` 把带 PID 的临时文件名写进了产物（`.cudafe1.stub.c` 一类路径）。
- 本包的处置：不比对 `.o` 哈希，一切以「重编后能链接、能跑、能自证 commit」为准 ⇒ 现象照登，不当成 bug 主张。

## 5 现象 D · `-ncmoe` 的粒度（该 commit 源码原文，行号现算）

- `common/arg.cpp:2754-2762`：选项 `{"-ncmoe", "--n-cpu-moe"}, "N"`，帮助文字原文
  `keep the Mixture of Experts (MoE) weights of the first N layers in the CPU`，实现体一行
  `llm_add_n_cpu_ffn_overrides(value, LLM_FFN_EXPS_REGEX, params.tensor_buft_overrides);`
- `common/common.h:1296`：`LLM_FFN_EXPS_REGEX = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps"`
- `common/common.h:1308-1315`：该函数体对 `i ∈ [0, n)` 逐个塞入 `blk\.{i}\.ffn_…_exps` 的 CPU buffer 覆盖。

⇒ **N 是层数，不是专家只数。** 再往下一层：专家权重在 gguf 里每层每个矩阵打包成**一个 3D 张量**（第 3 维 = expert），
而 buffer 覆盖按**张量名**匹配 ⇒ 单只专家没有可寻址的张量名。于是：

- `-ncmoe` 与 `-ot/--override-tensor` 都**无法表达**「某一层里、按 expert 索引选出的常驻专家子集」；
  能选的粒度只有「整层进主机」或「整层进 GPU」。
- 这一条是**装置粒度**陈述，不是优劣陈述：它只说明「想在 CPU/GPU 之间按专家切分」这类策略在该 commit 上没法交给它执行，
  因此也就没法在它上面做「同一粒度下的策略对照」。
- 未核对：没读 `tensor_buft_overrides` 的匹配实现细节（是否支持张量内部切片），没查更高版本是否已改。

## 6 本机测不到的那件事（用来解释 §7 为什么只写成「一致」而不写成「实测」）

想直接测 CPU 专家腿的 DRAM 流量来裁决归因，本机未特权**测不到**，四条凭据（一次现采）：

| 探测 | 结果 |
|---|---|
| `cat /proc/sys/kernel/perf_event_paranoid` | `4` |
| `perf stat -e cycles true` | 未特权直接被拒 |
| `perf stat -e uncore_imc/cas_count_read/ true` | `invalid event name` |
| `ls /sys/devices/system/cpu/.../powercap/intel-rapl/` | 只有 `package-0` 一个域，**无 DRAM 域** |
| `sudo -n true` | 需要密码（本轮不用 root） |

另一条环境局限：本机 `df` 读挂载表会进 D 态永久阻塞 ⇒ 包内脚本一律用 `timeout 3 stat -f -c '%a' /`，这条不是被测系统的问题。

## 7 现象归因（两堵墙的语言，≤300 字）

把专家权重从 GPU 搬到主机后，每 token 多付的串行时间随层数近似线性增长，看着像**字节墙**：
以 `-ncmoe 0` 为零点，前 2/4/8/12/16 层的每 token 增量分别是 3.036/5.759/11.547/17.188/23.160 ms，
用 gguf 元数据算出的该档主机侧专家字节数去除，得到 21.50/21.17/21.11/21.02/21.05 GB/s，
跨五档极差只有 2.26% —— 一个几乎不随负载变的常数，形状正好像带宽上限。
但本机同一窗口实测的 6 线程纯顺序读上界只有 19.92 GB/s，这五个数全都**越界**（105.5%~107.9%），
而真实主机腿还要在同一批字节上做 q4_K 反量化和 matmul，可达字节率只能更低。
⇒ 「越界即撞字节墙」这条推法不成立：可能是主机腿与 GPU 腿并非零重叠，也可能是那份字节账（均匀路由假设）本身偏了。
**算力墙**也未被排除：两堵墙的交叉点在本机**未定**，需要只动线程数（`-t 1/6/12`）才能分开 ——
纯读上界对线程数几乎不敏感（1/6/12 线程 18.77/19.92/19.28 GB/s），而算力侧吞吐近似随线程数放大。
DRAM 流量本机测不到（§6），所以这一节只能写成「与字节墙一致（流量未实测）」。

## 8 这个目录里有什么

| 文件 | 干什么 | 只读？ |
|---|---|---|
| `env_fp.sh` | 一次性打全环境指纹（含 `df` 阻塞的绕法、D 态把 loadavg 顶高的凭据、2 秒窗口的实测核忙） | 是 |
| `repro_compile_pathology.sh` | 现象 A/B 的最小复现：读 `build/compile_commands.json` **逐字重放**原始编译命令，只改 `-o` 到临时路径并去掉 `-MD/-MT/-MF` | 只读源码树与构建目录 |
| `bench_moe_offload.sh` | 一键计时：`-ncmoe` 多档 × pp/tg 分腿 × 每腿多次独立调用，同时按 ≥5Hz 采显存与主机内存，最后落一张带身份与押数的表 | 只写你自己指定的输出文件 |
| `ISSUE.md` | 本文件 | — |

## 9 已经排到哪一层 / 还没排什么

- **已排到**：能稳定复现「并发高 ⇒ 编译器内部错误成批、串行 ⇒ 不出现」，并能把失败 TU 单独拎出来重放（`MODE=ice`）；
  能稳定复现「同一命令两次 `.o` 不逐字相同」并定位到差异段与根因。
- **未排除（本机判不了）**：① 是 gcc 11.4.0 自身还是其读取的 CUDA 头/宏环境（本机 toolkit 根是拼的，见 §1）；
  ② 是编译器还是内存/热稳定性（本机无 ECC、无 memtest 轮次、无第二台机器）；
  ③ 现象 B 的 9.8 小时里 `cicc` 在做什么（无 profiler 权限，无中间产物）。
- **故意没做**：没有向 `-j`/`-O` 方向做参数二分，没有升级到更新的 gcc 或更新的 llama.cpp 再验一遍（换版本就不是同一个 commit 了），
  没有开 root，也没有把任何性能读数写成结论性对照。
