# Wrap-up overview — running a SwiGLU MoE on two legs, CPU+GPU (on this machine every single item pays for the same model)

> **This file is the English translation of `README.md`** (the same `writeups/` index). It is a translation, not a second
> text: every number, every `md5`-style evidence pointer, every archive filename and every table cell comes from the
> Chinese original verbatim; where the two disagree, **the Chinese text wins**. Kept in Chinese inside backticks are
> literal printed identifiers only — the OPTLOG section ids (`§5.2i附` …), the archive appendix markers
> (`P0-④a附`, `P1-②附`), the printed column marker `配对可用` (pairing-usable) and the archive series labels
> `甲/乙/丙/丁` = i–iv.

> **Writing red lines shared by the four documents** (pinned in every header, also written into OPTLOG §4/§5.1.8):
> ① **First-order and second-order quantities in two columns, always together**: relRMSE/L2rel and top-1 agreement/KL/TV
> must appear side by side; "error <1%" is not allowed to stand as a sentence on its own (methodology 22: where L2
> differs by 11.6x, KL differs by 303x, and in the gc=0→1 cell the two columns point in opposite directions).
> ② **Quality is reported only as a relative quantity, and the reference row must be attached**: swapping the real
> layer-8 MLP for "an 8-choose-2 fp32 dense MoE" is itself worth KL 1.897e-01 (bs=32) / 8.854e-02 (bs=128), top-1
> 84.38%/86.72% ⇒ **668x / 871x** dearer than the harshest engine setting. No KL in this project may be used as
> absolute ppl.
> ③ **Memory must be labelled either [peak MB] or [steady-state MB]**: at gc=5 both dtypes peak at the same 186.1MB,
> while steady state is 169.3(fp32) vs 109.8(bf16) (methodology 24). The two columns may not cross-reference each other.
> ④ **The three-way exchange uses only the two P0-④a archives** (same cell, same weights, same judge; gate ⓪ has
> already reconciled them); **every number points back to a verdict table the user ran themselves** (`results/` carries
> md5/date/header-line loadavg).
> ⑤ **In paired segments only rows whose `配对可用` (pairing-usable) is ✓ are trusted** (both legs land on L3 within
> ±10% and the faster round is 7/7 or 0/7); Δ on a ✗ row is the noise floor, not an effect size.
> ⑥ **Cross-process bimodal cells get an interval, never a single point**: A bs=128 `gc=3 bf16` = **1.35 / 1.74ms
> bimodal** (within-round σ=1%); it enters no denominator in the text (methodology 26).

---

## 1. The claim (one sentence) and its three legs

> Running a MoE on CPU+GPU heterogeneity: hot experts stay resident on the GPU, cold experts run on the CPU in
> int8/AVX2, **the two legs overlap**, and per-frame latency ≈ `max(CPU leg, GPU leg) + fixed serial host overhead`.
> Every measurable item on this machine pays for exactly this model.

| # | Who proves this leg | The single hardest number |
|---|---|---|
| ① **the model itself holds** | 乙-1 / P0-② (once `delay=3ms` pins the CPU leg down, every knife aimed at the CPU leg goes flat) | **the price of overlap is positive in 16/16 cells**: +8.5%~+67.6% (the gemm A setting rises monotonically with bs) |
| ② **the cost structure holds (two walls)** | T8/T14/乙-2 + P0-②③④a | CPU byte wall 49us/expert(gemm 2MB)~63us(swiglu 2.53MB)@42GB/s, compute wall 7us/slot@288GMAC/s, **crossing point ≈5 slot/expert**; GPU skinny calibration **250GB/s** |
| ③ **the gain decomposes and is attributable** | LADDER 14 knives + 乙-1/乙-2/乙-2b/乙-2c + P0-①②③④a | A/d0 **1.758 → 0.300ms (−82.9%)**, C/d0 **6.109 → 0.756ms (−87.6%)**; the −60~−76% under decode all comes from host-side serialization |

**The multiples that may be quoted externally** (P0-②; that table with A placed right, same machine, toy weights is the
only legal source): swiglu bs=128 **vs pure-CPU 5.47x / vs pure-GPU 1.51x**, bs=32 2.61x / 1.40x; gemm bs=128
4.18x / 1.25x.
🚨 **A multiple must always be reported together with its bs**: at bs=4 it is only 1.11~1.63x, and at bs=1 pure CPU
wins (heterogeneity does not pay off under decode).
🚨 The sentence external models like to write, "3.5x speed-up when CPU latency is 3ms", measures **1.0x**.

**The three hardest cells on real weights + three-way exchange** (`P0-④a`/`P0-④a附`; memory is reported as
**steady-state**, baseline = gc=0 **of the same dtype**):

| cell | baseline gc=0 | switched to | peak/steady MB | p50 | KL(P‖Q) | what it buys |
|---|---|---|---|---|---|---|
| bs=1 placed right, bf16 | 0.273ms / 0.1MB / 4.928e-03 | gc=3 | 111.4 / **65.9** | **0.215ms** | **1.353e-05** | spend 66MB ⇒ 21.2% faster **and** 364x better quality |
| bs=32 placed right, bf16 | 1.378ms / 0.3MB / 2.841e-04 | gc=5 | 186.1 / **110.0** | **0.390ms** | **1.180e-05** | spend 110MB ⇒ 71.7% faster **and** 24x better quality |
| bs=128 placed right, bf16 | 3.536→0.510 / 3.427→0.493 | gc=7 | 262.1 / **155.3** | **0.510 / 0.493ms** | **1.532e-06** | spend 155MB ⇒ **85.6% faster (same value in both rounds)** and 66x better quality |

---

## 2. What is being measured (the common conditions behind both figures and every table)

| item | value | source |
|---|---|---|
| **real source weights** | SmolLM-135M: D=576, N=1536, 30 layers, vocab 49152 | P0-①③④a (🚨**P0-② is not among them**: the headers of its two archives carry only `[被测] D=1024/expert=2048` + `种子=42` and **no `[真源]` line** = demo shape + `torch.randn` toy weights ⇒ per-archive list: §4 and `OPTLOG.md` §5.2z10) |
| **expert set** | the MLPs of layers [0,4,8,12,16,20,24,28] used as 8 experts, **top_k=2**, routing = embed row | same as above |
| **real routing hits** | hit% = [42.3, 13.2, 17.7, 6.8, 1.4, 12.6, 6.0, 0.1], **hottest/coldest = 433x**; A order [0,2,1,5,3,6,4,7] | `P0-④a` header line |
| **activation** | x = layer-8 MLP input (512, 576), corpus = this repository's readme pastiche (**out of domain**, only Δ is comparable) 7244 token | P0-③④a |
| **the 14 LADDER knives** | demo shapes bs=32/hidden=1024/D=1024/N=2048/E=8, random std=1 weights | OPTLOG §0/§1 |
| **the two legs** | `L2_zero-CUDA+pinned`: zero CUDA calls on the CPU side + pinned buffers, overlapped with the worker | same as above |
| **configuration A / C** | A = the genuinely hottest gc go to the GPU (placed right, hitting the byte wall); C = the genuinely coldest gc go to the GPU (placed wrong, hitting the compute wall) | same as above |
| **machine** | i5-10400 6C/12T, L3=12MB, DDR4 effective **42GB/s**; RTX3060 skinny GEMM measured **250GB/s**; no AVX-VNNI (uses `maddubs`) | T14/乙-2/T13 |

---

## 3. The two ledger figures (`writeups/`)

| figure | what it draws | data source |
|---|---|---|
| `fig1_ladder.png` | the cumulative bill of the first 14 knives (A/d0 and C/d0 as two polylines, log-y); grey diamonds draw the two steps outside the main line (+T8 refutation / +T12b off by default) | the LADDER table in OPTLOG §1 |
| `fig2_exchange.png` | the three-way exchange: x=**steady-state MB**, y=p50(log), circle colour=KL, hollow=fp32/filled=bf16, thick ring=Pareto frontier, green dashed line = this table's claim, purple box = cross-process bimodality | the two `P0-④a` archives |

```bash
/home/adomlans/miniconda3/envs/dl_lab/bin/python writeups/make_ledger.py
# ✅ 对账通过：36 个交换格 + 前沿集合 + 双峰两峰 + 11 行 LADDER(每格两端) 全部与归档逐格一致；LADDER 只在表头 `| 档位 | A/d0 | C/d0 | …` 起那张表里定位
#    画布注记：CLAIM 三件由 SWAP 现算 · fig1 两行降幅由 LADDER 现算 · 双峰差幅由两峰现算 · 存盘前逐数回查语料，白名单 = KL 色阶 6 条（现算）
# 🚨 上面两行 = 脚本现场输出里「对账回执」那两行的逐字重放（旧版只摘录第一行、漏掉第二行
#    ⇒ 「命令与结果一并给出 ⇒ 可逐条重放」在摘录层面不成立，本刀补齐；再往下的 wrote 两行是路径不抄）
```

🚨 The script **reconciles itself, but "reconciles" runs on two different rails** (this cut rewrote the wording to match the code):
- `verify()` checks four data structures = the exchange cells / the Pareto frontier / both bimodal peaks are reconciled
  **cell by cell against the `results/` archives**, while the 11 LADDER rows are reconciled **end-to-end against that LADDER
  table in `OPTLOG §1`** (it does **not** read `results/` ⇒ a cumulative bill has no md5, see the note below the §4 table);
- the **annotations** on the canvas are **not** what `verify()` checks: they are strings **computed from the data reconciled
  above**, plus a pass that re-checks every number in them against the corpus before saving (not found ⇒ same `SystemExit`,
  nothing is saved).
🚨 This place used to read "every number on the two figures is reconciled back to the archives" — that sentence was then
beyond what the code did (annotations were literal strings, not in any of the four data structures).
**On any mismatch it `SystemExit`s and refuses to draw the figure.** Not one number in the figures is a second
hand-entered copy.

---

## 4. Verdict-table index (the source of every number in the text; all of them run by the user)

| archive file (`results/`) | md5 first 8 | freshness evidence | what question it answers | the single hardest number |
|---|---|---|---|---|
| `2026-11-21_P0-④a_swap_3way.txt` | `a1dabef9` | date 10:41:44, header line 4000.035MHz loadavg 0.22/0.23 | memory↔latency↔quality exchange in the same cell (72 rows) + the dtype paired segment | the price of lower precision rises with gc to **−48~−53%** (only cashed in where bytes are the bound) |
| `2026-11-21_P0-④a附_bs128_crossproc.txt` | `a6b759d7` | date 11:35:42, header line 4000.971MHz loadavg **0.17/0.08** | the second-process evidence for the bs=128 absolute values (127 rows) | **−85.6%, same value in both rounds**; brings out the cross-process bimodality 1.35/1.74ms |
| `2026-11-21_P0-③_metrics_top1-kl.txt` | `fba72657` | date 09:28:34, loadavg 0.07/0.26, gates ①②③④⑤ all green; 🚨 the `bs=1` reference row = `KL=1.754e+00` / `top1=0.00%` = a **single-token draw** ⇒ at that setting only the KL magnitude reads | moving the quality claim from relRMSE to the token level (60 rows) | the int8 bill is **274~364x** dearer than bf16; bf16 is free at the token level |
| `2026-11-21_P0-②_base_4paths_user7r.txt` | `5bb8a840` | date 08:38:54 (clean window, md5 ≠ my own 11-20 run) | the first comparison **against somebody else**: heterogeneous / non-overlapping / pure-GPU / pure-CPU, four paths + gc sweep | overlap price positive 16/16; winner map 6/6/4; rule 8/8 dearer by +16~95% |
| `2026-11-21_P0-①_real_swiglu_bs1-128.txt` | `6a34d45c` | header line 4149.147MHz loadavg **0.81** (timing not admitted, gates are) | the full chain with real weights and real shapes | real routing is naturally skewed **433x**; D=576 exposed an out-of-bounds read in the tail block |
| `2026-11-21_red_after_P0-①.txt` | `6a37a7e1` | header line **3999.995**MHz loadavg **1.22** (the cell used to read "same as above", which pointed at 4149.147/0.81 — **not this file's header**); 🚨 above the `<0.8` load gate ⇒ full list of the 7: `OPTLOG.md` §5.2z10; only the gates are admitted here, no absolute reading quoted | all red lines green after P0-① + a new poisoned-neighbour tooth check | a red line must be able to prove it still bites |
| `2026-11-21_乙-2c_dtype_gc5-bs1.txt` | `ee301770` | header line 4236.320MHz loadavg 0.22/0.27 | the price of dropping precision on the GPU half (gemm/swiglu × A/C × bs) | end-to-end **−15.4%(gemm)/−33.9%(swiglu)**, not 2x |
| `2026-11-20_乙-2_swiglu_realshape.txt` | `ebf87c3b` | header line 4175.608MHz loadavg 0.25/0.90 | the three SwiGLU matrices (demo shape 6MB/expert): the two walls re-calibrated + four precision bills | **per slot** marginal cost ratio **3.07x** (column C `bs=32→128` slope: gemm 8.2 / swiglu 25.2 us/slot ⇒ no hidden serialization in the three matrices); 🚨the whole-frame ratio moves with bs **2.25→3.02**, the low-bs true value is 2.2~2.4 (solo gauge `3840ec53`); re-quantising h is only 1/5 |
| `2026-11-20_乙-2b_halves_bs1.txt` / `…乙-2b附_halves_bs32.txt` | `0bdd9f58` / `3725cc18` | attribution table (diagnostic gauge) | that +0.3ms which does not depend on slots is attributed to the fp32 bytes of the GPU half | 415us/126MB = **303GB/s** is already the card's read ceiling |
| `2026-11-19_T14_ab.txt` | `946b290a` | header line 4091.091MHz loadavg **0.27**, 11 paired rounds | the straggler tax: `static,32` → `guided` | one core-grabber attached: 839→**569us (−32%)**; end-to-end A −6.8%/C −12.4% |
| `2026-11-19_T14_red.txt` | `8fb8f1c3` | header line **4059.367**MHz loadavg **2.13** (🚨 above the `<0.8` load gate ⇒ full list of the 7: `OPTLOG.md` §5.2z10; 🚨 the merged row charged `T14_ab`'s header line to both files) | red-line re-verification (`check_redlines.py`) | `ALL RED LINES PASS`; only the gates are admitted, no absolute reading quoted |
| `2026-11-20_dig3_pointer_probe.txt` | `ecc8d623` | probe | inside an OpenMP parallel region `static thread_local` gets an empty copy | silently the wrong scale (a real bug, fixed) |
| `2026-11-22_P1-②c_err单价_bs512.txt` | `2e7f1cb2` | date 11:20:31, header line 4082.779MHz **🚨loadavg 0.82/2.63/2.68 = above this project's `<0.8` load gate** (the gate's own scope statement reads only "**P0-② style timing rounds**"; this file is a **deterministic quantity** of KL/ranking ⇒ **admitted in downgraded form** per what line 5 of the apparatus prints itself: "with loadavg>1.5 absolute values are uniformly inflated, only relative values inside one and the same run are meaningful" ⇒ 🚨**only rankings and ratios may be quoted, not one single absolute µs**), 66 cells + 27 archive anchors, 196s, average 2.07 shots/cell | the int8 **unit price** `u_e` of every expert + three models with **0 free parameters** fighting each other | the unit-price pole's within-segment Spearman **+1.00 in all three segments**, coverage traffic is left with **+0.60** on drift |
| `2026-11-22_P1-②d_dyn_gc3_bs512_priced.txt` | `3ce6836d` | date 12:18:12, header line 4105.837MHz loadavg 0.07/0.44/0.99, 33 rows, 83s, gate ⑨ 33/33 quotable | placement criterion switched from "hot" to "unit price": member set / coverage / KL / migration price tag **in the same cell** | the price-optimal roster is **3/3 segments = that segment's smallest measured KL**; coverage-optimal on drift is **1.60x dearer** |
| `2026-11-22_P1-②d附_dyn_gc3_bs512_r3_coolfix.txt` | `27f8c744` | date 13:04:42, header line 3999.273MHz loadavg **0.08/0.02/0.20**, re-run with a byte-identical command to the row above, 86s, gate ⓪ mismatch **0 cells** max `7.41e-05` | is the cool-fix's blast radius just the prediction row + can the price pole report a "value" | prediction down **8.0%** ↔ measured down **7.99%**; 🚨same round `\|P\|absmax=5.85e+19` ⇒ the phase-2 quality column is void |
| `2026-11-21_P0-④c_metrics_bs512.txt` | `13f8740c` | date 13:32:54, header line 4058.989MHz loadavg **0.19/0.10**, 88 rows | the catch-up run for the sample-resolution debt: the quality table re-measured at BS=512 | top-1 resolution **0.78pp → 0.195pp**; reference row KL `8.306e-02`/top-1 `90.43%` = **1585x** the harshest engine setting `5.240e-05` (the reference row of red line ②) |
| `2026-11-21_乙-2d_swap_bs1_traffic.txt` | `64436f8a` | date 14:24:53, header line 4083.863MHz loadavg **0.10/0.35**, 220 rows | traffic-sparse batching: can the dense tax really be eaten away | zero-traffic experts per frame **35.8→3.6us(÷9.9) / 20.6→1.8us(÷11.4)**; bs=1 best **0.184ms** < the same slice pure CPU `0.279ms` = **−34.1%** ⇒ "decode can only be carried by pure CPU" is void |
| `2026-11-21_乙-2d边界+P1v2_swap_bs32_rulev2.txt` | `f17fc0d0` | date 15:27:02, header line 4062.391MHz loadavg **0.04/0.32**, 271 rows | the 乙-2d boundary (bs=32) + the first setting of placement rule v2 | rule v2 is on average **2.8%** dearer over four cells at bs=32 (v1 61.3%), worst **+8.4%** (v1 **+206.9%**); on the traffic-worse side all 9/9 ✓ rows lose |
| `2026-11-21_P1v2_swap_bs128_rulev2.txt` | `25746271` | date 19:38:57, header line 4143.665MHz loadavg **0.16/0.11**, 281 rows | the second setting of placement rule v2 (bs=128, the only one with a cross-process axis) | v2 **hits the global optimum in 4/4 cells, average excess 0.0%** (v1 114.6%, worst **+303.7%**); 🚨in the same round traffic loses badly at bs=128, **+238.3%** ⇒ batching only lands at bs=1 |
| `2026-11-22_P1-②_dyn_gc3_bs512.txt` | `bd8eae3b` | date 09:18:38, header line 4075.886MHz loadavg **0.10/0.11**, 139 rows | 11 warm-start strategies in the same cell (dyn round one) | shuffle with the right members KL/A **3.87**, static_C **5.11**; hyst_1x with one migration 4.0 frames/**14.23ms** ⇒ **0.59** |
| `2026-11-22_P1-②b_dyn_gc3_bs512_startshuffle.txt` | `8f33ba36` | date 09:32:06, header line 4070.805MHz loadavg **0.20/0.48**, 149 rows | re-run after shuffling the start order (autocorrelation check of the position term) | 3.87 → **0.96 = 4.03x** (response **3.2 frames**) ⇒ half of that round's gain was the [start position], not the policy |
| `2026-11-22_P1-②附2_dyn轮转配对_dynpair_r1.txt` | `528be085` | date 19:35:46, header line 4000.029MHz loadavg **0.18/0.71**, 169 rows, n=7 | the first time dyn is given a [same-process rotation pairing] ruler | lands on D, on account: bottom_pair **8.88%**/bottom_seq **16.43%** ⇒ threshold **32.9%** > effect size 27%, bimodality 10/18 |
| `2026-11-22_P1-②附2附_dyn发数标度_dynpair_r2.txt` | `d9d54f5b` | date 20:45:02, header line 4052.066MHz loadavg **0.15/0.10**, 350 rows, n=25 | can adding shots sharpen the ruler down to 5% | lands on E1 [`甲` refuted, the stake paid off]: cumulative bottom n=7/13/19/25 = 10.70/2.22/3.14/**2.75%**, k=1.07, bottom_seq 7.53% ⇒ threshold 15.1%; ⭐**the scoring round made 0 decisions per arm** ⇒ "saves 20%~27%" re-reads as [a one-off placement at start-up] |
| `2026-11-23_P1-②附3_迁移价签重定_swapcost_r1.txt` | `6eabc1de` | date 07:05:35, header line 4055.857MHz loadavg **0.32/0.14**, 84 rows | what a migration price tag actually costs (measured for the first time) | sync `tag_main 19.30 frames/run × frame-length ruler 3.911ms = 75.5ms`; the flip itself p50 `15855µs` (≈4.1 frames) is only **1/5**; ratio 0.738 ⇒ lands on account (the G1 stake loses) |
| `2026-11-23_P1-②附4_价签事后归因_swapcost_r2.txt` | `0e305a89` | date 12:39:33, header line 3999.966MHz loadavg **0.00/0.04**, 111 rows | where those 75.5ms are spent | C 0.30 / H 21.76 / **M 64.80** / P −6.92 / T 79.94 ⇒ **M/T = 81%**, T=40.0ms/run, F=16.1ms/run ⇒ lands on **I2** = table 3's wall-clock price-tag gauge is void, `thr_rel` may not be re-calibrated from this table |
| `2026-11-23_P1-②附5_一次性价签_swapcost_r3.txt` | `22ff0967` | date 16:59:49, outer header line 800.000MHz (idle down-clocking, a single sample; inside the process **4129.68** = no violation) loadavg **0.16/0.06**, 164 rows | prising the price tag back from "steady-state penalty" into "one-off cost" | **sync once_main 4.89 frames = 19.9ms**, async_staged once **1.09 frame** ⇒ **ratio_once = 0.22**; steady-state P `sync 4.645 / async_direct 5.230 / async_staged 4.436 ms/frame`; frame-length ruler 4.057ms ⇒ lands on **J2** |
| `2026-11-23_P1-②附6_真漂移追踪_drifttrack_r1.txt` | `c299b2b9` | date 18:30:13, header line 4000.051MHz loadavg **0.01/0.05**, 388 rows, n=25 | the first of the pre-set decision tree K: can dyn keep up on a drifting corpus | 🚨lands **K0** (red c+e): bottom_pair 6.91%/bottom_seq 7.80% ⇒ threshold 15.6%, `O1 paired [0.9974, 0.5443, 0.6585]`, stars passed = **[]**, the K2 stake loses |
| `2026-11-23_P1-②附6附_磨尺子_drifttrack_r2.txt` | `3efbe364` | date 19:52:08, header line 4029.871MHz loadavg **0.45/0.43**, 654 rows | the ruler-sharpening round (only the ruler changes, not the question) | 🚨**apparatus-void round**: gate ⑥ 1027/1029 turned out to be false red from the predicate of fix ⑰ not being updated (measured hard red 0 + transient 2); all three sharpening items paid off (c′ 0.97%, d′ C1 3/3, e′ O1 ★2=[1,2]); lands M0, **not ratified** |
| `2026-11-23_P1-②附6附_磨尺子_drifttrack_r3.txt` | `96ecadf1` | date 20:26:15, header line 4000.449MHz loadavg **0.44/0.56**, 660 rows | re-run of the same K′ tree after fix ⑰ | all gates green (⑥' hard red 0 + transient 1/1029) ⇒ precondition a **green for the first time**; 🚨lands **M0 for the second time** (red e′: O1 ★2 blocks = [], paired `[1.0291, 0.5748, 0.6811]`); bottom_pair 4.18% meets the bar but bottom_seq **16.00%** ⇒ threshold **32.0%** |
| `2026-11-23_P1-②附6附2_换口径_drifttrack_r4.txt` | `48499173` | date 22:11:10, header line 4000.912MHz loadavg **0.01/0.03**, 686 rows, 305s, ROUNDS=48 ⇒ n=48, main ruler RULER=sum | the only independent variable = the estimator (per-block p50 → block sum): can changing the gauge sharpen the ruler | 🚨lands **M0″ for the third time**: main ruler bottom_pair **8.41%**/bottom_seq **6.94%** ⇒ threshold 16.8% > TARGET 5%; ⭐the main ruler's ★2 detail is empty (bimodality **0/21**), e″ green for the first time (O1 ★2 blocks [1,2]) ⇒ the only red item moves to c″; `O1 GAIN 0.6866` ⇒ ceiling **31.3%** (corroboration only), `H1 T=0.64` |
| `2026-11-24_P1-②附6附3_B1换装置_drifttrack_r5.txt` | `1f69a7cb` | date 13:01:17, 3511 rows, **five-process** loadavg **0.57/0.74/0.79/0.74/0.72 all <0.8** (idle-gate waits 0/110/110/110/120s), NP=5 ROUNDS=48, wall clock ≈32min | the only independent variable = the replication unit (shots → processes) + randomised arm-creation order: can changing the apparatus sharpen the ruler | 🚨lands **M0‴ for the fourth time**: `bottom_pair` per process `[5.81/5.03/7.42/5.05/4.73]%`, median **5.05%** (vs r4 8.41% = **−3.36pp**) **but still > TARGET=5.0%, short by 0.05pp** ⇒ the landing point may not be ratified; ⭐preconditions a‴/b‴/d‴/e‴ **green simultaneously for the first time** ⇒ only c‴ remains red; `O1 GAIN 0.7285` ⇒ ceiling **27.2%**, `T` cross-process median **0.578** (🚨corroboration only) |
| `2026-11-30_P1-②附6附6_B6同实例开关_driftonoff_r6.txt` | `4e6c652d` | date 19:30:58, header line `governor=powersave MHz=800.004 loadavg 0.14/0.32/0.64` **<0.8, passes the admission gate**, 2723 rows, **four processes** with wall clock `366~402s` (idle-gate waits 0/120/130/260s), NP=4 ROUNDS=48, main ruler RULER=sum | the only independent variable = the **pairing unit** (cross-instance A1/H1 → [legs-off / legs-on] of one and the same instance) + equal-amount remounting `6 swaps/leg` outside the timing window: does changing the pairing unit sharpen the ruler | 🚨lands **M0⁗ for the fifth time**: ⭐precondition `c⁗`, `bottom_pair⁗` per process `[1.17/3.12/2.92/2.96]%` with cross-process median **2.94%** ≤ TARGET=5.0% ⇒ **green for the first time in six rounds** of the K series (r5 was 5.05%); 🚨the red items go from 1 to **3** — `f⁗` the migration lag `lag⁗` median **7.69%** > 5% ⇒ `threshold⁗` pushed up to **15.4%** (> r5's ≈10.1%), `g⁗` `σ_T` median **0.0804** = **3.65×** `SPACING=0.022` (r5 3.9x ⇒ only 6% lower), `d⁗` the positive control fails the per-block majority; ⇒ `MASK=True`, the question fully masked, and the bet on `K2⁗` refuted. ⭐gate ⑥ **4×1176 = 4704 cells all green** (first-check red 0 / hard red 0 / transient 0) [same-gauge erratum as the 45th cut · pointer added to this row by the 46th cut: the `≈10.1%` in this row is r5's **lowest single-process value**, while the r5 number on the same gauge as `threshold⁗` = **`threshold‴ = 11.8%`** ⇒ the correct rise is `11.8% → 15.4%` (+3.6pp), ledger `OPTLOG` §5.2z14] |
| `2026-12-02_P1-②附6附6_B3换机器复现_driftonoff_r7.txt` | `e9b4e554` | 🚨**no `date` line** (the run command did not carry one ⇒ registered as a protocol gap; freshness is argued instead from the timestamps inside the archive and from the machine-state line), header line `MHz=2494.140 loadavg=0.15 0.40 0.72`, **0.15 <0.8 clears the admission gate**, 2722 lines, **four processes** with wall clocks `757~758s` (waiting-for-idle `0/130/120/130s` ⇒ ≈57min end to end), RSS `3597~3727MB`, **B3 = the second physical machine** (🚨the text of this face writes only the code name `B3`; the machine's identity lives in that archive's own header line) | the same ruler and the same `K⁗` tree moved onto a second machine — does the landing point move? | 🚨lands on **`M0⁗` = booked [for the sixth time]** (the `PREDICT6` landing is delivered): the one true red = `g⁗` median `σ_T` **`0.0391` = `1.78×`** `SPACING=0.022`; `c⁗` `底_pair⁗` **`1.02%`** and `f⁗` `滞后⁗` **`2.54%`** both turn green; the printed red of `d⁗` = an instrument defect (a) and **is not used as a reason for the landing**; `MASK` ⇒ the seven numbers of the question are neither read nor printed |
| `2026-12-04_P2-⑪附_rho阶梯_单调性考核_pricing_gap_ladder.txt` | `114c75a9` | date 17:46:22, header line `governor=powersave MHz=800.188 loadavg **0.73**/0.68/0.66`, **0.73 clears the <0.8 admission gate**, 42 lines, table-body hash `506e880a` (pure combinatorics with zero timing ⇒ the absolute values do not depend on core contention, so the header line serves as a freshness credential only, is not part of the table body and gets no md5) | "does the gap between the unit-price order and the exact optimum grow **monotonically** with heterogeneity `rho`" = the sentence the seventy-ninth cut put on an assessment slot: `E=8` and `phi=0.35` pinned, `rho` over 9 rungs x two targets (A unweighted / B weighted by `hit`) x 120 synthetic instances per rung | 🚨the monotonicity self-check printed in the table body rules **monotone non-decreasing = no** (inversions A `6/36`, B `17/36`; after dropping the trivial rung `6/28`, `17/28`) ⇒ the verbal claim this text used to make is void; what survives: at the same-size rung both targets hit 120 out of 120, at `rho` = 16 target A holds 73% (mean delta 0.0189) while target B still holds 96% (0.0024), and the naive index order's worst-case delta keeps a ladder-wide floor of 0.9259 and 0.9993; the exact DP reconciled against brute force cell by cell over 2160 cells |
| `2026-12-04_P2-⑪附2_rho阶梯_跨序均值对照_pricing_gap_ladder2.txt` | `2d3bb494` | date 18:09:59, header line `governor=powersave MHz=799.950 loadavg **0.78**/1.22/1.19`, **0.78 clears the <0.8 admission gate**, 71 lines, table-body hash `eaaa551a` (the segment it shares with the knife-eighty archive is byte-identical ⇒ that older table did not change by one cell) | the appendix the eighty-first cut added to the ladder table = it fills in the **mean** caliber where only a maximum was printed for the other three orders: `E=8` and `phi=0.35` pinned, `rho` over 9 rungs x two targets (A unweighted / B weighted by `hit`) x 120 synthetic instances per rung | 🚨this appendix overturns how knife eighty attributed that very thing to a rig limitation: on the **mean** caliber the unit-price order is no worse than the ratio order in A `1/9` (A `0/8` after dropping the trivial rung) and B `5/9` (`4/8`), the **same direction** as what the maximum column alone could show (A `1/9`, B `6/9`); it stays `9/9` against the heat and index orders on both targets (`8/8` after dropping the trivial rung); one newly booked shape (a booking, not a conclusion): in A's 8 non-trivial rungs the ratio order's mean delta is lower in every single one (`0.0029~0.0106` versus `0.0076~0.0189`), while on B the unit-price order wins `4/8` |
| `2026-12-04_P2-⑪附3_rho阶梯_E12phi060外部有效性_pricing_gap_ladder3.txt` | `b7bc8235` | date 21:11:56, header line `governor=powersave MHz=800.118 loadavg **0.76**/0.67/0.80` **0.76 clears the <0.8 gate**, 71 rows, table-body seal `004ed220` (pure combinatorics, zero timing ⇒ the absolute values are independent of core-grabbing; the header line is a freshness credential only — it enters neither the table body nor the md5) | the eighty-third cut's external-validity checkpoint re-run with two switches flipped = the two pinned constants become `E=12` and `phi=0.60`, while `rho` still walks the same 9 steps × two objectives (A unweighted / B weighted by `hit`) × 120 synthetic instances per step ⇒ do the two shapes of the previous table survive a different parameter set | 🚨the self-printed monotonicity check still says **monotone non-decreasing = no** (inversion pairs A `1/36` · B `1/36`; after dropping the trivial step `1/28` · `1/28`) ⇒ the verbal claim voided by the previous cut is not rescued by re-parameterising either; two things survive: the unit-price order is no worse than the heat order / index order on both objectives in all steps `9/9`, and the naive index order's mean delta on side A stays in `0.2492~0.3430`; a shape **different from** the `E=8` table: side A's hit rate falls from `99%` to `52%` (`rho` from 1.5 to 8, recovering to `61%` at the last step `rho=16`) while the `E=8` side is a flat band `73~85%` ⇒ the difference is **how fast it falls**, not an overall lower level; DP exact solution cross-checked against brute force cell by cell, 2160 cells[**knife ninety-five · 2026-12-05**] disclosure: that half-sentence of cross-archive comparison on this file's self-check line is a typed literal rather than something this table computes ⇒ it is a **wrong number**: the print says `比值序 A 侧 1/9、B 侧 6/9`, while reading this file's own Table 3 maximum columns under the same tolerance recomputes to side A 2/9 and side B 2/9 (`1/8`·`1/8` after dropping the trivial rung) ⇒ both sides are wrong. The archive is not retro-edited (touching the table body moves the checksum `004ed220`); the fix sits on the device side (knife ninety-two), and the credentials are the post-fix reruns `f45ff08e` and `c8c83bf8` |
| `2026-12-04_P2-⑪附4_rho阶梯_E12phi035单变量拆档_pricing_gap_ladder4.txt` | `bf49217b` | date 22:11:45, header line `governor=powersave MHz=800.011 loadavg **0.75**/1.15/1.08` **0.75 clears the <0.8 gate**, 71 rows, table-body seal `06b47b08` (pure combinatorics, zero timing ⇒ the absolute values are independent of core-grabbing; the header line is a freshness credential only — it enters neither the table body nor the md5) | the eighty-fifth cut flipped its two switches **together**; this archive splits them into single variables: it differs from `2d3bb494` by one `E` only (now `E=12`, `phi` still pinned at `0.35`) and from `b7bc8235` by one `phi` only ⇒ the tail the eighty-fifth cut booked as “one axis cannot be split into two” is closed by this file; `rho` still walks the same 9 steps × two objectives (A unweighted / B weighted by `hit`) × 120 synthetic instances per step | 🚨the self-printed monotonicity check still says **monotone non-decreasing = no** (inversion pairs A `1/36` · B `2/36`; after dropping the trivial step `1/28` · `2/28`) ⇒ re-parameterising does not rescue it either; side A's hit rate falls from `98%` (`rho=1.5`) to `48%` (`rho=12`) and recovers to `51%` at the last step `rho=16`, and both the A-side mean-delta upper bound `0.0277` and the maximum delta `0.3929` are the worst of the three files ⇒ “a different parameter set is steadier” does not hold on the `E` side; what still survives is the unit-price order being no worse than the heat order / index order on both objectives in all steps `9/9`, and the naive index order's mean delta on side A staying in `0.3305~0.3897`; DP exact solution cross-checked against brute force cell by cell, 2160 cells[**knife ninety-five · 2026-12-05**] the same disclosure, and this file is the more pointable one: inside the printed `比值序 A 侧 1/9、B 侧 6/9` the A side happens to be right while **the B side is a wrong number** — the recomputed truth is side A 1/9 and side B 3/9 (`0/8`·`2/8` after dropping the trivial rung). The same-parameter rerun `c8c83bf8` (table-body checksum `e7672c9a`) prints exactly 1/9·3/9 while the 36 data rows of the two table bodies are identical ⇒ "the checksum protects the numbers but not the sentence" gets its first **wrong-number-grade** credential (knife ninety-three only got as far as "two different sentences"). The checksum `06b47b08` stays untouched. |
| `2026-12-05_P2-⑪附5_rho阶梯_最大值口径现算_pricing_gap_ladder5.txt` | `f45ff08e` | date 19:28:42, header line `governor=powersave MHz=800.004 loadavg **0.44**/0.96/1.07`, **0.44 clears the <0.8 gate**, 71 rows, table-body checksum `c8cbe642` (pure combinatorics, zero timing ⇒ absolute values do not depend on core contention; the header line is only a freshness credential, it enters neither the table body nor its md5) | **the main checkpoint re-run after the knife-ninety-two device fix**: `E=8` and `phi=0.35` pinned, `rho` still walks 9 rungs × two objectives (A unweighted / B weighted by `hit`) × 120 synthetic instances per rung ⇒ the two maximum-column counts are now computed by **this file's own Table 3** and printed on the same self-check line, instead of copying another file's readings | 🚨the checksum differs from `2d3bb494` (`c8cbe642` ≠ `eaaa551a`) **while the 36 data rows of the table body are identical**: recompute rule = take the table-body rows of both files and compare them line by line ⇒ it returns **0 lines** of difference (that command contains a literal pipe character ⇒ inside a cell it would stretch five columns into six; the command itself sits at the end of §4.5 of `paper_short.md`) ⇒ the checksum moved while not one cell of the numbers moved, and the only change is that one sentence on the self-check line ⇒ "the checksum protects the numbers but not the sentence" used to be an inference, this file turns it into a contrast you can recompute cell by cell; the `比值序 A 侧 1/9、B 侧 6/9` computed by this file's own self-check line (`0/8`·`5/8` after dropping the trivial rung) matches the recomputed truth read off the same file's table body word for word ⇒ the knife-ninety-two sentence "change the E/phi pair and it becomes a wrong number" lands at this rung; DP exact solution cross-checked against brute force on 2160 cells |
| `2026-12-05_P2-⑪附6_rho阶梯_E12phi035现算自检对旧印面_pricing_gap_ladder6.txt` | `c8c83bf8` | date 20:30:04, header line `governor=powersave MHz=2150.231 loadavg **0.78**/1.19/1.14`, **0.78 clears the <0.8 gate**, 71 rows, table-body checksum `e7672c9a` (pure combinatorics, zero timing ⇒ the header line is only a freshness credential, it enters neither the table body nor its md5; this file's header MHz sits at 2150.231 rather than the 800 line of the earlier files ⇒ exactly the demonstration that the readings do not depend on core contention) | **the same rung re-run with the same parameters and the same seed as `bf49217b`** (`E=12` and `phi=0.35` pinned · `rho` walks 9 rungs × two objectives A/B × 120 synthetic instances per rung · seed and kappa bound untouched), the only independent variable is the device — knife ninety-two turned that cross-archive sentence on the self-check line from a typed literal into a value computed by the file's own Table 3 ⇒ this file exists to put the old print and the recomputed value side by side | 🚨the 36 data rows of the table body are identical to `bf49217b` (the recompute rule returns **0 lines** of difference; that command contains a literal pipe character ⇒ the command itself sits at the end of §4.5 of `paper_short.md`) while the checksum differs (`e7672c9a` ≠ `06b47b08`), **and the two self-check sentences differ too**: the old file prints `比值序 A 侧 1/9、B 侧 6/9` while this one prints side A 1/9 and side B 3/9 (`0/8`·`2/8` after dropping the trivial rung) ⇒ knife ninety-three's "the checksum protects the numbers but not the sentence" gets its first **wrong-number-grade** credential: it is not that both sentences are correct, it is that the old one cannot be computed from this table body. The mean-caliber self-check prints alongside it: side A no worse than the ratio order 2/9 (1/8 after dropping), heat order 9/9, index order 9/9; side B ratio order 4/9 (3/8 after dropping); DP exact solution cross-checked against brute force on 2160 cells |
| `2026-12-05_P2-⑪附7_rho阶梯_E16phi035第三考核位_pricing_gap_ladder7.txt` | `c0883a33` | date 22:12:05, header line `governor=powersave MHz=800.007 loadavg **0.57**/0.95/1.05`, **0.57 clears the <0.8 gate**, 71 rows, table-body checksum `0208653b` (pure combinatorics, zero timing ⇒ the header line is only a freshness credential, it enters neither the table body nor its md5) | **the third assessment position** (`E=16` and `phi=0.35` pinned · `rho` walks 9 rungs × two objectives A/B × 120 synthetic instances per rung · seed `20261204` and kappa bound `64` untouched) — it differs from the two earlier files by one number, `E` (`f45ff08e` is `E=8`, `c8c83bf8` is `E=12`) ⇒ from this file on the `E` axis has a third rung | 🚨the side-A ladder self-check prints **"monotone non-decreasing = yes"** for the first time (inversions **0** of 36 pairs; **0** of 28 after dropping the `rho = 1` trivial rung), while the six archives ahead of it all print "no" on side A (`f45ff08e`·`114c75a9`·`2d3bb494` with 6 each, `b7bc8235`·`bf49217b`·`c8c83bf8` with 1 each) ⇒ the side-A inversion count walks 6→1→0 along the `E` axis; with `phi = 0.35` held, walking `E` over 8/12/16 (`f45ff08e`, `c8c83bf8`, this file) gives a side-A delta mean of 0.0189→0.0277→0.0376 at the `rho = 16` rung and a share of exact-optimum hits of 73%→51%→36% ⇒ "the instances get harder in `E`" is itself monotone. 🚨Neither sentence may be read as the claim holding: still one rho ladder and one `(E, phi)` group, and none of the six "no" files was deleted. The mean-caliber self-check prints alongside it: side A no worse than the ratio order 1/9 (0/8 after dropping), heat order 9/9, index order 9/9; side B ratio order 2/9 (1/8 after dropping); DP exact solution cross-checked against brute force on 2160 cells |
| `2026-12-05_P2-⑪附8_rho阶梯_E16phi050第二个phi考核位_pricing_gap_ladder8.txt` | `97387638` | date 22:34:01, header line `governor=powersave MHz=800.046 loadavg **0.77**/1.18/1.26`, **0.77 clears the <0.8 gate**, 71 rows, table-body checksum `28afed81` (pure combinatorics, zero timing ⇒ the header line is only a freshness credential, it enters neither the table body nor its md5) | **the second axis gets a second point for the first time** (`E=16` and `phi=0.5` pinned · `rho` walks 9 rungs × two objectives A/B × 120 synthetic instances per rung · seed `20261204` and kappa bound `64` untouched) — it differs from `c0883a33` by one number, `phi` (`0.35`→`0.5`), while the seven archives ahead of it only ever walked the `E` axis at `phi=0.35` and `phi=0.60` | 🚨the **yes** that the previous file printed on side A for the first time **does not survive swapping `phi` at the same `E=16`**: this file prints **no** on side A (inversions **1** of 36 pairs; **1** of 28 after dropping the `rho = 1` trivial rung) and also **no** on side B (3 of 36; 3 of 28 after dropping) ⇒ the side-A walk `6`→`1`→`0` of knife ninety-eight is a property of the three points on the single `phi=0.35` line, not a property of the `E` axis; recomputed, the eight archives print `6` / `6` / `6` / `1` / `1` / `1` / `0` / `1` inversions on side A. At the same `E=16`, walking `phi` from 0.35 to 0.5 gives at the `rho=16` rung a side-A delta mean of 0.0376→0.0219 with the exact-optimum hit share staying 36%→36%, and a side-B delta mean of 0.0082→0.0019 with the share 53%→54%. 🚨Neither difference may be read as the criterion becoming accurate once the budget grows: the denominator of `delta` is the all-on-CPU cost and `phi` changes that denominator — on the same rung the mean "share of the exact optimum in the all-CPU cost" falls from 0.2105 to 0.1073 ⇒ the two files do not divide by the same quantity ⇒ across `phi` read the shape only, never the size. The mean-caliber self-check prints alongside: side A no worse than the ratio order 1/9 (0/8 after dropping), heat order 9/9, index order 9/9; side B ratio order 1/9 (0/8 after dropping); recomputed from this file's own Table 3 with the maximum columns and the same tolerance, ratio order A side 1/9 · B side 2/9 (`0/8`·`1/8` after dropping); DP exact solution cross-checked against brute force on 2160 cells |
| `2026-12-05_P2-⑪附9_rho阶梯_E12phi050补2x2角_pricing_gap_ladder9.txt` | `e6b56f34` | date 22:57:23, header line `governor=powersave MHz=3699.507 loadavg **0.79**/1.19/1.24`, **0.79 clears the <0.8 gate**, 71 rows, table-body checksum `e41292ff` (pure combinatorics, zero timing ⇒ the header line is only a freshness credential, it enters neither the table body nor its md5) | **the last corner of the 2x2 gets filled** (`E=12` and `phi=0.5` pinned · `rho` walks 9 rungs × two objectives A/B × 120 synthetic instances per rung · seed `20261204` and kappa bound `64` untouched) — this file differs from `bf49217b`/`c8c83bf8` by one `phi` (`0.35`→`0.5`) and from `97387638` by one `E` (`16`→`12`) ⇒ for the first time all four positions of `{12,16} x {0.35,0.5}` are filled, while the eight archives ahead of it had only walked three sides of that square | 🚨once the corner is filled, the sentence booked by knife ninety-eight that instances get harder as `E` grows **breaks on the `delta` mean**: on the `phi=0.35` side, walking `E` from `12` to `16` gives 0.0277→0.0376 (`+0.0099`), while on the `phi=0.5` side it gives 0.0229→0.0219 (**−0.0010, the other way**); yet at that same place the share where the price order hits the exact optimum goes 51%→36% on **both** `phi` values ⇒ the hit share says harder, the `delta` mean says not harder, **the two columns do not co-move ⇒ this text does not pick one column and speak** (the point booked by knife one hundred was the first example, this is the second). Verdict of this file: side A prints **no** (inversions 1 of 36 pairs; 1 of 28 after dropping the `rho = 1` trivial rung) and side B prints **no** as well (2 of 36; 2 of 28 after dropping); recomputed, the nine archives print 6 / 6 / 6 / 1 / 1 / 1 / 0 / 1 / 1 inversions on side A and of the six distinct `(E, phi)` positions still exactly one — `c0883a33` — prints yes, and this file's own inversion sits between the `rho=8` rung (0.019030) and the `rho=12` rung (0.016381). The ruler boundary comes with it: at the `rho=16` rung the mean share of the exact optimum in the all-CPU cost is 0.2206 (`12`/`0.35`), 0.1351 (`12`/`0.5`), 0.2105 (`16`/`0.35`), 0.1073 (`16`/`0.5`) ⇒ across `phi` read the shape only, never the size. The mean-caliber self-check prints alongside: side A no worse than the ratio order 2/9 (1/8 after dropping), heat order 9/9, index order 9/9; side B ratio order 1/9 (0/8 after dropping); recomputed from this file's own Table 3 with the maximum columns and the same tolerance, ratio order A side 1/9 · B side 3/9 (`0/8`·`2/8` after dropping); DP exact solution cross-checked against brute force on 2160 cells |

---

> 🚨**Data sources this table cannot cover (they are not `results/` archives ⇒ no md5)**: the **LADDER 14-knife
> cumulative bill** (`A/d0 1.758→0.300ms −82.9%` / `C/d0 6.109→0.756ms −87.6%`, cited by leg ③ in §1 and by `fig1`)
> and the two grey diamonds on `fig1` (`+T8` refutation / `+T12b` off by default) = their source is **the LADDER table
> in `OPTLOG §1`** [a cumulative bill ≠ a single verdict table].
> ⇒ it is reconciled **end-to-end, cell by cell, against that LADDER table in `OPTLOG §1` itself** by `make_ledger.py`'s
> `verify()` (🚨 not against `results/`: this row's source *is* OPTLOG and `results/` does not contain it ⇒ saying "reconciled
> cell by cell back into the `results/` archives" is false for this row; any mismatch immediately `SystemExit`s and refuses
> to draw the figure)
> ⇒ "not in this table" = not a single verdict table, **not** "no evidence"; the header sentence "the source of every
> number in the text" has exactly **this one exception**.

### 4.1 The 10 of the 54 `results/` archives (count: recompute) that [did not enter the text] — booked explicitly  [**knife ninety-three · 2026-12-05**: the new archive `2026-12-05_P2-⑪附5_rho阶梯_最大值口径现算_pricing_gap_ladder5.txt` (short code `f45ff08e`, archived verbatim from the run the user executed, header line `loadavg 0.44` clears the `<0.8` gate) enters the archive index above ⇒ one more row there; **it got its citation slot in the text the moment it was archived** (into the last item of §4.5 of `paper_short.md`) ⇒ it does not enter this list and this subsection stays at 10 files; `results/` recomputed = **50 `.txt` archives / 55 files in total**; in the same knife the entry and file counts in the root `README.md` / `README.en.md` / both RESUME pages / `ATTRIBUTION.md` were chased from 49·54 to 50·55 (recompute rule for that sync = `git -c core.quotePath=false ls-files results | grep -c '\.txt$'`)]

> The 8-character short codes appearing in the deliverables are measured in both directions [script gauge: the first 8
> md5 characters of `results/*.txt` against the full text of `writeups/*.md`]: after this round filled in the table
> below = **54 short codes, 0 dangling, all 54 files accounted for** (code count and file count: recompute) [44 cited in the text + 10 booked in this
> section] ⇒ **zero unbooked**; **before the fill-in it was 32 short codes, with 10 files neither cited in the text
> nor booked**. [Wording finalised: **"not cited in the text" is a deliberate choice, "unbooked" is the leak** — the
> two may not be written interchangeably, and the two-meaning phrase "zero citations" may not be used again.]
> Those 10 files are not lost, they were deliberately not cited — but "deliberately not cited" still has to be written
> down, otherwise a reader cannot tell **screened** from **never looked**.

| archive file | md5 first 8 | what it is | why it did not enter the text |
|---|---|---|---|
| `2026-11-20_P0-②_base_4paths.txt` | `85281ac9` | the first four-path run of P0-② (header line `loadavg=0.86`) | **superseded by the next day's clean window** ⇒ the text cites only `5bb8a840` [`date 08:38:54`, `loadavg=0.28`, fuller ROUNDS]; not one row of the old table is touched, it is simply not cited |
| `2026-11-21_P0-③补_metrics_corpus-input_txt_bs512.txt` | `0e0694aa` | **the change-of-corpus robustness round** (same shape as ④c, only the corpus axis swapped) | 🚨**a genuine missed citation**: the finalised conclusion "the tax `5.9x/20.9x/309x` reappears under another corpus, the bf16 knife stays negligible, but the gc=3 member set goes `{0,2,1}→{0,5,2}`" is both the robustness evidence of the quality section and the case for opening P1-② ⇒ it has been added to the "corpus" row of §7 and promoted into its own sub-section **`paper_short §7.1` (cross-corpus robustness)** |
| `2026-11-21_red_after_P1-②_dyn.txt` | `bb210c99` | a red-line regression file (**not a verdict table**) | it answers "do the gates still bite", and the text has no matching claim to hang it on; the red-line section of OPTLOG §3 does have it |
| `2026-11-22_乙-1b_nt扫描_swiglu_bs1-128.txt` | `5088fec0` | the `n_threads` adaptation verdict round (that 6MB/expert setting, 8 cells) | landing point = **⚪ write no rule** [in 7/8 cells the tax of fixed `nt=6` is ≤0.2%] ⇒ the code does not change ⇒ the text has nothing to cite; this round explicitly registered in `blog3 §7` that "this item is finalised ≠ future work" |
| `2026-11-22_乙-1b_nt扫描_decode_bs1-128_clean.txt` / `..._loadavg2.5.txt` | `0c6f77bd` / `556d5e9b` | the same round at the toy shape (2MB/expert), clean run / dirty run | same as above; the dirty run exists only to demonstrate [how a core-grabbing round is blocked by the gates], it produces no conclusion itself |
| `2026-11-22_乙-1c_配对税探针_pairtax_bs1-128.txt` | `38e09710` | the pairing-tax / cross-measurement water-level probe | **different level**: it compares [the same cell under two measurement gauges], not end-to-end ⇒ a different level from the two ledgers in §1/§3, mixing them would invent a false comparison; the conclusion "the tax is in [running the other setting], not in [being present]" is booked in OPTLOG §5.2b |
| `2026-11-22_乙-1d_镜像税_pairtax_gemm_bs1-128.txt` | `8185eadf` | the mirror tax (run in the reverse direction) | same as above; and its "the published C-column ratio is high by `6%~+29%`" has been **narrowed** to `−0.4%~−4.2%` by the same-gauge re-measurement `3840ec53` ⇒ 🚨the text may not cite the pre-narrowing version |
| `2026-11-22_乙-1e_solo口径比值_solopair_bs1-128.txt` | `3840ec53` | the `swiglu/gemm` ratio on the solo gauge (8 cells) | 🚨**a genuine missed citation**: it is the only evidence for "the low-bs true value is 2.2~2.4", and that `3.07x` sentence in §3.1 never carried it ⇒ **this round added it to the §4 index row and to `paper_short §3.1`** |
| `2026-11-22_乙-1f_双峰归因_bimodal_bs4-128.txt` | `fafa6a26` | the bimodality attribution probe (`ROUNDS=21`) | landing point = **D, on account** [bimodality is unrelated to core-grabbing, pool capacity and shot count] ⇒ no positive number to cite; but it **refuted one of this text's own mechanism hypotheses** (the bet on "resident steady state" lost), booked in OPTLOG §5.2e |

　One sentence on how to read it: **1 superseded + 1 non-verdict table + 6 different-level/landing-on-account + 2 genuine missed citations already added this round** (`0e0694aa`, `3840ec53`) + the seventy-first cut's newly archived 1 file (`b5e13add`) **— knife seventy-six correction: that file now has its citation slot in the text (into section four of `paper_short.md`) ⇒ it leaves this list, so the total goes from eleven to ten** + the eighty-fourth cut's newly archived 1 file (the external-validity checkpoint ⇒ the subsection is not written, so it is deliberately not cited) **— knife eighty-five correction: that file now has its citation slot in the text (into section 4.5 of `paper_short.md`) ⇒ it leaves this list, so the total goes from eleven to ten** = **all 10 files accounted for**; "finalised" and
"entered the text" are two different things, but **if you do not write it down nobody can tell which one it was**.

## 5. The P0 wrap-up checklist (OPTLOG §5.1)

| item | status | deliverable |
|---|---|---|
| P0-① real weights | ✅ | the `real_src=` trio + `./run_all.sh real`; the D=576 out-of-bounds read fixed + a poisoned-neighbour check added to the red lines |
| P0-② external baselines | ✅ | four paths × 16 cells + an 8-cell gc sweep (7 clean-window rounds by the user) |
| P0-③ real metrics | ✅ | `bench_metrics.py` → token-level top-1/top-5/KL/TV/ΔNLL/ppl |
| P0-④a data source | ✅ (+ appendix) | `bench_swap.py` three axes in one cell + gate ⓪ cross-code reconciliation over 60 anchors + the second-process evidence |
| **P0-④b writing** | **✅ this directory** | README + 3 blogs + 2 ledger figures (every number points back to an archive) |

---

## 6. P1 follow-up: the placement criterion swapped from [hot] to [unit price] (three verdict tables in the archive)

**In one sentence**: "who is hotter" is a proxy, "who makes int8 pay more KL" is the bill; and that ledger
**is only 8 floats** on this machine — one offline calibration is enough, online re-pricing **changes no decision**
(⇒ the originally planned shadow probe P1-②e is not opened).
The full development is in `blog2_two_walls_placement.md` §8; only the index and the hardest numbers live here.

### 6.1 price = `u_e`, 0 free parameters, endpoints verifiable (`2e7f1cb2`)

`u_e` = the KL measured when only expert e is put on the CPU leg (`gc=E−1`); `kappa_e = u_e / hit_e` = the expert's own
body error. Three poles that **fit no coefficient at all** are compared on "predicted KL ÷ measured KL" (23 cells
within a segment):

| pole | within-segment Spearman (readme / input.txt / drift) | cross-segment 23-cell ratio |
|---|---|---|
| M0 coverage traffic % (the old criterion) | +0.98 / +0.98 / 🚨**+0.60** | geometric mean 1.03, range **0.15~1.86** (22/23 inside [0.5,2]) |
| **M1 unit price `Σu_e`** | **+1.00 / +1.00 / +1.00** (n=9/10/6) | geometric mean **1.01**, range **0.92~1.11**, **23/23** |
| M2 old-gauge L2rel% | +0.98 / +1.00 / +0.71 | — |

The additive endpoint (harder than a correlation coefficient): **all-CPU measured KL ÷ `Σu_e` = 0.902 / 1.070 / 0.920**.
The reference row (swapping to the MoE itself, red line ② must print it together): KL `8.306e-02 / 8.586e-02 /
1.265e-01` = **1585x / 2263x / 2798x** that segment's worst setting.
The harshest cell: when the CPU leg holds only `{7}` (0.1% of traffic) M0 gives just **0.15x** of the measurement
(underestimating by 6.7x) ⇒ for a counting-type quantity the error shifts systematically with member identity,
**and no amount of coefficient tuning saves it**.

### 6.2 The verdict after swapping the pole (`3ce6836d`, 11 policies × 3 phases = 33 rows in one cell)

| segment | price-optimal roster (measured KL) | coverage-optimal roster (the old "floor" setting) | difference |
|---|---|---|---|
| readme | `{0,2,3}` = 9.370e-06 | `{0,1,2}` = 9.711e-06 | coverage-optimal is **3.6% dearer**, while it covers 73.1% > 66.8% of traffic |
| input.txt | `{0,2,5}` = 6.145e-06 | the same set | tie |
| drift | `{0,2,3}` = 1.301e-05 | `{0,5,6}` = 2.079e-05 | 🚨**1.60 times dearer** |

⇒ **in all three segments the price-optimal roster is exactly the gc=3 roster with the smallest measured KL**; the
"floor" in the old documents should be renamed [coverage-optimal setting], and `KL/floor < 1` is now a
**legitimate reading** (no longer the illusion of "the engine broke through the lower bound").
⇒ start-up / god's-eye `{0,2,1}` is **not** price-optimal in any of the three segments: `price gap` =
**8.6% / 44.1% / 21.7%**.

**Quantitative self-proof** (`27f8c744`): for that `{0,2,5}→{0,2,3}` migration the criterion printed a
**predicted 8.0% drop** before firing, and the measured drop was **7.99%**; `price_cal@input.txt` printed a price gap
of **30.3%**, while the archive arithmetic says **30.43%** was available; the price-optimal cell's `M1÷measured` =
**0.92 / 1.01 / 1.01**.
⇒ `thr_rel=5%` (a single migration measures 13.8~22.8ms = **2.6~4.4 frames**) became a cell-by-cell verifiable
numerical criterion instead of a slogan.

**Cross-domain**: the mean cross-segment Spearman of `kappa_e` is **+0.16** (−0.38/+0.76/+0.10) ⇒ **you cannot look up
one kappa table across corpora**; the `u_e` ranking is far more stable (+0.62/+0.88/+0.81) ⇒
**look up `u_e`, never bare kappa**.
`price_cal ≡ price_hit` (final member set and KL identical bit for bit) ⇒ online re-pricing changes no decision; the
only gap is the change-of-corpus cell (KL/A 0.85 vs oracle 0.59), and the replacement =
**keep one 8-float price table per domain, offline**.
🚨 cross-policy p50 in dyn rounds is **unreadable** (noise floor 15~39%: no rotation between policies + desktop core
grabbing); only the mechanism column and the quality column may be read.

### 6.3 Drift and migration: in **this project's four attempts** dynamic placement was never validly assessed even once (an honest account)[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.] [**public-face, newest cut: now = six decision trees / six bookings** (r7 `e9b4e554` is new = `M0⁗` the sixth) · not one character of the old heading moved]

**Conclusion first**: every **quotable** gain this project has about placement comes from **a one-off placement at
start-up** (choosing the resident set by the unit price `u_e`), not from "moving experts along with the traffic drift".
That conclusion was not designed in, it was forced out by two tables:

| archive | the fact | how to read it |
|---|---|---|
| `d9d54f5b` (dynpair r2, n=25) | **0 decisions per arm in the scoring round** (A1/A2/A3/C1/H1/H2 all 0 times/0ms) | that "saves 20%~27%" in the earlier dyn tables happened **outside the scoring round**, and can only be read as [a one-off placement at start-up] |
| `48499173` (drifttrack r4, n=48) | the scoring round did fire (H1 144 times/2208ms, H2 96 times/1489ms), but **the three questions may not be read** | having decisions ≠ being assessed; assessment requires the ruler to pass its preconditions first |

**Four pre-set decision trees, four times all died on [the ruler's preconditions]; the question was never read once**[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.] [public-face, newest cut: now = **six trees / six bookings**, r7 is the last row of the table below · old wording kept, not deleted]
(every criterion was written before the run and never changed afterwards):

| knife | archive | landing point | the only red item (all other preconditions green) |
|---|---|---|---|
| r1 `§5.2i` "K tree" | `c299b2b9` | **K0** on account | c the null control `bottom_pair 6.91%` > TARGET=5.0% (and e also red: O1 stars passed = []) |
| r3 `§5.2i附` "K′ tree" (sharpening the ruler, only the ruler changes, not the question) | `96ecadf1` | **M0 second time** on account | e′ O1 ★2 blocks = [] (paired `[1.0291, 0.5748, 0.6811]`); bottom_pair 4.18% meets the bar but **bottom_seq 16.00%** ⇒ threshold 32.0% |
| r4 `§5.2i附2` "K″ tree" (changing the gauge: per-block p50 → block sum) | `48499173` | **M0″ third time** on account | c″ `bottom_pair 8.41%` > TARGET=5.0% (n=48 ≥ N_MIN=45) ⇒ pairing threshold **16.8%** |
| r5 `§5.2i附3` "K‴ tree" (changing the apparatus: replication unit shots→processes + randomised arm-creation order) | `1f69a7cb` | **M0‴ fourth time** on account | c‴ cross-process `bottom_pair` **median 5.05%** > TARGET=5.0% (short by **0.05pp**) — the other a‴/b‴/d‴/e‴ green together for the first time |
| r6 `§5.2i附6` "K⁗ tree" (changing the pairing unit: cross-instance → legs-off/legs-on of one instance + equal-amount remounting) | `4e6c652d` | **M0⁗ fifth time** on account | 🚨three reds: `f⁗` `lag⁗` median **7.69%** > TARGET=5.0% ⇒ threshold⁗ **15.4%**, `g⁗` `σ_T` **0.0804** = 3.65× the decision-point spacing, `d⁗` the positive control fails the per-block majority ⇒ the question is fully masked (`MASK=True`); ⭐`c⁗` `bottom_pair⁗` median **2.94%**, green for the first time in six rounds |
| r7 `§5.2i附6` the **same** "K⁗ tree" moved onto **a second physical machine** (code name `B3`; the criteria and `ROUNDS=48` not one character changed ⇒ 🚨this is **not** touching the ruler a seventh time and **not** adding a fifth round of samples) | `e9b4e554` | **M0⁗ the sixth** booking | the one true red = `g⁗` median `σ_T` **`0.0391` = `1.78×`** `SPACING=0.022` (the lowest of six rounds; history series `3.9x → 3.65x → 1.78x`, **still `> 1`**); `c⁗` `底_pair⁗` **`1.02%`** and `f⁗` `滞后⁗` **`2.54%`** **both turn green** ⇒ threshold⁗ goes from `15.4%` to **`5.08%`**; the printed red of `d⁗` = an instrument defect (a), **not a reason for the landing** |

(r2 `3efbe364` is the **apparatus-void round**: gate ⑥ 1027/1029 was in fact false red from the predicate of fix ⑰ not
being updated, measured hard red 0 + transient 2, lands M0 **not ratified**, kept only as a process file.)

(r6 `4e6c652d` is **the only table where the bottom passes and the red is somewhere else**: for the first time the red items of the five rounds
no longer fall on `bottom_pair` but on **the cost the pairing method carries itself** (`lag⁗ 7.69%` ⇒ threshold⁗ 15.4%) and on **the error band of `T`** (`σ_T` = 3.65× the decision-point spacing).)

(r7 `e9b4e554` is **the first of the six rounds that was not produced on machine A**: the same ruler, the same `K⁗` tree, a second physical instance; the md5s of the 11 code files match verbatim on both sides, and so does the md5 of the 24000-character corpus.
What it changes is that the verdict 'unfit' stops being **the bill of one machine** and becomes **the bill of this ruler**: after the machine change `σ_T / decision-point spacing` went from `3.65×` to `1.78×` (the lowest of six rounds) **and is still red** ⇒ the red item is no longer just 'this A machine is bad'.
🚨Five **printing / masking defects** are registered in the same breath (none of them is fixed in code — fixing one = touching the ruler a seventh time): (a) `d⁗` has its direction hard-coded, (b) the audit line and the criteria do not share a source, (c) a process-level masking gap (the `D1` decision counts still print under `MASK`), (d) the landing corollary prints a **delivery** as a 'refutation' (the comparison never stripped `⁗`), (e) the landing reason printed 'booking [the fifth]', which was hard-coded in the previous round ⇒ **it is in fact the sixth; the r7 registration sections of this face's ledger and the main line's ledger are authoritative**.

**r4's real output = the first time the cause of death was refuted from "sampling noise" and shown to be [a fixed
arm-identity effect]**. Four pieces of evidence:

| no. | evidence | numbers |
|---|---|---|
| `甲` | the null-control arm A2 is systematically faster than A1, and **the forward and reverse rounds agree in sign in every block** | A2/A1 across three blocks **−8.4 / −7.5 / −4.1%** [forward −8.9/−8.2/−7.5, reverse −7.9/−6.7/−0.6] |
| `乙` | the second null-control arm A3 points the same way | A3/A1 across three blocks **−2.6 / −0.7 / −1.6%** (all three blocks negative; 🚨the per-block forward/reverse sign agreement only holds for A2) |
| `丙` | two arms that **never migrate** "collect for free" in the net-gain column | A2 **+23.0** / A3 **+4.5 ms/shot** (physically impossible: they never moved a single byte) |
| `丁` | once each arm's **own** cross-block geometric mean is divided out of the position curve, only the position term remains | residual **±2~3.6%** ⇒ that 8% is not on the position axis, it is a **fixed offset** drawn when the arm instance was created |

⇒ this 8% **does not eat shots** (r2 up to n=25, r4 up to n=48, neither moves it), **does not eat the estimator** (both
the p50 and the block-sum ruler sit near 8%), and **same-process pairing cannot remove it** (both sides of the pair are
the same arm instance). ⇒ a third round of added shots must still die, so after r4 **the added-shots road was closed**.

**r5 pushes the characterisation one step further: the attribution changed.** r5 (`1f69a7cb`) swapped the replication
unit from "shots" to "processes" (NP=5, 48 shots each) and randomised the arm-creation order: **`bottom_pair` median
8.41% → 5.05% (halved, but not through 5%)**, per process `[5.81/5.03/7.42/5.05/4.73]%`, same-configuration
instance-offset calibration **`σ_inst≈1.6%`**; diagnostic `乙` "the offset follows the arm-creation position" was eaten
by the range `[−4.32~3.89]%` (before A1 `+0.02%` vs after A1 `−1.13%`). ⇒ so it is not **arm identity** but
**one-off per instance** (the piece of memory allocated on the k-th go): **it does not eat shots, does not eat the
estimator, does not eat the arm-creation order, and does not eat the process count** — shuffling and switching
processes only **redistribute** the offsets between instances. (This round's `甲`/`乙`/`丙` diagnostics are the
corroboration column at the end of the combiner, **they do not enter the criterion**.)

**What changing the gauge won and did not win** (r4's only independent variable = the estimator; criterion numbers and
apparatus unchanged to the letter):

| item | r3 (per-block p50) | r4 (block sum, main ruler) | reading |
|---|---|---|---|
| bimodal cells | 11/21 | **0/21** (the main ruler's ★2 detail is empty) | ✅ it worked: migration spikes get spread over the whole block sum |
| bottom_seq (position term) | 16.00% | **6.94%** | ✅ it worked: ÷2.3 |
| bottom_pair (arm-identity term) | 4.18% | **8.41%** | 🚨 does not move: threshold 16.8% still > 2× TARGET |
| the two rulers in the same round, side by side | — | sum 8.41%/6.94% ↔ p50 8.10%/8.13% | changing the gauge compressed the position term, not the arm-identity term |

**The ceiling anchor is corroboration only, it does not enter the claim**: `O1` (a probe that knows the answer with zero
reaction latency, but pays the same flip) `GAIN = 0.6866` ⇒ **ceiling 31.3%** for placement gains on that drift
corpus; `H1 T = 0.64` (3.00 decisions/shot, `T_k = 0.88/0.67/0.63`, reaction latency 16/24 frames, flip 45.99ms/shot,
true net +51.68ms/shot), `H2 T = 0.34`. Cross-round T = 0.86 → 0.84 → 0.64 → **0.578** (r5's cross-process median);
r5's `O1 GAIN = 0.7285` ⇒ ceiling **27.2%** (the same order as 31.3% = the same corroboration reproducing at the
cross-process layer).
🚨 every one of those numbers comes from **the ruler whose preconditions did not pass**; they can only be read as
"machine health + a mechanism clue", never as "adaptation works".

**Disposition** (per hint ④ written before the run in the K″/K‴ trees): on account for the third time ⇒ this machine's
"BLK=24 frames + TARGET=5%" ruler is ruled [**unusable**]; r5, which changed the apparatus, landed on account **a
fourth time** ⇒ that verdict is **restated for the fourth time**. The direction of B1 (change the apparatus) is
supported by the data (−3.36pp) but is **not enough**, and the remaining gap is already outside what "buying a bit
more repetition" can solve: **B5 (folding instances into a repetition layer) was killed by offline arithmetic in `OPTLOG`
`§5.2i附4`** — `k=3` resident machines can buy the precondition to `P(green)≈98%`, but the `±1σ` of the question's `T`
is still **3.9x** the distance between decision points (resolving it needs `k≈47` ⇒ 329 resident machines ⇒
RSS ≈57.9GB = physically impossible), and **the killing point is not the working set** (21 machines ≈5.8GB / 22GB
available) but the structure "cross-instance pairing + denominator inflation". **B2 (a real drift corpus) was killed by
a zero-cost pre-check in `OPTLOG` `§5.2i附5`** — the pre-check probe only reads gate histograms, builds no arm, times
nothing ⇒ **it enters no record**, and its route verdict is "the stimulus of a real corpus may itself not exist"
⇒ **no ticket was filed and no measurement was produced**. ⇒ to touch measurement again only **B3 (change machine) /
B6 (same-instance switch, newly registered, touching it = touching the ruler for the sixth time)** remain, and both
need the user's nod.
🚨 Boundary: no added shots, no lowering of `TARGET=5.0`/`T_LO=0.60`/`thr_rel=0.05`, not one old table touched,
`swapper` still defaults to `"sync"`.

**Fifth re-statement (added 2026-11-30, evidence `4e6c652d` = `§5.2i附6`, the B6 same-instance switch round)**: B6 changed the pairing unit from
"across instances" to "[legs-off / legs-on] of one and the same instance", and the cross-process median of `bottom_pair⁗` fell from `5.05%` to
**`2.94%`** ⇒ **`c⁗` green for the first time in six rounds**; that much was bought. But the landing point is still **M0⁗ = the fifth booking**,
because the red items became **the cost of the pairing method itself**: `lag⁗` median **`7.69%`** > `TARGET=5.0%` ⇒ the pairing threshold⁗ is
pushed up to **`15.4%`** (above r5's ≈10.1%); the median `σ_T` **`0.0804`** = **`3.65×`** the decision-point spacing `SPACING=0.022`
(r5 was 3.9x ⇒ only a 6% drop)

> **[erratum · the 45th knife]** In the sentence above, writing r5's threshold as `≈10.1%` is **the wrong gauge**: that is the **lowest
> single-process value** among r5's five processes (p4, evidence `1f69a7cb` L2598); the r5 number on the same gauge as r6's cross-process
> `threshold⁗` is **`threshold‴ = 11.8%`** (`1f69a7cb` L3455) ⇒ the correct rise = **`11.8% → 15.4%` (+3.6pp)**, not +5.3pp (on the "median of
> the per-process thresholds" gauge it is `14.1% → 15.4%`). **The conclusion does not change**: the bottom went down and the threshold went up,
> neither the landing point nor the number of bookings moves. Note also that the two thresholds only share a slot in the formula — the
> dominant term changed its name (r5 = the rank bottom `bottom_order` / r6 = the migration lag `lag⁗`), they are not the same physical
> quantity. Not one old character is deleted; ledger: `OPTLOG` §5.2z14. [correction by the 46th knife: this line originally wrote r6's dominant
> term as `threshold⁗` (that is the name of the **threshold**); the archive's own name is `lag⁗` = `4e6c652d` L2665; the same mistake in three
> deliverables is corrected together, ledger: `OPTLOG` §5.2z15]

⇒ **"changing the pairing unit compresses the error band of T" is directly refuted**: the resolution bottleneck of `T` is not the pairing unit.
🚨The uglier item: **the extra-criterion prediction that B6 actually wanted to buy** (the cross-process spread of `T` should collapse relative
to r5) **is judged "not evaluated"** — landing on `M0⁗` triggers the mask, so the per-process values of `T` are covered together with the
question ⇒ the r5 reversal to a "one-off per-instance offset" is **neither confirmed nor refuted**. ⇒ **the verdict that this machine's ruler
is [unfit] is re-stated for the fifth time**, and this was the cleanest characterisation of the five rounds (the bottom already passes, the red
sits in the pairing cost and in σ_T). **B6 is consumed here**: it = the sixth and last time the ruler is touched ⇒ **the only way back to
measurement is B3 (change the physical machine, archived as shelved: there is no second machine available)**; and the `d⁗` red turned out to be
a direction-gauge defect in the combiner's cross-process implementation (the positive control is slower with its leg on by design, yet was
required to be "faster"), **which does not affect the landing point** (`f⁗/g⁗` are red independently); it is registered as a `fix ⑲` candidate,
but **fixing it = touching the ruler for the seventh time = forbidden**.

**Sixth re-statement (added 2026-12-02, evidence `e9b4e554` = `§5.2i附6`, the B3 change-of-machine repeat round r7)**: B3 took **the same ruler and the same `K⁗` tree** (the criteria `TARGET/T_LO/N_MIN/NP_MIN/TAX_MIN/BIM_THR/SPACING` and `ROUNDS=48` not one character changed
⇒ 🚨**not** touching the ruler a seventh time and **not** adding a fifth round of samples) to **a second physical machine**, and the landing **did not move one step**: still **`M0⁗` = booked [for the sixth time]**, and the `PREDICT6` landing written before the run was delivered. But **the cause of death moved position for the sixth time, and it got narrower**:
`底_pair⁗` cross-process median **`1.02%`** (per process `[0.88~1.67]`, `n=[48,48,48,48]`, `NP=4`) = the lowest floor of six rounds; `滞后⁗` median **`2.54%`** (`[1.62~3.26]`) is **below `TARGET=5.0%`** ⇒ `c⁗` and `f⁗` are **both green**.
🚨**the costliest refutation sits exactly in `f⁗`**: the load-bearing column of `PREDICT6` bet that '`滞后⁗` is truly red — a clean machine cannot buy away the asymmetry of who runs first' (measured on machine A in the previous round: `7.69%`); the second machine bought it to **`2.54%` ⇒ it turned green ⇒ that bet was wrong**;
the rank residual did not disappear but is no longer above the threshold. ⇒ **From now on this project has exactly one reason for its landing point**: `g⁗` median `σ_T` **`0.0391` = `1.78×` `SPACING=0.022`** (`σ_T / spacing` walks monotonically `3.9x → 3.65x → 1.78x`, still `> 1`).
`MASK` is still `True` ⇒ 🚨**not one of the seven numbers of the question is read or printed**, and r5's re-rank to a 'one-off per-instance offset' is **judged not evaluated for two rounds running** (neither established nor refuted); that off-criteria prediction (the cross-process scatter of `T` ought to collapse) **is still not evaluated as well**.
What stays visible under `MASK` is used only to show that **the new pairing does see real effects**: positive control `P1` per block `+131.70% / +83.62% / +42.92%` (★2 `3/3`), upper-bound anchor `Q1` per block `+0.11% / −26.93% / −22.46%` (★2 `2/3`).
⇒ **the wording of the verdict moves forward (old wording kept)**: it used to read 'this machine's ruler is unusable'; it should now read '**this ruler fails on two physical machines; the only red left is the error band of `T`**'; 🚨**it may not be written as 'the ruler has been polished clean'**
(the green of `c⁗`/`f⁗` only means 'repeatable inside one instance and cheap to pair'; the resolution of `T` is still short by `1.78×`); 🚨**the `d⁗` defect may not be used as a reason for the landing**; 🚨**re-running on the grounds that 'the `d⁗` red is false' is not allowed either** (`g⁗` has nothing to do with it — a re-run must land on `M0⁗` again).
⇒ one more stale wording registered: the sentence above this section saying 'there is no second machine available' **expires as of this cut** — **`B3` has been spent** (the sixth booking is what it produced); the old words stay but **may not be copied again**, and the main line has no runnable measurement left.

---

## 7. Limitations and future work (the honest version, no sugar-coating)

| category | specifics | impact |
|---|---|---|
| **corpus** | out-of-domain readme pastiche, **no held-out ppl** (`CORPUS=/path/to/wt2.txt` and it gets swapped the moment it arrives). ✅**The relative conclusions have been re-measured under a second corpus** (`0e0694aa`: second corpus = Shakespeare dialogue, 7314 token; the placed-wrong/placed-right tax `5.9x/20.9x/309x` reappears, the bf16 knife stays negligible); but the gc=3 resident member set changes with the corpus from `{0,2,1}` to `{0,5,2}` ⇒ on the small-gc end "static placement done right" is a function of the corpus; neither corpus is **strictly held-out** | absolute ppl is meaningless; the quality section reports relative quantities only (red line ②); across corpora only the **relative quantities** survive, the absolute scale does not; the standalone sub-section is **`paper_short §7.1`** |
| **the judge** | the judge is a same-architecture 8-choose-2 **fp32 dense MoE**, not the real SmolLM model | "swapping to the MoE itself" already costs 668~871x ⇒ this table's KL can only be read between gc settings and between dtypes |
| **the judge can be born dirty** | the judge `P` is born dirty: r3 phase-2 `\|P\|absmax=5.85e+19` ⇒ the reference KL was pushed to `2.564e+11` while **top-1 did not move a character**, the in-process gate ④ cross-difference is 0, and gate ⑨ still printed "33/33 quotable" | **the quality column of individual segments is void as a whole**; only the [reference-side absolute red line] + cross-bench archive reconciliation can catch it (methodology 36). The root cause is not settled; a probe is attached |
| **unit price across domains** | the mean cross-segment Spearman of `kappa_e` is **+0.16** (`u_e` is +0.62/+0.88/+0.81) | going live means **keeping one 8-float price table per domain**; re-pricing by online hits changes no decision ⇒ a shadow probe has no payoff |
| **sample resolution** | ✅**catch-up run is in the archive**: the `BS=512` quality table `13f8740c`. The remaining problem is only in the bs=1/128 cells: the top-1 denominator is that cell's bs, T=128 gives only **0.78pp**, T=1 is a **single-token coin** | the bs=512 setting's resolution **0.195pp** is usable; those bs=1 rows are still only readable for the order of magnitude of KL/TV |
| **the cross-process axis** | methodology 26 was just established: absolute values have second-process evidence only at bs=128, not at bs=1/32 | the 3 bimodal cells (all in bf16, where the CPU leg is heavy) get an interval, not a point |
| **the noise floor** | A 2~3%, C 8~18%; point-to-point exclusivity ⇒ small differences between adjacent gc are not readable | the only pairing in the tables is that dtype knife, and it still has to pass `配对可用` (pairing-usable) |
| **one-off per-instance offset** (in r4 it was called "fixed arm-identity effect", **r5 reversed the verdict**) | r4: different arm instances of the same configuration differ stably by **≈8%** (`48499173`); r5 (`1f69a7cb`): cross-process + randomised arm-creation order gives median **5.05%**, `σ_inst≈1.6%`, per-process worst cell `Δ%` range **4.73~7.42%** ⇒ it does not eat shots (n=25→48), does not eat the estimator (p50/block sum), does not eat the arm-creation order, **and does not eat the process count** | 🚨**this machine cannot resolve arm-to-arm differences below ≈5~7%** ⇒ on **this machine** anything smaller than that claiming "X is faster than Y" may not be read; the "BLK=24 + TARGET=5%" ruler is ruled [unusable], **verdict (fourth time)**. **B5 is killed by offline arithmetic**: `k=3` can buy precondition green (`P≈98%`) but the landing point stays unresolvable (the ±1σ of `T` = 3.9x the decision-point spacing; resolving needs `k≈47` = 329 instances = physically impossible) ⇒ all three ways of buying (more shots / more processes / more instances) are closed together. What transfers is the **measurement method** (pre-set decision tree + null control + per-instance offset check), not the numbers on this machine **🚨[added 2026-11-30 for r6 `4e6c652d` · status = not evaluated]**: B6 wanted to test this attribution with "same-instance legs-off/legs-on pairing", but that round landed on `M0⁗` ⇒ the question was masked together with `T` ⇒ the reversal is **neither confirmed nor refuted** ⇒ citing it may only say "r5's reversal, the test never ran"; fifth re-statement of the final verdict. ⇒ r7 (`e9b4e554`, B3 changes the machine) is **still judged 'not evaluated'** (`MASK` was in force for two rounds running) ⇒ this row stays 'neither confirmed nor refuted' and the text may not treat it as established |
| **the dense tax** | ✅**fixed** (乙-2d traffic-sparse batching landed): zero-traffic experts per frame **35.8→3.6us(fp32, ÷9.9) / 20.6→1.8us(bf16, ÷11.4)**; after batching the bs=1 best **0.184ms** is **34.1%** faster than the same slice pure CPU `0.279ms` | landing scope = segmented: bs=1 uses traffic, bs≥32 uses cat (at bs=128 traffic loses badly, **+238.3%** `25746271`); evidence `64436f8a` / `f17fc0d0` / `25746271` |
| **placement rule v2** | ✅delivered and it is the default (`v2 = unit price + compute wall`): over four cells at bs=32 on average **2.8%** dearer, at bs=128 **4/4 hits on the global optimum, average excess 0.0%** (v1 was 61.3% / 114.6%). 🚨**still not fixed**: the two bs=1 cells `A fp32 +7.0%`, `C fp32 +8.1%` (the bf16 side +0.0%) — bs=1 has only 2 slots so the rule's inputs degenerate, and widening the tie_band is not the antidote; also the GPU leg lacks a bs compute term | the old price of a placed-wrong setting (v1 era) measures short by **+101~106%** for fp32; the two bs=1 cells must be cited as [known to be non-optimal for the rule], never as the engine's price |
| **unmeasured item: natural drift on real text** | "how much would picking the best member per segment actually save on a real corpus" **has never been measured** — only a **zero-cost pre-check** was done (`scan_drift.py`: reads gate histograms only, builds no arm, times nothing ⇒ **enters no record, cashes in nothing**), and its route verdict is "the stimulus itself may not exist, and the one-off price tag far exceeds the amount that could be eaten" ⇒ **no ticket filed** | 🚨this text gives **no conclusion, positive or negative,** on "the gain of dynamic placement on real text"; the ceiling anchor that is in the archive **belongs to synthetic drift only**, and its verdict round did not pass its preconditions (corroboration only) ⇒ this line is registered as an **unmeasured item**, not written up as a negative result |
| **scale and parallelism extrapolation** | every measurement = **one machine, one card, `E=8`/top-2, the 135M shape, 7244 tokens of out-of-domain activation**; no multi-GPU, no NCCL, no all-to-all of expert parallelism (EP), no 64+ experts, no downstream task | this text is **single-machine heterogeneity metrology + a placement criterion**; for "tens to hundreds of experts / multi-card EP / much larger models" these numbers **do not apply by even one word**; 🚨this text **compares no number against any published MoE inference system** (not run = not in a table); things like KTransformers are to be read as **motivation** only |
| **reproducing on another machine** | the **only** way to turn the cause of death "this machine cannot resolve arm-to-arm differences of ≲5~7%" is **to change the physical instance**; there is no second machine at hand ⇒ **not done**. The four layers of repetition this machine can buy (shots `n=25→48` / estimator `p50→block sum` / randomised arm-creation order / process count `NP=5`) **were all bought out in r1~r5**; the preliminary probe `probe_b3_machine.sh` is in the archive | "this ruler fails" is a conclusion about **this machine + this apparatus**, **not a universal negation**; for the real gain of dynamic placement see the **unmeasured item** row |
| **this machine's constants** | 42GB/s, 250GB/s, 12MB L3, no VNNI, 6C/12T, desktop core-grabbing | the numbers belong to this machine; what transfers is the **conclusions and the method**, not the numbers |
| **P2 frozen** | int4, biased packing, VNNI, register blocking, the gc-times-bmm fused graph for `down`, large-bs/prefill tuning | all of it is either on the refutation list or only done with a P0 backstop, see OPTLOG §3/§5.3 |
| **fp16** | at the toy scale the swiglu intermediate magnitude overflows to nan=223; the overflow did not reproduce on real weights | the only candidate left is bf16 (has an exponent width, 8-bit mantissa) |
| **the amplitude of the synthetic drift is fixed** (it is not a free parameter); "raise the amplitude and re-judge" is registered as **will not do** | synthetic drift = [the two blocks' god's-eye members all differ] + a zero-reaction-latency oracle ⇒ it is already the ceiling of that question. The reason for not doing this control is **constructive**, not an omission: ① the precondition `bottom_pair` measures **the null-control arms that never fire**, so it is **independent of** stimulus amplitude — bigger drift cannot buy precondition green; ② "would a large effect be resolvable" was already answered by the positive control C1 **passing the stars in 3/3 blocks** (`3efbe364`/`96ecadf1`) | this text **does not claim** "dynamic placement never pays at any amplitude", it is answerable only for **this apparatus at this amplitude** (an amplitude real text does not reach); the derivation is in `paper_short.md` §6.5 |
| **data sources not in `results/`** | the LADDER 14-knife cumulative bill and the two grey diamonds on `fig1` come from **`OPTLOG §1`** (a ledger table, **no md5**) | the **only exception** to the §4 index header's "the source of every number in the text", registered explicitly below the §4 table; reconciled end-to-end, cell by cell, against **that `OPTLOG §1` table itself** by `make_ledger.py verify()` (**not** against `results/`) |

---

## 8. Reproducing (hard constraint: only this one machine, only this one interpreter)

```bash
cd <repo root>
# short names: red | real | base | metrics | swap | swiglu | dtype | t14 | dyn | err | decode | dynpair | swapcost | drifttrack
BS=1,32,128 GC=0,1,3,5,7,8 DTYPES=fp32,bf16 ROUNDS=7 ./run_all.sh swap   # the three-way exchange table
BS=128 GC=0,1,3,5,7,8 DTYPES=fp32,bf16 ROUNDS=7 ./run_all.sh swap          # second-process evidence (must be a separate process)
BS=1,32,128 GC=0,3,5,7,8 DTYPES=fp32,bf16 ROUNDS=3 ./run_all.sh metrics    # quality table (deterministic quantity, ROUNDS only proves gate ④)
# P1-②c the unit-price table (66 cells, slow) / P1-②d the criterion verdict round (33 rows, fast) —— both need loadavg<0.8
BS=512 PHASES=readme,input.txt,drift ROUNDS=1 ./run_all.sh err
GC=3 BS=512 FRAMES=64 PHASES=readme,input.txt,drift POLICIES=static_A,shuffle,static_p1,static_C,naive,hyst_1x,hyst_2x,hysteresis,price_cal,price_hit,price_orc ./run_all.sh dyn
# the `P1-②附` series (each needs header-line loadavg<0.8 to be admitted; verdict tables are run by a human who pastes the full text)
ROUNDS=25 ./run_all.sh dynpair      # ruler calibration: three arms on the same placement rotated + forward and reverse order (≈2min)
ROUNDS=3  ./run_all.sh swapcost     # migration price tag: sync vs async_staged (≈3min)
# the `§5.2i` series (drift tracking, 7 arms x 3 blocks x 24 frames, n=ROUNDS per cell; this is exactly the one r4 used)
(date; ROUNDS=48 NP=5 ./run_all.sh drifttrackN) 2>&1 | tee /tmp/p1i_drifttrack_r6.txt   # ≈40min; **per-process** header-line loadavg<0.8 to be admitted (next round number r6; B2/B5 are killed ⇒ it runs again only if B3/B6 get the nod)
(date; ROUNDS=48 NP=4 ./run_all.sh driftonoff) 2>&1 | tee /tmp/p1i_driftonoff_r6.txt   # ✅run completed on 2026-11-30 = verdict table `4e6c652d` (four processes, wall clock 366~402s + idle-gate waits ⇒ ≈33min end to end)
# 🚨[correction registered 2026-11-30] the drifttrackN line above was a [stale recipe] left over before B6 started (both the round label r6 and the script name are wrong): B6 used driftonoff / NP=4 / tee name p1i_driftonoff_r6.txt.
#    and **B6 may not be re-run** (it lands on M0⁗ ⇒ a re-run must land on M0⁗ again; "d⁗ is a false red" is not a ground for re-running). The only way back to measurement is B3 (change machine), and it needs the user's nod.
# ✅2026-12-02 the user ran it the same way **on B3 (the second physical machine)** = verdict table `e9b4e554` (body md5 `f7524647` once the 3 identity-declaration lines are removed): command = `ROUNDS=48 NP=4 ./run_all.sh driftonoff` (inside the archive `OUTD=/tmp/don_b3`, and it **must** start from `~/b3root/…/glu_variants/` — a deep replica, see the `PROJ_ROOT` root cause registered in this face's ledger `OPTLOG §5.2z23`)
#    ⇒ lands on **`M0⁗`, the sixth booking** (the one true red is `g⁗`). 🚨This table **may not be re-run either**; the previous round's `B6` and this round's `B3` are both spent ⇒ the main line has no runnable measurement left (touching the ruler a seventh time is banned), only ledger tails remain on the table.
```

- The interpreter **must** be `/home/adomlans/miniconda3/envs/dl_lab/bin/python`; **no matplotlib, no network** ⇒ the two figures are hand-drawn with PIL.    🚨**"no network" holds only for HF (erratum 42)**: measured today `pypi.org` = **HTTP 200** while `huggingface.co` = **Connection refused** ⇒ the correct wording = **HF unreachable** (weights and corpus must stay local), **PyPI reachable**; also the receipt "running the committed script reproduces the committed PNG byte for byte" **holds only on `Pillow >= 11.0`** (measured per version: `11.0.0 / 11.3.0 / 12.2.0 / 13.0.0` are byte-identical to the committed files, while `9.4.0` and `10.2.0/10.4.0` each form their own family).    🚨**Erratum (old text kept)**: that clause is **incomplete** — there is a second variable, the language subtag of `LC_CTYPE` (`LANG` or `LC_ALL` pointing there counts too) ⇒ the full condition = an acceptable `Pillow` **and** a non-CJK `LC_CTYPE`; the drawing script now pins it to a plain C locale right after import ⇒ **this receipt no longer depends on the environment**. The byte families and the per-version table are in the two Chinese log sections on the attribution correction and the closed case (no old table was touched).
- Admission gate for timing tables: header line **loadavg < 0.8**, `ROUNDS ≥ 7`, same-process rotation pairing + p50, **min-of-N forbidden**.
- Verdict tables are **run by a human who pastes the full text**; anything the model runs itself (smoke/attribution/diagnostic) is marked "does not enter the record".
- The **one-command version** of the six gates = `bash tools/run_gates.sh` (structure / traceability / alignment / ledger reconciliation / claim scope / counts ⇒ one aggregated exit code, and it exits 1 by itself when anything is red); the gate scripts themselves live in `tools/` ⇒ every green light in this repository is re-computable **inside the repository**, not only on its author's machine. 🚨**The one exception, on purpose**: the privacy gate is deliberately **not** shipped — reason in `../ATTRIBUTION.md` §3 item ⑥.

---

## 9. Going deeper (3 blogs + 1 short paper)

| piece | topic | in one sentence |
|---|---|---|
| `blog1_measurement.md` | 26 rules of measurement + pre-set decision trees | the cost of "telling the truth" on this machine: three error axes, two kinds of memory, two kinds of scale; 🚨§9: how a pre-set decision tree separates "no effect was measured" from "no effect could be measured", and how that ≈8% offset was reversed into "one-off per instance" by our own data |
| `blog2_two_walls_placement.md` | the two walls and the placement rule | on the CPU side the byte wall and the compute wall cross at ≈5 slot, on the GPU side you pay by weight byte ⇒ the rule needs both legs + a tie-breaking rule; 🚨§8: the fourth leg is the **unit price**, hit% is only its proxy; 🚨§9: the fifth leg is the **migration price tag**, and once it is measured the gain collapses to "a one-off placement at start-up" |
| `blog3_real_shape_bf16.md` | real shapes and reduced precision | the price of reduced precision rises with gc to −52%, the two separate bills int8:bf16 = 274~364x, zero-traffic experts 35us per frame |
| `paper_short.md` | the short paper (self-contained version) | four sections: the unit-price criterion (`u_e`, hitting the measured optimum in 3/3 segments) → the two walls + the dense tax → three knives on the migration price tag → 🚨**the negative result for dynamic placement** [= none of this project's four attempts passed its preconditions + the quantitative proof that the ruler is unusable, **not** a conclusion that "dynamic placement is ineffective"]; every number carries its archive md5 in parentheses [Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.] [Count update, knife seventy-four, public face: now six decision trees and six unsettled bookings; old wording kept, not deleted.] |
