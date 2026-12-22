# Zhixuan Cao (`曹志瑄`) · Target role: AI Infra internship (LLM inference systems / performance engineering)

> **This file is the English translation of `RESUME_onepage.md`.** It is a translation, not a second text: every number,
> every evidence pointer and every archive identifier is copied verbatim from the Chinese original; where the two
> disagree, **the Chinese text wins**. Chinese is kept inside backticks only where it is a literal printed identifier.

Nanjing, Jiangsu · github.com/adomlans/hetero-moe-placement · Jiangsu Police Institute · Cybersecurity and Law Enforcement · sophomore

> One sentence: on a desktop i5-10400 + RTX3060 I **hand-wrote a CPU-GPU heterogeneous MoE inference engine**, and then,
> with a measurement system built out of **pre-registered decision trees + empty controls + gates**,
> **I falsified the very gain I had originally set out to prove**, and added a quantitative proof of **why this machine's ruler does not qualify**.
> All of the evidence (94 verdict tables + 5 process dumps + 4000+ log lines; counts: recompute) is open source. [Knife one hundred and thirty-nine: `+1` table = the second table measured side by side with a published system on the same machine (external baseline D2-② thread ladder) ⇒ recompute 75] [Knife one hundred and forty: `+1` table = the third table measured side by side with a published system on the same machine (external baseline D2-③ IMC host-DRAM byte measurement · whole-file short code `86a40015` / table-body checksum `92d872fd`) ⇒ recompute 76] [Knife one hundred and forty-one: `+1` table = **the first table of the real-MoE tier** (routing statistics for OLMoE-1B-7B, a real router · whole-file short code `2dcf0212` / table-body checksum `ff3a741f` · `S_global = 1.760505` grey / `JS = 0.091491` green / 🚨`C4 = 0.800000` flip) ⇒ recompute 77] [Knife one hundred and forty-two: `+1` table = **the C4-attribution table** (the second table of the real-MoE tier · whole-file short code `3c656109` / table-body checksum `c6176439` · exit = ③ gauge-insensitive ⇒ `C4` downgraded to "gauge amplification") ⇒ recompute 78] [Knife one hundred and forty-three: `+1` table = **the third table of the real-MoE tier** (the `u_e` price table, all `1024` cells, plus the four-rule KL · whole-file short code `f31433cd` / table-body checksum `b6a67d46` · exits = `Q1` c divergence and `Q3` KL tie and 🚨`T3` does not hold) ⇒ recompute 79] [Knife one hundred and forty-four: `+1` table = the fourth table measured side by side with a published system on the same machine (external baseline D2-④ vLLM placement-mechanism contrast · whole-file short code `5d77ac42` / table-body checksum `056c643f` · `Q2` mechanism-dominated `rho_mech` = `6.7306` + `Q3` monotone dose-response `rho_s` = `0.971625` · 🚨`Q1` structured gauge only ⇒ no citable positive claim) ⇒ recompute 80] [Knife one hundred and sixty-six: `+1` table = the fourth table of the real-MoE tier (end-to-end cost of the GPU-resident set · whole-file short code `8d24f458` / table-body checksum `0b9abd62` · exit = transfer-dominated, margin explainable · 🚨apparatus fact = keeping all `1024` cells resident is not achievable) => recompute 81] [Knife one hundred and seventy-one: `+1` table = **the fifth table of the real-MoE tier** (the same residency ladder rerun over the `pinned` transfer path · whole-file short code `9829c574` / table-body checksum `9be653fa` · exit = each of the two transfer paths has its own linear margin · 🚨the two slopes are registered side by side ⇒ may not be read as either path being faster) => recompute 82] [Knife one hundred and seventy-two: `+1` table = **the sixth table of the real-MoE tier** (the transfer-mechanism side probe · pure bandwidth and arithmetic intensity · whole-file short code `6aefa1b4` / table-body checksum `51a0e75d` · exit = the in-place margin lands on the transfer-path overhead · 🚨`b`/`b′` are path constants, not mechanism constants ⇒ downstream must take them with the path label) => recompute 83] [Knife one hundred and seventy-three: `+1` table = **the seventh table of the real-MoE tier** (transfer-path segmentation probe · pinned two-stage share · whole-file short code `a51f6a4e` / table-body checksum `b21241fd` · exit = the two stages each hold half / no dominant stage · 🚨the two `GiB/s` are not on the same axis ⇒ may not be compared) => recompute 84] [Knife one hundred and seventy-four: `+1` table = **the eighth table of the real-MoE tier** (transfer-mechanism upper-bound probe · host → pinned pure `memcpy` block-size ladder · whole-file short code `d9c89bad` / table-body checksum `c5140bbe` · exit = the 12 MiB tier has already touched the upper bound · 🚨"upper bound" = the single-thread block-size dimension, not the absolute host memory-bandwidth ceiling) => recompute 85] [Knife one hundred and seventy-five: `+1` table = **the ninth table of the real-MoE tier** (transfer-mechanism absolute upper-bound probe · host → pinned pure `memcpy` multi-thread ladder · whole-file short code `387271ba` / table-body checksum `e003c633` · exit = scaling has reached a plateau, the absolute upper bound is nameable · 🚨"absolute upper bound" = this machine · this device · Python threads · B = 12 MiB · host-page → pinned-buffer dimension) => recompute 86][Knife one hundred and seventy-six: `+1` table = **the first table of the real-MoE routing line** (six-segment full-context F-gauge JS vs W comparison · per-segment exit · whole-file short code `a388cfc6` / table-body checksum `b3d4b626` · exit = six-segment extrapolation unblocked · writes off booking ② and device limitation ④) => recompute 87] [Knife one hundred and seventy-seven: `+1` table = **the second table of the real-MoE routing line** (fossil root-cause controlled reproduction shot · CPU-load comparison · whole-file short code `effa8932` / table-body checksum `69243525` · exit = C-B load hypothesis excluded) => recompute 88] [Knife one hundred and seventy-nine: `+1` table = **the third table of the real-MoE routing line** (six-segment four-rule KL · F-gauge · four-order residency combination and quality faces · whole-file short code `22b1e0cf` / table-body checksum `8c41dea3` · exit = Q1-c divergence + C5 triviality credential + KL reversal) => recompute 89] [Knife one hundred and eighty: `+1` table = **the real-MoE decode-side residency end-to-end cost table D5-①** (three orders × five budgets · greedy autoregressive `512` steps · whole-file short code `defd6ce3` / table-body checksum `bae96d19` · exit = transfer-dominated, margin explainable, the two gauges agree in direction, and the Q3 exit differs between the two gauges) => recompute 90] [Knife one hundred and eighty-one: `+1` table = **the synthetic decode-side residency end-to-end payoff table D5-②** (demand-sequence replay × measured cost model · zero new inference, zero timing · whole-file short code `428b3040` / table-body checksum `5bac3f7f` · exit = synthetic-window established · the Q3 win-cell count `5` of `16` registered only) => recompute 91] [Knife one hundred and eighty-two: `+1` table = **the real-MoE decode-side synthetic-vs-measured comparison and cost-model transferability table D5-③** (zero new inference, zero timing · whole-file short code `e37062b1` / table-body checksum `5e68b5a6` · exit = comparison face established and the cost model transfers across orders and budgets · the `12` same-order self-fit cells of S2-c registered only) => recompute 92] [Knife one hundred and eighty-six: `+1` table = **the real-MoE decode-side dynamic-window refresh family end-to-end measurement table D5-④** (four windows × four budgets · greedy autoregressive `512` steps · three wall-clock quantities · whole-file short code `02bb017e` / table-body checksum `dace4de2` · exit = measured face closed but the synthetic gauge does not hold · Q1=36/48 registered only) => recompute 93] [Knife one hundred and eighty-eight: `+1` table = **the real-MoE decode-side synthetic-gauge failure attribution table D5-⑤** (four windows × four budgets · `48` cells · zero new inference, zero timing, zero new measurement · whole-file short code `2bde2dd9` / table-body checksum `230d5fde` · exit = attribution holds · shrinkage `12.9679×` registered only) => recompute 94]

---

## 0. Education · Intent

**Jiangsu Police Institute** · Cybersecurity and Law Enforcement · **sophomore** ｜ based in Nanjing, Jiangsu ｜ intent: **AI Infra internship** (LLM inference systems / performance engineering)
Availability: **winter and summer breaks only** (full time inside a break)
My major is not in the CS track ⇒ so every claim below is built as a **reproducible command + raw archive**, not a spoken conclusion:
one i5-10400 + RTX3060, no team, no server, **everything checkable is in the repository**.

---

## 1. A negative result: **four pre-registered, pre-committed decision trees, and not one of them ever passed the "ruler pre-check"** ⇒ dynamic expert placement **was never validly evaluated** (🚨this is **not** a claim that "it does not work")

- Built a rig whose membership really does drift (7 arms × 3 blocks × 24 frames, with an **empty control** / a **positive control** / an **oracle upper-bound anchor**);
  **before each run** the pre-conditions, the question and the prediction were written into the docstring, and the landing is evaluated by code.
- Four trees, four unsettled bookings, and the only red item was always the empty-control floor: `底_pair` 6.91% → 4.18% → 8.41% → **5.05%** [Count update, knife fifty-four: now six decision trees, six unsettled bookings; old wording kept, not deleted.]
  (cross-process NP=5, short by **0.05pp** of `TARGET=5%`) ⇒ the landing is **never ratified**.
- The root cause was located: **a one-off per-instance offset** (`σ_inst≈1.6%`, per-process worst-cell range `4.73~7.42%`) — it
  **does not respond to more passes** (n=25→48), **not to the estimator** (p50 / block sums), **not to arm build order**, **not to the process count**
  ⇒ on this machine an inter-arm gap of ≲5~7% is not resolvable.
- The escape route "buy one more level of replication and it becomes decidable" is **killed by offline arithmetic**: `k=3` buys the pre-check up to `P(绿)≈98%`,
  but the landing stays undecidable (the question's `±1σ` is **3.9x** the spacing between decision points; deciding needs `k≈47` = 329 instances = physically impossible).
- And a reading of my own got **reversed** on the way: the decision counters show **0 decisions per arm in the timed rounds** ⇒ the "saves 20%~27%" was
  **a one-off placement at start-up**, not a dynamic one.

## 2. A transferable output: the placement criterion moved from "hotness" to "unit price"

- `u_e` = the KL measured when expert e alone is put on the CPU leg; the criterion = minimise `Σ 命中_e × u_e` under a budget.
  **0 free parameters, one offline table of 8 floats.**
- Checks: within-segment Spearman **+1.00 in all three segments**; across segments 23 cells 0.92~1.11; additivity predicted/measured 0.902/1.070/0.920;
  **in 3/3 corpus segments the resident set it selects is the segment's measured-KL minimum**; the old hotness/coverage criterion is **1.60x more expensive** on the drifting segment.
- Its boundary was measured as well: cross-domain `kappa_e` has an inter-segment Spearman of only **+0.16** ⇒ in production you **carry one price table per domain**.
- An extra deliverable, **the literature-positioning note** (ZH + EN): who sits in which slot, a not-found list, and the exact search strings each row came from — **no performance numbers at all** ⇒ `writeups/related_work.md`.

## 3. One cost map + two real gains

- **The two walls**: CPU byte wall 49~63us/expert @42GB/s, compute wall 7us/slot @288GMAC/s, **crossing point ≈5 CPU-resident experts**
  ⇒ "how many experts stay resident in the CPU" is not a capacity parameter, it is a **wall-choice** parameter. The GPU leg pays by weight byte (fp32→bf16 end to end **−15.4%/−33.9%**).
- **The dense tax** (a zero-traffic expert still pays 35.8us/20.6us every frame) → **traffic-sparse batching** pushes it down to **3.6us/1.8us** (÷9.9 / ÷11.4)
  ⇒ the best `bs=1` decode is **0.184ms** < the same share of **pure CPU** at 0.279ms = **−34.1%**, overturning "decode has to fall back to pure CPU".
  🚨The boundary is stated too: batching only lands at `bs=1`; at `bs=128` it loses **+238.3%**.
- **The price of overlap is positive in 16/16 cells** (+8.5%~+67.6%); `swiglu bs=128` vs pure CPU **5.47x** / vs pure GPU **1.51x**
  (🚨a ratio must always carry its bs: at `bs=4` it is only 1.11~1.63x, at `bs=1` pure CPU wins; external phrasings like "CPU at 3ms ⇒ 3.5x" measure **1.0x**).
- **Three knives on the migration price tag** (each knife's measurement definition overturned the previous one): synchronous one-off **19.9ms**, asynchronous staged **0.22x**
  ⇒ but **the default is not changed** (changing a default needs the user's nod).

## 4. Engineering surface / skills

- **CPU**: AVX2 `maddubs` int8 GEMV (no VNNI path), int8 symmetric quantisation and re-quantising `h`, OpenMP `guided` scheduling and the straggler tax (1 contended core: 839→569us).
- **GPU**: CUDA Graph capture and the "graph must not be re-recorded" gate, pinned buffers, D2H/H2D overlap, traffic-sparse batching, skinny GEMM calibrated at 250GB/s.
- **Measurement**: same-process rotation pairing (forward/reverse order), p50 / block sums (**min-of-N is banned**), empty control / positive control / oracle anchor, gates ⓪~⑨
  (bitwise equivalence, slot↔expert mapping re-checked, placement independence, zero migration on the static arm) — **the gates caught 4 real bugs**
  (`D=576` tail-block out-of-bounds read, `static thread_local` taking an empty copy inside an OpenMP parallel region, the referee born-dirty, the fake 27% produced by `ROUNDS=2`).
- Languages / stack: Python, C++/AVX2, CUDA/Triton, PyTorch (`torch.utils.cpp_extension`), performance profiling and statistics (pairing, Spearman, scaling-law fits).

## 5. The three sentences I volunteer as "do not cite"

1. "Dynamic placement saves 20%~27%" — **void**; that was a one-off placement at start-up.
2. "3.5x when the CPU latency is 3ms" — **measured 1.0x**.
3. "A 5% gap on this machine can be measured" — **it cannot**, and the arithmetic already shows the fix cannot be bought (329 instances).

> Repository: <https://github.com/adomlans/hetero-moe-placement> — every verdict table carries date / MHz / loadavg in its header line;
> the plotting scripts verify themselves against the archives and refuse to draw a figure when a cell does not match.
