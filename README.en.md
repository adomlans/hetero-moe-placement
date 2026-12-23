# Unit-price expert placement for heterogeneous MoE — measurements, price tags and one negative result on a 12-thread desktop

## Quick start (CPU only)

- Minimal CPU reproduction (standard library only, no weights, no GPU): `bash reproduce.sh`
- CPU tests: `python -m pytest` (interpreter notes in `requirements.txt`)
- Claims and status index: [`docs/CLAIMS.md`](docs/CLAIMS.md) (unassessed and refuted items kept as-is)
- Research-log index: [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) (the authoritative log is `OPTLOG.md`; index only, never rewritten)
- Pure-logic core: `src/hetero_moe/pricing.py` (`pricing_gap.py` is a thin entry point)
- Contributing: [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md); core entry functions in [`docs/core_entry.md`](docs/core_entry.md)
- GPU and real-weight runs are not part of the commands above: caliber and hard constraints are in the reproduce section below; dependencies are in `requirements-gpu.txt`.

> **English front page.** The authoritative text is Chinese (`README.md`, `writeups/paper_short.md`).
> This page and `writeups/paper_short_en.md` are translations of those two, held to the same gates:
> **every number below is copied verbatim from the Chinese text**, and every 8-hex code in backticks is the
> `md5` prefix of an archived verdict table in `results/` (all of them run by hand, full text committed,
> machine state in the header line). If a translation and the Chinese disagree, **the Chinese wins** — please open an issue.

**System under test.** On a CPU+GPU machine: hot experts resident on GPU, cold experts resident on CPU as **int8 weights, fetched by routing**, the two legs overlapped, so per-frame latency ≈ `max(CPU leg, GPU leg) + fixed serial host overhead`.
Model = SmolLM-135M **real weights**, `D=576, N=1536`, the 8 experts of one MLP layer used as 8 experts, `top_k=2`
(real routing is naturally skewed **433x** hottest:coldest). Machine = i5-10400 (6C/12T, DDR4 **measured 42GB/s**,
12MB L3, no AVX-VNNI) + RTX3060 (skinny-GEMM **measured 250GB/s**).

> 🚨**Two calibers must not be cross-cited**: the sentence above is the **real-source** caliber. **13** verdict tables ran on the **demo-shape** caliber (`D=1024/expert=2048` + `torch.randn` toy weights; live criterion `grep -l D=1024 results/*.txt`) ⇒ when quoting those 13, "real weights, real shapes" must not be written; per-archive list: `writeups/README_en.md` §4 and `OPTLOG.md` §5.2z10. [Knife one hundred and forty-one · 2026-12-09: routing **statistics** on a real router are now archived (`S_global = 1.760505` grey / `JS = 0.091491` green / 🚨`C4 = 0.800000` flip / zero-hit experts `0` · whole-file short code `2dcf0212` · table-body checksum `ff3a741f` · real-MoE tier, `16` layers × `64` experts × top-k `8` · six segments of `15360` tokens), but the `u_e` price table and the four-rule KL comparison on real routing **were not run** ⇒ the sentence above stays exactly as written; one more boundary is added: until 🚨`C4 = 0.800000` has an explanation, **no per-token real-routing claim** (the four-rule KL included) may be stated at all]
**Evidence** — the first number in this repository taken from an inference system nobody here wrote: same machine, same
`olmoe-1b-7b-0924-instruct-q4_k_m.gguf` (sha256 first 12 `8c310f1435a1`), same `llama-bench` gauge, **llama.cpp commit
`1579b025`** — moving expert layers from GPU to host slows tg down monotonically: **299.91 → 156.97 → 109.97 → 67.20 →
48.73 → 37.74 t/s** (`--n-cpu-moe` = 0/2/4/8/12/16 · 3 independent process calls per rung · last rung Δ = **+23.160 ms/token**,
whole-file short code `b7581835` · positive control `-ngl 0`, the whole model on CPU, **25.53 t/s** · peak VRAM 4169 → 543 MiB) [Knife one hundred and forty: that VRAM column and the `RSS` column of the D2-③ archive are **not comparable** — there the RSS sample reads `perf` itself and the VRAM peak carries no per-cell time window (global max), see `OPTLOG §5.312` ]
· 2026-12-09 · full text archived in `results/`, table-body checksum `11b9432c`.
　🚨That row is a **measurement comparison only**, not "our method is better": the `--n-cpu-moe` semantics in that commit =
the first N **layers** of experts go to the host (no criterion is involved) ⇒ "pick a subset of the experts inside one layer
by `u_e`" is **not expressible** there ⇒ comparable readings, no comparable claim. Which wall each rung hits is **still not
settled** (the last rung's derived 21.05 GB/s is *above* this machine's measured 19.92 GB/s read ceiling at 6 threads, and
DRAM traffic is not measurable without privileges here) [Knife one hundred and forty correction, Chinese text kept verbatim above: that half-sentence is **falsified by direct measurement** — at `paranoid=0` the uncore memory-controller counters read fine from user space (`2` prints `<not supported>`, `1` is refused), and RAPL does have **four** domains `package-0 / core / uncore / dram` (only `energy_uj` stays root-only) ⇒ the real reason was \"privileges were never dropped\", not \"no counters exist\"; probe generations and the calibration offset are in `OPTLOG §5.312`] — booked as unsettled, the deciding experiment is the thread ladder [knife one hundred and thirty-nine · 2026-12-09: that experiment **ran and is archived** ⇒ exit = **③ grey / unadjudicated** - the main criterion `S = ms/token(-t 1) / ms/token(-t 6) = 45.200 / 25.397 = 1.780` lands inside the pre-registered grey band `1.3 < S < 2.0` ⇒ no attribution sentence in either direction may be written; the same byte account crosses the ceiling at `-t 6` and `-t 12` (22.092 and 21.002 against the same-thread measured read ceilings 20.81 and 20.09) ⇒ what gets falsified is only the combination "this byte account + the whole Δ goes to the host leg", **not the byte wall itself**; cross-file consistency at N=16 is −4.14%, over the ±3% threshold 🔴 booked (the two windows sit on different noise floors: loadavg at start 1.24 / 0.44); table-body checksum `510b37bd` · whole-file short code `8cdd22b0`]. [Knife one hundred and forty · 2026-12-09: a different ruler measured the bytes directly ⇒ **Q1 exit = ① ledger and measurement agree** (measured 496.5 MB/token against a constructed 487.6 MB/token = +1.8%) and **Q2 exit = ⓐ the byte wall is the constraint (measured)** (19.70 GB/s = 95.2% of the 20.70 GB/s ceiling measured in the same window) ⇒ \"the `-ncmoe 16` leg is slow because of host DRAM\" no longer waits on the thread ladder; 🚨it does **not** adjudicate the `S = 1.780` grey band above (different criterion ⇒ it may not be written as turned green); table-body checksum `92d872fd` · whole-file short code `86a40015`]
　· ⭐**The first direct byte measurement off somebody else's system** (knife one hundred and forty · 2026-12-09): same machine, same gguf, same commit `1579b025`, but the ruler is now the memory-controller counters (`perf stat -a -e uncore_imc/data_reads/,data_writes/`, unprivileged at `paranoid=0`) — the CPU expert leg at `--n-cpu-moe 16` really reads **496.5 MB** of host DRAM per generated token against a constructed byte ledger of **487.6 MB**, i.e. **+1.8%** (`ratio = 1.018`, pre-registered band `0.8 <= ratio <= 1.2` = "ledger and measurement agree"); times the tg of the same call, **39.68 t/s**, that is **19.70 GB/s** = **95.2%** of the pure-read ceiling measured in the same quiet window (**20.70 GB/s**, 6 threads), and >=70% was pre-registered as "the byte wall is the constraint" ⇒ "this leg is slow because of host DRAM" stopped being an inference. Caliber: `olmoe-1b-7b-0924-instruct` Q4_K_M · bs 1 · prompt 0 / gen 128 · 2026-12-09 · table-body checksum `92d872fd` (whole-file md5 first 8 `86a40015`) · six instrument self-checks green (positive control **+1.0%** against a constructively known quantity · per-cell spread of 3 calls <= **0.93%** · idle background share **0.53%** · cross-file -0.29% / +0.79%). 🚨This answers only "why is it slow": neither question has an "our method is better" exit, and it does **not** adjudicate the `S = 1.780` grey band of knife one hundred and thirty-nine (different criterion, table-body checksum `510b37bd`).
　· ⭐**The placement-mechanism contrast of a second external system** (knife one hundred and forty-four · 2026-12-11): same machine, same OLMoE weights (this archive = the HF bf16 three shards, not a gguf); what changes is the external system itself = the two offload backends that ship inside **vLLM `0.32.0`** ⇒ once the expert-weight bytes left in VRAM are pinned, only the mechanism is left as an independent variable: `uva_gb6` (`6.890 GiB` in VRAM · **13.534 t/s**) ↔ `pf_g2_i1_s1` (the same `6.890 GiB` · **2.011 t/s**) ⇒ `ΔW = 0.000` (threshold `≤0.15`) · **`rho_mech` = 6.7306** ⇒ `Q2` exit = mechanism-dominated; inside the same mechanism the `UVA` segment's `12` points give **`rho_s` = 0.971625** (threshold `≥0.90`) ⇒ `Q3` exit = monotone dose-response. 🚨`Q1` is green as well, but **on a structured gauge only** — the offload CLI switches and the three dataclasses printed at run time are all on record, while entries of the "pick experts by a per-expert price" kind (`expert_index` / `expert_price` / `per_expert`) have **0 matching files** (the same caveat as the `--n-cpu-moe` one above: comparable readings, no comparable claim) · `23` beats = `19` measured + `1` lower-bound + `2` zero-controls + `1` positive control (positive control membw known by construction `160.0 GiB` ⇒ IMC conversion `161.570 GiB` = deviation **+0.981%**, threshold `±10%`) · 2026-12-11 · whole-file short code `5d77ac42` / table-body checksum `056c643f` · 🚨tier = **vLLM bf16 + GPU-offload single-request tier** (`max_num_seqs=1`) ⇒ the t/s here is not a throughput constant, it may not be extrapolated across machines or across tiers, and not one number may be converted with or placed alongside `u_e` / `o` / `R` / KL.

> 🚨 **This repository contains no "adaptive / dynamic placement works" claim.** Every citable gain comes from **one-shot placement at start-up**.
> 🚨 We **do not compare numbers with any published MoE inference system** (not run ⇒ not in a table). KTransformers-class systems are read as **motivation** only.  [Appended by knife one hundred and thirty-six, old wording kept, not deleted: the scope of this sentence has narrowed to **"not run ⇒ not in a table"** — the first published system actually run here is **llama.cpp commit `1579b025`** (same machine, same weights, same gauge · D2-① · 2026-12-09 · whole-file short code `b7581835` · see the evidence paragraph below), while KTransformers / PowerInfer have never been run on this machine and stay out of every table.] [Appended by knife one hundred and forty-four, old wording kept, not deleted: a second external system has now been run and archived (`5d77ac42` / table-body checksum `056c643f`), but its judgement side carries **a structured gauge only, with no per-expert price entry** (`expert_*` matching files = `0`) ⇒ `rho_mech` = `6.7306` answers only "how far apart the two mechanisms are on one machine, one weight set, inside one tier"; it is not a cross-system direction statement of any kind]
> 🚨 All constants are **machine-specific** (42GB/s, 250GB/s, 12MB L3, 6C/12T, a desktop steals cores). **What transfers is the method and the conclusion, not the numbers.**

![LADDER cumulative ledger (14 cuts)](writeups/fig1_ladder.png)
![memory ↔ latency ↔ quality exchange](writeups/fig2_exchange.png)

---

## Positioning in three sentences

1. **What it is**: a *measurement study* of expert placement for CPU+GPU MoE inference on one ordinary desktop, which delivers a
   **unit-price criterion `u_e`** (0 free parameters, one 8-float offline table) whose chosen resident set **is** the
   measured-KL-minimal one in **3/3 corpus segments**, plus a cost map of the two CPU walls.
2. **What it is not**: it is not a claim that adaptive placement pays. Across **four pre-registered decision trees**,[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.][Count update, knife fifty-four: now six decision trees, six unsettled bookings; old wording kept, not deleted.]
   dynamic placement was **never validly evaluated once** — all four trees died at the *ruler pre-check* — and the paper[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.][Count update, knife fifty-four: now six decision trees, six unsettled bookings; old wording kept, not deleted.]
   gives the quantitative reason **why this ruler fails on this machine**.
3. **Where the boundary is**: the constants do not travel (they are this box's), the scale does not travel
   (single node, single GPU, `E=8`/top-2, 135M shape), and no number here is a comparison with a published system.

---

## 0. Three-minute version

| # | What this leg rests on | The hardest single number |
|---|---|---|
| ① **The model itself holds** | 乙-1 / P0-② (`delay=3ms` kills the CPU leg; every cut aimed at it goes flat) | **Overlap pays in 16/16 cells**: +8.5%~+67.6% (gemm A column rises monotonically with bs) `5bb8a840` |
| ② **The cost structure holds (two walls)** | T8/T14/乙-2 + P0-①②③④a | CPU byte wall 49us/expert (gemm 2MB) ~63us (swiglu 2.53MB) at 42GB/s, compute wall 7us/slot at 288GMAC/s, **crossover ≈5 slots/expert**; GPU skinny **250GB/s** `ebf87c3b` |
| ③ **The gain is decomposable and attributable** | LADDER 14 cuts + 乙-1/乙-2/乙-2b/乙-2c + P0-①②③④a | A/d0 **1.758 → 0.300ms (−82.9%)**, C/d0 **6.109 → 0.756ms (−87.6%)**; the −60~−76% seen under decode all comes from host-side serialisation |

**Speedups you may quote** (🚨 **a ratio must always travel with its bs**): swiglu `bs=128` **5.47x vs pure-CPU / 1.51x vs pure-GPU**,
`bs=32` 2.61x / 1.40x; gemm `bs=128` 4.18x / 1.25x. 🚨 At `bs=4` it is only 1.11~1.63x, and at `bs=1` **pure CPU wins**;
the sentence outside models like to write — "CPU latency 3ms ⇒ 3.5x" — measures **1.0x** (`5bb8a840`).

**The two rules actually delivered**

- **Unit-price criterion `u_e`** (default): within-segment Spearman **+1.00 in all three segments**, 23 cross-segment cells
  **0.92~1.11**, the resident set it picks is the **measured-KL-minimal one in 3/3 segments**, and the coverage/heat criteria are
  **1.60x more expensive** on the drift segment (`2e7f1cb2`, `3ce6836d`). Across domains you need **one 8-float price table per domain**
  (`kappa_e` cross-segment Spearman is only +0.16).
- **Traffic-sparse batching (removes the dense tax)**: a zero-traffic expert costs **35.8→3.6us (fp32, ÷9.9) / 20.6→1.8us (bf16, ÷11.4)**
  per frame ⇒ at `bs=1` the best cell is **0.184ms** < the same build on **pure CPU 0.279ms** = **−34.1%** (`64436f8a`).
  🚨 It lands **only at `bs=1`**; at `bs=128` the traffic path loses badly, **+238.3%** (`25746271`).

**The negative result (four pre-registered trees, four unsettled bookings).** One changed variable per round; the criterion values and the rig code are never touched. *(2026-11-30 count update: **five pre-registered trees, five unsettled bookings** — added r6 `4e6c652d` = `M0⁗`, the fifth; no word of this line was deleted.)*[Count update, knife fifty-four: now six decision trees, six unsettled bookings; old wording kept, not deleted.]

| Round | The single changed variable | Landing | The only red item |
|---|---|---|---|
| r1 `c299b2b9` | Build the rig (7 arms × 3 blocks × 24 frames of synthetic drift) | **K0** | Empty control `底_pair 6.91% > TARGET=5%` |
| r3 `96ecadf1` | Change only the star rule (★ → ★2) | **M0, 2nd time** | oracle ★2 blocks = []; `底_pair 4.18%` passed but **`底_序 16.00%`** ⇒ threshold 32.0% |
| r4 `48499173` | Change only the estimator (per-block p50 → **block sum**) | **M0″, 3rd time** | `底_pair 8.41%` (bimodal 11/21 → **0/21**, `底_序` 16.00% → 6.94%, both worked, still red) |
| r5 `1f69a7cb` | Change only the replication unit (pass → **process**, NP=5) + randomise arm build order | **M0‴, 4th time** | per-process `底_pair` `[5.81/5.03/7.42/5.05/4.73]%`, median **5.05%**, short by **0.05pp** |
| r6 `4e6c652d` | Change only the **pairing unit** (instance-to-instance → legs-off vs legs-on **inside one instance**) + equal-cost dummy migrations hung outside the timed window (6/leg) | **M0⁗, 5th time** | ⭐ median `底_pair⁗` **2.94%**, green for the first time in six rounds; the red items are now three: median `滞后⁗` **7.69%** ⇒ threshold⁗ **15.4%**, median `σ_T` **0.0804** = **3.65×** the spacing between decision points, and the positive control also fails the per-block majority ⇒ `MASK=True`, all seven question values masked |

Qualitative conclusion: this box carries a **per-instance one-off offset** (`σ_inst≈1.6%`, worst-cell per-process range `4.73~7.42%`)
that **does not respond to the number of passes, to the estimator, to arm build order, or to the number of processes**
⇒ **arm-vs-arm differences of ≲5~7% are not resolvable on this machine.**
The escape hatch "buy one more layer of replication" was **killed offline**: `k=3` buys the pre-check at `P(green)≈98%`, but the
question still cannot be decided (the `±1σ` on `T` is still **3.9x** the spacing between decision points; deciding needs `k≈47`
= 329 instances = physically impossible).
2026-11-30 addition (`4e6c652d`): changing the pairing unit to legs-off vs legs-on **inside the same instance**, and hanging equal-cost dummy
migrations outside the timed window, did land the floor at **2.94%** — green for the first time in six rounds — but the pairing itself carries a
**7.69%** lag ⇒ the threshold rises to **15.4%** and `σ_T` **0.0804** is still **3.65×** the spacing between decision points, and the positive control
also fails the per-block majority ⇒ "**this box's ruler is not qualified to answer**" is restated for the **fifth** time, while the attribution this
round was meant to test (a one-off per-instance offset) is judged **not evaluated** (the question was masked, so is the off-criterion prediction).
B6 = the sixth and last knife on the ruler ⇒ **consumed**; what is left on the table is a different physical machine (B3, shelved: no second machine).

---

## 1. Three lines that may not be crossed

1. **A ratio travels with its bs.** Heterogeneity does not help under decode (`bs=1`); pure CPU wins there.
2. **Quality is reported as a relative quantity only.** The referee is a same-architecture 8-of-2 **fp32 dense MoE**, not the original
   model; "replacing a dense FFN with an MoE at all" already costs **668x / 871x / 1585x** (three bs settings), so within this reference
   frame KL differences between engine cells can only be read as "between gc values / between dtypes". The corpus is an
   **out-of-domain** readme patchwork and there is **no held-out ppl** ⇒ absolute ppl is meaningless.
3. **If the pre-check fails, the question may not be read.** Criterion, thresholds and landing are all **written down before the run**
   and evaluated by code; the pre-check (is the ruler fit) is separate from the question (the science). Four unsettled bookings are the price list of that discipline.[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.][Count update, knife fifty-four: now six decision trees, six unsettled bookings; old wording kept, not deleted.]

---

## 2. Not done (registered, not dressed up)

| Item | Status | Why |
|---|---|---|
| Reproduce on a second machine (B3) | **Not done** (resource-constrained ⇒ parked, **not disproved**) | The only way to overturn "≲5~7% is unresolvable here"; no second physical instance to hand. All four layers of replication buyable on one machine (passes / estimator / arm order / processes) were already spent in r1~r5. Candidate-machine probe `probe_b3_machine.sh` is committed |
| Same-instance switch (B6) | Left open | It would be a **sixth change to the ruler**, which conflicts with "criteria written down before the run" |
| What natural drift is worth on real text | **Unmeasured** (not a negative result) | One **zero-cost pre-scan** only (`scan_drift.py`: reads gate histograms, builds no arm, times nothing ⇒ not part of the record); no work order was issued on it ⇒ **no sign, positive or negative, is claimed** |
| held-out ppl / downstream tasks | Not done | Corpus is out-of-domain patchwork. Swapping corpora is one knob (`CORPUS=`) but it **is a new measurement**. And note: a new corpus **does not buy an absolute scale** — the ceiling is the referee, not the corpus |
| Multi-GPU / expert parallelism / 64+ experts / int4 / VNNI / large-bs tuning | Frozen | All in the disproof list, or gated behind P0 |
| Turn the synthetic drift up and re-judge | **Not done** (constructive reason ⇒ not an oversight) | The pre-check measures an **arm that never fires**, so it is independent of stimulus amplitude; "can it see a large effect" was already answered by positive control C1 passing the star in **3/3 blocks** (`3efbe364`/`96ecadf1`) ⇒ derivation in `writeups/paper_short.md` §6.5 |

---

## 3. Reproduce (hard constraint: **this machine, this interpreter**)

```bash
cd <repo root>
PY=/home/adomlans/miniconda3/envs/dl_lab/bin/python   # 🚨 this interpreter, not base (its 3.14 profiler is broken)
ROUNDS=3 ./run_all.sh red            # red lines: do the gates still bite
ROUNDS=25 ./run_all.sh dynpair       # ruler calibration (empty control + both orders)
(date; ROUNDS=48 NP=5 ./run_all.sh drifttrackN) 2>&1 | tee /tmp/p1i_drifttrack_r6.txt   # ≈32~40min
(date; ROUNDS=48 NP=4 ./run_all.sh driftonoffN) 2>&1 | tee /tmp/p1i_driftonoff_r6.txt   # ≈30~35min (the B6 rig)
# 🚨 the r6 in the two output filenames above is already used by `4e6c652d` ⇒ these two lines are a TEMPLATE: renumber before any real round; nothing is re-run here (B6 is consumed)
/home/adomlans/miniconda3/envs/dl_lab/bin/python writeups/make_ledger.py   # reconciles before drawing; refuses if numbers disagree
bash tools/run_gates.sh                        # the six gates in one command (structure / traceability / alignment / ledger / claim scope / counts); exits 1 if any is red
```

The gate scripts themselves are in `tools/` (**the gates are part of the deliverable**) — that is what makes every green light in this
repository re-computable by a stranger rather than only by its author. 🚨**One known exception**: the privacy scan is deliberately
**not** in the repository, because its pattern-reading logic would have to ship the pattern; see `ATTRIBUTION.md` §3 item ⑥.

- **Knob file and run snapshot (this cut)**: `./run_all.sh --config FILE <short-name>` (older spelling: `CONF=FILE ./run_all.sh <short-name>`) gathers one round's switches into a plain `KEY=VALUE` text, one key per line, `#` starts a comment. Only when a config is given does the entry point print a run snapshot: the knob file's own hash, `HEAD`, the dirty-file count, the interpreter version, the target script's hash, the hash of the ruler `bench_driftonoff.py`, plus every key's value from that file ⇒ any archived table can be traced back to the exact switches it was run with. Key names are limited to uppercase letters, digits and underscores; keys that could hijack the execution environment (`PATH`, `LD_PRELOAD`, `GIT_*`) are refused outright with a non-zero exit, before anything runs. 🚨With no config these functions print nothing at all ⇒ the default path stays byte-identical to the archived runs (smoke receipts in the matching `OPTLOG.md` section).
- **The pure-combinatorics piece has an entry too (knife seventy-eight)**: `./run_all.sh gap` runs `pricing_gap.py`, which writes the unit-price criterion of section four as an integer knapsack and gets the exact optimum by cross-checking dynamic programming against brute force. It does zero timing and touches zero GPU, and its readings are machine-independent (seeds always go through a string seed, so the interpreter hash seed is irrelevant) ⇒ it is **not a verdict table**, so the head-line load threshold for archived tables does not apply to it; the table body prints its own hash as a checksum ⇒ re-running it on another machine should agree digit for digit.

Commit thresholds this project set for itself: header `loadavg < 0.8`, `ROUNDS ≥ 7`, per-round σ%.
Verdict tables are run by the author and committed in full (machine state in the header); **anything run by a model is labelled "not part of the record"**.

---

## 4. Reading order

| Path | What it is | Language |
|---|---|---|
| `README.en.md` | this front page | EN |
| `writeups/paper_short_en.md` | **English short paper** (self-contained: abstract + 8 sections + limitations + reproduction) | EN |
| `writeups/blog1_measurement_en.md` | **English blog1** (metrology: three error axes, two memory columns, two kinds of scales, ten gates, and how the ruler got proven unfit) | EN |
| `writeups/blog2_two_walls_placement_en.md` | **English blog2** (the two walls, placement rule v1→v2, the four missing legs and the fifth: the price tag of a migration) | EN |
| `writeups/blog3_real_shape_bf16_en.md` | **English blog3** (real shape and bf16: which conclusions survive, the price of dropping precision, the two bills paid separately, the Pareto frontier) | EN |
| `writeups/README_en.md` | **English wrap-up index** (the translation of `writeups/README.md`: the claim and its three legs, §2 what is measured, the §4 verdict-table index with freshness credentials, §4.1 the ten files booked explicitly, §4.2 the seven-row evidence map for the paper (two short codes per citable number), §6.3 the four unsettled bookings, §7 limitations in the honest version) [Knife one hundred and forty-eight: the [ten] in this cell is the reading from before knife eighty-five ⇒ booked in place as **17** (criterion = the line in `writeups/README.md` §4.1 reading "63 cited in the text + 17 booked here = 80"; both counts: recompute); old wording kept, not deleted] | EN [Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.] [Count update, knife fifty-four: now six decision trees, six unsettled bookings; old wording kept, not deleted.][🚨Knife one hundred and eighty-four chase (zero measurement · criteria file outside the repo · no new archive · old wording kept, not deleted): the live "§4.1 the ten files booked explicitly" in this cell and the knife-one-hundred-and-forty-eight note's "17" are both stale ⇒ chased level in place = **29** (criterion = read the heading line of §4.1 in `writeups/README.md`; the table count takes the recomputed value as authoritative); this cell has two faces, and the Chinese face on the root `README.md` directory-map row is chased by the same knife to the same figure.] |
| `README.md` | Chinese front page (authoritative) | ZH |
| `writeups/paper_short.md` | Chinese short paper (authoritative) | ZH |
| `writeups/related_work.md` / `writeups/related_work_en.md` | **literature positioning** (who sits in which slot, a not-found list, the exact search strings each row came from; deliberately **no performance numbers**) | ZH + EN |
| `writeups/README.md` | deliverable index: §4 lists all 94 archived tables with their freshness credentials (count: recompute), §4.1 accounts for the 29 [Knife one hundred and forty-eight: that digit was stale in this mirror; the current figure is **17**, recompute via "63 + 17 = 80" in `writeups/README.md` §4.1. This cell also gains §4.2, the evidence map for the paper, which knife one hundred and forty-seven added right after that booked list] that never made the text [knife eighty-five: `b7bc8235` now has its citation slot in the text, so this list goes from eleven to ten], §7 limitations (honest version) [Knife one hundred and thirty-eight: two counts on this row changed in place — archived files `73` to `74`, and the booked list `10` to `11` — both driven by knife one hundred and thirty-seven's external-baseline table `b7581835`; counts: recompute] [Knife one hundred and thirty-nine: the archive count on this row changed in place from `74` to `75` and the booked list from `11` to `12`, driven by the D2-② thread-ladder archive `8cdd22b0` (table-body checksum `510b37bd`); counts: recompute] [Knife one hundred and forty: the archive count on this row changed in place from `75` to `76` and the booked list from `12` to `13`, driven by the D2-③ IMC host-DRAM byte-measurement archive `86a40015` (table-body checksum `92d872fd`, exits = Q1 ① and Q2 ⓐ); counts: recompute] [Knife one hundred and forty-one: the archive count on this row changed in place from `76` to `77` and the booked list from `13` to `14`, driven by the first real-MoE-tier archive `2dcf0212` (table-body checksum `ff3a741f`; exits = `S_global` grey / `JS` green / 🚨`C4` flip); counts: recompute] [Knife one hundred and forty-two: the archive count on this row changed in place from `77` to `78` and the booked list from `14` to `15`, driven by the C4-attribution table `3c656109` (table-body checksum `c6176439`; exit = ③ gauge-insensitive ⇒ `C4` downgraded from "flip" to "gauge amplification"); counts: recompute. 🚨Registered rather than hidden: the `11` inside the clause above was **already stale when this mirror was written** (the English mirror of that clause was never chased knife by knife); the Chinese canonical text carries the current figure and is authoritative for this row] [Knife one hundred and forty-three: the archive count on this row changed in place from `78` to `79` and the booked list from `15` to `16`, driven by the third real-MoE-tier archive `f31433cd` (table-body checksum `b6a67d46`; exits = `Q1` c divergence and `Q3` KL tie and 🚨`T3` does not hold); counts: recompute] [Knife one hundred and forty-four: the archive count on this row changed in place from `79` to `80` and the booked list from `16` to `17`, driven by the fourth table measured side by side with a published system on the same machine, the vLLM offload-backend contrast `5d77ac42` (table-body checksum `056c643f`; exits = `Q2` mechanism-dominated and `Q3` monotone dose-response and 🚨`Q1` structured gauge only); counts: recompute] [Knife one hundred and sixty-six: this row's archive count moves `80`->`81` and the booked-list figure `17`->`18`, driven by the fourth table of the real-MoE tier `8d24f458` (table-body checksum `0b9abd62`; exit = transfer-dominated, margin explainable); counts: recompute] [Knife one hundred and seventy-one: this row's archive count moves `81`->`82` and the booked-list figure `18`->`19`, driven by the fifth table of the real-MoE tier `9829c574` (table-body checksum `9be653fa`; the only independent variable = the transfer path of the ladder legs = `pinned` two-stage; exit = each of the two transfer paths has its own linear margin); counts: recompute] [Knife one hundred and seventy-two: this row's archive count moves `82`->`83` and the booked-list figure `19`->`20`, driven by the sixth table of the real-MoE tier `6aefa1b4` (table-body checksum `51a0e75d`; exit = the in-place margin lands on the transfer-path overhead); counts: recompute] [Knife one hundred and seventy-three: this row's archive count moves `83`->`84` and the booked-list figure `20`->`21`, driven by the seventh table of the real-MoE tier `a51f6a4e` (table-body checksum `b21241fd`; exit = the two stages each hold half / no dominant stage); counts: recompute] [Knife one hundred and seventy-four: this row's archive count moves `84`->`85` and the booked-list figure `21`->`22`, driven by the eighth table of the real-MoE tier `d9c89bad` (table-body checksum `c5140bbe`; exit = the 12 MiB tier has already touched the upper bound); counts: recompute] [Knife one hundred and seventy-five: this row's archive count moves `85`->`86` and the booked-list figure `22`->`23`, driven by the ninth table of the real-MoE tier `387271ba` (table-body checksum `e003c633`; exit = scaling has reached a plateau, the absolute upper bound is nameable); counts: recompute][Knife one hundred and seventy-six: this row's archive count moves `86`->`87` and the booked-list figure `23`->`24`, driven by the first table of the real-MoE routing line `a388cfc6` (table-body checksum `b3d4b626`; exit = six-segment extrapolation unblocked); counts: recompute] [Knife one hundred and seventy-seven: this row's archive count moves `87`->`88` and the booked-list figure `24`->`25`, driven by the second table of the real-MoE routing line `effa8932` (table-body checksum `69243525`; exit = C-B load hypothesis excluded); counts: recompute][Knife one hundred and seventy-nine: this row's archive count moves `88`->`89`, driven by the third table of the real-MoE routing line `22b1e0cf` (table-body checksum `8c41dea3`; exit = Q1-c divergence + C5 triviality credential + KL reversal); counts: recompute][Knife one hundred and eighty: this row's archive count moves 89->90, driven by the decode-side residency end-to-end cost table D5-① `defd6ce3` (table-body checksum `bae96d19`; exit = transfer-dominated, margin explainable); counts: recompute][Knife one hundred and eighty-one: this row's archive count moves 90->91 and the §4.1 booking list moves 27->28, driven by the synthetic decode-side residency end-to-end payoff table D5-② `428b3040` (table-body checksum `5bac3f7f`; exit = synthetic-window established; zero new inference); counts: recompute][Knife one hundred and eighty-two: this row's archive count moves 91->92 and the §4.1 booking list moves 28->29, driven by the real-MoE decode-side synthetic-vs-measured comparison and cost-model transferability table D5-③ `e37062b1` (table-body checksum `5e68b5a6`; exit = comparison face established and the cost model transfers across orders and budgets; zero new inference); counts: recompute] | ZH (English version above)[🚨Knife one hundred and eighty-five chase (zero measurement · criteria file outside the repo · no new archive · old wording kept, not deleted): the live figure in this cell read `11` while the last note in this row's chain of notes already carried the current figure ⇒ this knife chases the live figure level in place to `29` (criterion = the heading line of §4.1 in `writeups/README.md`; the count takes the recomputed value as authoritative); the `17` inside the knife-one-hundred-and-forty-eight note on this row is stale in the same way, is registered as it stands, and is not deleted; 🚨this knife deliberately adds no further entry to this row's chain of notes, because that chain already carries the current figure and one more entry would be a second duplicate counted entry; the Chinese face on the root `README.md` directory-map row already carried the same figure and is not touched by this knife.][Knife one hundred and eighty-six: this row's archive count moves 92->93 and the §4.1 booking list moves 29->30, driven by the real-MoE decode-side dynamic-window refresh family end-to-end measurement table D5-④ `02bb017e` (table-body checksum `dace4de2`; exit = measured face closed but the synthetic gauge does not hold; four windows × four budgets · greedy autoregressive `512` steps · three wall-clock quantities); counts: recompute][Knife one hundred and eighty-eight: this row's archive count moves 93->94 and the §4.1 booking list moves 30->31, driven by the real-MoE decode-side synthetic-gauge failure attribution table D5-⑤ `2bde2dd9` (table-body checksum `230d5fde`; exit = attribution holds; zero new inference, zero timing, zero new measurement); counts: recompute] |
| `writeups/blog1_measurement.md` / `writeups/blog2_two_walls_placement.md` / `writeups/blog3_real_shape_bf16.md` | measurement discipline / the two walls and the price derivation / real shape + bf16 + decode | ZH (all three blogs now also exist in English above) |
| `RESUME_onepage.md` / `RESUME_onepage_en.md` | **one-page resume** (the English file is the translation of the Chinese one; identity fields and no e-mail address — contact is via Issues) | ZH + EN (English translated) |
| `OPTLOG.md` | the lab log itself (4000+ lines: pre-registration, landing, bookings, invalidations) | ZH |
| `CHANGELOG.md` | release log: which public snapshot got pinned as a tag, what that version ships, what it explicitly does not ship, and what it leaves open (every statement carries a recompute command; no SHA and no second version list are copied there) | ZH |
| GitHub release page for the pinned snapshot | the public shop window for that version: what it ships, what it explicitly does not ship, what stays open, plus three recompute commands at the end; the URL and the note about what this machine cannot verify are kept in `CHANGELOG.md` only, deliberately not repeated here | deciding whether it is citable and which snapshot to cite |
| `results/` | **94 verdict tables + 5 five-process dumps from r5 + 1 P0-window-red evidence file = 100 files** (count: recompute) [Knife one hundred and thirty-nine: `+1` table = the D2-② thread-ladder archive `8cdd22b0` / table-body checksum `510b37bd` ⇒ recompute 75 tables / 81 files] [Knife one hundred and forty: `+1` table = the third external-baseline table, the D2-③ IMC byte measurement `86a40015` / table-body checksum `92d872fd` ⇒ recompute 76 tables / 82 files] [Knife one hundred and forty-one: `+1` table = the first real-MoE-tier archive `2dcf0212` / table-body checksum `ff3a741f` ⇒ recompute 77 tables / 83 files] [Knife one hundred and forty-two: `+1` table = the C4-attribution table `3c656109` / table-body checksum `c6176439` ⇒ recompute 78 tables / 84 files] [Knife one hundred and forty-three: `+1` table = the third real-MoE-tier archive, the `u_e` price table with all `1024` cells and the four-rule KL `f31433cd` / table-body checksum `b6a67d46` ⇒ recompute 79 tables / 85 files] [Knife one hundred and forty-four: `+1` table = the fourth table measured side by side with a published system on the same machine, the vLLM offload-backend contrast `5d77ac42` / table-body checksum `056c643f` ⇒ recompute 80 tables / 86 files] [Knife one hundred and sixty-six: `+1` table = the fourth table of the real-MoE tier `8d24f458` / table-body checksum `0b9abd62` => recompute 81 tables / 87 files] [Knife one hundred and seventy-one: `+1` table = the fifth table of the real-MoE tier `9829c574` / table-body checksum `9be653fa` => recompute 82 tables / 88 files] [Knife one hundred and seventy-two: `+1` table = the sixth table of the real-MoE tier `6aefa1b4` / table-body checksum `51a0e75d` => recompute 83 tables / 89 files] [Knife one hundred and seventy-three: `+1` table = the seventh table of the real-MoE tier `a51f6a4e` / table-body checksum `b21241fd` => recompute 84 tables / 90 files] [Knife one hundred and seventy-four: `+1` table = the eighth table of the real-MoE tier `d9c89bad` / table-body checksum `c5140bbe` => recompute 85 tables / 91 files] [Knife one hundred and seventy-five: `+1` table = the ninth table of the real-MoE tier `387271ba` / table-body checksum `e003c633` => recompute 86 tables / 92 files][Knife one hundred and seventy-six: `+1` table = the first table of the real-MoE routing line `a388cfc6` / table-body checksum `b3d4b626` => recompute 87 tables / 93 files][Knife one hundred and seventy-seven: `+1` table = the second table of the real-MoE routing line `effa8932` / table-body checksum `69243525` => recompute 88 tables / 94 files][Knife one hundred and seventy-nine: `+1` table = the third table of the real-MoE routing line `22b1e0cf` / table-body checksum `8c41dea3` => recompute 89 tables / 95 files][Knife one hundred and eighty: `+1` table = the decode-side residency end-to-end cost table D5-① `defd6ce3` / table-body checksum `bae96d19` => recompute 90 tables / 96 files][Knife one hundred and eighty-one: `+1` table = the synthetic decode-side residency end-to-end payoff table D5-② `428b3040` / table-body checksum `5bac3f7f` => recompute 91 tables / 97 files][Knife one hundred and eighty-two: `+1` table = the real-MoE decode-side synthetic-vs-measured comparison and cost-model transferability table D5-③ `e37062b1` / table-body checksum `5e68b5a6` => recompute 92 tables / 98 files][Knife one hundred and eighty-six: `+1` table = the real-MoE decode-side dynamic-window refresh family end-to-end measurement table D5-④ `02bb017e` / table-body checksum `dace4de2` => recompute 93 tables / 99 files][Knife one hundred and eighty-eight: `+1` table = the real-MoE decode-side synthetic-gauge failure attribution table D5-⑤ `2bde2dd9` / table-body checksum `230d5fde` => recompute 94 tables / 100 files] | raw |

🚨 **Translation status, stated as a rule instead of a list**: every file in this repository whose prose carries a claim now has
an English counterpart, and **which** files those are is machine-decidable rather than remembered: `git ls-files | grep -E
'_en\.md$|README\.en\.md$'` prints them. This file deliberately keeps no second enumeration of that set, because every such list
written here has gone stale inside one round. **What is not translated and will not be: `OPTLOG.md`** — the working lab log,
4000+ lines of pre-registration, landing, bookings and invalidations, an order of magnitude longer than everything translated put
together, and a log rather than a claim — and **`ATTRIBUTION.md`**, whose content is upstream licence text, the scope statements this front page
already makes in English, and the self-check commands — nothing in it is a measurement.

While translating, **no sentence of a Chinese original was rewritten**: the edit made to the original being translated is an inserted
pointer line near the top of the file, and that property is stated **as a criterion per knife** rather than as a fixed pair of numbers —
for the knife you are checking, `git show --numstat --format="" <knife> -- <the Chinese original>` must report **`deleted == 0`**,
i.e. insertion only. 🚨 **Registered as the fourth public false statement (`OPTLOG §5.2z10`)**: the wording used here used to *be* a
fixed pair, **added 2 / deleted 0**, and git refutes that pair. Recomputed 2026-11-29 (by the repository owner), the translation knives
do show `2 added / 0 deleted` on the original each of them translates — with one exception, `writeups/paper_short.md` is `1/0` —
but **the Chinese front page `README.md` is itself a Chinese original**, and across that same run of knives it reads `676df42` 9/0 ·
`60612bf` 1/0 · **`2645dde` 2/1** · `4d26a05` 1/0 · `e4739f9` 2/1 · `1abc7d7` 3/2 · `ca3bd1a` 4/0 · `1e7682f` 2/0, so **3 of the 8
have `deleted != 0`**; and the knife that wrote the sentence quoted just above, `2645dde`, is itself `2/1` ⇒ **it was false at the
moment it was committed**, which is a different and worse failure than merely going stale. The fixed numbers are therefore gone and
only the criterion remains. The Chinese front
page's index was appended to, and **stale pointers were corrected rather than left standing, three of them**: in an early round a
row that described the English blog1 as the translation of "the row above" (the Chinese original actually sits three rows lower);
then the header line of `README.md`, which named only two files as the English material after the set had already grown; and in
the present round the replacement text of that same header line, because it replaced one list with another list and a list goes
stale the moment the next translation lands — it now points at the table above instead of enumerating. Corrections to this
paragraph are likewise **kept rather than silently edited**: an earlier version said the deliverable index was **not** translated
(stale the moment the English index landed) and the version immediately before this one said **only `OPTLOG.md` is left**, which
was untrue at the moment it was written, because `ATTRIBUTION.md` had never been translated either.

Every English file is machine-checked against its Chinese original (structure 1:1, and no number either lost or invented), and the
whole markdown set is re-validated in the same round (every table's column count is machine-checked; we deliberately do not quote
the table total here — appending a log section changes it, so any total written into this file would go stale within one round).

**Retro-check, registered**: that alignment gate is **younger** than the oldest English file, and running it backwards over that
file in the same round as the resume translation caught **1** real defect in it — a zero of the Chinese original had been rendered
as the English word "zero" instead of the digit, which is exactly what the gate's reverse check (no number of the original may be
lost) fails on. Fixed in the same round, so the sentence above about every English file being machine-checked became true only
then; before that it was an over-claim about one file, and we record it as such instead of pretending otherwise.

**Term map** (for reading the Chinese tables): 空对照 = empty/never-firing control arm · `底_pair` = pair floor · `底_序` = order floor ·
挂账 = booked unsettled (no verdict) · 预设判决树 = pre-registered decision tree · 前置 = pre-check · 落点 = landing ·
价签 = price tag · 稠密税 = dense tax · 双峰 = bimodality · 每实例一次性偏移 = per-instance one-off offset · 追认 = ratify.

---

## 5. Licence and attribution

The code tree derives from `labmlai/annotated_deep_learning_paper_implementations` (MIT, see `LICENSE`); all of this project's work
is inside the `glu_variants` subtree. See `ATTRIBUTION.md`, which also records that **`HANDOFF.md` (the Chinese working handoff file)
is deliberately not published**.

**Author**: 曹志瑄 (Zhixuan Cao) · Jiangsu Police Institute · Cybersecurity and Law Enforcement · sophomore · GitHub [@adomlans](https://github.com/adomlans)
— no e-mail address in the public repository (scraping); please use Issues.
　　**Boundary note, stated plainly**: the sentence above covers three places — the current tip's files, every commit's metadata
　　**and every blob in history** — and it only became true after a full-history rewrite done **after** the first push. Before that
　　rewrite, this repository's pushed history really did contain a real address (13 file×commit entries). The rewrite's self-check
　　and the **honest boundary** after the force-push (GitHub may retain the old objects for a while; clones made earlier keep the old
　　blobs) are in `ATTRIBUTION.md` §5 row 4; the scan command is `ATTRIBUTION.md` §3 item ⑤. Apart from that one string the rewrite
　　changed not a single byte (tip tree identical, diff = 0 bytes).
　　**Measured update (2026-11-26)**: the force-push landed (remote tip = `ca3bd1a`) and a **fresh clone measures 0 across full history**;
　　but fetching the discarded old tip SHA explicitly still retrieves the old history ⇒ the sentence above about retained objects is a
　　measurement, not modesty (only a GitHub Support request or deleting and recreating the repository would remove them for good).  (Knife forty-six addendum: the remote tip quoted in the parentheses above was a live reading frozen into the body text and is stale by now; remote state has to be recomputed on the spot, the check being `git ls-remote --heads <deploy-key URL> main`, and the body text of this repository is **not** allowed to hard-code a remote short code again.)
