# Unit-price expert placement for heterogeneous MoE — measurements, price tags and one negative result on a 12-thread desktop

> Short paper, self-contained English version of `paper_short.md`. Deeper links (Chinese): derivations of the criterion and of the
> price tags in `blog2_two_walls_placement.md` §8/§9; the measurement discipline and "why this ruler fails" in
> `blog1_measurement.md` §9; index and reproduction in `README.md` §4/§8.
> **Every number carries the `md5` prefix (first 8) of the archived verdict table it came from.** All archives are in `results/`,
> all were run by hand and committed in full, with machine state in the header line.

---

## Abstract

On an 8-expert / top-2 SwiGLU MoE, with 3 experts resident on GPU and the rest resident on CPU as **int8 weights, fetched by
routing**, on an i5-10400 (6C/12T, dual-channel DDR4, measured 42GB/s, 12MB L3, no AVX-VNNI) + RTX3060, we show:

1. **Use "unit price", not "heat", as the placement criterion.** `u_e` = the KL measured when expert *e* alone is put on the CPU leg.
   0 free parameters; on 3/3 corpus segments the resident set it selects **is** the measured-KL-minimal one (`2e7f1cb2`, `3ce6836d`).
2. **The CPU side has two walls and the crossover must be measured.** The byte wall (weight bytes / 42GB/s) and the compute wall
   (AVX2 `maddubs` ceiling) cross at ≈5 CPU-resident experts; the GPU side pays by weight bytes (`ebf87c3b`, `0bdd9f58`).
3. **Zero-traffic experts still pay (the dense tax), and it can be removed.** After traffic-sparse batching:
   **35.8→3.6us (fp32) / 20.6→1.8us (bf16)** per frame, so `bs=1` decode becomes **34.1% faster than the pure-CPU path** of the same build (`64436f8a`).
4. **Negative result (the headline; scope = this paper's four attempts)**: **dynamic placement — moving experts as traffic drifts —[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.] [Count update, knife seventy-four, public face: now six decision trees and six unsettled bookings; old wording kept, not deleted.]
   was never validly evaluated once across four pre-registered, pre-committed decision trees.** All four trees died at the *ruler[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.] [Count update, knife seventy-four, public face: now six decision trees and six unsettled bookings; old wording kept, not deleted.]
   pre-check*. The final qualitative cause, called "arm-identity fixed effect ≈8%" in r4 and **reclassified in r5 as a
   per-instance one-off offset** (`σ_inst≈1.6%`, worst-cell per-process range 4.73~7.42%): engine instances built from literally the
   same configuration carry a stable offset unrelated to ground truth, and it **does not respond to the number of passes, to the
   estimator, to arm build order, or to the number of processes** ⇒ **arm-vs-arm differences of ≲5~7% are not resolvable on this
   machine** (`48499173`, `1f69a7cb`). The escape hatch "**buy one more layer of replication**" was **killed offline**: `k=3` resident
   instances raise the pre-check to `P(green)≈98%` but still cannot decide the outcome (the `±1σ` on the question's `T` remains
   **3.9x** the spacing between decision points; deciding needs `k≈47` = 329 resident instances = RSS 57.9GB = physically impossible),
   and what kills it is **not** the working set but the pair "cross-instance pairing + denominator inflation".

🚨 **This paper contains no "adaptive placement works" claim.** Every citable gain comes from **one-shot placement at start-up**.

---

## 1. System under test and the boundary of the claim

- Model: SmolLM shapes (`D=576, N=1536`), the 8 experts of layer 8's MLP used as 8-of-2, **real weights, real shapes**.
  🚨**The two calibers must not be cross-cited**: **real-source** = SmolLM-135M's real weights and real shapes (the archive
  header literal `[真源]`, w1/w3/w2 together **2.53MB**/expert); **demo-shape** = `D=1024/expert=2048` + `torch.randn` toy
  weights (gemm one matrix 2MB, SwiGLU three matrices 6MB/expert). **13** archives in `results/` ran on the demo-shape
  caliber (live criterion `grep -l D=1024 results/*.txt`, recomputed this round) ⇒ the sentence above **does not cover them**:
  `ebf87c3b`, `3840ec53`, `ee301770` cited in §3.1/§3.2 of this paper and `5bb8a840` cited in §1 are all among them;
  per-archive inventory: `OPTLOG.md` §5.2z10.
- **Referee** = a same-architecture 8-of-2 **fp32 dense MoE**, not the original model ⇒ quality is reported as **relative quantities
  only**, and only next to the reference row: "replacing a dense FFN with an MoE at all" already costs
  **356x / 668x / 871x / 1585x** (four bs settings, `fba72657`, `13f8740c`; the `bs=1` setting = reference row `KL=1.754e+00` ÷
  that setting's cheapest cell `4.928e-03`, 🚨 `top1=0.00%` on that reference row is a single draw ⇒ only the KL magnitude reads) — inside that reference frame, KL differences between engine
  cells can only be read as "between gc values / between dtypes".
- Memory is always reported as **peak / steady state** in two columns (high-water and steady state differ by ~200MB, `5bb8a840`).
- All constants are machine-specific (42GB/s, 250GB/s, 12MB L3, 6C/12T, a desktop steals cores).
  **What transfers is the method and the conclusion, not the numbers.**

---

## 2. Measurement method (the "rig" of this paper)

| Part | How | The accident it prevents |
|---|---|---|
| Same-process rotation pairing | all arms of one cell alternate **inside one process**, one forward and one reverse round | cross-process drift in absolute values being read as a gain |
| Aggregation | **p50 / block sum**; 🚨 **min-of-N forbidden** | `ROUNDS=2` manufactured a fake 27%; T8 a fake −16% |
| Commit threshold | header `loadavg < 0.8`, `ROUNDS ≥ 7`, per-round σ% | a core-contended round entering the record |
| Empty control group | 2~3 arms with **literally identical configuration that never fire** | — (the protagonist of §6) |
| Positive control | one arm that is **known to be slow** (member set deliberately wrong) | "the ruler is broken" being read as "there is no effect" |
| Upper-bound anchor (oracle) | the probe knows every block's correct answer, zero reaction latency, but **pays the same migration cost** | conflating "it tracks slowly" with "the ceiling was never there" |
| Gates ⓪~⑨ | bitwise equivalence, slot↔expert mapping re-checked, graph not re-recorded, counters and routing identical, placement independence, zero migration in the static arm … | caught **4 real bugs** |
| **Pre-registered decision tree** | pre-conditions + question + prediction, **written into the docstring before the run**, evaluated automatically by code, landing printed | picking, afterwards, whichever threshold explains the result |

**The key discipline**: pre-conditions (is the ruler fit) and question (the science) are **separate**. Pre-check fails ⇒ the question
may not be read, and the landing can only be "booked unsettled".

---

## 3. Evidence for the three legs

### 3.1 Two walls on the CPU side

The marginal cost of one CPU expert is `max(weight bytes / 42GB/s, compute)`, and the two walls cross at
**≈5 slots/expert** (`ebf87c3b`). **The exact caliber of `3.07x`** 【that round ran on the demo shape `D=1024/N=2048`:
gemm one matrix 2MB/expert, SwiGLU three matrices 6MB/expert】: taking the slope between the C-column points `bs=32→128`
⇒ gemm `8.2us/slot`, swiglu `25.2us/slot` ⇒ **3.07x marginal cost per slot** ⇒ the three matrices hide **no extra serialisation**,
they honestly pay 3x. 🚨 It is neither a whole-frame ratio nor "real shape vs demo shape": the whole-frame `swiglu/gemm` moves with bs —
rotation caliber, C column bs=1/4/32/128 = **2.25/2.79/2.89/3.02** (`ebf87c3b`); solo caliber =
**2.241/2.310/2.690/3.018** (`3840ec53`) ⇒ **≈3x holds only at bs=128; the low-bs truth is 2.2~2.4**.
For the real shape (SmolLM `D=576/N=1536`, w1/w3/w2 = **2.53MB**/expert) the byte wall is **63us/expert**, not the 147us of the 6MB case.

### 3.2 The GPU side pays by weight bytes

Taking the hot experts' weights on the GPU half from fp32 to bf16: end-to-end **−15.4% (gemm) / −33.9% (swiglu)** (`ee301770`),
but **calibration values must be measured**: the effective bandwidth of a bare `mm` and the end-to-end realised gain are not the
same thing (the `dtrate` probe).

### 3.3 Dense tax and decode

A zero-traffic expert still pays **35.8us (fp32) / 20.6us (bf16)** per frame — 🚨those two numbers are a **derived quantity** of
`64436f8a`, not a native reading in the archive: the same `cat` implementation's `gc=3→8` per-frame difference ÷ 5 experts =
fp32 `(0.433 − 0.254)/5 = 0.0358ms`, bf16 `(0.318 − 0.215)/5 = 0.0206ms` (endpoints = rows 46 / 48 / 58 / 60 of the block-A
placed-right table; arithmetic and row inventory in `OPTLOG.md` §5.2z10); traffic-sparse batching
compresses it to **3.6 / 1.8us** (÷9.9 / ÷11.4), so the best `bs=1` cell is **0.184ms** < the same build on pure CPU **0.279ms**
= **−34.1%** ⇒ the intuition "under decode you must fall back to pure CPU" is void (`64436f8a`).
🚨 Batching lands only at `bs=1`: at `bs=128` the traffic path loses **+238.3%** (`25746271`).

---

## 4. The unit-price criterion (this paper's transferable output)

**Definition** `u_e` = the KL measured when only expert *e* is placed on the CPU leg (`gc = E−1`); `kappa_e = u_e / hit_rate_e`.
**Criterion** resident set = the one that minimises `Σ_{e∈CPU} hit_e × u_e` under the capacity budget; swap threshold `thr_rel = 5%`.
**Cost** 0 free parameters, one offline table of **8 floats**.

| Check | Result | Archive |
|---|---|---|
| Within-segment rank stability | Spearman **+1.00 in all three segments** (n=9/10/6) | `2e7f1cb2` |
| Cross-segment rank stability | 23 cells **0.92~1.11** | `2e7f1cb2` |
| Additivity (verifiable at the endpoints) | predicted / measured = **0.902 / 1.070 / 0.920** | `2e7f1cb2` |
| **Is the selected resident set the measured optimum** | **3/3 segments: yes** | `3ce6836d` |
| Versus the old criteria (coverage / heat) | coverage-optimal is **1.60x more expensive** on the drift segment | `3ce6836d` |
| One checkable prediction | predicted drop **8.0%** ↔ measured **7.99%** | `27f8c744` |
| Cross-domain | `kappa_e` cross-segment Spearman only **+0.16**, `u_e` **+0.62/+0.88/+0.81** ⇒ look up the `u_e` table, **one copy per domain** | `2e7f1cb2` |

⇒ "who is hotter" is a proxy; "who makes int8 pay more KL" is the bill. And that ledger is 8 floats on this machine.

> 🚨**The header-load caliber of `2e7f1cb2`** (a header of `loadavg 0.82/2.63/2.68` above the `<0.8` threshold — it is **one of 7**
> archives committed anyway, and the earlier claim "the only archive in this repository" is false; the other 6 = `8fb8f1c3` **2.13**,
> `85281ac9` **0.86**, `6a34d45c` **0.81**, `6a37a7e1` **1.22**, `bb210c99` **1.44**, `556d5e9b` **2.54**; criterion = read the
> first `loadavg` number of every header against `0.8`, full list and live recomputation in `OPTLOG.md` §5.2z10): ① everything the text takes from it is **ranks and ratios**
> (Spearman +1.00 in all three segments, cross-segment 0.92~1.11, additivity 0.902/1.070/0.920, `kappa_e` cross-segment +0.16) —
> **not one absolute µs**; ② `u_e` itself is a **KL = deterministic quantity**: recomputing on the same input is bitwise identical, and
> core contention changes the **elapsed time**, not the **reading**; ③ line 5 of the archive carries a downgrade notice **printed by the
> rig itself** ("with `loadavg > 1.5` absolute values are inflated overall — a desktop is stealing cores — read only relative values
> within one run"); ④ the original scope of the `<0.8` threshold was written for "**P0-② style timed rounds**".
> ⇒ it **remains a valid verdict table**, but **only ranks/ratios may be quoted**. This boundary is also in the freshness-credential
> column of the corresponding row of `writeups/README.md` §4.

🚨**The criterion of this section is now formalised (archived by the seventy-second cut, short code `b5e13add`)**: "pick the resident subset by unit price" is written as an integer knapsack — choose a set of experts inside the residency budget so that the cost on the CPU leg is minimal; the **exact optimum** under that same form comes from dynamic programming cross-checked cell by cell against brute force (120 synthetic instances per cell, zero timing, zero measurement). The readings: in the same-size cells (`rho` = 1) the unit-price order picks exactly that optimum, the `delta` mean is `0.0000` and the "unit-price order = optimum" share is `100%`; when the size ratio is raised to `rho` = 16 the gap rises to `0.0189` (gauge A) and `0.0024` (gauge B), the worst single cell being `0.2778`, while the popularity order in the same cell reaches `0.7913` ⇒ the transferable output of this repository therefore gains one more **upper-bound gauge**: "how far from optimal" stops being an adjective and becomes a computable number bounded between zero and one; 🚨it rewrites not one existing `u_e` reading in this section.

### 4.4 A `rho` ladder: the claim "the gap grows with heterogeneity" put on an assessment slot — it did not pass (archive `114c75a9`, table-body hash `506e880a`)

| Ladder rung (`E=8` and `phi=0.35` pinned, 120 instances per rung) | share where unit-price = exact optimum, target A / target B | unit-price mean delta A / B | index-order worst-case delta A / B |
|---|---|---|---|
| `rho = 1` (same size, trivial rung) | 100% / 100% | 0.0000 / 0.0000 | 0.9625 / 0.9998 |
| `rho = 8` | 75% / 87% | 0.0137 / 0.0034 | 0.9343 / 0.9996 |
| `rho = 16` (16x spread in sizes) | 73% / 96% | 0.0189 / 0.0024 | 0.9480 / 0.9993 |
| monotonicity self-check printed in the table body | inversions A `6/36`, B `17/36` | after dropping the trivial rung A `6/28`, B `17/28`, so monotone non-decreasing = no | ladder-wide floor A `0.9259`, B `0.9993` |

- **The claim that dies here**: "the gap between the unit-price order and the exact optimum grows **monotonically** with heterogeneity" — the verdict comes from the self-check the table body prints itself (fourth row), not from the prose. Before this cut the sentence existed only as a verbal claim with no falsifiable table on disk; the seventy-ninth cut built the assessment slot and the eightieth cut, on the table the user ran, killed it.
- **What survives** (all three read from this one archive `114c75a9`): (i) **at the same-size rung both targets hit 120 out of 120** — but that rung is also what makes monotonicity look good (with equal sizes a per-count budget and a per-byte budget are equivalent, so the unit-price order must be optimal), so the text **drops it before discussing monotonicity**; (ii) **`hit` weighting changes the conclusion**: target A falls from 100% to 73% while its mean delta rises to 0.0189, whereas target B still holds 96% at `rho = 16` with mean delta 0.0024 ⇒ the damage from heterogeneity lands **only on the unweighted target**; (iii) **the one thing that is stable across targets is how expensive the naive orders are**: the index order's worst-case delta has a ladder-wide floor of 0.9259 and 0.9993 (in the worst case it pays essentially the whole CPU leg), the popularity order reaches 0.7913 and 0.6359 at worst, while the unit-price order is no worse than either naive order in 9/9 rungs (A capped at 0.2778, B at 0.1636).
- **Limitation of this rig (booked, caliber unchanged)**: the table prints the **mean** delta only for the unit-price order and only the **maximum** for the other three orders ⇒ cross-order comparison is possible only on the maximum column; and it does not compare means against another equally cheap heuristic (the ratio order) — on the maximum column the unit-price order is no worse than the ratio order in only 1/9 rungs for target A and 6/9 for target B ⇒ **the unit-price criterion beats the naive orders, it does not win everything**. [**knife eighty-two · 2026-12-04 revokes this item**: the mean column now exists, supplied by archive `2d3bb494` (same instance batch and same `scan_cell` as the column above) ⇒ the rig-limitation attribution is void — it was an attribution error of the previous cut, not a limitation of this table. New reading: on the mean caliber the unit-price order is no worse than the ratio order in A `1/9` (A `0/8` after dropping the trivial rung) and B `5/9` (`4/8`), the **same direction** as what the maximum column alone could show (A `1/9`, B `6/9`), and neither caliber supports putting the unit-price order above the ratio order; against the heat and index orders it stays `9/9` on both targets (`8/8` after dropping the trivial rung) ⇒ the claim this section keeps narrows to one sentence: **the unit-price order walks away from the two worst orders with zero tuning**; and size awareness changing direction with the `hit` weighting (in A's 8 non-trivial rungs the ratio order's mean delta is lower in every one, `0.0029~0.0106` versus `0.0076~0.0189`, while on B the unit-price order wins `4/8`) is booked as a shape, not written as a conclusion]
- **Cross-check**: exact DP versus brute force reconciled cell by cell over 2160 cells (all instances at `E = 8`), per-cell absolute difference < 1e-9 — the exact-optimum side is not this paper's own assertion.

### 4.5 External-validity assessment slot: the §4.4 ladder re-run on another pair `(E, phi)` — the shape replicates, but the "share of hitting the exact optimum" is more brittle than the old table suggested (archive `b7bc8235`, table-body hash `004ed220`)

| Reading after dropping the `rho = 1` trivial rung, min~max over the 8 rungs (formula = recompute `min`/`max` over the table-body columns of the two archives; per-rung values live in the archives) | `E=8` with `phi=0.35` (archive `2d3bb494`) | `E=12` with `phi=0.60` (archive `b7bc8235`) | how to read this row |
|---|---|---|---|
| share where the unit-price order = the exact optimum, A / B | `73%~85%` / `86%~96%` | `52%~99%` / `64%~98%` | not a uniformly lower level: it **drops faster as `rho` rises** — E=12's A runs `99→85→65→57→59→52→57→61%` rung by rung while E=8's A stays a flat band (on `b7bc8235`) |
| unit-price mean delta A / B | `0.0076~0.0189` / `0.0012~0.0059` | `0.0001~0.0165` / `0.0002~0.0080` | in both slots the A side pays about an order of magnitude more than the B side |
| ratio-order mean delta A / B | `0.0029~0.0106` / `0.0013~0.0114` | `0.0012~0.0051` / `0.0003~0.0020` | the ratio order is never dearer than the unit-price order in either slot ⇒ "unit-price beats the ratio order" does not hold |
| unit-price no worse than the heat / index orders (8 rungs) A / B | `8/8` / `8/8` | `8/8` / `8/8` | the one shape that replicates across the two slots: the unit-price order walks away from the two worst orders |
| monotonicity self-check printed in the table body (inversions after dropping the trivial rung, out of 28 pairs) | A `6`, B `17` | A `1`, B `1` | both slots print monotone non-decreasing = no ⇒ the claim §4.4 killed is not an accident of this one parameter pair |

- **Why this section exists**: the §4.4 ladder is pinned to one pair `(E=8, phi=0.35)` ⇒ whether the shape is bound to that pair is not something the earlier tables can answer. The eighty-third cut changed the two switches `E` and `phi` together (the other pair takes `E=12` with `phi=0.60`) and the eighty-fourth cut archived the run the user executed, which is the file cited above. The rig did not change by one character: same ruler, same DP-versus-brute-force cross-check, same seed and the same number of instances per cell.
- **One axis cannot be split into two (booked as a boundary)**: `E` and `phi` were changed **together** ⇒ this section can only say "the shape replicates on this pair of parameters" and cannot attribute any difference above to `E` alone or to `phi` alone (splitting them needs another single-variable assessment slot ⇒ booked as a tail, not started in this cut). [**knife eighty-seven · 2026-12-04 this tail is now closed**: the single-variable assessment slot was archived verbatim by the user as `bf49217b` (`E=12` with `phi=0.35` — it differs from `2d3bb494` by one `E` and from `b7bc8235` by one `phi`) ⇒ the three-archive comparison table below turns “cannot be split” into “it has been split”; the old wording of this item is kept, as usual]

| The three archives compared along two **single-variable** axes (after dropping the `rho = 1` trivial rung, min~max over the 8 rungs; formula = recompute `min`/`max` over the table-body columns of the three archives; per-rung values live in the archives) | `E=8` with `phi=0.35` (archive `2d3bb494`) | `E=12` with `phi=0.35` (archive `bf49217b`, newly archived by this cut) | `E=12` with `phi=0.60` (archive `b7bc8235`) | how to read this row |
|---|---|---|---|---|
| share where the unit-price order = the exact optimum, A / B | `73%~85%` / `86%~96%` | `48%~98%` / `72%~99%` | `52%~99%` / `64%~98%` | along the `E` axis what falls is the **lower bound** (`73%` → `48%`) while the upper bound instead rises to `98%` ⇒ not a uniformly worse level, but larger dispersion inside a single archive (`bf49217b`) |
| the **upper bound** of the unit-price mean delta on side A (the first difference along each axis is written inside the cell) | `0.0189` | `0.0277` (along the `E` axis `+0.0088`) | `0.0165` (along the `phi` axis `-0.0112`) | what the eighty-fifth cut read with both switches flipped at once, `0.0189` → `0.0165` (`-0.0024`) = **two opposite-signed changes that roughly cancel** (formula = `0.0277 - 0.0189 = +0.0088` and `0.0165 - 0.0277 = -0.0112`) ⇒ it cannot be read as “the criterion is insensitive to the parameters” (`2d3bb494` · `bf49217b` · `b7bc8235`) |
| unit-price maximum delta A / B | `0.1271~0.2778` / `0.0584~0.1636` | `0.0337~0.3929` / `0.0049~0.1688` | `0.0101~0.2570` / `0.0168~0.2112` | the worst cell of the three archives lands on this `E`-axis archive (A `0.3929`) ⇒ the tail risk is lifted by `E` alone (`bf49217b`) |
| ratio-order mean delta A / B | `0.0029~0.0106` / `0.0013~0.0114` | `0.0017~0.0071` / `0.0005~0.0071` | `0.0012~0.0051` / `0.0003~0.0020` | in all three parameter sets the ratio order is never dearer than the unit-price order ⇒ “unit-price beats the ratio order” fails in both directions once the axis is split (`bf49217b`) |
| unit-price no worse than the heat / index orders (8 rungs) A / B | `8/8` / `8/8` | `8/8` / `8/8` | `8/8` / `8/8` | the only shape that does not move along either axis ⇒ the single claim surviving this section is still this one (`bf49217b`) |
| monotonicity self-check printed in the table body (inversions after dropping the trivial rung, out of 28 pairs) | A `6` · B `17` | A `1` · B `2` | A `1` · B `1` | all three parameter sets print monotone non-decreasing = no ⇒ the claim §4.4 killed is still dead after the single-variable split (`bf49217b`) |
| share of the all-CPU cost taken by the exact optimum, A / B | `0.2647~0.3705` / `0.1538~0.2194` | `0.2206~0.3011` / `0.0966~0.1329` | `0.0935~0.1242` / `0.0360~0.0425` | the `phi` axis cuts this denominator by more than half (`0.2206~0.3011` → `0.0935~0.1242`) while the `E` axis only lowers it one notch ⇒ the two archives across `phi` **cannot be compared on absolute magnitudes directly**; this section only compares orders inside one archive (`b7bc8235`) |

- **Now that the axis is split, “the shape replicates” needs a qualification**: the upper bound of the mean delta on side A moves `+0.0088` along the `E` axis and `-0.0112` along the `phi` axis ⇒ the `-0.0024` read by the eighty-fifth cut is **two opposite-signed changes that roughly cancel**, not the criterion being insensitive to the parameters; this cut only books the cancellation and does not invert it into “`E` is harmful / `phi` is helpful” —— the three self-checks in the table above all print monotone non-decreasing = no, so no monotonic story stands up on either axis (`bf49217b`).
- **`E` on its own is the worst of the three axes**: the A-side mean-delta upper bound `0.0277`, the maximum delta `0.3929` and the hit-rate lower bound `48%` all land on `bf49217b` ⇒ “a different parameter set is steadier” does not hold on the `E` side (`bf49217b` differs from `2d3bb494` by one `E`).
- **Only the cross-order item survives**: the unit-price order is no worse than the heat / index orders in all three archives `8/8` each; the number of rungs where it is no worse than the ratio order stays below half in every archive —— A `0/8` (`2d3bb494`) · `1/8` (`bf49217b`) · `1/8` (`b7bc8235`), B `4/8` · `3/8` · `3/8` ⇒ the claim of this section is still that one sentence: **the unit-price order walks away from the two worst orders with zero tuning**, not “the unit-price order wins” (`bf49217b`).
- **The external validity here reaches the parameter surface only**: every reading still comes from the same 12-core desktop, the same interpreter and the same synthetic size distribution, and the `E=12` rung sits inside what the exact DP can enumerate ⇒ "a different machine / real scale" is outside this section's scope (see §7 Limitations).
- **How many rungs are no worse than the ratio order (caliber completed)**: after dropping the trivial rung, out of 8 rungs the unit-price order is no worse than the ratio order in A `0/8` / B `4/8` on the old slot and A `1/8` / B `3/8` on the new one ⇒ neither side reads as "unit-price wins"; the two are put side by side only to show this is **not a single-point accident** but a shape shared by this family of parameters.
- **Change the column and the rung count moves by one (self-limiting · the check sits on this line)**: on the same batch of instances (`E=8` and `phi=0.35` ⇒ `114c75a9` and `2d3bb494` are the same batch, the same `scan_cell`), "no worse than the ratio order" counts A `1/9` · B `6/9` on the **maximum** column, A `1/9` · B `5/9` on the **mean** column, and A `0/8` · B `4/8` on the mean once the trivial rung is dropped ⇒ the sentence above about "never a majority" holds only on the mean caliber after dropping that rung: switch to another column or another dropping rule and this count shifts by one rung ⇒ this paper writes it as a shape, not as a claim. Same place, one device fact is booked: that half-sentence of cross-archive comparison inside the archive's self-check line (`比值序 A 侧 1/9、B 侧 6/9`) is a **typed literal in the printout**, not something this table computes (`grep -n '第八十刀只能按' pricing_gap.py` shows it), and the paper re-derived it column by column, rung by rung, before copying it in —— reading `114c75a9` with `awk -F"|" '/^\| [AB]\(/ {t=substr($2,2,1); n[t]++; if ($10+0 <= $12+0+1e-9) c[t]++} END {for (k in n) printf "%s %d/%d\n", k, c[k], n[k]}'` returns A `1/9` · B `6/9` ⇒ the literal is not a wrong number today, but the table-body hash does not protect it (it lives inside the table body, so touching it moves the hash). [knife ninety-one · 2026-12-04] [knife ninety-two · 2026-12-05] 🚨 the sentence above that this literal "is not a wrong number today" holds on **that one rung only**: reading the same `awk` check into the other two archives —— `b7bc8235` (`E=12` with `phi=0.60`) returns A `2/9` · B `2/9` from its own table 3 and `bf49217b` (`E=12` with `phi=0.35`) returns A `1/9` · B `3/9`, while the table body of both of them prints `比值序 A 侧 1/9、B 侧 6/9` ⇒ that sentence **is a wrong number** inside the hash-protected table body, and it also says "the same table" while copying another archive's readings. Archives are not retro-edited (touching the table body moves the hash, and booked hashes must not change) ⇒ the fix goes into the device: from this cut `pricing_gap.py` computes those two counts from **its own table 3** and prints them on the same self-check line, the typed literal is gone (recomputed check `grep -c '第八十刀只能按' pricing_gap.py` returns `0`); the data columns of table 3 and of the table 3 appendix did not move by one byte, and the default-caliber hash `598c4945` (table 1 plus table 2) is still there verbatim ⇒ the price is booked too: re-running the ladder rung prints a new self-check line and a new hash that differ from the three booked archives (the data columns stay identical rung by rung ⇒ cell-level reconciliation goes through the table body, not through the whole-archive hash). [**knife ninety-three · 2026-12-05**] The cost registered above now has its own archive: the rerun of the main checkpoint after the device fix is archived as `f45ff08e` (table-body checksum `c8cbe642`, header line `loadavg 0.44` clears the `<0.8` gate). Its table body is byte-identical to that of `2d3bb494` — recompute rule: at the repository root `diff <(grep -E '^\| [AB]\(' the old file) <(grep -E '^\| [AB]\(' the new file)` returns **0 lines** of difference (36 rows per rung × 2 files = 72 table rows) ⇒ what changed is only that one sentence on the self-check line and the checksum itself ⇒ "the checksum protects the numbers but not the sentence" used to be an inference; this file makes it a contrast you can recompute cell by cell: identical numbers with a different checksum is exactly the positive credential for that sentence. [**knife ninety-five · 2026-12-05**] The same event now has a second physical instance at a second checkpoint: the rerun at `E=12` and `phi=0.35` is archived as `c8c83bf8` (table-body checksum `e7672c9a`, header line `loadavg 0.78` clears the `<0.8` gate). Its table body is byte-identical to the old file `bf49217b` (checksum `06b47b08`) — the `diff` rule above recomputes to **0 lines** of difference ⇒ what changed is only that self-check sentence and the checksum. 🚨And the old file's sentence cannot be read off this table body: the old file prints "ratio order A side 1/9, B side 6/9", while this file computes it from its own Table 3 and prints A side 1/9 · B side 3/9 (dropping the trivial rung = A 0/8 · B 2/8). The same awk rule (the `delta maximum` column, the same `1e-9` tolerance, truncated before the appendix table title) gives the true values of the three old archives = `b7bc8235` A 2/9 · B 2/9, `bf49217b` A 1/9 · B 3/9, `2d3bb494` A 1/9 · B 6/9 ⇒ of the three files exactly one (`2d3bb494`) had its hardcoded literal right, and in the other two the table body held in place by a checksum prints wrong numbers ⇒ wherever this text touches the rung counts of this family it follows the recomputed value only and quotes no sentence from inside an archive file.
- **The third assessment position lands (ladder file 7 = whole file `c0883a33` / table-body checksum `0208653b`, run by the user with the full text archived; header loadavg `0.57` clears the `<0.8` gate)**: this file delivers two new facts at once. First — the side-A ladder self-check **prints "monotone non-decreasing = yes" for the first time** (inversion count `0` of `36` pairs; after dropping the `rho = 1` trivial rung, `0` of `28`), while the six archives ahead of it all print "no" on side A (`f45ff08e`, `114c75a9`, `2d3bb494` with `6` each, `b7bc8235`, `bf49217b`, `c8c83bf8` with `1` each) ⇒ the side-A inversion count walks `6`→`1`→`0` along the `E` axis. Second — with `phi = 0.35` held and `E` walked over `8`/`12`/`16` (`f45ff08e`, `c8c83bf8`, `c0883a33`), the side-A delta mean at the `rho = 16` rung = `0.0189`→`0.0277`→`0.0376`, and the share where the price order hits the exact optimum = `73%`→`51%`→`36%` ⇒ the instances getting harder in `E` is itself monotone. 🚨Neither sentence may be read as the claim holding: this is still one rho ladder and one `(E, phi)` group, none of the six "no" files was deleted, and between "prints yes for the first time" and "the claim holds" there still sit the number of ladders and the number of rungs. [**knife ninety-eight · 2026-12-05**]
- **The first assessment position that moves `phi` lands (ladder file 8 = whole file `97387638` / table-body checksum `28afed81`, run by the user with the full text archived; header loadavg `0.77` clears the `<0.8` gate)**: what this file delivers is not a new shape but **a rebuttal aimed at the previous cut** — the file before it (`c0883a33`) printed **monotone non-decreasing = yes** on side A for the first time, while this file changes only `phi`, from `0.35` to `0.5`, keeping `E` pinned at `16`, and side A goes back to **no** (inversion count `1` of `36` pairs; after dropping the `rho = 1` trivial rung, `1` of `28`); side B prints **no** as well (`3` of `36`; `3` of `28` after dropping) ⇒ the walk `6`→`1`→`0` along the `E` axis booked by knife ninety-eight is the reading of three points on the single `phi=0.35` line ⇒ printing yes for the first time is a **property of one position**, not a property of the `E` axis, and may not be extrapolated to another `phi`. Recomputed: the eight archives print `6` / `6` / `6` / `1` / `1` / `1` / `0` / `1` inversions on side A, and of the five distinct `(E, phi)` positions exactly one — `c0883a33` — prints yes ⇒ this family of readings stays a majority of no. One more ruler boundary comes with it: at the same `E=16`, walking `phi` from `0.35` to `0.5` gives at the `rho=16` rung a side-A delta mean of 0.0376→0.0219 and a side-B delta mean of 0.0082→0.0019, which looks like the criterion becoming accurate as the budget grows — but the denominator of `delta` is the all-on-CPU cost and `phi` changes that denominator (on the same rung the mean share of the exact optimum in the all-CPU cost goes 0.2105→0.1073) ⇒ across `phi` one may read the shape but never the size; and the hit share of the price order, side A 36%→36% and side B 53%→54%, does not co-move with the delta-mean column on this point ⇒ this text does not pick one column and speak. [**knife one hundred · 2026-12-05**]
- **The last corner of the 2x2 lands (ladder file 9 = whole file `e6b56f34` / table-body checksum `e41292ff`, run by the user with the full text archived; header loadavg `0.79` clears the `<0.8` gate)**: what this file delivers is again a rebuttal, and this time the thing it refutes is monotonicity along the `E` axis — once all four positions of `{12,16} × {0.35,0.5}` are filled, recomputing gives: on the `phi=0.35` side, walking `E` from `12` to `16` moves the side-A delta mean at the `rho=16` rung from 0.0277 to 0.0376 (`+0.0099`), while on the `phi=0.5` side the very same step moves it from 0.0229 to 0.0219 (**−0.0010, the other way**) ⇒ the sentence booked by knife ninety-eight that instances get harder as `E` grows holds on the delta mean only along the single `phi=0.35` line. And at that same place the share where the price order hits the exact optimum goes 51%→36% on both `phi` values ⇒ the hit-share column and the delta-mean column point in opposite directions at these two positions ⇒ this text does not pick one column and speak. This file itself: side A prints **no** (inversion count `1` of `36` pairs; after dropping the `rho = 1` trivial rung, `1` of `28`; that inversion sits between the `rho=8` rung's 0.019030 and the `rho=12` rung's 0.016381) and side B prints **no** (`2` of `36`; `2` of `28` after dropping). Recomputed: the nine archives print `6` / `6` / `6` / `1` / `1` / `1` / `0` / `1` / `1` inversions on side A, and of the six distinct `(E, phi)` positions still exactly one — `c0883a33` — prints yes ⇒ this family of readings stays a majority of no. The ruler boundary is booked as usual: the four positions have the mean share of the exact optimum in the all-CPU cost at the `rho=16` rung of 0.2206 / 0.1351 / 0.2105 / 0.1073 ⇒ changing `phi` changes the denominator, so across `phi` one may read the shape but never the size. [**knife one hundred and two · 2026-12-05**]
- **The difficulty axis steps outside the `2x2` square for the first time (ladder file 10 = whole file `73ea0fc2` / table-body checksum `24b10c07`, run by the user with the full text archived; header loadavg `0.77` clears the `<0.8` gate; the run took `1308` seconds)**: this file fills the `phi=0.35` line out to four positions `{8,12,16,20}` ⇒ outside the square there is finally a point. What it refutes is the walk along `E` that this ledger booked one knife ago: side A of this file prints **no** (inversion count `2` of `36` pairs; `2` of `28` after dropping the `rho = 1` trivial rung; both inversions anchored at the `rho=8` rung's 0.034029), so the walk of inversion counts along `E` changes from `6 → 1 → 0` to **`6 → 1 → 0 → 2`**; recomputed over the ten archives the side-A inversion counts are 6 / 6 / 6 / 1 / 1 / 1 / 0 / 1 / 1 / 2, and of the seven distinct `(E, phi)` positions still exactly one — `c0883a33` — prints yes ⇒ this family of readings stays a majority of no. The very same step (`E` from `16` to `20`, the `rho=16` rung) moves the delta mean from 0.0376 to 0.0317 (**−0.0059, the other way**) ⇒ the reversal booked last knife on the `phi=0.5` side is now on the table for both `phi` values, while the other three columns at that same rung are all monotone — hit share 73%→51%→36%→27%, delta maximum 0.2778→0.2226→0.1884→0.1422, mean share of the exact optimum in the all-CPU cost 0.2689→0.2206→0.2105→0.1835 ⇒ of those four columns only the delta mean fails to be monotone ⇒ **the third example of two columns that do not co-move**. The ruler boundary is booked as usual, and what it tightens is a sentence this ledger wrote one knife ago: that denominator spreads by `0.0854` across the four rungs ⇒ the earlier wording that it stays in one band across `E` was over-stated, **across `E` too one may read direction only, and reading size requires matching denominators first**. The instrument boundary is booked in the same stroke: the DP exact solution is cross-checked against brute force on `2160` cells with `1048576` subsets enumerated per cell (this family had previously been cross-checked at no more than `16` experts) ⇒ the cross-check cost grows exponentially in `E` (this whole file took `1308` seconds) ⇒ the difficulty axis is measured only as far as `E` around `20`; this knife does not modify the instrument, it registers the boundary. [**knife one hundred and three · 2026-12-05**]
- **The inversion cliff gets its inserted point (ladder file 12 = whole file `e8b243b7` / table-body checksum `f257f130`, run by the user with the full text archived; header loadavg `0.74` clears the `<0.8` gate)**: this slot inserts `E=10` with `phi=0.35` — it fills the `phi=0.35` line out to five positions `{8,10,12,16,20}`, and it exists to answer the one question the previous knife left behind: is `6 → 1` a cliff or a slope. Answer: a slope, and its very first step eats four of them — the side-A inversion count walking along `E` changes from the previous knife's `6 → 1 → 0 → 2` to **`6 → 2 → 1 → 0 → 2`**. This file prints **no** on side A (inversions `2` of `36` pairs; `2` of `28` after dropping the `rho = 1` trivial rung): one sits between 0.011759 at `rho=3` and 0.009906 at `rho=4` (amplitude 0.001853), the other between 0.020130 at `rho=8` and 0.019427 at `rho=12`; side B prints **no** too (`1` of `36`; `1` of `28` after dropping), its single inversion sitting between 0.006442 at `rho=12` and 0.006269 at `rho=16`, amplitude **0.000173** — while on that same `E` axis the largest side-B inversion of the `E=8` file is 0.004045, one order of magnitude away ⇒ the shape "side B inversions come in handfuls" is already gone by the step from `E=8` to `E=10`. 🚨The more consequential thing this file establishes is a new reading boundary: **changing `E` changes the instance set** — the 120 instances of each rung come from the same seed `20261204`, but change `E` and the whole feasible set changes ⇒ previous knives only forbade reading **size across** `phi`; this file pushes one step further: **shape** too may not be attributed across positions — that swap between which of `rho=3` and `rho=4` comes first is 0.011759 against 0.009906 at `E=10` and a different pair of numbers over a different 120 instances at `E=8`, and the two differences may not be subtracted ⇒ along `E` one may read only the column "prints yes or prints no"; every other column is compared only inside one and the same position. The mean-caliber self-check prints alongside: side A no worse than the ratio order 2/9 (1/8 after dropping), heat order 9/9, index order 9/9; side B no worse than the ratio order **7/9 (6/8 after dropping) = the highest of the same caliber over the twelve files** (the previous highest was 5/9); recomputed from this file's own Table 3 with the maximum columns and the same tolerance, ratio order A side 2/9 · B side 6/9 (`1/8`·`5/8` after dropping) ⇒ one caliber gives two objectives the separated pair 2 and 7 ⇒ this new high does not read as "the price order wins", it is only booked as printed. 🚨An instrument fact lands too: this file was run twice in a row (header date `14:00:38` and `14:00:45`, loadavg `0.78` and `0.74`, MHz `800.001` and `800.022`), the 36 table-body rows and the four self-check rows are character-for-character identical and the checksum is the same single `f257f130` ⇒ "the table body does not depend on machine state" gains one more cell-by-cell checkable physical example, after the two landed by knives ninety-five and ninety-six. DP exact solution cross-checked against brute force on `2160` cells. [**knife one hundred and six · 2026-12-06**]
- **The high-`E` end of the second `phi` line lands (ladder file 11 = whole file `72ac7fc4` / table-body checksum `6cba26a0`, run by the user with the full text archived; header loadavg `0.74` clears the `<0.8` gate; the run took `1730` seconds)**: this slot pins `E=20` with `phi=0.5`, and the `phi=0.5` line now holds three positions `{12,16,20}`. This file prints **yes** on side A (inversion count `0` of `36` pairs; `0` of `28` after dropping the `rho = 1` trivial rung) ⇒ the **second yes of the twelve archived files**; the two yeses sit at `(E=16, phi=0.35)` and `(E=20, phi=0.5)`, which is one diagonal, while the four neighbours of those two positions — `(12,0.35)`, `(12,0.5)`, `(16,0.5)`, `(20,0.35)` — all print no ⇒ "which assessment slot is more prone to monotone" is still not readable, and this knife only books where the two yeses are. On this file side A the "price order = optimum" share at the four rungs `rho=6/8/12/16` is 19% / 24% / 25% / 19%, while the `delta` mean of the same four rungs is 0.0175 / 0.0178 / 0.0198 / 0.0265 (monotone non-decreasing) ⇒ one column monotone and the other not, the two-columns-that-do-not-co-move here being a fact on one and the same axis; this text does not pick one column and speak. Side B prints **no** (`1` of `36`; `1` of `28` after dropping), its single inversion sitting between 0.003252 at `rho=6` and 0.003173 at `rho=8`, amplitude **0.000079** ⇒ the quantity the previous knife measured as "the smallest inversion amplitude among the rows that can be recomputed from that `4`-digit column of Table 3" falls from 0.000096 to **0.000079**, leaving a factor of only 1.58 between it and the half-grid resolution of the printed face, 0.00005 ⇒ that boundary is closing on one whole grid; this knife does not touch the instrument, it only books the new number. The cross-caliber comparison aligns for the first time: this file's Table 3-appendix gives, on the mean caliber, "price order no worse than the ratio order" as A side 1/9 and B side 1/9 (`0/8` each after dropping), and recomputed from this file's own Table 3 with the maximum columns and the same tolerance it is also A side 1/9 and B side 1/9 (`0/8` each after dropping) ⇒ of the eleven archives carrying a comparison self-check row, this is the first time the two objectives return the same pair of numbers at the same time (before this, the coincidence fell only on side A; on side B there was not a single instance). 🚨The instrument boundary is booked, and it changes a sentence the previous knife wrote itself: **elapsed time is not a controlled quantity**. Two whole files at the same `E=20`: ladder file 10 took 1308 seconds (header `MHz=802.541`) and this file took 1730 seconds (header `MHz=3999.963`) ⇒ the header frequency is more than twice as high while the elapsed time is 32% larger, and in the opposite direction ⇒ the real credential behind "the difficulty axis is measured only as far as `E` around `20`" is the `1048576` subsets enumerated per cell and the `2160` cross-checked cells, not the seconds; from here on, anything about "how far up this family can go" reports the enumeration scale and no longer the seconds. First-minus-last: A **+0.026542**, B **+0.005030**. [**knife one hundred and six · 2026-12-06**]
- **The first repeatability axis lands (ladder file 13 = whole file `e1f3f5d1` / table-body checksum `08b39404`, run by the user with the full text archived; header loadavg `0.77` clears the `<0.8` gate; the run took `1` second)**: this rung moves no parameter, it moves the **instances per cell** — `E=8` and `phi=0.35` untouched, only `120` becomes `180` (the comparison file = whole file `f45ff08e` / checksum `c8cbe642`), which is what makes the question "are the inversions structure or sampling noise" answerable for the first time. The printed inversion counts (after dropping the `rho = 1` trivial rung) go A `6 → 3` and B `17 → 13` ⇒ the sampling-noise explanation wins. But **which step** the inversions sit at passes the `n` test only `4` of `10` = `40%` of the time (this file has `6` adjacent descending edges, `4` shared with the other two `n`) ⇒ this knife institutes the caliber: **a claim about which step an inversion sits at needs at least two instance counts printed at the same position; one count alone is a reading, not a position**. Cross-check `3240` cells = 2 × 9 × 180 ⇒ every cell fully cross-checked, zero sampling. 🚨A comparability boundary is instituted at the same time: **the `delta` maximum column is not comparable across `n`** — the mean over the nine rungs goes A side 0.1654→0.1848 and B side 0.1009→0.1301, while over the same three `n` the `delta` mean, A 0.0109→0.0110 and B 0.0030→0.0029, and the hit shares A 81.56%→80.89% and B 91.44%→91.89% all hold inside ±2% ⇒ the extreme-value column grows because the sampling face grows, not because the criterion degrades. The other new credential of this knife is **cross-operator**: the same file run by the model returns, under the gauge "36 data rows + 8 quote rows" = 44 rows, md5 first 8 = `3ddec7b2`, character-for-character identical with the archived one (the gauge is written out here, so anyone holding both originals can recompute it) ⇒ the three items in the header line (`date` / `MHz` / `loadavg`) are confirmed to be nothing but freshness credentials. First-minus-last after dropping the trivial rung: A **+0.005047**, B **+0.000981**. [**knife one hundred and eight · 2026-12-06**]
- **The last rung inside the fully-cross-checked region lands (ladder file 14 = whole file `aa6a5f8a` / table-body checksum `9e91e806`, run by the user with the full text archived; header loadavg `0.77` clears the `<0.8` gate; the run took `1` second)**: the instances per cell go up to `227`, the cross-check prints `4086` cells = 2 × 9 × 227 ⇒ still fully cross-checked cell by cell; and since 2 × 9 × 228 = 4104 > 4096 while floor(4096 / 18) = 227, **`n ≥ 228` can never serve as a credential** — the previous knife had only a model-run demonstration of that, from this file on it is an archived one. Reading the three `n` together: inversion counts (after dropping `rho = 1`) go A `6 → 3 → 4` and B `17 → 13 → 11`, adjacent descending edges go `8 → 6 → 6`, their union is `10` and only `4` of them are shared by all three `n` = `40%` (`A 1.5→2`, `B 3→4`, `B 6→8`, `B 12→16`) ⇒ the position caliber above is not rhetoric, this file computes it. 🚨Attribution reversed: the `2` side-B inversions the previous knife left at this position, those "the heuristic share does not fall, the exact optimum degrades by itself" ones (`8→16` and `12→16`), **both fall to zero** at `n = 180` and in this file ⇒ the position is still there and the explanation flips ⇒ "which kind of inversion holds it up" is a position-type claim too and needs two instance counts as well. 🚨Denominator sensitivity, self-enforced: the same "`rho ≥ 6` high end" gauge gives, over the three `n` at this position, `4`/`8`, `3`/`6`, `3`/`6` = `50%` each, while the previous knife computed `73%` by pooling `9` assessment positions ⇒ from here on any high-end concentration must state its denominator in the same paragraph. The same file run by the model returns, under the same 44-row gauge, md5 first 8 = `c2e5fc7b`, character-for-character identical with the archived one. First-minus-last after dropping the trivial rung: A **+0.004939**, B **+0.001731** ⇒ the first-minus-last difference may not be cited as a trend claim on its own, only alongside the inversion count and the position stability. [**knife one hundred and eight · 2026-12-06**]
- **The `n` ladder lands at a second assessment position (ladder file 15 = whole file `fde3465d` / table-body checksum `0ffea66b`, run by the user with the full text archived; header loadavg `0.73` clears the `<0.8` gate; the run took `7` seconds)**: what moves is still the instances per cell — `E=12` and `phi=0.35` untouched, only `120` becomes `180` (the comparison file = whole file `bf49217b` / checksum `06b47b08`) — and the first thing this buys is not a new reading but **the reading device itself**. The A-side inversion count after dropping the `rho = 1` trivial rung is `1 → 0 → 1` over the three instance counts, and the printed monotonicity verdict reads `no → yes → no` character for character ⇒ ⭐**the binary verdict monotone non-decreasing = yes is a function of `n`**: the two yes verdicts previously cited as an achievement (`(E=16, phi=0.35)`, whole file `c0883a33`, and `(E=20, phi=0.5)`, whole file `72ac7fc4`, both single-rung `n = 120`) are **retracted from this knife on and may not be cited again**, and the reading that those two yes verdicts form a diagonal in the 3×2 grid is void. The position face collapses the same way: the union of adjacent descending edges over the three rungs is `5`, `0` of them shared by all three = `0%`, and even two-instance-count agreement leaves `1` edge = `20%` (at `E=8` the previous knife measured `40%`) ⇒ the position caliber instituted one knife ago reads zero here. Attribution: the last `B 8→12` inversion the previous knife left here, the exact-optimum-degrades-by-itself one, is no longer a descending edge at `n = 180` or in this file ⇒ all `3` of those explanations are **withdrawn**. Cross-check `3240` cells = 2 × 9 × 180 ⇒ every cell fully cross-checked, zero sampling. First-minus-last after dropping the trivial rung: A **+0.026684**, B **+0.007389**. [**knife one hundred and nine · 2026-12-06**]
- **The last rung of the `n` ladder lands (ladder file 16 = whole file `f62a27bf` / table-body checksum `99e5d563`, run by the user with the full text archived; header loadavg `0.77` clears the `<0.8` gate; the run took `10` seconds)**: the instances per cell go up to `227`, the ceiling of the fully-cross-checked region, and the cross-check prints `4086` cells = 2 × 9 × 227 ⇒ still fully cross-checked cell by cell. The A-side inversion count (after dropping `rho = 1`) returns to `1` and prints no ⇒ of the three rungs only the `180` one ever printed yes, so the retraction above is not rhetoric. The `delta` maximum column being incomparable across `n` is confirmed at this position for the second time: the mean over the nine rungs goes A 0.1426→0.1490→0.1494 (+4.8%) and B 0.0727→0.0817→0.0956 (+31%), while over the same three `n` the `delta` mean goes A 0.0127→0.0122→0.0126 and B 0.0029→0.0032→0.0033 and the hit shares go A 69.89%→71.11%→70.44% and B 84.44%→84.78%→84.44%, all inside ±2% ⇒ the extreme-value column still grows because the sampling face grows. 🚨High-end concentration hits the denominator floor at this position: the same `rho ≥ 6` high-end gauge gives over the three rungs A `1/1`, not applicable, `1/1` and B `2/2`, `1/1`, `1/1` ⇒ all `100%` on denominators of only `1`~`2` ⇒ this knife institutes the caliber that printing a percentage is forbidden when the denominator is `< 5`. Two more cross-operator credentials are handed over, and their strength rises from the 44-row short code to **all 32 characters of the table-body checksum** (`0ffea66b` and `99e5d563`, model-run ⇒ not part of the record); re-checking an old caliber also caught and registered one wording error: **the checksum is not a pure function of the assessment position, it also encodes the print-face version** — the two files at the same position carry checksums `06b47b08` and `e7672c9a`, and a line-by-line `diff` locates the only difference in those `2` cross-order mean self-check lines; after dropping them the remaining `42` lines have an identical md5 = `4ab777b6`. First-minus-last after dropping the trivial rung: A **+0.025140**, B **+0.006987**. [**knife one hundred and nine · 2026-12-06**]

---

## 5. Three cuts at the migration price tag (each cut overturned the previous caliber)

| Cut | How it was measured | Result | Landing |
|---|---|---|---|
| 1 (`6eabc1de`) | wall-clock difference of the flip window ÷ frame length | sync **19.30 frames/flip × 3.911ms = 75.5ms**; the flip itself p50 15855µs ≈ 4.1 frames ⇒ **only 1/5** | booked unsettled |
| 2 (`0e305a89`) | window split into C/H/**M**/P and attributed | sync **M/T = 81%** ⇒ the money is the **steady-state placement penalty while flipped**, not the switch itself | **I2**: table 3's price-tag caliber void; `thr_rel` must not be recalibrated on it |
| 3 (`22ff0967`) | add a control that is **flipped for whole segments** ⇒ `once=(tag+tagf)/2` cancels the steady term **by construction** | sync **once = 4.89 frames = 19.9ms**; async_staged once 1.09 frames ⇒ **ratio_once = 0.22**; the steady term **4.645 ms/frame** reported separately | **J2** (prediction hit) |

Self-consistency: after normalising both rulers to **ms/frame**, the self-consistency gap for sync is **9%** (<50%)
⇒ "the cancellation holds", so `19.9ms` may be used.
⇒ **what `thr_rel` needs is "how many frames does one switch cost" (a one-off); the steady term has the opposite sign in a real
decision and cannot be the threshold.**

---

## 6. Negative result: dynamic placement was not evaluated once in this project's four attempts, plus a quantitative proof that the ruler is unfit[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.] [Count update, knife seventy-four, public face: now six decision trees and six unsettled bookings; old wording kept, not deleted.]

### 6.1 Observation: the timed rounds never fired

`d9d54f5b` (n=25) reads the **decision counters** (immune to bimodality): **0 decisions per arm in the timed rounds**
(A1/A2/A3/C1/H1/H2 all 0 times / 0ms). ⇒ the "saves 20%~27%" seen in earlier dyn tables happened **outside the timed rounds**
(at start-up), and under the timed caliber it can only be read as **【one-shot placement at start-up】**.

### 6.2 The rig: a corpus whose membership really drifts + four trees, four unsettled bookings [count update 2026-11-30: **five trees, five unsettled bookings** — r6 `4e6c652d` adds the fifth landing `M0⁗`]  [count update 2026-12-02: **six trees, six bookings** (r7 `e9b4e554` is new = `M0⁗` the sixth, the single changed variable = **the machine**) · not one character of the old heading or of the old bracket note moved]

| Cut | The single changed variable | Landing | The only red item |
|---|---|---|---|
| r1 `c299b2b9` | Build the rig (7 arms × 3 blocks × 24 frames; the oracle sets of different blocks are pairwise different; all gates green) | **K0** | empty control `底_pair 6.91% > TARGET=5%`; oracle star-passing blocks = [] |
| r3 `96ecadf1` | Change only the ruler (★ → ★2: both clusters must individually pass and agree in sign) | **M0, 2nd time** | oracle ★2 blocks = []; `底_pair 4.18%` passed but **`底_序 16.00%`** ⇒ threshold 32.0% |
| r4 `48499173` | Change only the estimator (per-block p50 → **block sum**; criterion values and rig code untouched) | **M0″, 3rd time** | `底_pair 8.41% > 5%` (n=48 ≥ N_MIN=45) ⇒ threshold 16.8% |
| r5 `1f69a7cb` | Change only the replication unit (**pass → process**, NP=5) and randomise arm build order | **M0‴, 4th time** | cross-process median of `底_pair` **5.05%** > 5% (short by **0.05pp**) — a‴/b‴/d‴/e‴ green simultaneously for the first time |
| r6 `4e6c652d` | Change only the **pairing unit** (across instances → legs-off / legs-on of one and the same instance) + equal-amount remounting 6 swaps/leg outside the timing window | **M0⁗, 5th time** | ⭐cross-process median `底_pair⁗` **2.94%** ≤ 5% (green for the first time in six rounds); 🚨three red items: `滞后⁗` **7.69%** ⇒ threshold⁗ **15.4%**, `σ_T` **0.0804** = 3.65× the spacing, the positive control fails the per-block majority ⇒ `MASK=True` and the question is fully masked |
| r7 `e9b4e554` | **change the machine only** (same ruler, same `K⁗` tree → a second physical machine `B3`; criteria and number of samples not one character changed) | **M0⁗ the sixth** | ⭐the one true red = `g⁗` median `σ_T` **`0.0391` = `1.78×`** `SPACING=0.022` (`3.9x → 3.65x → 1.78x`, monotonically closer and still `> 1`); `底_pair⁗` **`1.02%`** and `滞后⁗` **`2.54%`** both green ⇒ threshold⁗ **`5.08%`**; the printed red of `d⁗` = an instrument defect, not a reason for the landing |

(r2 `3efbe364` is the voided-rig round: gate ⑥ 1027/1029 turned out to be a **false red** from an un-updated predicate — measured hard
reds 0 + transient 2 ⇒ lands at M0, **not ratified**.)

r4 worked exactly where it was supposed to: bimodality **11/21 → 0/21**, the order term `底_序` **16.00% → 6.94%**, the oracle anchor
green for the first time. The single red item was still the same one ⇒ one must answer "why neither more passes nor a better
estimator fixes it". r5 changed the **unit of replication**: the median of `底_pair` went **8.41% → 5.05%**
(per-process `[5.81/5.03/7.42/5.05/4.73]%`) = halved, but **did not cross TARGET=5%**, by 0.05pp ⇒ fourth unsettled booking.
r6 (`4e6c652d`) changed the **pairing unit**: legs-off against legs-on of one and the same instance, with an **equal amount of empty remounting**
(6 swaps/leg) hung on both legs outside the timing window. The median of `底_pair⁗` went **5.05% → 2.94%** (per-process `[1.17/3.12/2.92/2.96]%`)
⇒ pre-check `c⁗` **green for the first time in six rounds**; but the red items became three: the pairing carries its own lag `滞后⁗`, median
**7.69%** > 5% ⇒ threshold⁗ **15.4%** (above r5's ≈10.1%), median `σ_T` **0.0804** = **3.65×** the decision-point spacing

> **[erratum · the forty-fifth knife]** In the sentence above, writing r5's threshold as `≈10.1%` is **the wrong gauge**: that is the **lowest
> single-process value** among r5's five processes (p4, evidence `1f69a7cb` L2598); the r5 number on the same gauge as r6's cross-process
> `threshold⁗` is **`threshold‴ = 11.8%`** (`1f69a7cb` L3455) ⇒ the correct rise = **`11.8% → 15.4%` (+3.6pp)**, not +5.3pp (on the "median of
> the per-process thresholds" gauge it is `14.1% → 15.4%`). **The conclusion does not change**: the bottom went down and the threshold went up,
> neither the landing nor the number of bookings moves. Note also that the two thresholds only share a slot in the formula — the dominant term
> changed its name (r5 = the rank bottom `底_序` / r6 = the migration lag `滞后⁗`), they are not the same physical quantity. Not one old
> character is deleted; ledger: `OPTLOG` §5.2z14. [correction: this line originally wrote r6's dominant term as `threshold⁗` (that is the name of
> the **threshold**); the archive's own name is `滞后⁗` = `4e6c652d` L2665; the same mistake in three deliverables is corrected together, ledger:
> `OPTLOG` §5.2z15]

(`SPACING=0.022`; r5 was 3.9x ⇒ only a 6% drop ⇒ **the resolution bottleneck of `T` is not the pairing unit**), and the positive control fails
the per-block majority ⇒ landing **M0⁗, the fifth booking**. 🚨This paper therefore **withdraws the "established" status of an attribution that
was taking shape**: r6 had planned to use the clean pairing to test r5's reclassification to a **per-instance one-off offset**, but that
extra-criterion prediction was judged **"not evaluated"** (the mask covers `T` along with the question) ⇒ the reclassification is **neither
confirmed nor overturned**, and this paper cites it only as "not evaluated". B6 = the sixth and last time the ruler is touched ⇒ **consumed**;
to decide this again the only option left is a different physical machine (B3, shelved for want of a second usable machine).

### 6.3 Qualification: arm-identity fixed effect ≈8% → **per-instance one-off offset** (this paper's technical contribution)

| Evidence (labels 甲/乙/丙/丁 = i–iv are the ids used in the Chinese archives) | Value | What it rules out |
|---|---|---|
| **甲** (i) A2/A1 over three blocks **−8.4/−7.5/−4.1%**, forward and reverse rounds of each block **agree in sign** (forward −8.9/−8.2/−7.5, reverse −7.9/−6.7/−0.6) | sign agreement | order effects (forward and reverse contribute equally, so agreement cannot be an order effect) |
| **乙** (ii) A3/A1 negative in all three blocks **−2.6/−0.7/−1.6** (🚨 per-block sign agreement holds only for A2) | two instances agree | a single machine's fluke |
| **丙** (iii) net-gain column A2 **+23.0** / A3 **+4.5 ms/pass** | an arm that never migrates "gains for free" | real acceleration (physically impossible) |
| **丁** (iv) after dividing out each arm's **own** cross-block geometric mean, the order curve leaves only **±2~3.6%** | the 8% is not on the order axis | order, number of passes, estimator |

⇒ the offset is drawn **at the moment the arm is built** (allocator / page tables / graph pool / where the resident set lands —
uncontrollable items): it **does not eat passes** (n=25→48 leaves it unmoved), **does not eat the estimator** (p50 and block sum agree
in magnitude), and **same-process pairing cannot cancel it** (both sides of the pair are the same instance).
⇒ **r4's judgement at the time: arm-vs-arm differences below ≈8% are unresolvable here**, and TARGET=5% sits just below that line
【🚨 the current caliber is not 8% — after r5 changed the rig it narrowed to **≲5~7%**; everywhere in this paper §7's
"per-instance one-off offset" row is authoritative】. Disposition, following the pre-committed hint: **more passes are blocked**; next
cut changes the rig = **process-level replication + randomised arm build order**.

**r5 (`1f69a7cb`) reclassified the attribution.** After changing the rig and randomising build order: the median of `底_pair` fell to
5.05% (still red by 0.05pp), but the competing hypothesis "the offset follows the arm's build position" was swallowed by its own
range band `[−4.32~3.89]%` (before A1 `+0.02%` vs after A1 `−1.13%`), and the same-configuration offset calibration came out at
**`σ_inst≈1.6%`** ⇒ the offset is **not bound to arm identity** but is **per-instance and one-off** (the k-th block of memory handed
out): shuffling and switching processes only **redistribute** offsets between instances without changing their distribution.
⇒ the quantitative conclusion "**5% is not measurable on this box**" is **unchanged**, but its cause is downgraded from "attributable
to identity" to "**not attributable**" — which is a harder negative result.

### 6.4 The upper-bound anchor: how much is edible ≠ you can eat it

`O1` (zero reaction latency, pays the same flip) `GAIN = 0.6866` ⇒ the placement gain on this drift corpus has an
**upper bound of 31.3%**; edible per frame **blk1 3.168 / blk2 3.022 ms/frame**, blocks are 24 frames ⇒ **sync pays back in
6.3/6.6 frames, async in 1.4 frames** ⇒ **"it is too expensive so you should not act" does not hold (mathematically reachable)**.
`H1 T = 0.64` (across rounds 0.86→0.84→0.64→**0.578**, the last being r5's cross-process median); r5's `O1 GAIN = 0.7285`
⇒ upper bound **27.2%**. 🚨 **all of these come from the ruler that failed its pre-check** ⇒ corroboration only, never a claim.

### 6.5 Why the control "turn the drift up and judge again" does **not** have to be run (zero measurement, a constructive answer)

The control outside reviewers ask for most often is: "what if the ruler fails only because the stimulus is too small? Turn the
synthetic drift up until the effect beats the noise floor, then judge again." On this rig that sentence **structurally hits nothing**,
for three reasons:

1. **The pre-check ruler is independent of stimulus amplitude**: `底_pair` measures the **empty control arm** — configuration
   literally identical, **never firing, never deciding**. However large the stimulus, it does not change "how far apart two same-build
   instances read" ⇒ turning the drift up **cannot buy a green pre-check** (item c is red by construction).
2. **"Can it see a large effect" already has an answer: it can.** Positive control C1 (member set deliberately wrong, known to be
   slow) passed the star in **3/3 blocks** in both r2 and r3 (`3efbe364`, `96ecadf1`) ⇒ the ruler is not blind, it simply cannot read `≲5~7%`.
3. **And the net effect of this question falls exactly in the unreadable band**: the drift amplitude here is already the ceiling
   (pairwise-different oracle sets per block + zero-latency oracle, `O1 GAIN 0.7285` ⇒ upper bound 27.2%), yet after subtracting the
   flip price tag (sync `once 19.9ms` ≈ 4.89 frames, `22ff0967`) the **net** difference between dyn and static drops into the noise
   band. Pushing it out of the band would require a stimulus **unreachable by real text** — and "what is it worth on real text" is a
   different matter, registered in §7 as an **unmeasured item**, on which **this paper gives no sign, positive or negative**.

⇒ Turning the amplitude up would indeed manufacture a scenario where "dynamic placement pays", but **the existence of that scenario
is not this paper's question**. Registered as *will not do*.

---

## 7. Limitations

- **Corpus**: out-of-domain readme patchwork, **no held-out ppl**; quality is reported only in relative terms (`CORPUS=` swaps it).
  ✅ **The relative conclusions were re-measured on a second corpus** ⇒ separate subsection §7.1.
- **Referee**: a same-architecture fp32 dense MoE, not the original model; and the referee can be **born-dirty** (one stage-2 run with
  `|P|absmax=5.85e+19` pushed the reference KL to `2.564e+11` while top-1 did not move) ⇒ the quality columns of some segments are void
  as a whole; root cause not settled (probe attached).
- **Sample resolution**: the top-1 denominator is that cell's bs; the bs=512 setting was added (`13f8740c`, resolution **0.195pp**),
  bs=1 is still a single-token coin.
- **Placement rule v2**: the default. Mean overpricing **2.8%** at bs=32; at bs=128 **4/4 optimal, 0.0%**;
  🚨 the two bs=1 cells are **unfixed** (`A fp32 +7.0%`, `C fp32 +8.1%`).
- **Noise floor / per-instance offset**: A 2~3%, C 8~18%; between same-configuration instances there is also `σ_inst≈1.6%` and a
  worst-cell range of 4.73~7.42% ⇒ **no "who is faster" statement of ≲5~7% may be read on this machine**; buying replication layers was
  killed by calculation (deciding needs `k≈47` = 329 instances = physically impossible).
- **Dynamic placement**: see §6. Asynchrony can compress the one-off price tag to **0.22x** (`22ff0967`), but **the default remains
  sync** (changing a default requires the author's approval).
- **Unmeasured item (not a negative result)**: whether natural drift on real text can feed a dynamic placement loop — **not measured**.
  One zero-cost pre-scan only (reads gate histograms, builds no arm, times nothing ⇒ not part of the record, earns no realisation),
  on which **no work order was issued** ⇒ this paper gives **no sign, positive or negative**, on what dynamic placement is worth on
  real text; the committed upper-bound anchor belongs to **synthetic drift** only and its round failed the pre-check (corroboration only).
- **Scale and parallelism**: every measurement is single-node single-GPU with `E=8`/top-2 and a 135M shape (🚨the two calibers of §1:
  real-source / demo-shape); no multi-GPU, no NCCL, no
  expert-parallel all-to-all, no 64+ experts, no downstream tasks ⇒ this is **single-node heterogeneity metrology and a placement
  criterion**; for larger scale **not one of these numbers applies**. Nor do we compare numbers with any published MoE inference
  system (not run ⇒ not in a table).
- **Reproduction on another machine**: the only way to overturn "≲5~7% is unresolvable here" is **a different physical instance**; none
  to hand ⇒ **not done** (all four layers of replication buyable on one machine — passes / estimator / arm build order / processes —
  were spent in r1~r5; the candidate-machine probe is committed) ⇒ "this ruler is unfit" is a statement about **this machine plus this
  rig**, **not a universal negation**.
- **P2, frozen**: int4, biased packing, VNNI, register tiling, large-bs tuning — all in the disproof list or gated behind P0.
- **Data that is not in `results/`**: the LADDER 14-cut cumulative ledger (`A/d0 1.758→0.300ms` / `C/d0 6.109→0.756ms`) and the two grey
  diamonds in `fig1` (`+T8` disproof / `+T12b` default-off) come from **the LADDER table in `OPTLOG §1`** ⇒ they **have no md5** (a
  cumulative ledger is not a single verdict table), but `writeups/make_ledger.py`'s `verify()` **reconciles every cell, both ends,
  against that LADDER table in `OPTLOG §1` itself** (the line "all 11 LADDER rows (both ends of each cell) agree cell by cell with the
  archives" in its output is that check; 🚨 not against `results/` — this row's source *is* OPTLOG and `results/` does not contain it). ⇒ the **only**
  exception to "§4 index lists the source of every number in the text", registered explicitly under the table in `writeups/README.md` §4.

### 7.1 Cross-corpus robustness (reorganising data already held — **not a new measurement**)

The quality section originally stood on a single corpus (this repository's readme patchwork) ⇒ we ran one control that changed
**only the corpus axis** (`0e0694aa`: second corpus = the dialogue of the English play *Coriolanus*, 7314 tokens; same as §4c shape,
same gates, `BS=512`, 20 cells green):

- **What did not change**: the "wrong placement ÷ right placement" tax **5.9x / 20.9x / 309x** (gc=3/5/7) **reproduced** on the second
  corpus; the bf16 cut stayed negligible (top-1 cell-by-cell 100.00, same as fp32; absolute KL `≤6.7e-06`); the engine's own 10 cells
  `|ΔNLL| ≤ 3.95e-04`, ppl ratio ∈ [0.9996, 1.0001] ⇒ still inside noise.
- **What did change**: the hit histogram reordered (hottest/coldest `433x → 201x`) ⇒ **the gc=3 resident member set went
  `{0,2,1} → {0,5,2}`**, and only for gc≥5 do the two corpora agree ⇒ at the small-gc end, "static placement done right" is
  **a function of the corpus**. This is the same axis as §4's "`kappa_e` cross-segment Spearman only +0.16 ⇒ one price table per domain".
- 🚨**Caliber**: this corpus was very likely seen during pre-training ⇒ this subsection claims only **robustness to a corpus change in
- **A platform-side booking that never came due (finalized on the deadline day)**: the pre-force-push commit is still fetchable by SHA, so the object-GC criterion in ticket `Ticket 5065130` was never met; every round's verbatim reading and the criterion itself live in the lab log, and this file deliberately does not copy the round count (copying it once is what makes it drift). It is a platform fact, so it is not evidence for any claim here and it does not enter any decision tree.
  relative terms**, and is **not written up as a strict held-out**; neither corpus gives an absolute scale.

---

## 8. Reproduction

```bash
cd <repo root>
PY=/home/adomlans/miniconda3/envs/dl_lab/bin/python   # 🚨 this interpreter, not base (its 3.14 profiler is broken)
ROUNDS=3 ./run_all.sh swapcost      # the three-cuts rig
ROUNDS=25 ./run_all.sh dynpair      # ruler calibration (empty control + both orders)
(date; ROUNDS=48 NP=5 ./run_all.sh drifttrackN) 2>&1 | tee /tmp/p1i_drifttrack_r6.txt   # ≈40min
# commit threshold: header loadavg<0.8; verdict tables are run by the author and committed in full, model runs are labelled "not part of the record"
```

**The discipline of this paper is itself part of the deliverable**: criteria written down before the run, landings evaluated by code,
a failed pre-check blocking the question, the primary ruler designated before the run (no picking a favourite between two rulers),
and not one old table touched. The four unsettled bookings are the price list of that discipline.[Count update, knife forty-five: now five decision trees, five unsettled bookings; old wording kept, not deleted.] [public-face, newest cut: now = **six decision trees / six bookings**, r7 `e9b4e554` is the last row of the table in §6.2 · old wording kept, not deleted]
The fifth price list arrived on 2026-11-30 as `4e6c652d` (M0⁗, the fifth booking): what it bought is not an answer but **the fact
that some answers cannot be bought with this rig** — the bottom now passes (`2.94%`), what is red has moved to the pairing method's
own cost and to the error band of `T`, and the attribution that was supposed to be tested was judged **not evaluated**.

The sixth price list is `e9b4e554` of 2026-12-02 (M0⁗ the sixth): this time **the single changed variable is the machine** — the same ruler, the same `K⁗` tree, criteria and number of samples not one character changed, the landing still `M0⁗` and the question still never once read. It bought two pieces of new knowledge that **outlive the landing**: (i) `g⁗` is **the only truly red criterion that stayed red across all six rounds**, and `σ_T / decision-point spacing` walks monotonically `3.9x → 3.65x → 1.78x`; (ii) the bet this paper originally placed on '`滞后⁗` is truly red' **was wrong** (on the second machine `2.54%` turned green) ⇒ **the reason for this paper's landing point is written as `g⁗` only, from now on**. 🚨The scope limit stays as before: say only 'this ruler fails on two physical machines', never 'the ruler has been polished clean', and cite none of the masked readings of the question (r5's re-rank is **not evaluated for two rounds running**).
