# Positioning in the literature: which cell each external work sits in, and which cell this repository's conclusion sits in

> This file is a **positioning file**, not a survey: it only answers "is the objective an external work optimises the same
> thing as what this repository measured". It reproduces no number from any external work and it does not supply mechanisms
> that those works did not put in their own title line.
> Every query string, and for every hit its submission date / first author / author count / primary category, lives in the
> ledger file `OPTLOG.md` §5.2z33 (recomputable).
> Translated counterpart of `related_work.md`; where the two disagree, **the Chinese text wins**.

> 🚨 This file calls itself the positioning file for "which cell each external work sits in", yet **how large the file itself is, and how many of its cells the paper text actually lands on**, never had an anchor [knife one hundred and fifty-nine · 2026-12-13 · zero measurement] ⇒ these are **three numbers that move independently**, each with its own recompute anchor, none of them may testify for another, and the block copies no current value (all three are printed only by the commands below):
> **The first = the size of this file itself**: the number of rows in the two tables of §3 and §4 whose first cell carries an identifier, recompute = `awk -F'|' '/^## 3\./{f=1} /^## 5\./{f=0} f && $2 ~ /[0-9][0-9][0-9][0-9]\.[0-9][0-9][0-9][0-9][0-9]/' writeups/related_work_en.md | wc -l`   🚨it is a **row** count, not an identifier count: one of those rows cites a second, differently-numbered work inside its own cell; the de-duplicated identifier count and the per-item readings are recorded in the ledger `§5.331`
> **The second = the landing in the paper text** (this knife's new anchor): the number of identifiers from this file that occur literally in the paper text, recompute = `grep -oE '\b[0-9]{2}(0[1-9]|1[0-2])\.[0-9]{5}\b' writeups/paper_short_en.md | LC_ALL=C sort -u | wc -l`   🚨the criterion carries **month-field validation**: the same-shaped grab without that validation returns one extra token out of the paper's own table body, and that token is a column of ratios in that text rather than an identifier (verbatim in the ledger `§5.331`) ⇒ without that validation the sentence "the paper cites external work" would be a false green
> **The third = the landing across the whole outward face**: the number of the same identifiers that occur literally in "all version-controlled `.md` files minus this pair and minus the ledger `OPTLOG.md`", recompute = `comm -12 <(grep -ohE '[0-9]{2}(0[1-9]|1[0-2])\.[0-9]{5}' writeups/related_work_en.md | LC_ALL=C sort -u) <(grep -ohE '[0-9]{2}(0[1-9]|1[0-2])\.[0-9]{5}' $(git ls-files '*.md' | grep -vE 'related_work|^OPTLOG\.md$') | LC_ALL=C sort -u) | wc -l`   🚨a non-zero value here does **not** mean a citation slot exists — every item this knife recomputed sits in the argument position of one grep command string (each identifier and its file recorded in the ledger `§5.331`) ⇒ it measures "the literal string occurs", not "it was cited", and it may not testify for the second; every sort is pinned to `LC_ALL=C`

## 0. Why this section carries no performance number

This repository measured the resolving power of its own ruler on its own machine, and the measured answer is that arm-to-arm
differences of a **single-digit percentage are not resolvable on this machine** (the wording is in `paper_short.md` and
`blog1_measurement.md`). Under that premise, a throughput / latency / memory figure from an external work **cannot be checked
on this machine**: copying it in would mean treating the one thing this repository never demonstrated about itself as evidence.
So this section keeps only two kinds of checkable material — **the retrieval record**, and **the reading of each title line**.

## 1. How the evidence was retrieved (recomputable)

- Channel: the arXiv search page `https://arxiv.org/search/?searchtype=all&sortby=relevance&query=<query>`, from which the
  title / first author / author count / submission date / primary category were taken. Retrieval date = 2026-12-02;
  per-item timestamps are in the ledger file.
- 🚨On the same day the machine-readable arXiv endpoint `export.arxiv.org` answered 403 for this host (network face refused)
  ⇒ **this section does not use the machine-readable endpoint**, and the refusal itself is recorded in the ledger file.
  When recomputing from a machine where that endpoint answers, re-check every identifier below.
- Every query is written as a quoted phrase plus `AND`. 🚨That search page **does not honour field prefixes** — a `ti:` prefix
  is treated as a literal word. That is a measured fact: switch the queries back to field prefixes and every not-retrieved entry in
  §6 turns into a false green.
- Two reading rules, each for its own purpose. **Named-entity check** (does a given name exist at all): the top hits' title
  lines must contain the term for it to count as retrieved, otherwise it goes to §6. **Topic query** (a phrase plus `AND`):
  the top hits are registered as "title line verified"; why they matched (mostly on the abstract face) is not pursued on this
  channel, and this section does not supply mechanisms for those works on that basis.

## 2. Evidence strength grades

- **A (citable here)**: the hit is present on the search page and its title-level fields (title / first author / submission
  date / primary category) were transcribed one by one.
- **B (used only for cell positioning)**: abstract and body were **not read** ⇒ this section only says which cell the work
  sits in; it does not restate that work's mechanism and does not restate that work's numbers.
- **C (not a claim)**: a name this channel did not retrieve ⇒ it goes to the list in §6 and enters no outward claim.
- Every item in §3 and §4 below satisfies A and B at once: **existence checked, internal claims not checked**.
- How this file was made, stated plainly: the model ran the queries and transcribed the hits, and no human read the external
  bodies item by item ⇒ the strength ceiling of this section is grade B.
- From 12-04 one extra boundary, tightening only: the machine-readable response carries an **abstract face** besides the title
  face ⇒ this section allows a third **read-only use** = using the abstract face to check exactly one thing, **whether a name exists**.
  Out of bounds = void: no mechanism may be written from the abstract face and not one number is copied into this file
  ⇒ the §0 statement that this section carries no performance number stands unchanged; which entries had the abstract face used
  that way is listed item by item in that round's ledger subsection.

## 3. Same cell: experts placed below the GPU in the storage hierarchy

| Short name · identifier | Objective read off the title line | Measurement condition read off the title line | Difference of wording versus this repository |
|---|---|---|---|
| `Fiddler` · 2402.07033 | orchestration between CPU and GPU for MoE model inference | machine scale not stated in the title | this repository measures a **unit-price criterion for one-shot placement**, and treats "can placement itself be assessed on this machine" as a separate question |
| `MoE-Infinity` · 2401.14361 | MoE inference on a personal machine with a sparsity-aware expert cache | personal machine (same hardware class as this rig) | the closest item in this cell, but its claim is about caching while this repository's claim is about **measurement and price tags** |
| `FlashMoE` · 2601.17063 | reducing solid-state-drive input/output bottleneck on edge devices plus learned cache replacement | edge device plus solid-state drive | this rig has no solid-state-drive leg and no learned replacement policy |
| `CCAMoE` · 2611.28550 | cache-conditioned adaptive inference, applied to already-offloaded MoE | machine scale not stated in the title | the adaptiveness in its title is a **policy**; the unsettled landing point here asks whether **this machine can resolve** the difference a policy makes |
| `MixMoMo` · 2611.33981 | mixed precision plus GPU and NPU execution for very large MoE on mobile devices | mobile device plus NPU | different hardware stack; the price tags in this repository are **not extrapolated** to that stack |
| `Multi-GPU Adaptive Expert Offloading` · 2611.10219 | adaptive expert offloading for multi-GPU inference | multiple GPUs | the sources of arm-to-arm difference on multiple GPUs are not the same structure as the per-instance one-off offset on this machine, so the local conclusion **does not extrapolate** |
| `IsoMoE` · 2611.27604 | placement-invariant hybrid CPU-GPU inference plus lossless low-bit experts | hybrid CPU-GPU rig | it sets the objective to "the result does not depend on how you place"; this repository measures "which placement the unit price picks first" ⇒ different criteria, different objects |
| `vExpert` · 2611.06057 | virtualised expert storage plus adaptive load balancing | distributed inference | the cross-device premise is not inside this repository's apparatus |
| `HybriMoE` · 2504.05897 | hybrid CPU-GPU scheduling plus cache management for MoE inference | machine scale not stated at title level | it spends its effort on how **scheduling and caching** run at execution time, this repository on the **measurement and the price tag** of a one-shot opening placement; and there is no cross-device leg in this rig ⇒ not one of its readings can be checked here |
| `MoE-Lightning` · 2411.11217 | high-throughput MoE inference on memory-constrained GPUs | memory-constrained GPU (constrained hardware here too) | the constraint is the shared premise; but its title-level claim is **throughput** while this repository measures only **unit price and resolution** ⇒ this section exchanges no numbers with it |
| `Ostinato` · 2611.11533 | low-latency CPU-GPU MoE inference for local agents | the title says "local", no machine scale given | its title-level claim is the **latency of a runtime rig**, this repository measures **the unit-price criterion for a one-off placement at start-up**; and there is no agent-style request stream in this rig ⇒ this section exchanges no numbers with it |

## 4. Neighbouring cells: serving-level placement, in-cluster load balancing, training-side heterogeneity

| Short name · identifier | Objective read off the title line | Measurement condition read off the title line | Difference of wording versus this repository |
|---|---|---|---|
| `MoETuner` · 2502.06643 | serving-level balanced expert placement jointly with token routing | serving-level system, scale not stated in the title | it treats placement as a **decision variable**; this repository stops at "is the single unit-price scalar enough" and is not formalised yet [**knife seventy-six**: the scope of that half-sentence narrows — this repository has by now written the short paper's criterion in that section as an integer knapsack and given the exact optimal bound under the same form (short code `b5e13add`, citation slot in section four of that file); 🚨**the runtime layer is still not formalised** · old wording kept, not deleted] |
| `TopoEP` · 2609.35481 | topology-aware load balancing for expert-parallel **training** | training time | training time and inference time are two questions; this repository has no training experiment |
| `TEMPO` · 2608.13057 | makespan-aware expert-parallel load balancing across memory-bound and compute-bound regimes | expert-parallel cluster | same shape of reading as this repository's "two walls", different scale: it is at cluster scale, this repository measures the crossover on one CPU leg |
| `Communication-Aware Placement and Pruning` · 2607.05116 | communication-aware placement together with pruning for MoE inference | scale not stated in the title | it couples pruning with placement; this repository does not move one byte of weights |
| `MoHGE` · 2604.23108 | heterogeneous grouped experts for language modelling | training-side architecture experiments | it changes the **model shape**, this repository changes **where things sit**; recorded here as an adjacent cell only, its results not restated |
| `HMoE` · 2408.10681 | heterogeneous mixture of experts for language modelling | training side (scale not stated at title level) | same row as `MoHGE` (training-side architecture): it changes the **model shape**, this repository changes **where the experts live**; 🚨 the same abbreviation is also a different work = `2211.08253` (hypernetwork MoE for domain generalization) ⇒ not the same thing, so every citation here carries its identifier |
| `Exact Quantile Balancing and Load-Error Injection` · 2609.28053 | construction of the balancing metric itself plus load-error injection | evaluation-methodology level | it asks how to construct a balancing metric, this repository asks whether the ruler resolves anything at all; this repository puts the second question first |
| `Placement Is Free, Composition Is Not` · 2609.20269 | placement is cheap and composition is the hard part; a provably balanced Latin-square construction | constructive / proof route | the closest item to this repository's intuition, but it is a proof route and this repository is a measurement route ⇒ different criteria, different objects |
| `RankCast` · 2611.33542 | phase-aware rank balancing during serving | MoE serving system | the object it adjusts is a parallel group, not a resident expert set |
| `Physically Partitioned KVCache` · 2609.14507 | load balancing between CPU and GPU, the entry point is a physically partitioned KVCache format | neither model scale nor machine scale stated at title level | it moves **KVCache**, not expert membership ⇒ a different layer from this repository's `u_e` criterion ⇒ it lands in the neighbouring cell rather than the same one |

## 5. Why none of the above is a counterexample

- **Different apparatus ⇒ no counterexample relation**: each of them reaches its conclusion on its own apparatus, while the
  unsettled landing point here is fenced inside this machine's apparatus (one card, dual-channel memory, and a stable offset
  between engine instances built from the same configuration). Different apparatus means neither side refutes the other.
- **They report mean arm-to-arm difference; this repository's cause of death is not a mean difference**: what this repository
  measured is a stable offset between same-configuration engine instances that is unrelated to ground truth, and it does not
  respond to the number of passes, to the estimator, or to arm build order. Mean differences can be reported in finer detail;
  this offset is not averaged away.
- **This repository never reproduced any of them on this machine** ⇒ it has **no standing** to say they do not hold. This
  section says only "not a counterexample", never "they would not work here either".
- **The same holds in reverse**: the unsettled landing point here is this repository's verdict on its own ruler and is **not**
  a criticism of those works.

## 6. Not retrieved (grade C - not an outward claim)

The names below come from an external review (see the disposition table in `OPTLOG.md` §5.2z33). This repository searched each
of them on the **same channel**:

- `OmniPlacement`: one hit returned, but the top hit's title line does not contain the term ⇒ judged **not retrieved**.
- `LPLB`: one hit returned, term not in its title line ⇒ judged **not retrieved** (that same hit is already recorded at title
  level in the `TEMPO` row).
- `EPLB`: several hits returned, none with the acronym in the top title lines ⇒ judged **not retrieved at title level**, and
  what the acronym denotes was not verified.
- `GRACE` (as a named system): several hits returned, but none of the top three title lines contains the term ⇒ judged **not
  retrieved at title level**; if the term appears elsewhere in a body text, this channel did not read that far.
- Added again on 12-04, through the **fetch-by-identifier** channel of that same machine-readable endpoint
  `https://export.arxiv.org/api/query?id_list=2611.11533,2609.14507` — the one new row added to each of the two tables above;
  retrieval date = 2026-12-04, HTTP `200`, `entry=2`, returned revision numbers = `v2` and `v1`;
  🚨this round read only the title line and the identifier in the response body, and the two new rows quote none of the abstracts (that `KTransformers` side-evidence in §6 is a pre-existing entry from another round);
  there is no `arxiv:comment` field at all ⇒ venue and acceptance cannot be checked ⇒ this file states no venue.
- `MegaBlocks` / `GShard` / `Switch Transformers`: each returned a relevance-ordered list, but **no top hit's title line is
  one of those original works** ⇒ judged "the originals did not surface on this channel", and nothing here rests on them.
- 🚨The same review offered an arXiv identifier `2503.23679` as support. This channel **did** retrieve that identifier, and its
  title line is `The Devil is in the Distributions: Explicit Modeling of Scene Content is Key in Zero-Shot Video
  Captioning` - a video-captioning paper, unrelated to expert placement ⇒ **the identifier is unusable**, and nothing here
  rests on it (an identifier existing is not the same as that identifier being the thing it was offered for).
- `MoE-Balance` (as a named system): re-checked on 12-04 through the machine-readable endpoint; the top hits' title lines **still do**
  not contain the term (they returned names such as `BRANCH-MoE` and `CIPHER-MoE`) ⇒ the **not-retrieved** verdict stands, and nothing
  here rests on it.
- 🚨`KTransformers`: **the verdict changed this round, and the slap is recorded.** Under this file's named-entity rule it stays **not
  retrieved at title level** ⇒ still not cited. But the 12-04 machine-readable re-check surfaced **abstract-level** corroboration twice:
  the abstract of `2504.05897` states that it is implemented on top of the `kTransformers` framework (lower-case initial in the original),
  and the abstract of `2609.14507` lists it beside `vLLM` and `SGLang` ⇒ last round's "the name itself is doubtful" overstated it;
  the corrected wording is "**the name has corroboration, but its paper, its venue and its two speed-up ranges were not retrieved on
  this channel**". 🚨This file writes no mechanism from that and copies not one of its numbers.
- 🚨**An abbreviation must always carry its identifier** (a trap measured on 12-04): on this channel `HMoE` returns both `2408.10681`
  (heterogeneous experts for language modelling) and `2211.08253` (hypernetwork MoE for domain generalization), two unrelated works
  ⇒ a citation that gives only the short name is bound to drift.
- 🚨This list is **not** evidence that those works do not exist; it is the record that this channel did not return them and
  that this repository therefore does not cite them.

## 7. The four things this section does not do

- **No reproduction of external numbers, and no same-machine comparison against external designs**: the resolving power of this
  machine does not allow it, and doing so would produce a table that says nothing.
- **No supplied mechanisms for external works**: their abstracts and bodies were not read, so writing them would be a
  second-hand claim copied from elsewhere.
- **No change to any criterion of this repository**: the ruler was not touched by one character and no extra passes were added;
  this section produces no new measurement and no new verdict number.
- **No completeness claim**: one retrieval pass, one channel, title level only — that is the boundary of this section, not a
  defect list.

## 8. Every query string used (the source of all external evidence here, recomputable as a block)

- `"expert offloading"` / `"mixture-of-experts" AND "offloading"` / `"Fiddler" AND "Mixture-of-Experts"`
  / `"MoE-Infinity"` / `"expert placement"` — for §3.
- `"EPLB"` / `"LPLB"` / `"MoETuner"` / `"GRACE" AND "Mixture-of-Experts"` / `"expert parallelism"`
  / `"OmniPlacement"` / `"MoHGE"` — for §4 and §6.
- Added 12-04, one group through the **machine-readable endpoint** `https://export.arxiv.org/api/query?search_query=all:<query>&max_results=6`:
  `"HybriMoE"` / `"MoE-Lightning"` / `"HMoE"` — for the three new rows in §3 and §4; `"MoE-Balance"` / `"KTransformers"` — for the §6 re-check.
  Retrieval date = 2026-12-04, HTTP `200` throughout; the per-query hits and status codes are transcribed into that round's ledger
  subsection, while 🚨the raw retrieved payloads live only in `/tmp` evidence files (not committed, and cleared at any time) ⇒ anyone can fetch them
  afresh from the URL above, so no identifier in this file depends on that temporary copy.
- `"MegaBlocks"` / `"GShard"` / `"Switch Transformers"` / `"heterogeneous mixture-of-experts"`
  / `"integer linear programming" AND "mixture-of-experts"` / `"heterogeneous" AND "expert" AND "placement"`
  — for §6 and for the pending bookings (the formalisation cell is in the ledger disposition table).
- For each query the hit count and every hit (identifier / submission date / author count / first author / primary category /
  full title) are transcribed verbatim, without filtering, in the evidence table of `OPTLOG.md` §5.2z33.
