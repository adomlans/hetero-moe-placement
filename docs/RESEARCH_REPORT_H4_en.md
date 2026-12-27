<!-- SPDX-License-Identifier: MIT -->

# Pre-registered heterogeneous MoE placement assessment: one criterion not triggered, one anchor falsified

> Purpose: to present run1 (KL proxy metric) and H4 (end-to-end heterogeneous latency) as one research report that outside readers can cite and review; the negative results are the core contribution, not an appendix.
> Scope: OLMoE-1B-7B-0924-Instruct (revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`), i5-10400 + RTX 3060 12 GiB, the first 256 tokens of seg0 (tok_sha `82e5898f1a2c`), static-resident caliber; KL-side budget `phi=0.25`, 16 resident experts per layer.
> What it does not do: design a new protocol or run a new experiment; present index-order wins as a positive claim; read "criterion not triggered" as "falsified"; extrapolate to dynamic placement, other models, other hardware, or prefill settings.

## Abstract

On a heterogeneous machine, "which experts stay resident on the GPU" is a static placement question: rank by heat, by unit price `u_e`, or by index — which ordering is better? Two rounds of pre-registered assessment, with criteria frozen before the runs, answer it.
In the first round (run1, KL proxy metric), `u_e` satisfied neither the support condition nor the falsification condition — criterion not triggered (PROTOCOL §6).
In the second round (H4, end-to-end decode latency), on the anchor keep=16 the relative difference of index order against `u_e` is 8.18% (two-level bootstrap 95% CI upper bound -0.0772 < 0),
and frozen protocol §7 **falsified** the claim that ranking the static resident set by `u_e` beats heat order and index order;
the descriptive direction is consistent across all four keep tiers. The KL residual and the latency falsification point the same way across calibers, but only H4 fired a frozen falsification criterion. The core deliverable is not a "winning" criterion, but a pre-registration machine that pushes a hypothesis cleanly to a not-triggered or falsified exit, together with a reproducible cross-caliber negative-result evidence package.

## 1. Problem and claim

A common approach to heterogeneous MoE inference keeps hot experts resident on the GPU and leaves cold experts on the CPU to be fetched by routing. The question is: what decides the **selection order of the resident set**? Heat (hit frequency) is the usual answer; this work earlier proposed an alternative criterion — the unit price `u_e`, the KL cost measured when expert `e` alone is placed on the CPU leg, with lower `u_e` meaning a smaller cost of leaving that expert on the CPU. `u_e` has 0 free parameters and one offline table, and on the demonstration-shape tier (8 experts, top-2, toy weights) the resident set it selected had the smallest measured KL on 3/3 corpus segments. The demonstration-shape tier is not a real MoE, though: the routing is artificial and the shape is fake. A genuine test must sit on a real model with a real router, with the criterion frozen before the experiment runs — otherwise picking the caliber after seeing the result is just post-hoc explanation.

The work therefore splits the claim into two decidable questions: **(a)** on the KL proxy metric, does `u_e` order beat heat order and index order? **(b)** on end-to-end decode latency, does `u_e` order beat both? Each question is assessed with its own frozen criterion, with exits limited to support / falsification / criterion not triggered (PROTOCOL §6).

## 2. Method: the pre-registration assessment machine

Both rounds share one discipline: model, revision, input window, budget, and the three control orderings (`u_e` / heat / index) held fixed; same seeds, same input; criteria and thresholds written before the run and not relaxed afterwards; raw records outside the repo, analysis scripts in the repo, and result documents copied verbatim from the analysis artifacts.

**run1** (`docs/PROTOCOL.md` §8, P1–P6): bf16, L=16, E=64, top_k=8, `phi=0.25`, 16 resident experts per layer, the first 256 tokens of seg0. Support: `u_e` at least 5% below both controls,
and strictly lower on at least 12/16 layers; falsification: a control satisfies the symmetric condition; anything else is criterion not triggered (PROTOCOL §6).

**H4** (frozen at commit `ad2ca16`, `docs/H4_PREREG_DRAFT.md`): the same model and input, RTX 3060 12 GiB, **static residency** as the only caliber (dynamic replacement is a separate protocol), anchor keep=16; 1 warm-up pass, decode 128 tokens; primary metric median per-token decode latency including all transfers, with a 95% bootstrap CI. `n=9` blocks per arm (conservative batch-variance upper bound, not a point-estimate power value), blocks randomised (`ORDER_SEED=20261227`), **two-level bootstrap** (B=10,000, `BOOTSTRAP_SEED=20261227`: resample blocks first, then tokens within blocks, relative differences paired by block); token-only CIs serve only as a sensitivity check. The 5% threshold is an engineering-perceptibility threshold for latency, independent of run1's 5% KL criterion and of any run1/H1–H5 data.

## 3. First round: KL proxy metric — criterion not triggered

Measured run1 results: the relative difference of `u_e` is +7.01% against heat order and -4.91% against index order,
with strictly lower layers on only 7/16 against either control.
The support condition (at least 5% and at least 12/16) was not met;
the falsification condition was not met either — heat order had a relative difference of -6.55% against `u_e`,
but strictly lower on only 7/16 layers as well. Verdict: **criterion not triggered (PROTOCOL §6)** — the positive claim is not supported, but this is not "falsified".

Diagnostics around run1 (description only, no new thresholds):
H1 selected order per layer, the hybrid mean was above the heat mean, strictly lower on 5/8 against `u_e` and 3/8 against heat (threshold 6/8), criterion not triggered;
H2 changed the corpus segment to seg1, heat order had a relative difference of -13.01% against `u_e`, direction consistent with seg0 (diagnostic, no threshold, no post-hoc test added);
H3 on the keep gradient: keep=8/16/24 heat order, keep=32 flips to `u_e` (9:7 layers), non-monotone, descriptive only, and the flip can only be promoted to a claim by a new pre-registration plus a power analysis, with no threshold set from this round's data.

## 4. Second round: end-to-end latency — anchor falsified

The H4 formal run completed 108/108 independent processes, all rc=0 (4 keeps × 9 blocks × 3 orderings, serial, in `--schedule` order; version lock torch 2.15.0+cu132 / CUDA 13.2 / driver 580.196.07, stop on drift). Median per-token decode latency on the anchor keep=16:

| Strategy | Median (s/token) | Two-level 95% CI | Decode miss-rate median |
|---|---|---|---|
| Index order | 0.263245 | [0.262255, 0.264140] | 0.7583 |
| `u_e` order | 0.286688 | [0.285645, 0.288053] | 0.8226 |
| Heat order | 0.303185 | [0.300672, 0.309710] | 0.8690 |

The relative difference of index order against `u_e` is -0.0818, with two-level 95% CI [-0.0870, -0.0772] (upper bound -0.0772 < 0 and magnitude at least 5%) — the falsification symmetric condition fired by index order, and the anchor verdict is falsification (`u_e` vs heat: relative difference -0.0544, CI upper bound -0.0437 < 0, but support requires both controls). Latency and decode miss-rate orderings agree at all four keep tiers, index, then `u_e`, then heat (descriptive, no threshold set, not in the verdict); decode miss rate is a descriptive accompanying metric, not in the verdict.

One measurement finding deserves separate mention: the miss-rate ordering at decode is exactly the reverse of prefill (heat order has the lowest miss rate in prefill, the highest at decode). Prefill and decode routing distributions differ, so a prefill miss rate must not be extrapolated to decode — which is also why this protocol takes decode latency as its only primary metric.

## 5. Why does index order win? — an unexcluded mechanism

Index order wins at all four keeps, a pattern that looks more like a systematic phenomenon than an isolated anomaly. But this work has **no evidence** for why it wins. One unexcluded explanation is an accidental alignment between expert numbering and GPU execution order / memory layout, making "resident by index" happen to hit the layout the hardware prefers; another candidate is that the routing distribution itself correlates with numbering. The two explanations are indistinguishable on this round's data, so "the mechanism behind the index-order win is unexcluded" is listed as a threat-list item and **not** written as a new finding. Testing it would need a separate independent pre-registered protocol, with thresholds not derived from this round's data.

## 6. Cross-caliber reading and boundaries

Both rounds point the same way: on the KL proxy metric, `u_e` criterion not triggered (residual case, post-hoc classification, not a protocol exit); on end-to-end latency, H4 falsified. Direction agreement is not "falsified" — only H4 fired a frozen falsification criterion; run1's not-triggered remains only not-triggered. H4's falsification applies only to the OLMoE-1B-7B / RTX 3060 / seg0-W256 / static-resident caliber, not extrapolated to dynamic placement, other models, other hardware, or prefill settings. The 3/3 results on the demonstration-shape tier must not be cited across calibers either.

## 7. Reproducibility

CPU-only minimal reproduction: `bash reproduce.sh` (standard library only, no weights, no GPU); tests: `python -m pytest`. The H4 formal-run script `scripts/run_h4_latency.py` (script_sha12 `592648878ae0`) and the two-level bootstrap analysis (`--analyze`) are in the repo; 108 raw records sit outside the repo at `~/.local/share/gv_k/protocol/h4_latency/`, and `latency_analysis.json` is the sole source of numbers for the result document. The claim and status index is `docs/CLAIMS.md`; the frozen protocol is `docs/H4_PREREG_DRAFT.md` (`ad2ca16`, unchanged after freezing); the six gates (`bash tools/run_gates.sh`) check structure, provenance, alignment, reconciliation, caliber, and counts item by item.

## 8. Conclusion

On the real MoE, the positive claim for `u_e` is not supported: KL criterion not triggered, and end-to-end latency falsified by index order. The contribution is at the methodology level — a pre-registration assessment machine that pushes a hypothesis cleanly to a not-triggered or falsified exit, and a reproducible cross-caliber negative-result evidence package. The mechanism behind the index-order win is unexcluded; that is a question for a further independent pre-registered protocol (if any), not one this round's data can answer.

## Evidence sources

- `docs/H4_LATENCY_RESULT.md` (commit `159f983`): H4 anchor verdict, four-keep descriptive table, two-level CIs with token-only comparison, threats and boundaries.
- `docs/PROTOCOL.md` §8 + `docs/ADVISOR_REPORT_H1H4.md` §0: run1/H1/H2/H3 criteria, results, and verdict comparison table.
- `docs/CLAIMS.md`: claim and status index (run1 criterion not triggered (PROTOCOL §6); end-to-end falsified (H4 pre-registration)).
- `docs/H4_PREREG_DRAFT.md` (frozen at `ad2ca16`): the frozen H4 protocol; `scripts/run_h4_latency.py` (script_sha12 `592648878ae0`): formal-run and analysis script.

## Unresolved TODOs

- The mechanism behind the index-order win is unexcluded; the H3 keep=32 flip is deferred; both need a new pre-registration plus a power analysis and are not done now.
- The English version of this report has been written to `docs/RESEARCH_REPORT_H4_en.md` (1:1 translation, gates ②③ pass); the arXiv/workshop submission form is to be confirmed (see `docs/SUBMISSION_PREP.md`).

## Advisor confirmation items

- Whether this report's caliber matches `docs/CLAIMS.md` and `docs/H4_LATENCY_RESULT.md`;
- Whether this report should serve as the arXiv/workshop draft, or whether the English version comes first.
