# arXiv submission source

`main.tex` is the LaTeX source for the arXiv submission. It is a faithful
translation of `docs/RESEARCH_REPORT_H4_en.md` (itself a 1:1 translation of
`docs/RESEARCH_REPORT_H4.md`); all numbers are copied verbatim from the
English report.

## Upload

1. Go to <https://arxiv.org/submit> and create / sign in to an account.
2. Upload `main.tex` as the source (submit as `LaTeX` source; do not upload
   a compiled PDF as the only artifact).
3. Enter the author email on the submission form (it is intentionally not
   hard-coded in `main.tex`).
4. Suggested categories: `cs.LG` primary, `cs.DC` cross-list — confirm on the
   submission form before submitting.
5. After acceptance, record the arXiv identifier back in
   `docs/SUBMISSION_PREP.md` and `docs/CLAIMS.md` only with a separate commit.

## Local compile check (optional, needs a TeX Live install)

```bash
pdflatex main.tex
pdflatex main.tex
```

The artifact (scripts, frozen protocols, result documents) is at
<https://github.com/adomlans/hetero-moe-placement>. H4 raw records are kept
outside the repository; `latency_analysis.json` is the sole source of
numbers for the H4 result document.
