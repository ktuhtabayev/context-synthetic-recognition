# context-synthetic-recognition — project memory for Claude Code

Python implementation (library + CLI + desktop GUI) of the context-synthetic model of recognition
algorithms (CS-model) of the author's article (an unpublished draft, kept outside the repository).

Start here: `docs/glossary.md` (the article's terms, symbols and code names), `docs/DECISIONS.md`
(ADR log; ADR-058 onwards rebuild the project on the article), `docs/architecture.md`.

Non-negotiables (details in DECISIONS.md):
- Specification = the article (ADR-058). Its stages give the structure: R-IPS → local contexts →
  synthetic features Ψ(r) → additional features (hierarchical agglomerative algorithm) →
  meta-algorithm → evaluation. Names come from `docs/glossary.md`.
- The Excel experiment workbook (`tests/data/workbooks/Excel experiment [Heart-Disease (10, 13, 2)].xlsx`)
  and the three check workbooks beside it are acceptance tests (tolerance 1e-9), run with the
  preset `excel-experiment`; `csr validate` must pass. The workbook rounds its scores, the package
  does not: the 13 cells where that breaks a tie are recorded differences (ADR-097), never fixed by
  rounding.
- Admissible k: odd, k_min = 3, by default k ≤ min|Kᵢ| of the training classes — never hard-coded.
- Exact values (ADR-097): no computed value is rounded, truncated, clipped to a precision or
  snapped to a grid in core/, evaluation/, comparison/, services/ or data/. Comparisons use the
  real IEEE-754 doubles (==, <, >) — no isclose/allclose/epsilon in a computation. Sums over
  features run left to right in feature order (column by column in float64), never numpy's
  pairwise sum, so a value does not depend on the array's shape or layout. Ties (truly equal
  doubles) → smaller original index. Rounding only to show a number to a person (GUI labels,
  report text, Excel number formats, figure ticks); a shown number never feeds a computation and
  stored or exported values stay in full. `tests/test_exact_values.py` guards the source.
- Normalization fitted on the training objects only (for R-IPS on E₁ = E₀ ∖ T).
- A new object is represented and classified without its class (Theorem); every protocol re-fits
  the whole pipeline per fold.
- Defaults follow the article. Four switches deviate from it when on and are flagged ⚠ in docs,
  outputs and GUI: `rips.keep_blocked_cover`, `rips.training: moved`,
  `additional_features.class_means: running`, `additional_features.majorizing_passes: 2`.
- Nothing in the project may mention or point to the author's earlier projects or their code — no
  names, paths, "ported from" or legacy identifiers in code, comments, docs, commit messages or
  file names.
- The draft article and the author's source folders (`resources/`, `docs/handoff/`: untracked,
  ADR-060) stay outside the repository and are never modified; the path of the manuscripts is never
  written into the project.
- One ADR per decision in `docs/DECISIONS.md`, in the article's terms. Ask the author before
  anything that changes numerical results. Never invent results: every number comes from a real
  run and is pinned by a test.
- The core is pure (no I/O); CLI and GUI share the services; the GUI computes nothing.
- Windows only (ADR-049); Python 3.12 `.venv`; quality gates: ruff, mypy --strict, pytest with
  coverage ≥ 90 %, `csr validate`.
