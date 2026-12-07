# End-to-End Showcase: IEEE Transactions Two-Column PINN Manuscript (`FMC-PINN`)

This directory contains a complete, real-world research & manuscript showcase generated end-to-end by **Antigravity (CPU)** + **OpenAI Codex CLI (GPU)** using `antigravity-codex-work-skill` (in combination with `nature-*` scientific skills).

- **Paper Title**: *Anisotropic Fourier-Modulated Causal Physics-Informed Neural Networks for Fast Transient Heat Conduction Surrogate Modeling and Diffusivity Inversion*
- **Deliverables**:
  - Two-Column IEEE Transactions Word Manuscript: [manuscript/IEEE_Transactions_PINN_HeatConduction_Manuscript.docx](./manuscript/IEEE_Transactions_PINN_HeatConduction_Manuscript.docx)
  - Exact Word-Rendered PDF Proof (12 pages): [manuscript/IEEE_Transactions_PINN_HeatConduction_Manuscript.pdf](./manuscript/IEEE_Transactions_PINN_HeatConduction_Manuscript.pdf)
  - Markdown Source & Verified BibTeX: [manuscript/manuscript.md](./manuscript/manuscript.md) · [manuscript/references.bib](./manuscript/references.bib)

---

## 1. Dual-Agent Execution Workflow

1. **Blueprint & Shared Contracts (Antigravity — CPU)**:
   - Authored [docs/research_plan.md](./docs/research_plan.md), [docs/terminology_ledger.md](./docs/terminology_ledger.md), and [docs/figure_contracts.md](./docs/figure_contracts.md).
2. **Phase 1 — MATLAB R2025b Reference & 175-Run Multi-Seed CUDA Suite (Codex CLI — GPU)**:
   - Dispatched via [docs/codex_phase1_task.md](./docs/codex_phase1_task.md) -> execution report [results/codex_phase1_report.md](./results/codex_phase1_report.md).
   - Solved public `PINNacle` `Heat2D_Multiscale` ($\alpha_y/\alpha_x = 2.5 \times 10^5$) and a grid-converged MATLAB R2025b Crank–Nicolson composite heat-spreader benchmark ([matlab/generate_benchmark_B.m](./matlab/generate_benchmark_B.m)) across $n = 5$ paired random seeds (`src/*.py`), exporting five-seed statistical tables (`results/exp*_summary.csv`).
3. **Phase 2 — AI Conceptual Schematic & Publication Figures (Codex CLI — GPU)**:
   - Dispatched via [docs/codex_phase2_task.md](./docs/codex_phase2_task.md) -> execution report [results/codex_phase2_report.md](./results/codex_phase2_report.md) & collision/alignment QA [results/figure_qa_report.md](./results/figure_qa_report.md).
   - Generated clean text-free 3D isometric base concept art via Codex `gpt-image` ([figures/fig1_ai_provenance.json](./figures/fig1_ai_provenance.json)), composited crisp vector labels + multi-color dashed neural-physics architecture diagram (`Fig. 1`), and rendered 600-DPI publication plots (`Figs. 2–6`, plus OriginPro `.opju` script [src/plot_figures_origin.py](./src/plot_figures_origin.py)).
4. **Phase 3 — Independent Code Review & Scientific Re-Verification (Codex CLI — GPU)**:
   - Ran `codex exec review` -> uncovered boundary-Sobol correlation `[P1]` and timing/hash hygiene `[P2]` issues ([results/codex_code_review.md](./results/codex_code_review.md)), fixed the codebase, and re-verified summary statistics before locking manuscript claims.
5. **Phase 4 — Citation Verification, IEEE Two-Column `.docx` Compilation & Page QA (Antigravity — CPU)**:
   - Verified all 32 references against Crossref `published-print` volume/year metadata ([docs/reference_verification_report.md](./docs/reference_verification_report.md)).
   - Compiled [manuscript/manuscript.md](./manuscript/manuscript.md) with `md-to-word` + `apply_ieee_twocolumn.py` (`AUDIT PASS: Zero unrendered '$', '\', or '::' tokens`) and visually audited all 12 rendered pages (`manuscript/page_previews/page_01.png` .. `page_12.png`).

---

## 2. Publication Figures Gallery (`figures/`)

### Fig. 1 — AI 3D Heat-Spreader Concept + Multi-Color Dashed `FMC-PINN` / `FMC-PINN-Inv` Architecture
![Fig. 1 Framework](./figures/fig1_framework.png)

### Fig. 2 — Public `PINNacle` Multiscale Anisotropic Benchmark ($\alpha_y/\alpha_x = 2.5 \times 10^5$, $n = 5$ Seeds)
![Fig. 2 Multiscale Benchmark](./figures/fig2_multiscale_benchmark.png)

### Fig. 3 — Five-Seed Module Ablation, Temporal Causality Drift & Midline Fourier Spectrum
![Fig. 3 Ablation Mechanisms](./figures/fig3_ablation_mechanisms.png)

### Fig. 4 — Parametric Surrogate Generalization vs. MATLAB R2025b Single-Query Latency
![Fig. 4 Parametric Surrogate](./figures/fig4_parametric_surrogate.png)

### Fig. 5 — Continuous Heterogeneous Diffusivity Field Reconstruction From 36 Noisy Thermocouples
![Fig. 5 Inverse Field](./figures/fig5_inverse_field.png)

### Fig. 6 — Noise Sensitivity, Sensor Sparsity & Scalar Diffusivity Inversion
![Fig. 6 Inverse Robustness](./figures/fig6_inverse_robustness.png)

---

## 3. Rendered IEEE Transactions Two-Column `.docx` / `.pdf` Page Previews

All 12 rendered pages are available in [manuscript/page_previews/](./manuscript/page_previews/). Selected layout highlights:

| Page 1 (Spanned Title/Author + Balanced 2-Col Abstract & Intro) | Page 2 (Full-Width Spanned Double-Column `Fig. 1`) |
| --- | --- |
| ![Page 1](./manuscript/page_previews/page_01.png) | ![Page 2](./manuscript/page_previews/page_02.png) |

| Page 3 (Single-Line Right-Numbered OMML Equations `(1)`–`(7)`) | Page 5 (Full-Width Spanned Three-Line `TABLE I` + Two-Line Caption) |
| --- | --- |
| ![Page 3](./manuscript/page_previews/page_03.png) | ![Page 5](./manuscript/page_previews/page_05.png) |

| Page 6 (Spanned `Fig. 2` + `TABLE II` Ablation Layout) | Page 12 (Balanced Final-Page IEEE `[1]`–`[32]` References) |
| --- | --- |
| ![Page 6](./manuscript/page_previews/page_06.png) | ![Page 12](./manuscript/page_previews/page_12.png) |
