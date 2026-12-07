# Codex CLI Phase 2 Execution Brief (Nature-Skill Publication Figures, AI Schematic, & QA Audit)

## Role & Strict Operating Constraints
You are acting as the **Scientific Visualization, AI Schematic Generation, and Code/QA Review Engine** in `<WORKSPACE_ROOT>`.
1. **Mandatory Skill Loading**:
   - Load and follow `~/.codex/skills\nature-figure\SKILL.md`, `static/core/contract.md`, `static/core/stance.md`, `static/fragments/backend/python.md`, `references/qa-contract.md`, and `references/ai-graphical-abstract-workflow.md`.
   - Also load your image-generation skill/tool (`~/.codex/skills\generate-image\SKILL.md` / `creative-production` / native Codex image generation tool) for the physical schematic illustration in Figure 1!
   - **Project instructions in `docs/figure_contracts.md`, `docs/research_plan.md`, and `docs/terminology_ledger.md` take highest priority.**
2. **Zero Synthetic Plotting Data**: Every quantitative curve, heatmap, error bar, and scatter point in Figures 2–6 MUST read directly from the real Phase 1 experimental outputs in `results/` and `data/`. Never hardcode or fabricate numbers!

---

## Tasks to Execute in Phase 2

### Task 1: Verify All Phase 1 Experimental Outputs & Statistical Summary
1. Confirm that all experiments in `results/` (Benchmark A `Heat2D_Multiscale` 5 methods × 5 seeds, Ablations × 5 seeds, Benchmark B Parametric Surrogate vs. MATLAB R2025b × 5 seeds, and Inverse Field & Scalar Diffusivity Reconstruction across noise `{0%, 1%, 2%, 5%}` and sensors `{9, 16, 36, 64}` × 5 seeds) are complete and aggregated cleanly into:
   - `results/exp1_multiscale_per_seed.csv` & `results/exp1_multiscale_summary.csv`
   - `results/exp2_ablation_per_seed.csv` & `results/exp2_ablation_summary.csv`
   - `results/exp3_parametric_speedup_per_seed.csv` & `results/exp3_parametric_speedup_summary.csv`
   - `results/exp4_inverse_noise_per_seed.csv` & `results/exp4_inverse_noise_summary.csv`
   - `results/exp4_inverse_sensors_per_seed.csv` & `results/exp4_inverse_sensors_summary.csv`
   - `results/exp4_scalar_inversion_summary.csv`
   - `results/statistical_summary.json`
   If any summary CSV or `statistical_summary.json` was incomplete in Phase 1, run/complete the aggregation script first so every table is 100% complete and verified!

### Task 2: Generate Figure 1 (`figures/fig1_framework.{pdf,png,svg}`) Using Codex AI Image Generation + Crisp Vector Architecture
Per user directive ("如需额外的生图，需要让codex调用他的生图模型来进行生图") and `ai-graphical-abstract-workflow.md`:
1. Use your **image-generation model/tool** (e.g., Creative Production / OpenAI `gpt-image` / `generate-image` skill) to generate a clean, high-resolution, white-background scientific isometric illustration saved to `figures/fig1_ai_spreader_concept.png` depicting:
   - A 2D/thin-plate heterogeneous composite electronic heat spreader substrate with a central localized microprocessor heat source, internal spatially varying thermal conductivity zone (subtle smooth thermal gradient glow), isothermal cooling heat-sink edges, and a regular $6 \times 6$ array of miniature thermocouple sensor probes on the surface.
   - **Important**: Instruct the image model NOT to render tiny embedded paragraph text, fake numbers, or institutional logos inside the raster artwork so there is zero garbled AI text! Save a provenance note in `figures/fig1_ai_provenance.json`.
2. Compose the complete **Figure 1 (`figures/fig1_framework.pdf`, `figures/fig1_framework.png` at 600 DPI, and Illustrator-editable `figures/fig1_framework.svg`)** at exact IEEE Transactions double-column width (`7.16 in` = `181.9 mm`):
   - **Panel `a`**: The AI-generated physical composite thermal spreader illustration (`fig1_ai_spreader_concept.png`) framed cleanly with crisp Matplotlib/SVG vector callouts (`Localized heat source q(x,y,t)`, `Heterogeneous α*(x,y)`, `Isothermal boundary u = 0`, `Sparse noisy sensors Ns`).
   - **Panel `b`**: Clean publication-grade vector architectural schematic of `FMC-PINN` & `FMC-PINN-Inv` matching `src/models.py` and `src/train_forward.py` exactly: Coordinates $(x, y, t, \boldsymbol{\mu})$ -> `AMF` (Anisotropic Multiscale Fourier Coordinate Embedding) -> 4-Layer Width-152 `Tanh` MLP -> `Hard-BC/IC` Distance Ansatz $\hat{u}_\theta(\mathbf{x}, t)$ + Companion `Softplus` Diffusivity Subnetwork $\hat{\alpha}_\xi(\mathbf{x})$ -> `Causal-RAD` Stratified Sobol Temporal Causality & Residual-Adaptive Sampling + `L-BFGS` Polish.

### Task 3: Render Publication Figures 2–6 (`nature-figure` Python Backend + Full QA Gates)
Write clean, modular plotting scripts under `src/plot_figures.py` (exporting source data CSVs per figure into `figures/source_data/` for Origin/archive compatibility, plus Illustrator-editable `.svg`, vector `.pdf`, and 600 DPI `.png` into `figures/`):
1. **`figures/fig2_multiscale_benchmark.{pdf,png,svg}`** (`7.16 in` wide):
   - Public `PINNacle` `Heat2D_Multiscale` benchmark: COMSOL FEM ground truth vs. `Vanilla-PINN` and `FMC-PINN` temperature maps & absolute error maps $|\hat{u}-u^*|$, 1D high-frequency spatial slice $u(x, y=0.5, t^*)$ across methods, and multi-seed (`n = 5`, mean ± SD) $\text{Rel-}L_2(u)$ convergence curves.
2. **`figures/fig3_ablation_mechanisms.{pdf,png,svg}`** (`7.16 in` wide, 1×3 row):
   - Panel `a`: `n = 5` ablation study (`FMC-PINN (Full)`, `w/o AMF`, `w/o Hard-BC/IC`, `w/o Causal-RAD`, `w/o L-BFGS`) showing mean ± SD and overlaid individual seed markers.
   - Panel `b`: Temporal relative error profile $e(t)$ across $t \in [0, T]$ comparing `FMC-PINN (Full)`, `w/o Causal-RAD`, and `Vanilla-PINN`.
   - Panel `c`: Spatial Fourier amplitude spectrum $|\widehat{u}(k_x)|$ showing high-wavenumber mode preservation.
3. **`figures/fig4_parametric_surrogate.{pdf,png,svg}`** (`7.16 in` wide):
   - Held-out test condition $(\alpha_1, \mu_q)$ comparison: MATLAB R2025b reference field, `FMC-PINN` prediction, `FMC-PINN` error map, `Data-MLP` error map, and Accuracy–Latency Pareto plot (log-log inference latency in ms vs. $\text{Rel-}L_2(u)$ across MATLAB R2025b grids and neural surrogates on CPU/GPU, `n = 5` mean ± SD).
4. **`figures/fig5_inverse_field.{pdf,png,svg}`** (`7.16 in` wide):
   - Ground-truth heterogeneous diffusivity $\alpha^*(x,y)$ with $6 \times 6$ thermocouple sensor locations, reconstructed $\hat{\alpha}(x,y)$ for `FMC-PINN-Inv` vs. `Vanilla-PINN-Inv` ($\sigma_{\text{noise}} = 2\%$), pointwise relative error maps ($2\%$ & $5\%$ noise), and 1D cross-inclusion profile with `n = 5` mean ± SD uncertainty ribbon.
5. **`figures/fig6_inverse_robustness.{pdf,png,svg}`** (`7.16 in` wide, 1×3 row):
   - Panel `a`: Diffusivity $\text{Rel-}L_2(\alpha)$ vs. Gaussian noise $\sigma_{\text{noise}} \in \{0\%, 1\%, 2\%, 5\%\}$ (`n = 5` mean ± SD with seed markers, `FMC-PINN-Inv` vs. `Vanilla-PINN-Inv`).
   - Panel `b`: Diffusivity $\text{Rel-}L_2(\alpha)$ and temperature $\text{Rel-}L_2(u)$ vs. sensor count $N_s \in \{9, 16, 36, 64\}$ at $2\%$ noise (`n = 5` median/IQR or mean ± SD with individual seed points so the single-seed variance at $N_s=64$ is transparently visible).
   - Panel `c`: Scalar thermal diffusivity identification $(\hat{\alpha}_0, \hat{\alpha}_1)$ vs. true targets $(\alpha_0^*=0.05, \alpha_1^*=0.05)$ and resulting total field $\text{Rel-}L_2(\alpha)$ across $\sigma_{\text{noise}} \in \{0\%, 1\%, 2\%, 5\%\}$ (`n = 5` mean ± SD from `results/exp4_scalar_inversion_per_seed.csv`), illustrating the $(\alpha_0, \alpha_1)$ collinearity trade-off cleanly.

### Task 4: Mandatory `nature-figure` Automated & Visual QA Preflight
Run all 4 `nature-figure` QA tools from `~/.codex/skills\nature-figure\scripts\` (note: `python` already has `pymupdf` installed for `audit_figure_collisions.py`!):
1. `require_matplotlib_panel_alignment()` integrated into Matplotlib figure generation (`tolerance_pt=1.5`, saving `figures/*.alignment.json`).
2. `validate_figure.py` on `src/plot_figures.py`.
3. `audit_pdf_text.py --min-pt 5` on every exported `figures/fig*.pdf`.
4. `audit_figure_collisions.py` on every exported `figures/fig*.pdf` (saving `figures/*.collision-audit.json`).
Fix any `FAIL` (`text-text`, `text-stroke`, `text-page-clipping`, alignment failure, or glyph < 5 pt) and visually inspect the rendered PNGs so every figure is crisp, uncluttered, and publication-ready! Record all QA verdicts in `results/figure_qa_report.md`.
