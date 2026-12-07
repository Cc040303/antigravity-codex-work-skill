# Figure Contracts (`nature-figure` + IEEE Transactions Specifications)

All figures follow the `nature-figure` five-point contract and QA pipeline (`audit_panel_alignment.py`, `validate_figure.py`, `audit_pdf_text.py --min-pt 5`, `audit_figure_collisions.py`), sized explicitly for **IEEE Transactions two-column US Letter layout**:
- **Single-column width**: `3.50 in` (`88.9 mm`)
- **Double-column width**: `7.16 in` (`181.9 mm`)
- **Typography**: Arial / Helvetica sans-serif inside figures (standard IEEE/Nature figure legibility), 6–8 pt labels, bold lowercase panel tags (`a`, `b`, `c`, ...) at 8 pt, rendered glyph floor >= 5.0 pt, `pdf.fonttype = 42`, `svg.fonttype = 'none'`, 600 DPI PNG/TIFF + vector PDF/SVG exports.
- **Color Policy**: Unified low-saturation colorblind-safe scientific palette (`viridis` / `cividis` / `inferno` for temperature fields, `PuBu` / `YlOrRd` for positive error magnitudes, `RdBu_r` centered at zero for signed residuals; never `jet` or `rainbow`). Consistent method colors across all figures:
  - `FMC-PINN` / `FMC-PINN-Inv` (Ours): `#1F4E79` / `#0072B2` (deep authoritative blue, primary salient series)
  - `Causal-PINN`: `#009E73` ( bluish green)
  - `SA-PINN`: `#CC79A7` (muted magenta)
  - `RFF-PINN`: `#E69F00` (amber)
  - `Vanilla-PINN` / `Vanilla-PINN-Inv`: `#7F7F7F` (neutral slate gray)
  - `Data-MLP`: `#D55E00` (vermilion dashed)
  - Reference (`COMSOL FEM` / `MATLAB R2025b`): `#111111` (black solid/markers)

---

## Figure 1: Physical Scenario & `FMC-PINN` / `FMC-PINN-Inv` Architecture (`fig1_framework`)
- **Width**: Double-column (`7.16 in` / `181.9 mm`)
- **Archetype**: `schematic-led composite` (AI-generated physical concept illustration via Codex image generation model + crisp vector architectural block diagram)
- **Core Conclusion**: `FMC-PINN` unifies physical heat-spreader sensing, anisotropic multiscale Fourier modulation, exact distance-function boundary enforcement, and causal PDE residual weighting for both forward surrogate prediction and inverse diffusivity identification.
- **Panels**:
  - `a`: AI-generated physical concept illustration (generated via Codex's image model following `ai-graphical-abstract-workflow.md`—clean isometric scientific illustration of a 2D heterogeneous composite electronic heat spreader with localized chip heat source, isothermal cooling boundaries, and sparse thermocouple sensor grid, free of garbled text/fabricated numbers) paired with clean vector callouts.
  - `b`: Forward & Inverse dual-network architecture (`AMF` coordinate encoder -> dual-gate modulated MLP -> `Hard-BC/IC` distance ansatz $\hat{u}_\theta$ + companion `Softplus` diffusivity subnetwork $\hat{\alpha}_\xi$ -> `Causal-RAD` temporal slice weighting & sensor Huber/L2 loss).

## Figure 2: Public `PINNacle` Multiscale Heat Conduction Benchmark (`fig2_multiscale_benchmark`)
- **Width**: Double-column (`7.16 in` / `181.9 mm`)
- **Archetype**: `image plate + quant`
- **Core Conclusion**: On the public `PINNacle` `Heat2D_Multiscale` benchmark, `FMC-PINN` resolves high-wavenumber ($20\pi x$) anisotropic thermal diffusion where `Vanilla-PINN` and single-scale baselines suffer severe spectral bias.
- **Panels**:
  - `a`: COMSOL FEM ground-truth temperature field $u^*(x,y,t)$ vs. `Vanilla-PINN` and `FMC-PINN` predicted fields and pointwise error $|\hat{u}-u^*|$.
  - `b`: 1D high-frequency spatial profile $u(x, y=0.5, t^*)$ comparing COMSOL FEM, `Vanilla-PINN`, `RFF-PINN`, `Causal-PINN`, and `FMC-PINN`.
  - `c`: Multi-seed (`n = 5`, mean ± SD shaded band) relative $L_2$ error convergence curves across training iterations for all 5 methods.

## Figure 3: Module Ablation, Temporal Causality, & Spectral Recovery (`fig3_ablation_mechanisms`)
- **Width**: Double-column (`7.16 in` / `181.9 mm`)
- **Archetype**: `quantitative grid` (1×3 equal-span row)
- **Core Conclusion**: Each component of `FMC-PINN` (`AMF`, `Hard-BC/IC`, `Causal-RAD`, and `L-BFGS` refinement) contributes non-redundantly by eliminating spectral attenuation, boundary leakage, and temporal error drift.
- **Panels**:
  - `a`: Ablation comparison (`n = 5` seeds: mean ± SD bars/intervals with individual seed dots overlaid) on $\text{Rel-}L_2(u)$ across all 5 ablation variants.
  - `b`: Instantaneous relative $L_2$ error $e(t)$ vs. normalized time $t/T$ comparing `FMC-PINN (Full)` against `w/o Causal-RAD` and `Vanilla-PINN`.
  - `c`: Spatial Fourier amplitude spectrum $|\widehat{u}(k_x)|$ demonstrating accurate high-frequency mode preservation by `AMF`.

## Figure 4: Parametric Surrogate Generalization & Speedup vs. MATLAB R2025b (`fig4_parametric_surrogate`)
- **Width**: Double-column (`7.16 in` / `181.9 mm`)
- **Archetype**: `asymmetric mixed-modality figure`
- **Core Conclusion**: Across unseen operating parameters $(\alpha_1, \mu_q)$, parametric `FMC-PINN` matches MATLAB R2025b Crank–Nicolson fields within ~1% relative $L_2$ error while accelerating single-condition evaluation by over two orders of magnitude and outperforming physics-free `Data-MLP` away from sensors.
- **Panels**:
  - `a`: Held-out test condition temperature field comparison: MATLAB R2025b reference, `FMC-PINN` prediction, `FMC-PINN` pointwise error, and `Data-MLP` pointwise error.
  - `b`: Accuracy vs. Single-Query Inference Latency Pareto plot (log-log: wall-clock time in ms vs. $\text{Rel-}L_2(u)$, showing MATLAB R2025b coarse/medium/fine solvers vs. `Vanilla-PINN`, `Data-MLP`, and `FMC-PINN` on CPU & GPU, `n = 5` mean ± SD).

## Figure 5: Continuous Spatially-Varying Thermal Diffusivity Reconstruction (`fig5_inverse_field`)
- **Width**: Double-column (`7.16 in` / `181.9 mm`)
- **Archetype**: `image plate + quant`
- **Core Conclusion**: `FMC-PINN-Inv` accurately reconstructs continuous heterogeneous thermal diffusivity $\alpha(x,y)$ from $N_s = 36$ sparse noisy interior sensors without prior knowledge of inclusion geometry.
- **Panels**:
  - `a`: Ground-truth diffusivity field $\alpha^*(x,y)$ with $6 \times 6$ thermocouple sensor locations overlaid.
  - `b`: Reconstructed $\hat{\alpha}(x,y)$ by `FMC-PINN-Inv` at $\sigma_{\text{noise}} = 2\%$ vs. `Vanilla-PINN-Inv`.
  - `c`: Pointwise relative error $|\hat{\alpha}(x,y)-\alpha^*(x,y)|/\alpha^*(x,y)$ at $\sigma_{\text{noise}} = 2\%$ and $5\%$.
  - `d`: Cross-inclusion 1D profile slice with `n = 5` seed uncertainty band (mean ± SD) comparing ground truth, `FMC-PINN-Inv`, and `Vanilla-PINN-Inv`.

## Figure 6: Measurement Noise & Sensor Sparsity Sensitivity (`fig6_inverse_robustness`)
- **Width**: Double-column (`7.16 in` / `181.9 mm`) or Single-column (`3.50 in` stacked) — use Double-column 1×3 row for balanced visual hierarchy
- **Archetype**: `quantitative grid`
- **Core Conclusion**: `FMC-PINN-Inv` maintains stable sub-3% diffusivity reconstruction across 0%–5% Gaussian noise and down to $N_s = 16$ sensors, with rapid unbiased convergence on scalar parameters $(\alpha_0, \alpha_1)$.
- **Panels**:
  - `a`: Diffusivity $\text{Rel-}L_2(\alpha)$ vs. noise level $\sigma_{\text{noise}} \in \{0\%, 1\%, 2\%, 5\%\}$ (`n = 5` seeds, mean ± SD) for `FMC-PINN-Inv` vs. `Vanilla-PINN-Inv`.
  - `b`: Diffusivity $\text{Rel-}L_2(\alpha)$ vs. sensor count $N_s \in \{9, 16, 36, 64\}$ at $\sigma_{\text{noise}} = 2\%$ (`n = 5` seeds, mean ± SD).
  - `c`: Scalar parameter identification trajectories $(\hat{\alpha}_0(k), \hat{\alpha}_1(k))$ vs. optimization iteration across noise levels (`n = 5` mean ± SD).
