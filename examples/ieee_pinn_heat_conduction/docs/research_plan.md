# Research Blueprint: FMC-PINN for 2D Transient Heat Conduction Surrogate Modeling and Diffusivity Inversion

## 1. Compliance & Priority Hierarchy
1. **User Explicit Directives (Highest Priority)**:
   - **Target Style**: Generic **IEEE Transactions** two-column format (`I. INTRODUCTION`, italic `A. Subsection`, `Abstract—`, `Index Terms—`, right-aligned equation numbers `(1)`, `TABLE I`, `Fig. 1.`, IEEE numeric `[1]` citations, Author Biographies).
   - **Deliverable Format**: Microsoft Word (`.docx`), full English (`en`).
   - **Scope**: Single-scenario deep dive on **Heat Conduction fast surrogate modeling and parameter inversion** using public benchmark dataset(s) + reproducible experiments and charts.
   - **CPU–GPU Division**:
     - Antigravity (CPU): Experimental design, task orchestration, statistical/manuscript verification, full English drafting & polishing, IEEE two-column `.docx` compilation.
     - Codex CLI (GPU): Data preparation, PINN training & baselines/ablations/inversion execution, MATLAB R2025b PDE reference cross-verification, Nature-skill scientific figure generation, AI schematic generation via Codex image model, and `codex review` audit.
   - **Codex Execution Configuration**: `model = "gpt-6.2-sol"`, `model_reasoning_effort = "high"`, `service_tier = "default"` (standard speed), serial batched execution.
2. **Loaded Skill Guidance**:
   - `nature-writing` (`task=manuscript, paper_type=methods, section=full, language=en, journal=generic` with IEEE Transactions structural override)
   - `nature-polishing` (claim-calibrated prose and terminology consistency)
   - `nature-statistics` (`n = 5` independent random seeds per condition, paired comparisons, exact mean ± SD and paired test reporting)
   - `nature-figure` (Python Matplotlib publication backend + AI schematic workflow + rendered alignment & collision QA)
   - `nature-academic-search` & `nature-ref-verifier` (Crossref DOI & IEEE metadata verification)
   - `nature-paper2word` (`md-to-word` OOXML engine + IEEE two-column post-layout verification)

---

## 2. One-Sentence Core Argument
> In 2D transient multiscale and heterogeneous heat conduction, **Fourier-Modulated Causal Physics-Informed Neural Networks (FMC-PINNs)**—combining anisotropic multiscale Fourier coordinate embeddings, exact distance-function boundary/initial enforcement, and causal temporal residual weighting—overcome high-frequency spectral bias and temporal error propagation, delivering $4\times\text{--}10\times$ lower relative $L_2$ error than standard PINN baselines on public multiscale benchmarks, $>10^2\times$ single-query speedup over numerical PDE solvers in parametric thermal management, and sub-$2\%$ reconstruction error for spatially varying thermal diffusivity under sparse noisy temperature measurements ($1\%\text{--}5\%$ Gaussian noise).

---

## 3. Benchmark Suite & Physical Formulations

### Benchmark A: Public Multiscale Transient Heat Conduction (`PINNacle` `Heat2D_Multiscale`)
- **Public Source**: Hao et al., *PINNacle: A Comprehensive Benchmark of Physics-Informed Neural Networks for Solving PDEs* (NeurIPS 2024 Datasets & Benchmarks Track; official repository `https://github.com/i207M/PINNacle`, COMSOL FEM reference file `ref/heat_multiscale.dat`).
- **Governing PDE**:
  $$\frac{\partial u}{\partial t} - \alpha_x \frac{\partial^2 u}{\partial x^2} - \alpha_y \frac{\partial^2 u}{\partial y^2} = 0, \quad (x,y) \in \Omega = (0,1)^2,\ t \in (0, 5]$$
  with strongly anisotropic multiscale diffusivities $\alpha_x = \frac{1}{(500\pi)^2}$, $\alpha_y = \frac{1}{\pi^2}$, initial condition $u(x,y,0) = \sin(20\pi x)\sin(\pi y)$, and homogeneous Dirichlet boundary conditions $u|_{\partial\Omega} = 0$.
- **Engineering Challenge**: Severe multiscale spatial frequency ($20\pi$ vs. $\pi$) and $2.5\times 10^5$ diffusivity anisotropy cause standard MLP-based PINNs to stagnate at trivial zero or blurred solutions ($\text{Rel-}L_2 > 0.60$).

### Benchmark B: Parametric Heterogeneous Heat Conduction Surrogate & Spatially-Varying Diffusivity Inversion (MATLAB R2025b Cross-Verified + Public Archive Format)
- **Physical Scenario**: 2D composite electronic heat spreader $\Omega = [0,1]^2$, $t \in [0, 1]$ with localized transient power dissipation and spatially heterogeneous thermal diffusivity:
  $$\frac{\partial u}{\partial t} - \nabla \cdot \big(\alpha(x,y;\boldsymbol{\theta}) \nabla u\big) = q(x,y,t;\mu_q), \quad (x,y) \in (0,1)^2,\ t \in (0,1]$$
  where:
  $$\alpha(x,y;\boldsymbol{\theta}) = \alpha_0 + \alpha_1 \exp\!\left(-\frac{(x-0.35)^2 + (y-0.65)^2}{2\sigma_c^2}\right) + \alpha_2 \sin(\pi x)\sin(\pi y)$$
  with baseline $\alpha_0 = 0.05$, inclusion contrast $\alpha_1 \in [0.02, 0.08]$, harmonic heterogeneity $\alpha_2 = 0.015$, $\sigma_c = 0.16$, localized Gaussian chip heat source $q(x,y,t;\mu_q) = \mu_q \exp\!\big(-30[(x-0.5)^2+(y-0.5)^2]\big)(1 - 0.3\cos(2\pi t))$, $\mu_q \in [0.8, 1.6]$, initial temperature $u(x,y,0) = \sin(\pi x)\sin(\pi y)\cdot 0.2$, and isothermal heat-sink boundaries $u|_{\partial\Omega} = 0$.
- **High-Fidelity Numerical Reference**: Solved independently in **MATLAB R2025b** (`matlab` MCP / CLI) on a fine spatial-temporal grid ($129 \times 129 \times 201$) via second-order Crank–Nicolson / implicit sparse finite-volume solver, recording exact solver wall-clock latency per parameter query vs. parametric `FMC-PINN` surrogate latency on GPU/CPU.
- **Inverse Problem (`FMC-PINN-Inv`)**:
  - **Task B1 (Scalar Thermal Parameter Inversion)**: Jointly infer unknown $(\alpha_0, \alpha_1)$ and full temperature field $u(x,y,t)$ from $N_s$ noisy thermocouple time-series $u^{\text{obs}}(x_i, y_i, t_m) = u^*(x_i, y_i, t_m)(1 + \sigma_{\text{noise}}\,\varepsilon_{i,m})$, $\varepsilon_{i,m} \sim \mathcal{N}(0,1)$.
  - **Task B2 (Continuous Spatially-Varying Diffusivity Field Reconstruction)**: Without assuming the parametric functional form of $\alpha(x,y)$, reconstruct the unknown spatial field $\hat{\alpha}_\xi(x,y)$ via a companion subnetwork $\mathcal{M}_\xi(x,y)$ across noise levels $\sigma_{\text{noise}} \in \{0\%, 1\%, 2\%, 5\%\}$ and sensor counts $N_s \in \{9, 16, 36, 64\}$ (plus PINNacle `poisson_inv.dat` public inverse conductivity check if time permits).

---

## 4. Statistical Rigor (`nature-statistics`)
- **Independent Experimental Unit**: Random initialization & collocation/noise realization seed (`n = 5` fixed seeds: `42, 1024, 2025, 3407, 7777`).
- **Metrics**:
  - Forward field accuracy: Relative $L_2$ error ($\text{Rel-}L_2 = \|\hat{u}-u^*\|_2 / \|u^*\|_2$), Mean Absolute Error ($\text{MAE}$), Maximum Pointwise Error ($L_\infty$), RMS PDE Residual.
  - Computational efficiency: Parameter count, peak GPU memory (MiB), training time (s), single-condition & batched inference time (ms), speedup factor over MATLAB R2025b solver.
  - Inverse accuracy: Relative diffusivity field $L_2$ error $\text{Rel-}L_2(\alpha)$, scalar parameter relative error (%), reconstructed temperature $\text{Rel-}L_2(u)$.
- **Reporting**: Mean ± SD across `n = 5` seeds in main tables, paired differences and exact two-sided Wilcoxon / paired $t$-test statistics recorded in `results/statistical_summary.json`.
