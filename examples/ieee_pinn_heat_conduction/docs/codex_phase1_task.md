# Codex CLI Phase 1 Execution Brief (Data, MATLAB Reference, & Multi-Seed PINN Experiments)

## Role & Strict Operating Constraints
You are acting as the **GPU & Scientific Computing Execution Engine** in `<WORKSPACE_ROOT>`.
1. **Skill Activation**: Load and follow relevant local skills in `~/.codex/skills` where helpful—specifically `matlab` (and your `matlab` MCP server / `<MATLAB_ROOT>/bin/matlab.exe -batch`) and `nature-statistics` (strict `n = 5` independent random seeds, raw per-seed CSV logging, no fabricated numbers). **User project instructions in `docs/research_plan.md` and `docs/terminology_ledger.md` take highest priority.**
2. **Hardware Awareness**: Host GPU is **NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM)**. Design PyTorch batch/collocation sizes and network dimensions (e.g., hidden width 128, 4 hidden layers, ~65k–95k params, collocation batch 4096–8192 with automatic differentiation in FP32) so every training run utilizes CUDA cleanly (< 2.5 GB VRAM) and the **entire Phase 1 experimental suite finishes within ~12–18 minutes total wall-clock time**.
3. **Zero Fabrication**: Every single metric in `results/` MUST come from actual executed code on real data. Read `docs/research_plan.md` and `docs/terminology_ledger.md` first.

---

## Tasks to Execute in Phase 1

### Task 1: Environment Check & Public Benchmark Dataset Acquisition (`data/`)
1. Check existing Python environments on the machine (e.g., `python`, `<LOCAL_PYTHON_OR_TOOL_PATH>`, or virtualenvs under `<LOCAL_ML_ENV_DIR>` / `<LOCAL_DRIVE>`) to reuse an environment that already has `torch` with CUDA enabled (`torch.cuda.is_available() == True`), `numpy`, `scipy`, `matplotlib`, `pandas`. If none has CUDA `torch`, create/use a clean `.venv` or existing Python env and install required packages. Record the exact Python executable path in `results/env_info.json`.
2. Download the **public PINNacle benchmark dataset** for 2D Multiscale Transient Heat Conduction (`Heat2D_Multiscale`, Hao et al., NeurIPS 2024):
   - Fetch `https://raw.githubusercontent.com/i207M/PINNacle/main/ref/heat_multiscale.dat` -> save to `data/pinnacle_heat_multiscale.dat`.
   - Also fetch `https://raw.githubusercontent.com/i207M/PINNacle/main/src/pde/heat.py` -> save to `data/pinnacle_heat_pde_ref.py` so you verify the **exact** PDE coefficients, domain, initial condition, boundary condition, and `.dat` column layout (`x, y, t=0..5` COMSOL FEM reference solution) used by PINNacle!
   - Parse and save a clean processed archive `data/benchmark_A_multiscale.npz` with exact metadata (`data/benchmark_A_meta.json`).

### Task 2: MATLAB R2025b High-Fidelity Parametric & Heterogeneous Heat Conduction Benchmark (`matlab/` & `data/`)
1. Write a clean, self-contained MATLAB script `matlab/generate_benchmark_B.m` and execute it using **MATLAB R2025b** (via the `matlab` MCP server or `"<MATLAB_ROOT>/bin/matlab.exe" -batch "run('matlab/generate_benchmark_B.m')"`).
2. `generate_benchmark_B.m` must solve the 2D transient heterogeneous heat conduction PDE on $\Omega = [0,1]^2$, $t \in [0,1]$:
   $$\frac{\partial u}{\partial t} - \nabla \cdot \big(\alpha(x,y;\boldsymbol{\theta}) \nabla u\big) = q(x,y,t;\mu_q), \quad u|_{\partial\Omega} = 0$$
   with:
   - $\alpha(x,y;\alpha_0,\alpha_1,\alpha_2) = \alpha_0 + \alpha_1 \exp\!\left(-\frac{(x-0.35)^2 + (y-0.65)^2}{2\times 0.16^2}\right) + \alpha_2 \sin(\pi x)\sin(\pi y)$, baseline $\alpha_0 = 0.05$, $\alpha_2 = 0.015$.
   - $q(x,y,t;\mu_q) = \mu_q \exp\!\big(-30[(x-0.5)^2 + (y-0.5)^2]\big)\big(1 - 0.3\cos(2\pi t)\big)$.
   - Initial condition $u(x,y,0) = 0.2 \sin(\pi x)\sin(\pi y)$ (satisfies $u|_{\partial\Omega}=0$ smoothly).
   - Use a second-order Crank–Nicolson sparse implicit finite-volume/conservative finite-difference scheme on a fine grid ($N_x = N_y = 129$, $N_t = 201$, $\Delta t = 0.005$) AND perform a grid-convergence check against a coarser grid ($65 \times 65 \times 101$) + a finer reference ($257 \times 257 \times 401$) on the nominal case $(\alpha_1=0.05, \mu_q=1.2)$ to record numerical discretization verification error and exact MATLAB wall-clock solve time!
   - Generate a parametric dataset of **16 operating conditions**:
     - 12 training/interpolation conditions + 4 held-out test parameter conditions spanning $(\alpha_1, \mu_q) \in [0.02, 0.08] \times [0.8, 1.6]$, plus the nominal inverse-benchmark high-resolution reference $(\alpha_0=0.05, \alpha_1=0.05, \alpha_2=0.015, \mu_q=1.2)$.
   - Save outputs to `data/benchmark_B_matlab.mat` and `data/matlab_timing_and_grid_check.json` (convert to `.npz` in Python if convenient).

### Task 3: Forward Surrogate Modeling & Baselines (`src/` -> `results/`)
Implement modular, clean PyTorch code under `src/` (`models.py`, `losses.py`, `train_forward.py`, `train_parametric.py`, `train_inverse.py`, `evaluate_stats.py`) and run across **`n = 5` fixed seeds `[42, 1024, 2025, 3407, 7777]`**:
1. **Experiment 1 — Public Benchmark A (`PINNacle` `Heat2D_Multiscale`) Forward Comparison (`n = 5` seeds each)**:
   Compare 5 methods under matched parameter budget (~70k–90k parameters) and matched training budget (e.g., AdamW epochs + L-BFGS steps; note exact hyperparameter fairness):
   - `Vanilla-PINN`
   - `RFF-PINN` (isotropic single-scale Fourier features)
   - `Causal-PINN` (temporal causal weights without anisotropic multiscale Fourier modulation or hard BC/IC)
   - `SA-PINN` (self-adaptive collocation/BC weights)
   - `FMC-PINN` (Proposed: Anisotropic Multiscale Fourier-Modulated coordinate embedding aligned with multiscale spatial frequencies + exact distance-function `Hard-BC/IC` ansatz + `Causal-RAD` temporal causal & residual-adaptive weighting + L-BFGS polish).
   *Tip for `Heat2D_Multiscale`*: Notice $\alpha_x = 1/(500\pi)^2$ and $u(x,y,0)=\sin(20\pi x)\sin(\pi y)$! Scaling/normalizing the PDE residual or incorporating multiscale frequency bands $\{1, 5, 10, 20\}$ in `AMF` + exact hard IC/BC ansatz $\hat{u}(x,y,t) = u_0(x,y)e^{-c_0 t} + 16x(1-x)y(1-y)\tanh(\eta t)\mathcal{N}_\theta(x,y,t)$ (or $\hat{u}(x,y,t) = u_0(x,y) + 16x(1-x)y(1-y) t \,\mathcal{N}_\theta(x,y,t)$) makes `FMC-PINN` dramatically outperform standard PINNs! Verify that every method computes the exact true PDE residual cleanly.
2. **Experiment 2 — Ablation Study on Benchmark A & Benchmark B Nominal Case (`n = 5` seeds each)**:
   Evaluate:
   - `FMC-PINN (Full)`
   - `w/o AMF`
   - `w/o Hard-BC/IC`
   - `w/o Causal-RAD`
   - `w/o L-BFGS`
3. **Experiment 3 — Parametric Multi-Condition Surrogate & Speedup vs. MATLAB R2025b (`n = 5` seeds)**:
   Train parametric `FMC-PINN` conditioned on $(\alpha_1, \mu_q)$ (physics-informed over $(\mathbf{x}, t, \alpha_1, \mu_q)$) vs. `Data-MLP` (trained only on sparse interior sensor observations without physics loss) and `Vanilla-PINN` (parametric), evaluated on the held-out test parameter conditions from MATLAB Benchmark B! Measure:
   - Held-out test $\text{Rel-}L_2(u)$, $\text{MAE}(u)$, $L_\infty(u)$, and physics residual RMS;
   - Single-query and batched (16-query) inference wall-clock latency (ms) on GPU and CPU vs. MATLAB R2025b numerical PDE solver wall-clock time, reporting exact speedup ratios!

### Task 4: Inverse Thermal Diffusivity Identification (`FMC-PINN-Inv`, `n = 5` seeds)
On Benchmark B nominal heterogeneous target $\alpha^*(x,y)$:
1. **Continuous Spatially-Varying Diffusivity Field Reconstruction**:
   Jointly train $\hat{u}_\theta(x,y,t)$ and positive diffusivity subnetwork $\hat{\alpha}_\xi(x,y) = \alpha_{\min} + \text{Softplus}(\mathcal{M}_\xi(x,y))$ (with unknown interior $\alpha(x,y)$ and boundary $\alpha|_{\partial\Omega}$ weakly anchored or regularized via mild $H^1$ smoothness, check identifiability carefully!) against `Vanilla-PINN-Inv` (standard MLP inverse PINN without AMF/Causal/Hard-BC):
   - **Noise Sensitivity Grid** (`n = 5` seeds per level, $N_s = 36$ sensors on $6\times 6$ interior array, 41 time snapshots): $\sigma_{\text{noise}} \in \{0\%, 1\%, 2\%, 5\%\}$.
   - **Sensor Sparsity Grid** (`n = 5` seeds per count, fixed $\sigma_{\text{noise}} = 2\%$): $N_s \in \{9, 16, 36, 64\}$ ($3\times 3, 4\times 4, 6\times 6, 8\times 8$ interior arrays).
2. **Scalar Parameter Inversion Table**:
   Also run parametric diffusivity coefficient inversion for unknown $(\alpha_0, \alpha_1)$ under $\sigma_{\text{noise}} \in \{0\%, 1\%, 2\%, 5\%\}$ (`n = 5` seeds) to quantify exact parameter recovery bias and standard deviation!

### Task 5: Save All Structured Artifacts & Run Statistical Verification
Save cleanly into `results/`:
- `results/exp1_multiscale_per_seed.csv` & `results/exp1_multiscale_summary.csv`
- `results/exp2_ablation_per_seed.csv` & `results/exp2_ablation_summary.csv`
- `results/exp3_parametric_speedup_per_seed.csv` & `results/exp3_parametric_speedup_summary.csv`
- `results/exp4_inverse_noise_per_seed.csv` & `results/exp4_inverse_noise_summary.csv`
- `results/exp4_inverse_sensors_per_seed.csv` & `results/exp4_inverse_sensors_summary.csv`
- `results/exp4_scalar_inversion_summary.csv`
- `results/plot_fields_cache.npz` (containing full 2D spatial predictions, ground truth, pointwise absolute error maps, loss convergence histories, time-slice profiles, and reconstructed $\hat{\alpha}(x,y)$ vs $\alpha^*(x,y)$ maps for Phase 2 publication plotting!)
- `results/statistical_summary.json` (following `nature-statistics`: exact `n=5`, mean, SD, median, IQR, paired mean differences, two-sided paired t-test p-values and Wilcoxon signed-rank statistics).

Write a concise completion summary to stdout / output message summarizing all achieved metrics and verifying zero NaNs or missing files.
