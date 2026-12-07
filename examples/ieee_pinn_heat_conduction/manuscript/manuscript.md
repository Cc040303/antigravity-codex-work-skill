---
bibliography: references.bib
csl: ieee.csl
crossref:
  eq-prefix: "Eq."
---

%% Title Anisotropic Fourier-Modulated Causal Physics-Informed Neural Networks for Fast Transient Heat Conduction Surrogate Modeling and Diffusivity Inversion

%% Author Yingjie Chen

%% Date Chongqing University of Technology, Chongqing 400054, China

%% Abstract *Abstract*—Fast forward surrogate evaluation and sparse-sensor thermal diffusivity identification are critical for online thermal management of heterogeneous electronic substrates. However, standard physics-informed neural networks (PINNs) suffer from severe directional spectral bias, boundary-penalty gradient competition, and parabolic temporal causality drift. This article presents a Fourier-Modulated Causal Physics-Informed Neural Network (`FMC-PINN`) for fast forward and parametric 2D transient heat conduction modeling, alongside a positivity-preserving dual-network inverse framework (`FMC-PINN-Inv`) for reconstructing spatially varying thermal diffusivity from sparse noisy thermocouple measurements. `FMC-PINN` integrates axis-aligned anisotropic multiscale Fourier (`AMF`) coordinate embeddings, an exact parameter-independent distance-function initial and boundary condition (`Hard-BC/IC`) trial ansatz, and stratified quasi-Monte Carlo Sobol collocation with causal temporal weighting and residual-adaptive distribution (`Causal-RAD`) resampling followed by quasi-Newton polishing. Evaluated across five independent random seeds on the public `PINNacle` multiscale heat conduction benchmark ($\alpha_y/\alpha_x = 2.5 \times 10^5$), `FMC-PINN` reduces relative $L_2$ temperature error from 100.47% ± 0.42% (`Vanilla-PINN`) to 24.36% ± 1.79% ($4.12\times$ reduction, $p = 9.14 \times 10^{-8}$) within 84 MiB GPU memory. On a MATLAB R2025b Crank-Nicolson verified composite heat-spreader benchmark, parametric `FMC-PINN` achieves 1.31% ± 0.08% generalization error on unseen operating conditions—outperforming `Vanilla-PINN` (10.76%) and sparse-sensor `Data-MLP` (18.11%)—while delivering $20.97\times$ single-query and $58.74\times$ batched GPU speedups. Under 1%–5% Gaussian sensor noise with 36 thermocouples, `FMC-PINN-Inv` reconstructs full temperature fields within 1.59%–1.79% error and continuous heterogeneous diffusivity fields within 11.16%–11.50% error (10.06% median at 2% noise), substantially outperforming `Vanilla-PINN-Inv` (19.75%–20.28%).

%% Keywords *Index Terms*—Anisotropic Fourier features, inverse heat conduction, parametric surrogate modeling, physics-informed neural networks (PINNs), temporal causality, thermal diffusivity identification.

# I. INTRODUCTION

%% First Paragraph Rapid and physically consistent modeling of transient heat conduction underpins thermal reliability assessment in power electronics, three-dimensional integrated circuits, and composite heat spreaders [@Cai2021HeatPINN; @Coenen2026IEEE1; @Chen2026IEEE7]. In runtime thermal monitoring, model predictive temperature control, and reliability-oriented packaging optimization, an engineering solver must address two coupled tasks: fast forward field evaluation across parameterized operating conditions and accurate inverse identification of spatially varying thermal diffusivity from sparse, noisy temperature sensors [@Zobeiry2021HeatPINN; @Jiang2026IEEE2; @Zhang2026IEEE3]. Classical mesh-based discretizations, such as the finite element method (FEM) and conservative Crank-Nicolson finite-volume schemes, provide high forward accuracy when material properties and boundary conditions are fully specified. Nevertheless, repeated fine-grid time integration becomes computationally expensive in multi-query design or control loops, while PDE-constrained adjoint inversion requires dozens of coupled forward-adjoint solves and exhibits strong sensitivity to high-frequency measurement noise when interior sensors are sparse [@Cai2021HeatPINN; @Mishra2022InverseGenError].

Purely data-driven coordinate networks and neural operators amortize forward inference to millisecond latency once trained on precomputed simulation archives [@Lu2021DeepONet; @Li2021FNO; @Hua2026IEEE5]. However, unconstrained regression networks do not enforce parabolic energy conservation between sparse sensors or near cooling boundaries, degrading generalization in unsampled regions [@Karniadakis2021PIML; @Cuomo2022SciMLReview]. Physics-informed neural networks (PINNs) mitigate data scarcity by embedding strong-form partial differential equation (PDE) residuals into the training objective via automatic differentiation, unifying mesh-free forward surrogate modeling and ill-posed parameter identification within a single optimization framework [@Raissi2019PINN; @Lu2021DeepXDE; @Baldan2023IEEE4; @Roppert2025IEEE6].

Despite this unified formulation, recent standardized benchmarks demonstrate that conventional multilayer perceptron (MLP) PINNs frequently fail on transient multiscale and strongly anisotropic heat conduction problems [@Hao2024PINNacle; @Takamoto2022PDEBench]. Three interacting optimization pathologies govern this breakdown. First, coordinate MLPs exhibit spectral bias toward low-wavenumber eigenmodes, causing high-frequency spatial temperature oscillations to collapse prematurely toward trivial flat states when directional thermal diffusivities differ by orders of magnitude [@Rahaman2019SpectralBias; @Tancik2020Fourier; @Wang2021FourierPINN; @Wong2022SinusoidalPINN]. Second, penalty-based soft enforcement of initial and Dirichlet boundary conditions induces competing gradient flows against interior PDE residuals, leading to persistent boundary leakage and hyperparameter fragility [@Wang2021GradPathologies; @Wang2022NTKPINN; @Sukumar2022HardBC; @Lu2021HardInverse]. Third, uniform spatiotemporal collocation violates parabolic temporal causality by penalizing late-time PDE residuals before early-time transient layers are resolved, propagating initial errors across the time horizon [@Wang2024Causality; @McClenny2023SAPINN; @Wu2023SamplingPINN; @Anagnostopoulos2024RBA]. Although sinusoidal mappings, hard distance functions, causal weighting, and adaptive sampling have been proposed individually, their joint necessity and statistical reliability across multiscale forward benchmarks, parametric multi-query surrogates, and noisy heterogeneous diffusivity inversion remain insufficiently established [@Hao2024PINNacle; @deGiuli2024IEEE8; @Jagtap2020AdaptiveAct].

To address these coupled challenges, this study develops `FMC-PINN` for fast forward and parametric transient heat conduction surrogate modeling, together with `FMC-PINN-Inv` for joint temperature-diffusivity inversion under sparse noisy sensing. As illustrated in Fig. 1, the architecture combines directional anisotropic multiscale Fourier (`AMF`) coordinate embeddings, a parameter-independent distance-function hard initial and boundary condition (`Hard-BC/IC`) ansatz, and stratified Sobol collocation with causal temporal weighting and residual-adaptive distribution (`Causal-RAD`) resampling followed by L-BFGS polishing. Every claim is evaluated under a paired five-seed statistical protocol ($n = 5$) against public COMSOL FEM benchmark data (`PINNacle` `Heat2D_Multiscale`) [@Hao2024PINNacle] and a grid-converged MATLAB R2025b Crank-Nicolson benchmark suite.

![](../figures/fig1_framework.png){width=18.0cm}

%% Image Caption Fig. 1. Overview of the physical thermal-spreader sensing configuration and the unified `FMC-PINN` / `FMC-PINN-Inv` architecture. (a) Conceptual illustration of a composite electronic heat spreader with localized transient chip heating $q(x,y,t)$, heterogeneous diffusivity $\alpha^*(x,y)$, isothermal heat-sink boundaries ($u=0$), and sparse interior thermocouple array ($N_s$) (3D conceptual base graphic generated via OpenAI `gpt-image` and annotated with physical boundary/sensor labels; schematic only, non-data). (b) Dual-branch neural-physics pipeline integrating `AMF` directional harmonic embeddings, a four-layer width-152 `Tanh` temperature MLP, exact `Hard-BC/IC` distance lifting for $\hat{u}$, a companion three-layer width-32 `Tanh` + shifted `Softplus` diffusivity subnetwork $\hat{\alpha}$ with spatial-gradient regularization, and stratified Sobol `Causal-RAD` + fixed-point `L-BFGS` polishing.

The principal contributions of this study are fourfold:

1. We couple axis-aligned `AMF` harmonic embeddings with a parameter-independent `Hard-BC/IC` lifting ansatz, eliminating boundary-penalty gradient competition and overcoming spectral collapse on anisotropic multiscale heat conduction ($\alpha_y/\alpha_x = 2.5 \times 10^5$).
2. We formulate a memory-frugal stratified Sobol `Causal-RAD` optimization strategy paired with fixed-sample quasi-Newton L-BFGS refinement, suppressing temporal error accumulation while bounding peak GPU memory below 95 MiB.
3. We establish `FMC-PINN-Inv` using a positivity-constrained `Softplus` diffusivity subnetwork and $H^1$ Sobolev regularization, characterizing both non-parametric spatial field reconstruction and parametric compensation trade-offs across sensor sparsity ($N_s$ ∈ {9, 16, 36, 64}) and noise levels (0%–5%).
4. Through 175 independent CUDA runs across five random seeds with paired $t$-tests, Holm multiplicity adjustments, and exact Wilcoxon signed-rank tests, we quantify accuracy, wall-clock speedups relative to MATLAB R2025b, and identifiability boundaries.

# II. PHYSICAL PROBLEM FORMULATION

## A. Governing Transient Heat Conduction Equations

%% First Paragraph Consider a two-dimensional square thermal domain $\Omega = (0, 1)^2 \subset \mathbb{R}^2$ with boundary $\partial\Omega$ over a finite time interval $t \in [0, T]$. Let $\mathbf{x} = (x, y)^\top \in \Omega$ denote spatial coordinates and $u(\mathbf{x}, t) \in \mathbb{R}$ denote temperature rise above an isothermal cooling sink. Conservation of thermal energy in an orthotropic or spatially heterogeneous solid over $(\mathbf{x}, t) \in \Omega \times (0, T]$ yields the parabolic governing equation:

$$\frac{\partial u}{\partial t} - \nabla \cdot \big(\mathbf{A}(\mathbf{x}) \nabla u\big) - q(\mathbf{x}, t) = 0$$ {#eq-gov-general}

subject to boundary-compatible initial ($\mathbf{x} \in \bar{\Omega}$) and homogeneous Dirichlet boundary ($(\mathbf{x}, t) \in \partial\Omega \times [0, T]$) conditions:

$$u(\mathbf{x}, 0) = u_0(\mathbf{x}), \quad u(\mathbf{x}, t)\big|_{\partial\Omega} = 0$$ {#eq-ic-bc}

where $\mathbf{A}(\mathbf{x}) \in \mathbb{R}^{2 \times 2}$ is the symmetric positive-definite thermal diffusivity tensor and $q(\mathbf{x}, t)$ is the normalized volumetric heat source.

## B. Multiscale Anisotropic and Parametric Heterogeneous Benchmarks

%% First Paragraph Two complementary physical specializations of @eq-gov-general are studied to test spectral stiffness, parametric multi-query generalization, and heterogeneous inverse identifiability.

### 1) Benchmark A (Multiscale Anisotropic Diffusion)

%% First Paragraph Adopted directly from the public `PINNacle` benchmark (`Heat2D_Multiscale`) [@Hao2024PINNacle], Benchmark A specifies constant diagonal orthotropic diffusivity $\mathbf{A} = \operatorname{diag}(\alpha_x, \alpha_y)$ without internal heat generation ($q \equiv 0$) over $\Omega \times (0, 5]$ and initial state $u_0(x, y) = \sin(20\pi x)\sin(\pi y)$:

$$\frac{\partial u}{\partial t} - \alpha_x \frac{\partial^2 u}{\partial x^2} - \alpha_y \frac{\partial^2 u}{\partial y^2} = 0$$ {#eq-bench-a}

with $\alpha_x = (500\pi)^{-2} \approx 4.053 \times 10^{-7}$ and $\alpha_y = \pi^{-2} \approx 1.013 \times 10^{-1}$. In @eq-bench-a, the diffusivity anisotropy ratio reaches $\alpha_y / \alpha_x = 2.5 \times 10^5$ while the initial state contains ten full spatial periods along $x$. Because $\alpha_x (20\pi)^2 = 1.6 \times 10^{-3} \ll \alpha_y \pi^2 = 1$, rapid $20\pi x$ spatial oscillations persist across $t \in [0, 5]$ as overall amplitude decays exponentially at rate $\lambda_{\text{exact}} = 1.0016$, creating an acute trap in which standard PINNs collapse to $u \approx 0$ to minimize interior residuals while violating $u_0(x,y)$.

### 2) Benchmark B (Parametric Heterogeneous Composite Spreader)

%% First Paragraph Benchmark B models transient heat spreading across a composite electronic substrate on $\Omega \times (0, 1]$ with isotropic spatially varying diffusivity $\mathbf{A}(\mathbf{x}) = \alpha(\mathbf{x}; \boldsymbol{\theta})\mathbf{I}_2$, expanding @eq-gov-general in strong divergence form as:

$$\frac{\partial u}{\partial t} = \alpha(\mathbf{x})\nabla^2 u + \nabla \alpha(\mathbf{x}) \cdot \nabla u + q(\mathbf{x}, t; \mu_q)$$ {#eq-bench-b}

The heterogeneous diffusivity field superposes a base substrate value $\alpha_0 = 0.05$, an off-center high-conductivity Gaussian inclusion of contrast $\alpha_1$ centered at $\mathbf{x}_c = (0.35, 0.65)^\top$ with radius $\sigma_c = 0.16$, and a smooth harmonic background $\alpha_2 = 0.015$:

$$\alpha(\mathbf{x}; \alpha_0, \alpha_1) = \alpha_0 + \alpha_1 e^{-\|\mathbf{x} - \mathbf{x}_c\|_2^2 / (2\sigma_c^2)} + \alpha_2 \sin(\pi x)\sin(\pi y)$$ {#eq-diffusivity-field}

With initial temperature $u_0(x, y) = 0.2\sin(\pi x)\sin(\pi y)$ and package center $\mathbf{x}_0 = (0.5, 0.5)^\top$, transient chip heating is prescribed as:

$$q(\mathbf{x}, t; \mu_q) = \mu_q e^{-30\|\mathbf{x} - \mathbf{x}_0\|_2^2}\big(1 - 0.3\cos(2\pi t)\big)$$ {#eq-heat-source}

In parametric surrogate modeling, the operating vector $\boldsymbol{\mu} = (\alpha_1, \mu_q)^\top \in [0.02, 0.08] \times [0.8, 1.6]$ varies continuously across unseen inclusion-contrast and thermal-load combinations.

## C. Ill-Posed Inverse Diffusivity Identification Problem

%% First Paragraph For inverse identification on Benchmark B under nominal conditions ($\alpha_0^* = 0.05$, $\alpha_1^* = 0.05$, $\mu_q = 1.2$, yielding $\alpha^*(\mathbf{x}) \in [0.050, 0.111]$), the diffusivity distribution $\alpha^*(\mathbf{x})$ is unknown and only $N_s = n_{\text{side}}^2$ interior thermocouples on a regular $n_{\text{side}} \times n_{\text{side}}$ array record noisy temperatures at $N_\tau = 41$ uniform time instants $t_m \in [0, 1]$ with $\varepsilon_{s,m} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$:

$$u^{\text{obs}}(\mathbf{x}_s, t_m) = u^*(\mathbf{x}_s, t_m)\big(1 + \sigma_{\text{noise}}\,\varepsilon_{s,m}\big)$$ {#eq-noisy-obs}

with relative noise $\sigma_{\text{noise}}$ ∈ {0%, 1%, 2%, 5%} and sensor counts $N_s$ ∈ {9, 16, 36, 64}. We investigate both continuous spatial field reconstruction of $\alpha(\mathbf{x})$ without prior geometric templates and low-dimensional scalar identification of $\boldsymbol{\theta} = (\alpha_0, \alpha_1)^\top$. Because $\alpha(\mathbf{x})$ enters @eq-bench-b through second-order temperature derivatives and sensors are absent on $\partial\Omega$, small temperature perturbations amplify into large conductivity oscillations unless regularized [@Mishra2022InverseGenError].

# III. METHODOLOGY: FMC-PINN AND FMC-PINN-INV

## A. Unified Network Architecture

%% First Paragraph `FMC-PINN` pairs a compact four-layer `Tanh` MLP backbone (hidden width $W = 152$, Xavier uniform weight initialization with output gain $0.2$, 72,961 parameters in non-parametric mode and 73,265 in parametric mode) with three physics-aligned structural mechanisms. All forward evaluations and second-order automatic-differentiation passes run in strict `FP32` arithmetic with TensorFloat-32 disabled to avoid mantissa truncation in $\partial_{xx}u$ and $\partial_{yy}u$. Verification on analytical and manufactured solutions confirms exact `FP32` operator residuals below $1.2 \times 10^{-7}$ on Benchmark A and $2.0 \times 10^{-6}$ on Benchmark B.

## B. Anisotropic Multiscale Fourier Coordinate Embedding

%% First Paragraph Coordinate MLPs exhibit rapidly decaying NTK eigenvalues at high spatial frequencies [@Wang2022NTKPINN], whereas isotropic Random Fourier Features (`RFF`) [@Tancik2020Fourier] project all space-time coordinates through random Gaussian wavevectors, injecting spurious high-frequency temporal oscillations when spatial diffusivities are strongly anisotropic [@Wang2021FourierPINN]. `AMF` maps physical inputs to centered cube coordinates $\tilde{\mathbf{z}} = (2x - 1,\, 2y - 1,\, 2t/T - 1)^\top \in [-1, 1]^3$ and appends deterministic axis-aligned sinusoidal harmonics strictly along the spatial coordinates:

$$\boldsymbol{\gamma}_{\text{AMF}}(x, y) = \big[\mathbf{s}_x^\top,\, \mathbf{c}_x^\top,\, \mathbf{s}_y^\top,\, \mathbf{c}_y^\top\big]^\top \in \mathbb{R}^{16}$$ {#eq-amf}

where $\mathbf{s}_z = \sin(\pi \mathbf{b}_z z)$ and $\mathbf{c}_z = \cos(\pi \mathbf{b}_z z)$ ($z \in$ {$x$, $y$}) use directional half-wavenumber vectors $\mathbf{b}_x = [1, 5, 10, 20]^\top$, $\mathbf{b}_y = [1, 2, 3, 4]^\top$ on Benchmark A to span the $20\pi x$ multiscale spectrum, and $\mathbf{b}_x = \mathbf{b}_y = [1, 2, 3, 4]^\top$ on Benchmark B. In parametric mode, centered operating coordinates $\tilde{\boldsymbol{\mu}} = \big((\alpha_1 - 0.05)/0.03,\, (\mu_q - 1.2)/0.4\big)^\top \in [-1, 1]^2$ concatenate with $\tilde{\mathbf{z}}$ and $\boldsymbol{\gamma}_{\text{AMF}}(x, y)$ at the input layer.

## C. Exact Distance-Function Boundary and Initial Lifting

%% First Paragraph Penalty-based soft boundary and initial losses introduce competing gradient directions against the interior PDE loss [@Wang2021GradPathologies; @Sukumar2022HardBC]. `FMC-PINN` enforces @eq-ic-bc identically via an analytical lifting-and-distance ansatz:

$$\hat{u}_\theta(\mathbf{x}, t, \boldsymbol{\mu}) = u_0(\mathbf{x}) e^{-\kappa_0 t} + \phi(\mathbf{x})\psi(t)\mathcal{N}_\theta(\mathbf{x}, t, \boldsymbol{\mu})$$ {#eq-hard-ansatz}

with smooth spatial bubble function and temporal ramp factor:

$$\phi(x, y) = 16x(1 - x)y(1 - y), \quad \psi(t) = 1 - e^{-2t}$$ {#eq-distance-factors}

where $\kappa_0$ is a fixed geometry-scale decay constant ($\kappa_0 = 0.5$ on Benchmark A and $\kappa_0 = 0.8$ on Benchmark B) that is independent of unknown PDE diffusivities. In @eq-hard-ansatz and @eq-distance-factors, $\phi|_{\partial\Omega} = 0$ and $u_0|_{\partial\Omega} = 0$ guarantee exact homogeneous Dirichlet satisfaction at every instant, while $\psi(0) = 0$ and $\psi'(0) = 2$ enforce $\hat{u}_\theta(\mathbf{x}, 0) \equiv u_0(\mathbf{x})$ without restricting initial temporal derivatives $\partial_t \hat{u}_\theta(\mathbf{x}, 0)$.

## D. Stratified Sobol Temporal Causality and Residual-Adaptive Optimization

%% First Paragraph To respect parabolic information flow from $t = 0$ toward $t = T$ [@Wang2024Causality], the horizon $[0, T]$ is partitioned into $M_t = 4$ equal temporal strata, and $N_b / M_t$ scrambled quasi-Monte Carlo Sobol points ($N_b = 512$) are drawn per stratum at each update. Denoting the stratum-mean squared strong-form residual as $\bar{\mathcal{L}}_k(\theta) = \frac{M_t}{N_b}\sum_{i \in \mathcal{I}_k} r_\theta^2(\mathbf{x}_i, t_i)$, cumulative causal weights $w_k = \exp\!\big(-\epsilon \sum_{j=1}^{k-1} \bar{\mathcal{L}}_j(\theta)\big)$ ($w_1 = 1$, $\epsilon = 1.0$, detached via stop-gradient) gate downstream strata:

$$\mathcal{L}_{\text{PDE}}(\theta) = \frac{1}{M_t} \sum_{k=1}^{M_t} w_k \bar{\mathcal{L}}_k(\theta)$$ {#eq-causal-loss}

Every $\tau_{\text{RAD}} = 24$ AdamW steps, `Causal-RAD` evaluates $4 N_b$ candidate Sobol points and resamples $N_b / M_t$ points per stratum without replacement using the mean-floored residual distribution [@Wu2023SamplingPINN]:

$$p_{k,i} \propto r_\theta^2(\mathbf{x}_{k,i}, t_{k,i}) + \bar{r}_k^2 + 10^{-8}$$ {#eq-rad-prob}

Training interleaves fresh scrambled Sobol batches and `RAD` batches on alternate steps for $K_{\text{Adam}} = 156$ forward updates (164 inverse updates) using fused AdamW ($\text{lr} = 10^{-3}$, weight decay $10^{-5}$), followed by $K_{\text{QN}} = 12$ L-BFGS steps (`history_size = 10`, step size $0.25$) on fixed collocation points with frozen causal weights.

## E. Dual-Network Positivity-Preserving Diffusivity Inversion

%% First Paragraph In `FMC-PINN-Inv`, continuous diffusivity $\hat{\alpha}_\xi(\mathbf{x})$ is parameterized by a three-layer, width-32 `Tanh` MLP (2,241 parameters) mapped through $\operatorname{Softplus}(z) = \log(1 + e^z)$ with floor $\alpha_{\min} = 0.005$ to guarantee parabolic well-posedness:

$$\hat{\alpha}_\xi(\mathbf{x}) = \alpha_{\min} + \operatorname{Softplus}\big(\mathcal{M}_\xi(2x - 1, 2y - 1)\big)$$ {#eq-alpha-net}

For scalar parameter identification, $\hat{\boldsymbol{\theta}} = (\hat{\alpha}_0, \hat{\alpha}_1)^\top = 0.05\,\operatorname{Softplus}(\mathbf{v})$ uses two trainable parameters $\mathbf{v} \in \mathbb{R}^2$. Given mini-batches $\mathcal{B}_{\text{obs}}$ of size 512 sampled from noisy thermocouple measurements @eq-noisy-obs, with $\mathcal{L}_{\text{data}}(\theta) = |\mathcal{B}_{\text{obs}}|^{-1}\sum_{(\mathbf{x}_i, t_i, u_i^{\text{obs}}) \in \mathcal{B}_{\text{obs}}} (\hat{u}_\theta(\mathbf{x}_i, t_i) - u_i^{\text{obs}})^2$ and $H^1$ Sobolev smoothness penalty $\mathcal{R}_{H^1}(\xi) = N_b^{-1}\sum_{j=1}^{N_b} \|\nabla_{\mathbf{x}} \hat{\alpha}_\xi(\mathbf{x}_j)\|_2^2$, joint optimization minimizes:

$$\mathcal{L}_{\text{Inv}}(\theta, \xi) = \mathcal{L}_{\text{PDE}} + \lambda_{\text{obs}}\,\mathcal{L}_{\text{data}} + \lambda_\alpha\,\mathcal{R}_{H^1}$$ {#eq-inv-loss}

with $\lambda_{\text{obs}} = 50$ and $H^1$ Sobolev smoothness weight $\lambda_\alpha = 0.02$ ($\lambda_\alpha = 0$ for scalar inversion). Auxiliary parameters $\xi$ or $\mathbf{v}$ use a $5\times$ AdamW learning rate ($5 \times 10^{-3}$, zero weight decay) before joint L-BFGS polishing.

# IV. EXPERIMENTAL SETUP AND NUMERICAL RESULTS

## A. Benchmark Verification, Baselines, and Statistical Protocol

%% First Paragraph All neural experiments were executed on a single workstation equipped with an NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM, CUDA 12.4, PyTorch 2.5.1) and MATLAB R2025b. For Benchmark A, reference solutions were loaded directly from the public `PINNacle` COMSOL 6.0 FEM dataset (12,657 unstructured spatial nodes across 51 time steps $t \in [0, 5]$, verified against the analytical eigenmode within $\text{Rel-}L_2 = 1.46 \times 10^{-2}$ and zero boundary error) [@Hao2024PINNacle]. For Benchmark B, high-fidelity reference trajectories were generated in MATLAB R2025b using a conservative midpoint-face Crank-Nicolson finite-volume solver with AMD sparse Cholesky factorization. Joint space-time grid refinement across $65 \times 65 \times 101$, $129 \times 129 \times 201$, and $257 \times 257 \times 401$ grids yielded an observed convergence order of $2.0012$, a 129-vs-257 discretization discrepancy of $\text{Rel-}L_2 = 4.52 \times 10^{-5}$, and linear-system relative residuals below $5.31 \times 10^{-15}$. Sixteen parametric conditions were solved: a $4 \times 3$ training grid $(\alpha_1, \mu_q)$ ∈ {0.02, 0.04, 0.06, 0.08} × {0.8, 1.2, 1.6} and four strictly interior held-out test conditions {(0.03, 1.0), (0.05, 1.0), (0.05, 1.4), (0.07, 1.4)}.

We compared `FMC-PINN` against four matched-budget physics-informed baselines (`Vanilla-PINN` [@Raissi2019PINN], isotropic `RFF-PINN` [@Tancik2020Fourier], `Causal-PINN` [@Wang2024Causality], and adversarial self-adaptive `SA-PINN` [@McClenny2023SAPINN]) using soft penalty weights $\lambda_{\text{IC}}$ ∈ {10, 20} and $\lambda_{\text{BC}} = 10$ with stratified full-edge Sobol Dirichlet boundary sampling, plus a purely data-driven coordinate surrogate (`Data-MLP`, trained on $36 \times 41$ interior sensor readings per training condition) in the parametric task and `Vanilla-PINN-Inv` in inverse tasks. Accuracy is quantified by relative $L_2$ error $\text{Rel-}L_2(u) = \|\hat{u} - u^*\|_2 / \|u^*\|_2$, mean absolute error ($\text{MAE}$), maximum pointwise error ($L_\infty$), and independent 1,024-point Sobol PDE residual root-mean-square ($\text{PDE RMS}$).

Every experimental condition was replicated across $n = 5$ fixed independent random seeds ({42, 1024, 2025, 3407, 7777}), totaling 175 independent GPU runs. Treating seed as the independent experimental unit paired across methods, we report mean ± sample standard deviation (SD) alongside median and interquartile range (IQR) where skewness occurs, two-sided paired $t$-tests ($\text{df} = 4$) with Holm step-down multiplicity adjustment within each experiment-metric family, and exact two-sided Wilcoxon signed-rank tests (note that for $n = 5$ unanimous seed wins, $W = 0$ attains the minimum possible exact two-sided $p_{\text{Wilcoxon}} = 0.0625$).

## B. Multiscale Anisotropic Heat Conduction Benchmark

%% First Paragraph On the public `PINNacle` `Heat2D_Multiscale` benchmark (Table I and Fig. 2), all four soft-constrained baselines failed to resolve the $20\pi x$ oscillatory temperature field, stagnating at $\text{Rel-}L_2(u)$ between $1.0047 \pm 0.0042$ (`Vanilla-PINN` and `Causal-PINN`) and $1.0672 \pm 0.0439$ (`RFF-PINN`). Inspection of Table I reveals the mechanism of this failure: `Vanilla-PINN` and `Causal-PINN` achieved a seemingly small interior $\text{PDE RMS}$ of $0.0087 \pm 0.0051$ by collapsing rapidly toward the trivial $u \approx 0$ solution, leaving $L_\infty$ error above $1.033$ at $t = 0$. Adding isotropic `RFF` projections without hard initial lifting exacerbated gradient stiffness ($\text{PDE RMS} = 0.3497 \pm 0.1462$), while `SA-PINN` ($1.0084 \pm 0.0024$) could not overcome spectral bias through point reweighting alone.

%% Table Caption **TABLE I** :: FIVE-SEED FORWARD COMPARISON ON PUBLIC PINNACLE MULTISCALE HEAT CONDUCTION BENCHMARK A ($t \in [0, 5]$, $n = 5$ SEEDS)

| Method | Params | $\text{Rel-}L_2(u)$ ($\downarrow$) | $\text{MAE}(u)$ ($\downarrow$) | $L_\infty(u)$ ($\downarrow$) | $\text{PDE RMS}$ | Train Time (s) | Peak VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Vanilla-PINN` [@Raissi2019PINN] | 70,529 | $1.0047 \pm 0.0042$ | $0.0870 \pm 0.0031$ | $1.0333 \pm 0.0117$ | $0.0087 \pm 0.0051$ | $2.27 \pm 0.05$ | 50.0 |
| `RFF-PINN` [@Tancik2020Fourier] | 72,961 | $1.0672 \pm 0.0439$ | $0.1121 \pm 0.0116$ | $1.1089 \pm 0.0664$ | $0.3497 \pm 0.1462$ | $2.83 \pm 0.11$ | 50.0 |
| `Causal-PINN` [@Wang2024Causality] | 70,529 | $1.0047 \pm 0.0042$ | $0.0870 \pm 0.0031$ | $1.0333 \pm 0.0117$ | $0.0087 \pm 0.0051$ | $2.36 \pm 0.10$ | 50.0 |
| `SA-PINN` [@McClenny2023SAPINN] | 74,753 | $1.0084 \pm 0.0024$ | $0.0866 \pm 0.0025$ | $1.1268 \pm 0.0304$ | $0.1421 \pm 0.0646$ | $2.33 \pm 0.04$ | 50.0 |
| **`FMC-PINN` (Ours)** | **72,961** | **$0.2436 \pm 0.0179$** | **$0.0247 \pm 0.0025$** | **$0.2269 \pm 0.0030$** | **$0.0569 \pm 0.0045$** | **$6.59 \pm 1.31$** | **84.0** |

%% Table Note Values denote mean ± SD across $n = 5$ paired random seeds evaluated on all $12,657 \times 51$ COMSOL FEM reference nodes. `SA-PINN` includes 4,224 trainable adaptive weights alongside 70,529 network parameters. Paired $t$-test comparing `FMC-PINN` against each baseline on $\text{Rel-}L_2(u)$ yields $p \le 3.29 \times 10^{-6}$ (Holm-adjusted $p \le 3.29 \times 10^{-6}$; exact Wilcoxon $W = 0, p = 0.0625$).

In contrast, `FMC-PINN` reduced $\text{Rel-}L_2(u)$ by $4.12\times$ to $0.2436 \pm 0.0179$ (paired difference $-0.7611 \pm 0.0189$, $t = -90.00, p = 9.14 \times 10^{-8}$ vs. `Vanilla-PINN`), lowered $\text{MAE}$ by $3.52\times$ to $0.0247 \pm 0.0025$, and reduced $L_\infty$ by $4.55\times$ to $0.2269 \pm 0.0030$. As shown in Fig. 2, `FMC-PINN` preserved all ten high-frequency $x$-wavelengths across the diffusive decay envelope while requiring only $6.59 \pm 1.31\text{ s}$ of training and 84.0 MiB of reserved GPU memory.

![](../figures/fig2_multiscale_benchmark.png){width=18.0cm}

%% Image Caption Fig. 2. Performance on the public `PINNacle` `Heat2D_Multiscale` benchmark ($n = 5$ seeds). (a) Spatial temperature fields and pointwise absolute errors $|\hat{u} - u^*|$ at $t = 1$ comparing COMSOL FEM reference, `Vanilla-PINN`, and `FMC-PINN`. (b) Midline high-frequency cross-section $u(x, y=0.5, t=1)$ showing preservation of all ten $20\pi x$ spatial periods by `FMC-PINN` versus trivial amplitude collapse in soft-constrained baselines. (c) Recorded five-seed optimization objective trajectories across 156 AdamW updates and 12 L-BFGS steps (mean ± SD shaded bands; vertical dotted line marks L-BFGS start).

## C. Module Ablation and Mechanistic Analysis

%% First Paragraph Table II and Fig. 3 quantify the individual contribution of each architectural mechanism on both Benchmark A and the nominal Benchmark B composite spreader. Removing exact boundary/initial lifting (`w/o Hard-BC/IC`) caused the largest degradation on both problems: $\text{Rel-}L_2(u)$ jumped $3.63\times$ on Benchmark A from $0.2436 \pm 0.0179$ to $0.8854 \pm 0.1842$ ($t = -7.41, p = 1.77 \times 10^{-3}$) and $5.23\times$ on Benchmark B from $0.00753 \pm 0.00034$ (0.75%) to $0.03936 \pm 0.00550$ (3.94%, $t = -13.49, p = 1.75 \times 10^{-4}$). This confirms that eliminating soft IC/BC gradient conflict is a prerequisite before spectral embeddings can take effect.

%% Table Caption **TABLE II** :: FIVE-SEED ABLATION STUDY ON BENCHMARK A (MULTISCALE) AND BENCHMARK B (HETEROGENEOUS NOMINAL) ($n = 5$ SEEDS)

| Variant | Benchmark A $\text{Rel-}L_2(u)$ | Benchmark A $\text{MAE}(u)$ | Benchmark A $p_{\text{paired}}$ | Benchmark B $\text{Rel-}L_2(u)$ | Benchmark B $\text{MAE}(u)$ | Benchmark B $p_{\text{paired}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FMC-PINN (Full)`** | **$0.2436 \pm 0.0179$** | **$0.0247 \pm 0.0025$** | — | **$0.00753 \pm 0.00034$** | **$0.00069 \pm 0.00006$** | — |
| `w/o AMF` | $0.5431 \pm 0.0003$ | $0.0666 \pm 0.00004$ | $3.29 \times 10^{-6}$ | $0.00972 \pm 0.00053$ | $0.00094 \pm 0.00005$ | $1.26 \times 10^{-4}$ |
| `w/o Hard-BC/IC` | $0.8854 \pm 0.1842$ | $0.1090 \pm 0.0262$ | $1.77 \times 10^{-3}$ | $0.03936 \pm 0.00550$ | $0.00379 \pm 0.00050$ | $1.75 \times 10^{-4}$ |
| `w/o Causal-RAD` | $0.2620 \pm 0.0112$ | $0.0274 \pm 0.0017$ | $3.63 \times 10^{-3}$ | $0.00790 \pm 0.00030$ | $0.00072 \pm 0.00004$ | $1.52 \times 10^{-1}$ |
| `w/o L-BFGS` | $0.2445 \pm 0.0181$ | $0.0249 \pm 0.0025$ | $2.35 \times 10^{-2}$ | $0.00918 \pm 0.00172$ | $0.00084 \pm 0.00017$ | $6.72 \times 10^{-2}$ |

%% Table Note $p_{\text{paired}}$ denotes unadjusted two-sided paired $t$-test ($\text{df} = 4$) comparing `FMC-PINN (Full)` against each ablated variant on $\text{Rel-}L_2(u)$. On Benchmark A, Holm-adjusted $p$-values are $2.63 \times 10^{-5}$ (`w/o AMF`), $8.85 \times 10^{-3}$ (`w/o Hard-BC/IC`), $1.45 \times 10^{-2}$ (`w/o Causal-RAD`), and $7.05 \times 10^{-2}$ (`w/o L-BFGS`).

Removing directional Fourier harmonics (`w/o AMF`) more than doubled multiscale error on Benchmark A to $0.5431 \pm 0.0003$ ($t = -36.70, p = 3.29 \times 10^{-6}$) and increased Benchmark B error by 29.1% to $0.00972 \pm 0.00053$ ($p = 1.26 \times 10^{-4}$). As revealed by the midline Fourier spectrum at $t = 1$ in Fig. 3c, without `AMF` the plain MLP correction vanishes at $10\text{ cycles/unit }x$, leaving the $20\pi x$ harmonic frozen at the uncalibrated initial-lifting amplitude $e^{-\kappa_0 t} = e^{-0.5} \approx 0.607\text{ K}$ rather than tracking the true diffusive decay ($0.362\text{ K}$), whereas `FMC-PINN` actively modulates the harmonic amplitude toward the COMSOL FEM reference ($0.455 \pm 0.016\text{ K}$). Removing `Causal-RAD` significantly degraded multiscale accuracy on Benchmark A ($0.2620 \pm 0.0112$, $p = 3.63 \times 10^{-3}$, Holm $p = 0.0145$), whereas on smooth single-mode Benchmark B its effect was modest ($0.00790 \pm 0.00030$, $p = 0.152$). Finally, L-BFGS refinement consistently improved every seed on both benchmarks ($W = 0$) and tightened cross-seed SD on Benchmark B by $5.0\times$ (from $0.00172$ to $0.00034$).

![](../figures/fig3_ablation_mechanisms.png){width=18.0cm}

%% Image Caption Fig. 3. Module ablation, temporal error propagation, and spectral modulation on Benchmark A ($n = 5$ seeds). (a) Paired five-seed $\text{Rel-}L_2(u)$ ablation comparison (mean ± SD with individual seed markers). (b) Slice-normalized instantaneous relative error $\|\hat{u}(\cdot, t) - u^*(\cdot, t)\|_2 / \|u^*(\cdot, t)\|_2$ across normalized time $t/T$ (late-time amplification reflects normalization by the exponentially decaying reference norm $e^{-1.0016 t}$; `Causal-RAD` suppresses late-time error relative to `w/o Causal-RAD` while avoiding `Vanilla-PINN`'s 100% initial collapse). (c) Midline spatial Fourier amplitude spectrum ($y = 0.5, t = 1$) at the $10\text{ cycles/unit }x$ ($20\pi x$) peak comparing COMSOL FEM, `FMC-PINN (Full)`, and `w/o AMF`.

## D. Parametric Multi-Condition Surrogate and Solver Speedup

%% First Paragraph Table III and Fig. 4 evaluate zero-retraining generalization across the four held-out Benchmark B operating conditions $(\alpha_1, \mu_q)$ alongside wall-clock inference speedups relative to MATLAB R2025b. Parametric `FMC-PINN` achieved an overall held-out $\text{Rel-}L_2(u)$ of $0.0131 \pm 0.0008$ (1.31%, spanning 1.02% ± 0.12% on condition 15 to 1.43% ± 0.14% on condition 16) and $\text{PDE RMS} = 0.0209 \pm 0.0011$. By comparison, parametric `Vanilla-PINN` yielded $8.24\times$ higher error ($0.1076 \pm 0.0113$, $t = -19.34, p = 4.21 \times 10^{-5}$), while physics-free `Data-MLP`—despite training directly on 17,712 labeled interior sensor readings across the 12 training conditions—suffered $13.88\times$ higher error ($0.1811 \pm 0.0162$, $t = -23.69, p = 1.88 \times 10^{-5}$) and large physical conservation violations ($\text{PDE RMS} = 0.1718 \pm 0.0329$) in unsampled regions near the chip hotspot and cooling boundaries.

%% Table Caption **TABLE III** :: HELD-OUT PARAMETRIC SURROGATE ACCURACY AND INFERENCE LATENCY VS. MATLAB R2025B CRANK-NICOLSON SOLVER ($n = 5$ SEEDS)

| Solver / Surrogate | Held-Out $\text{Rel-}L_2(u)$ | Held-Out $\text{MAE}(u)$ | $\text{PDE RMS}$ | 1-Query Latency (ms) | 1-Query Speedup | 16-Query Latency (ms) | 16-Query Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MATLAB R2025b ($129^2 \times 201$) | $4.52 \times 10^{-5}$ (disc.) | $3.52 \times 10^{-6}$ | — | 482.14 (CPU) | $1.00\times$ | 5,399.10 (CPU) | $1.00\times$ |
| MATLAB R2025b ($257^2 \times 401$) | Ref. | Ref. | — | 4,165.73 (CPU) | $0.12\times$ | — | — |
| `Data-MLP` (GPU / CPU) | $0.1811 \pm 0.0162$ | $0.0181 \pm 0.0015$ | $0.1718 \pm 0.0329$ | 13.64 / 38.75 | $35.41\times$ / $12.45\times$ | 70.77 / 592.96 | $78.42\times$ / $9.13\times$ |
| `Vanilla-PINN` (GPU / CPU) | $0.1076 \pm 0.0113$ | $0.0096 \pm 0.0008$ | $0.0768 \pm 0.0049$ | 5.83 / 19.65 | $105.85\times$ / $25.18\times$ | 52.89 / 284.28 | $103.74\times$ / $19.13\times$ |
| **`FMC-PINN` (GPU)** | **$0.0131 \pm 0.0008$** | **$0.00124 \pm 0.00010$** | **$0.0209 \pm 0.0011$** | **$23.72 \pm 4.47$** | **$20.97\times \pm 4.26\times$** | **$97.63 \pm 30.05$** | **$58.74\times \pm 14.16\times$** |
| **`FMC-PINN` (CPU)** | **$0.0131 \pm 0.0008$** | **$0.00124 \pm 0.00010$** | **$0.0209 \pm 0.0011$** | **$43.46 \pm 4.02$** | **$11.17\times \pm 1.00\times$** | **$672.41 \pm 28.96$** | **$8.04\times \pm 0.35\times$** |

%% Table Note Neural latencies measure direct $129 \times 129$ terminal-field evaluation at $t = 1$ returned to host CPU memory (including host-to-device input transfer, forward pass, device-to-host copy, and CUDA synchronization; median of 3 timed repeats after 2 warmups per seed). Speedups are referenced to the $129 \times 129 \times 201$ MATLAB R2025b Crank-Nicolson solver (482.14 ms nominal single solve, which must march sequentially across all 200 steps $\Delta t = 0.005$ to reach $t = 1$; 5,399.10 ms serial 16-condition sweep). Training time for parametric `FMC-PINN` is $7.44 \pm 0.56\text{ s}$ (92.0 MiB peak VRAM).

For full $129 \times 129$ terminal-field evaluation including host-device transfers, `FMC-PINN` bypasses sequential time stepping and required $23.72 \pm 4.47\text{ ms}$ per single query on GPU ($20.97\times \pm 4.26\times$ faster than the $129^2 \times 201$ MATLAB solver and $175.6\times$ faster than the $257^2 \times 401$ fine MATLAB solve) and $97.63 \pm 30.05\text{ ms}$ for a batched 16-condition sweep ($58.74\times \pm 14.16\times$ speedup; median $66.00\times$). Even on a 4-thread CPU without GPU acceleration, `FMC-PINN` delivered an $11.17\times$ single-query speedup while maintaining 1.31% accuracy.

![](../figures/fig4_parametric_surrogate.png){width=18.0cm}

%% Image Caption Fig. 4. Parametric multi-condition generalization and computational efficiency on Benchmark B ($n = 5$ seeds). (a) Held-out unseen operating condition ($\alpha_1 = 0.03, \mu_q = 1.0, t = 1$) temperature fields and pointwise absolute error maps comparing MATLAB R2025b reference, `FMC-PINN`, and `Data-MLP`. (b) Accuracy versus nominal single-query latency across MATLAB R2025b grid levels ($65^2$, $129^2$, and $257^2$ reference at 4,166 ms) and neural surrogates evaluated on GPU and CPU.

## E. Spatially Varying and Scalar Thermal Diffusivity Inversion

%% First Paragraph Table IV and Figs. 5 and 6 summarize joint temperature-diffusivity reconstruction on Benchmark B. With $N_s = 36$ interior thermocouples ($6 \times 6$ array), `FMC-PINN-Inv` reconstructed the full spatiotemporal temperature field within $\text{Rel-}L_2(u)$ = 1.60% ± 0.18% at 0%–2% noise and 1.79% ± 0.18% at 5% noise, outperforming `Vanilla-PINN-Inv` (6.42%–6.50%) by more than $3.6\times$ across all noise levels ($p \le 5.82 \times 10^{-6}$, Holm $p = 1.81 \times 10^{-5}$). Simultaneously, continuous non-parametric diffusivity error $\text{Rel-}L_2(\alpha)$ decreased from 20.28% ± 3.57% (`Vanilla-PINN-Inv`) to 11.16% ± 2.16% (`FMC-PINN-Inv`, median 10.06%, $\text{MAE}(\alpha) = 0.00555$) at 2% noise ($t = -4.83, p = 8.43 \times 10^{-3}$, Holm $p = 0.0169$) and remained stable at 11.50% ± 2.13% under 5% noise ($t = -4.19, p = 0.0138$, Holm $p = 0.0169, W = 0$). Decomposing $\text{Rel-}L_2(\alpha)$ by region shows lower error in the sensor-covered interior (11.12% ± 2.15% at 2% noise) than along the unsensed boundary $\partial\Omega$ (12.94% ± 3.30%), whereas `Vanilla-PINN-Inv` exhibited 28.20% ± 7.93% boundary diffusivity error due to soft-BC temperature distortion.

%% Table Caption **TABLE IV** :: CONTINUOUS AND SCALAR THERMAL DIFFUSIVITY INVERSION ACROSS MEASUREMENT NOISE AND SENSOR SPARSITY ($n = 5$ SEEDS)

| Setting ($N_s$, $\sigma_{\text{noise}}$) | Method | Temp. $\text{Rel-}L_2(u)$ | Diffusivity $\text{Rel-}L_2(\alpha)$ | Median $\text{Rel-}L_2(\alpha)$ | Interior $\text{Rel-}L_2(\alpha)$ | Boundary $\text{Rel-}L_2(\alpha)$ | Clean Sensor RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $N_s = 36$, 0% | `Vanilla-PINN-Inv` | $0.0642 \pm 0.0026$ | $0.1938 \pm 0.0229$ | 0.2030 | $0.1920 \pm 0.0217$ | $0.2687 \pm 0.0749$ | 0.00811 |
| $N_s = 36$, 0% | **`FMC-PINN-Inv`** | **$0.0160 \pm 0.0018$** | **$0.1153 \pm 0.0217$** | **0.1038** | **$0.1147 \pm 0.0218$** | **$0.1442 \pm 0.0240$** | **0.00243** |
| $N_s = 36$, 1% | `Vanilla-PINN-Inv` | $0.0643 \pm 0.0028$ | $0.1975 \pm 0.0241$ | 0.2016 | $0.1958 \pm 0.0232$ | $0.2710 \pm 0.0717$ | 0.00812 |
| $N_s = 36$, 1% | **`FMC-PINN-Inv`** | **$0.0159 \pm 0.0018$** | **$0.1121 \pm 0.0212$** | **0.1026** | **$0.1116 \pm 0.0212$** | **$0.1340 \pm 0.0278$** | **0.00241** |
| $N_s = 36$, 2% | `Vanilla-PINN-Inv` | $0.0645 \pm 0.0030$ | $0.2028 \pm 0.0357$ | 0.2007 | $0.2009 \pm 0.0349$ | $0.2820 \pm 0.0793$ | 0.00814 |
| $N_s = 36$, 2% | **`FMC-PINN-Inv`** | **$0.0160 \pm 0.0018$** | **$0.1116 \pm 0.0216$** | **0.1006** | **$0.1112 \pm 0.0215$** | **$0.1294 \pm 0.0330$** | **0.00242** |
| $N_s = 36$, 5% | `Vanilla-PINN-Inv` | $0.0650 \pm 0.0033$ | $0.2003 \pm 0.0409$ | 0.1987 | $0.1984 \pm 0.0405$ | $0.2803 \pm 0.0763$ | 0.00821 |
| $N_s = 36$, 5% | **`FMC-PINN-Inv`** | **$0.0179 \pm 0.0018$** | **$0.1150 \pm 0.0213$** | **0.1041** | **$0.1147 \pm 0.0213$** | **$0.1310 \pm 0.0335$** | **0.00272** |
| $N_s = 9$, 2% | **`FMC-PINN-Inv`** | $0.0276 \pm 0.0010$ | $0.1749 \pm 0.0264$ | 0.1641 | $0.1755 \pm 0.0261$ | $0.1413 \pm 0.0497$ | 0.00176 |
| $N_s = 16$, 2% | **`FMC-PINN-Inv`** | $0.0175 \pm 0.0021$ | $0.1106 \pm 0.0328$ | 0.0966 | $0.1098 \pm 0.0325$ | $0.1451 \pm 0.0528$ | 0.00241 |
| $N_s = 64$, 2% | **`FMC-PINN-Inv`** | $0.0181 \pm 0.0033$ | $0.1469 \pm 0.0638$ | 0.1034 | $0.1461 \pm 0.0633$ | $0.1836 \pm 0.0832$ | 0.00269 |
| $N_s = 36$, 2% | **Scalar `FMC-PINN-Inv`** | **$0.0133 \pm 0.0005$** | **$0.1019 \pm 0.0040$** | **0.1031** | **$0.1011 \pm 0.0039$** | **$0.1368 \pm 0.0086$** | **0.00202** |

%% Table Note All entries report mean ± SD (plus median for $\text{Rel-}L_2(\alpha)$) across $n = 5$ seeds (164 AdamW updates + 12 L-BFGS steps, training time 6.29–6.87 s, peak VRAM 92.0 MiB). Clean Sensor RMSE measures root-mean-square temperature error against noise-free ground truth at the sensor coordinates, confirming absence of noise overfitting ($\approx 0.0024$ vs. 2%–5% observation noise RMSE of 0.0040–0.0082).

Across the sensor-sparsity sweep at $\sigma_{\text{noise}}$ = 2% (Fig. 6b), increasing sensor count from $N_s = 9$ ($3 \times 3$) to $N_s = 16$ ($4 \times 4$) and $N_s = 36$ ($6 \times 6$) reduced median $\text{Rel-}L_2(\alpha)$ from 16.41% to 9.66% and 10.06% ($p = 8.43 \times 10^{-3}$ vs. `Vanilla-PINN-Inv` at $N_s = 36$). At $N_s = 64$ ($8 \times 8$), median $\text{Rel-}L_2(\alpha)$ remained 10.34% (9.50%–10.34% across three seeds), whereas two of five seeds settled in shallower local minima (20.82% and 22.45%, yielding IQR = 10.49% and mean 14.69% ± 6.38%) because drawing a fixed sensor mini-batch of 512 samples out of $64 \times 41 = 2,624$ total observations diluted per-sensor temporal coverage during the fixed 164-step horizon.

![](../figures/fig5_inverse_field.png){width=18.0cm}

%% Image Caption Fig. 5. Non-parametric reconstruction of spatially varying thermal diffusivity $\alpha(x,y)$ on Benchmark B ($N_s = 36$ thermocouples, $n = 5$ seeds). (a) Ground-truth heterogeneous diffusivity $\alpha^*(x,y)$ with $6 \times 6$ thermocouple locations and cross-inclusion transect ($y = 0.648$, white dashed line). (b) Five-seed mean reconstructed diffusivity fields at $\sigma_{\text{noise}}$ = 2% comparing `FMC-PINN-Inv` and `Vanilla-PINN-Inv`. (c) Pointwise relative error $|\hat{\alpha} - \alpha^*| / \alpha^*$ maps at 2% and 5% noise. (d) Cross-inclusion diffusivity profile along $y = 0.648$ at 2% noise (mean ± SD bands across five seeds).

In parametric scalar inversion (bottom row of Table IV and Fig. 6c), `FMC-PINN-Inv` achieved tight cross-seed repeatability across 0%–5% noise ($\text{Rel-}L_2(u)$ = 1.30%–1.47%, $\text{Rel-}L_2(\alpha)$ = 10.18%–10.21%). Notably, at 2% noise, the inferred scalar estimates settled consistently at $\hat{\alpha}_0 = 0.0574 \pm 0.0004$ (+14.7% above $\alpha_0^* = 0.05$) and $\hat{\alpha}_1 = 0.0267 \pm 0.0002$ (−46.7% below $\alpha_1^* = 0.05$), while recovering peak diffusivity $\hat{\alpha}_{\max} = 0.0963 \pm 0.0004$ (true $0.1112$). Because the central Gaussian heat source at $(0.5, 0.5)$ partially overlaps the broad off-center Gaussian inclusion ($\sigma_c = 0.16$) at $(0.35, 0.65)$, an upward shift in background diffusivity $\alpha_0$ partially offsets a downward shift in inclusion amplitude $\alpha_1$ with minimal change in interior temperature (1.33% field error), a bias pattern consistent with compensatory coupling between the two scalar parameters under single-source excitation.

![](../figures/fig6_inverse_robustness.png){width=18.0cm}

%% Image Caption Fig. 6. Inverse sensitivity to measurement noise, sensor sparsity, and scalar parameter collinearity ($n = 5$ seeds). (a) Continuous diffusivity $\text{Rel-}L_2(\alpha)$ across $\sigma_{\text{noise}}$ ∈ {0%, 1%, 2%, 5%} at $N_s = 36$ (mean ± SD and per-seed markers). (b) Joint diffusivity (circles) and temperature (triangles) relative $L_2$ errors across $N_s$ ∈ {9, 16, 36, 64} at $\sigma_{\text{noise}}$ = 2%. (c) Scalar diffusivity estimates $(\hat{\alpha}_0, \hat{\alpha}_1)$ relative to ground-truth targets ($0.05$, dotted line) and resulting field $\text{Rel-}L_2(\alpha)$ across noise levels.

# V. DISCUSSION

%% First Paragraph Taken together, the five-seed forward, ablation, parametric, and inverse benchmarks demonstrate that coupling exact distance-function lifting with directional multiscale Fourier embeddings and causal Sobol sampling resolves the primary failure modes of standard PINNs in transient heat conduction while keeping computational overhead below 10 s and 95 MiB VRAM. Crucially, the Benchmark A results clarify why isolated PINN enhancements often underperform in standardized evaluations [@Hao2024PINNacle]: when initial and Dirichlet conditions are enforced softly (`Vanilla-PINN`, `RFF-PINN`, `Causal-PINN`), the network can minimize interior parabolic residuals by collapsing toward $u \approx 0$ before sinusoidal or causal mechanisms propagate initial high-frequency energy. Conversely, enforcing `Hard-BC/IC` without `AMF` (`w/o AMF`, $\text{Rel-}L_2$ = 54.31%) anchors $t = 0$ exactly but leaves the plain MLP unable to modulate high-wavenumber $20\pi x$ interior harmonics away from the initial lifting envelope, proving that `Hard-BC/IC` and `AMF` act multiplicatively rather than additively.

In relation to prior physics-informed thermal surrogates in electronic packaging and industrial control [@Cai2021HeatPINN; @Coenen2026IEEE1; @Jiang2026IEEE2; @Chen2026IEEE7], parametric `FMC-PINN` bridges the gap between mesh-based accuracy and operator-level latency. Purely data-driven regression (`Data-MLP`) achieved slightly lower raw GPU latency (13.64 ms vs. 23.72 ms) because it omits `AMF` harmonics and lifting arithmetic, yet its 18.11% error and $0.1718$ PDE residual render it unsuitable outside sensor locations. Relative to the verified MATLAB R2025b Crank-Nicolson solver, `FMC-PINN` provides a $20.97\times$ single-query GPU speedup and a $58.74\times$ 16-query batched speedup, making it particularly effective for batched thermal design sweeps, digital-twin state estimation, and ensemble uncertainty propagation where dozens of operating points are queried simultaneously.

Three concrete claim boundaries govern the practical deployment of this framework. First, in continuous diffusivity inversion, `FMC-PINN-Inv` reduces $\text{Rel-}L_2(\alpha)$ to ≈ 10% median (11.16% mean) under 1%–5% noise without overfitting noisy thermocouples (Clean Sensor RMSE $\approx 0.0024$), but does not reach sub-2% conductivity error under a single central heat source and short 164-step budget. Boundary diffusivity error (12.94%–14.42%) exceeds interior error because $\nabla u$ is nearly normal to $\partial\Omega$ and no boundary heat-flux sensors are present, while scalar $(\alpha_0, \alpha_1)$ estimates exhibit opposite-sign compensation around the $0.05$ target; incorporating multi-location sequential heat-source actuation or boundary flux measurements provides a direct discriminating test to separate background and inclusion conductivities. Second, at denser sensor arrays ($N_s = 64$), fixed observation mini-batches (512 samples) increased seed variance (IQR = 10.49%), indicating that sensor batch size or optimization horizon should scale proportionally with $N_s N_\tau$. Third, our analytical distance factor $\phi(x,y) = 16x(1-x)y(1-y)$ assumes rectangular boundaries; extending `FMC-PINN` to perforated or irregular chip geometries requires R-function or neural distance-field lifting [@Sukumar2022HardBC].

# VI. CONCLUSION

%% First Paragraph This study introduced `FMC-PINN` and `FMC-PINN-Inv` for fast forward surrogate modeling and sparse-sensor diffusivity identification in 2D transient multiscale and heterogeneous heat conduction. By unifying axis-aligned anisotropic multiscale Fourier embeddings (`AMF`), parameter-independent exact initial and boundary lifting (`Hard-BC/IC`), and stratified Sobol causal-adaptive optimization (`Causal-RAD`) with L-BFGS polishing, `FMC-PINN` reduced relative $L_2$ error by $4.12\times$ on the public `PINNacle` multiscale heat benchmark, achieved 0.75% nominal and 1.31% unseen-parameter error on a MATLAB R2025b verified composite spreader benchmark, and delivered $20.97\times$ single-query and $58.74\times$ batched GPU speedups within a 92 MiB memory footprint. Under 0%–5% Gaussian measurement noise, `FMC-PINN-Inv` reconstructed transient temperature fields within 1.59%–1.79% error and continuous diffusivity distributions with ≈ 10% median error from as few as 16–36 interior sensors while revealing fundamental single-source identifiability trade-offs. Future work should integrate R-function distance fields for complex 3D package geometries and multi-excitation optimal sensor placement to eliminate background-inclusion conductivity collinearity.

# ACKNOWLEDGMENT {.unlisted}

%% First Paragraph The author thanks the developers of the open-source `PINNacle` benchmark suite for providing public COMSOL Multiphysics reference datasets used in Benchmark A. In accordance with IEEE publication policies on AI-generated content, the author discloses that the three-dimensional conceptual heat-spreader base illustration in Fig. 1(a) was generated using Codex CLI's native OpenAI image generation model and subsequently annotated with vector technical callouts in Python; all simulation fields, experimental metrics, and quantitative plots in Figs. 1(b)–6 are derived strictly from verified numerical computations.

%% References Title REFERENCES
