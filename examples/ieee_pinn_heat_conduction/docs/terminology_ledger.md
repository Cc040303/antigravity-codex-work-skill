# Terminology Ledger & Notation Contract

Locked canonical forms to be used identically across code, figures, tables, captions, and IEEE Transactions manuscript sections.

## 1. Method & Baseline Names
- **Proposed Forward Framework**: `FMC-PINN` (Fourier-Modulated Causal Physics-Informed Neural Network)
- **Proposed Inverse Framework**: `FMC-PINN-Inv` (Dual-Network Fourier-Modulated Causal PINN for Diffusivity Inversion)
- **Baselines**:
  1. `Vanilla-PINN`: Standard MLP PINN with uniform collocation weighting and soft boundary penalty.
  2. `RFF-PINN`: Random single-scale isotropic Fourier feature PINN with soft boundary penalty.
  3. `Causal-PINN`: Temporal causality-weighted PINN without anisotropic multiscale Fourier modulation or hard boundary ansatz.
  4. `SA-PINN`: Self-adaptive point-weighted PINN baseline.
  5. `Data-MLP`: Purely data-driven coordinate MLP surrogate trained on sparse interior sensors without PDE residual regularization.
- **Ablation Variants**:
  - `FMC-PINN (Full)`
  - `w/o AMF` (without Anisotropic Multiscale Fourier-Modulated embedding)
  - `w/o Hard-BC/IC` (replaces exact distance ansatz with soft penalty loss)
  - `w/o Causal-RAD` (replaces causal temporal + residual-adaptive weighting with uniform PDE loss)
  - `w/o L-BFGS` (AdamW optimization only, omitting quasi-Newton refinement)

## 2. Mathematical Notation
- Spatial domain: $\Omega = (0,1)^2 \subset \mathbb{R}^2$, boundary $\partial\Omega$, spatial coordinates $\mathbf{x} = (x, y)^\top$
- Temporal interval: $[0, T]$, time variable $t$
- Parametric operating vector: $\boldsymbol{\mu} = (\alpha_1, \mu_q)^\top$
- Temperature state field: $u(\mathbf{x}, t)$ (ground truth $u^*$, neural prediction $\hat{u}_\theta$)
- Spatially varying thermal diffusivity: $\alpha(\mathbf{x})$ (ground truth $\alpha^*$, reconstructed $\hat{\alpha}_\xi$)
- Volumetric heat source: $q(\mathbf{x}, t)$
- Distance / lifting functions: $g_0(\mathbf{x}, t)$ (initial/boundary lifting), $\phi_{\partial\Omega}(\mathbf{x}) = 16x(1-x)y(1-y)$, $\psi_t(t) = 1 - \exp(-\eta t)$
- Causal temporal slice weights: $w_k = \exp\!\big(-\epsilon \sum_{j=1}^{k-1} \mathcal{L}_{\text{PDE}}^{(j)}\big)$, causality parameter $\epsilon > 0$
- Relative $L_2$ error: $\text{Rel-}L_2(u) = \frac{\|\hat{u} - u^*\|_2}{\|u^*\|_2}$
- Relative diffusivity error: $\text{Rel-}L_2(\alpha) = \frac{\|\hat{\alpha} - \alpha^*\|_2}{\|\alpha^*\|_2}$
- Sensor count & noise level: $N_s$ sensors, Gaussian relative noise level $\sigma_{\text{noise}} \in \{0\%, 1\%, 2\%, 5\%\}$
- Replication unit: $n = 5$ independent random seeds (`{42, 1024, 2025, 3407, 7777}`)
