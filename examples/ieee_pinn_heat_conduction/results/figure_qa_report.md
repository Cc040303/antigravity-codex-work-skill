# Phase 2 figure QA report

2026-11-28 · IEEE Transactions double-column layout · Matplotlib Python backend

## Phase 1 data verification

All six per-seed CSVs, all six summary CSVs and the statistical JSON were complete. The read-only verification used the existing [aggregation routines](../src/evaluate_stats.py) to rebuild each table in memory, matched the CSVs with round-trip float parsing, and reproduced all 112 paired comparisons, their exact two-sided signed-rank tests and their Holm adjustments. The run manifest code and reference hashes matched the inputs on disk. All 280 cache entries were readable and all numeric entries were finite. Every stored per-seed history, prediction and sensor array in the plotting catalog matched its original run archive exactly. All reference fields and plotting axes also matched the COMSOL and MATLAB data archives under the Phase 1 sampling rules. The saved aggregates passed these checks without regeneration.

| Experiment | Design | Per-seed rows | Summary rows |
|---|---|---:|---:|
| Multiscale | 5 methods × 5 seeds | 25 | 5 |
| Ablation | 2 benchmarks × 5 variants × 5 seeds | 50 | 10 |
| Parametric | 3 surrogates × 5 seeds, each evaluated on 4 held-out conditions | 15 | 3 |
| Continuous inverse, noise sweep | 2 methods × 4 noise levels × 5 seeds, 36 sensors | 40 | 8 |
| Continuous inverse, sensor sweep | 2 methods × 4 sensor counts × 5 seeds, 2% noise | 40 | 8 |
| Scalar inverse | 1 method × 4 noise levels × 5 seeds, 36 sensors | 20 | 4 |

The **190** table rows represent **175 distinct runs** with seeds 42, 1024, 2025, 3407 and 7777. Benchmark A's FMC-PINN comparison is shared with the full ablation. The 36-sensor, 2% noise case is shared across the two continuous inverse sweeps. Scalar inversion was run for the four noise settings at 36 sensors. The approved design consists of these one-factor sweeps. It has no full noise-by-sensor factorial. The three MATLAB grid-check measurements come from a single R2025b nominal-case run and have no random-seed replication. [Statistical summary](statistical_summary.json) · [Phase 1 run manifest](phase1_runs/manifest.json) · [MATLAB timing and grid check](../data/matlab_timing_and_grid_check.json)

## Rendered preflight

All six final PDFs measure **515.52 pt (7.16 in)** in width. Every PNG is **4,296 px** wide with **600 DPI** metadata. PDF labels are selectable and embedded, and the SVGs retain editable text and vector paths. Field maps and the Fig. 1a concept illustration are embedded raster layers. SVG structure was checked directly. Illustrator import and final manuscript placement were outside this preflight.

| Figure | PNG size (px) | Panel alignment at 1.5 pt | PDF minimum glyph | PDF collision audit | PNG visual check |
|---|---:|---|---:|---|---|
| [1 Framework](../figures/fig1_framework.pdf) | 4296 × 2448 | PASS, a/b (0 pt top-edge offset) | 6 pt, PASS | PASS, 0 fails, 0 warnings | PASS |
| [2 Multiscale benchmark](../figures/fig2_multiscale_benchmark.pdf) | 4296 × 2688 | PASS, b/c | 6 pt, PASS | PASS, 0 fails, 0 warnings | PASS |
| [3 Ablation mechanisms](../figures/fig3_ablation_mechanisms.pdf) | 4296 × 1667 | PASS, a/b/c | 6 pt, PASS | PASS, 0 fails, 0 warnings | PASS |
| [4 Parametric surrogate](../figures/fig4_parametric_surrogate.pdf) | 4296 × 2220 | PASS, a/b | 6 pt, PASS | PASS, 0 fails, 0 warnings | PASS |
| [5 Inverse field](../figures/fig5_inverse_field.pdf) | 4296 × 2796 | PASS, a/b and c/d | 6 pt, PASS | PASS, 0 fails, 0 warnings | PASS |
| [6 Inverse robustness](../figures/fig6_inverse_robustness.pdf) | 4296 × 1955 | PASS, a/b/c | 6 pt, PASS | PASS, 0 fails, 0 warnings | PASS |

The render-time alignment gate enforced the tolerance on the labeled panel frames or axes. Insets and color bars belong to their parent panels. The final PNGs were inspected individually for within-panel map alignment, readable labels, legend clearance, data clipping and shared-scale consistency. Strict collision audits found no visible text overlaps, text crossed by strokes, or clipped text. Contained text inside the Fig. 1 process boxes is intentional. Each figure has an alignment JSON and a collision JSON beside its exports.

The revised Fig. 1 measures **7.16 × 4.08 in**. Panel a retains the artwork and callouts at their original scale. Visual inspection of panel b confirmed clearance around the dashed branch frames, optional pathways, RAD loop and vector icons. The exported SVG contains editable text, dashed vector paths and one embedded image for panel a. Its text measures 6–8.6 pt using the physical scale of its viewBox. [Alignment audit](../figures/fig1_framework.alignment.json) · [Collision audit](../figures/fig1_framework.collision-audit.json)

The static source validator reported **17 passes, 4 warnings and 0 failures** after the Fig. 1b revision. Two warnings concern the PNG-only raster export and the shared width constant. The others concern mathtext subscripts and the rotated RAD label. The PDF glyph audit measured a 6 pt minimum, and the rendered collision audit and visual review confirmed spacing around the rotated label. [Project figure contracts](../docs/figure_contracts.md) · [IEEE Author Center formats and dimensions](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/)

## Panel audit and data lineage

For all five-seed means and intervals, SD is the sample SD. The displayed error maps are the error **of the seed-mean prediction**, with individual predictions and pointwise errors retained in the CSVs. Coordinates and physical snapshots are selected from saved grid nodes. No observations or seeds were dropped within the displayed conditions. The source CSVs use original physical scales and fractional relative errors.

| Panel | Evidence and display | Source | Visual |
|---|---|---|---|
| 1a | AI concept with a blank central chip, perimeter heat-sink rails, heterogeneous region and a visually verified 6 × 6 probe array. Text and leaders are vector overlays. | [PNG](../figures/fig1_ai_spreader_concept.png), [provenance](../figures/fig1_ai_provenance.json) | PASS |
| 1b | Temperature and diffusivity branches checked against the implementation. AMF concatenates axis-wise sine/cosine features and normalized coordinates, with operating parameters in the parametric model only. Temperature uses four width-152 Tanh layers and hard lifting. The continuous diffusivity network uses three width-32 Tanh layers and a Softplus floor. Training uses stratified Sobol, causal weighting, residual-adaptive sampling, squared sensor mismatch and field-gradient regularization in the inverse branch, then L-BFGS with fixed samples and weights. | [Models](../src/models.py), [training loop](../src/train_forward.py) | PASS |
| 2a | First post-initial archived snapshot at $t=1$. Five-seed prediction means and their absolute errors share temperature and error scales, respectively. The signed temperature is centered at zero. | [Maps](../figures/source_data/fig2a_maps.csv), [PINNacle source](https://github.com/i207M/PINNacle) | PASS |
| 2b | COMSOL and all five method means at $y=0.5$, $t=1$. Profiles use all 129 saved $x$ nodes. | [Midline](../figures/source_data/fig2b_midline.csv) | PASS |
| 2c | Five-seed mean ± SD for the recorded training objective at each of 168 evaluations per method, with the AdamW to L-BFGS transition marked. Log lower bands are bounded by the displayed positive axis floor. The methods have different objective terms and weights. | [Objective history](../figures/source_data/fig2c_training_objective.csv), [final relative errors](../figures/source_data/fig2_final_relative_errors.csv) | PASS |
| 3a | Benchmark A ablation, mean ± SD and all five points per variant. Full denotes FMC-PINN (Full). The abbreviated axis labels map to the canonical names in the CSV. | [Ablation](../figures/source_data/fig3a_ablation.csv) | PASS |
| 3b | Each of six saved times uses the instantaneous reference norm in the denominator. Curves show mean ± SD for the full method, w/o Causal-RAD and Vanilla-PINN. | [Temporal error](../figures/source_data/fig3b_temporal_error.csv) | PASS |
| 3c | One-sided linear-amplitude FFT at $y=0.5$, $t=1$. The uniform grid is treated as $[0,1)$ to avoid repeating the periodic endpoint. Interior frequency magnitudes use $2/N$ and DC/Nyquist use $1/N$. Neural spectra show five-seed mean ± SD. | [Midline spectra](../figures/source_data/fig3c_midline_spectra.csv) | PASS |
| 4a | First archived held-out condition, $(\alpha_1,\mu_q)=(0.03,1)$, at $t=1$. Temperature and error maps use pairwise shared scales. | [Held-out fields](../figures/source_data/fig4a_heldout_fields.csv) | PASS |
| 4b | Six surrogate device points use paired five-seed means and horizontal and vertical SD. Accuracy pools the four held-out trajectories. Surrogate timings return one nominal terminal grid to host memory. MATLAB grid-check timing includes the nominal trajectory solve and storage. The coarser-grid errors use common nodes relative to the 257 grid. | [Surrogate latency and accuracy](../figures/source_data/fig4b_latency_accuracy_seeds.csv), [MATLAB grids](../figures/source_data/fig4b_matlab_grids.csv) | PASS |
| 5a | Reference diffusivity, all 36 archived sensor locations, and the dashed cross-section used in 5d. | [Field maps](../figures/source_data/fig5abc_field_maps.csv), [sensor coordinates](../figures/source_data/fig5a_thermocouples.csv) | PASS |
| 5b | Five-seed mean estimates at 2% noise, with one diffusivity scale shared with the reference. | [Field maps](../figures/source_data/fig5abc_field_maps.csv) | PASS |
| 5c | Both methods at 2% and 5% noise under one relative-error scale, using absolute mean-prediction deviation divided by the reference. | [Field maps](../figures/source_data/fig5abc_field_maps.csv) | PASS |
| 5d | Nearest archived cross-inclusion slice to $y=0.65$, at $y=0.6484375$. Ribbon is five-seed mean ± SD at 2% noise. | [Inclusion profile](../figures/source_data/fig5d_inclusion_profile.csv) | PASS |
| 6a | Field diffusivity error across four discrete noise levels at 36 sensors. Mean ± SD and all seeds are shown. Horizontal seed offsets are for legibility. | [Noise sweep](../figures/source_data/fig6a_field_noise.csv) | PASS |
| 6b | Both methods and both field errors at each of four sensor counts at 2% noise. Mean ± SD and all seeds are shown. Horizontal offsets distinguish method and metric. | [Sensor sweep](../figures/source_data/fig6b_sensor_count.csv) | PASS |
| 6c | Final coefficient and field error means ± SD by noise level. Both coefficient targets are recovered from the saved estimates and signed errors. | [Scalar endpoints](../figures/source_data/fig6c_scalar_inversion.csv) | PASS |

## Interpretation limits for the manuscript

- **Fig. 2c** uses the observed training objectives. Phase 1 saved only the final evaluation-set relative errors and no intermediate model checkpoints or evaluation-set predictions. A relative-error convergence curve cannot be recovered from these archives.
- **Fig. 3b–c** show late-time relative-error growth as the COMSOL temperature norm decays. At the dominant 10 cycles per unit $x$, the COMSOL amplitude is 0.362 K, the full model gives 0.455 ± 0.016 K and w/o AMF gives 0.607 K to three decimals. The result supports reduced amplitude bias with AMF in this slice. Both learned variants retain the dominant mode.
- **Fig. 4b** is an accuracy–latency comparison under the preserved workloads. They differ in error scope and in the numerical output returned, so the plot omits a common Pareto frontier. The 257 × 257 MATLAB grid is identified by its measured runtime and zero self-error in an annotation because zero lies outside the log scale. The Phase 1 nominal comparisons give **20.97× GPU** and **11.17× CPU** speedups against the 129-grid solver. [Phase 1 results](codex_phase1_report.md)
- **Fig. 5 and Fig. 6a–b** support about **11.16% ± 2.16%** continuous diffusivity error at 36 sensors and 2% noise for FMC-PINN-Inv. At 64 sensors, seeds 42 and 2025 returned about 20.82% and 22.45% diffusivity error, respectively. The other three seeds returned about 9.50%–10.34%. The observed variance involves two higher-error seeds. The archived noise and sensor sweeps do not support a sub-3% continuous diffusivity claim.
- **Fig. 6c** reports endpoints across noise levels because Phase 1 did not save coefficient trajectories. The four noise conditions exhibit opposite biases about the common target of 0.05, with mean total field errors around 10.2%. The bias pattern is consistent with compensation between estimates. It does not establish collinearity or identifiability by itself.
- **Fig. 1a** is a synthetic concept illustration of the simulated setup. The supplied artwork is 1536 × 1024 pixels. It is embedded in the editable composite, whose PNG export is 600 DPI. The exact native model version was unavailable in the generation response. Generic IEEE Author Center guidance calls for acknowledging the AI system, figure portion and extent of generation. The project names a generic Transactions layout. Journal-specific eligibility has not been established. [Image provenance](../figures/fig1_ai_provenance.json) · [IEEE AI disclosure policy](https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/)

## Reproduction

From the repository root, use the [plotting script](../src/plot_figures.py) and existing Phase 1 outputs. With no figure numbers it renders all six. The alignment helper is loaded from the installed Nature Figure scripts directory, overridable with the `NATURE_FIGURE_SCRIPTS` environment variable.

```powershell
python src/plot_figures.py
```

