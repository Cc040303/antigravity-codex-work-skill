The boundary sampler systematically omits half of each edge from the soft-constraint comparisons, and the reported speedups compare different outputs. The patch also has confirmed resume and clean-checkout failures that prevent reproducing the committed results as delivered.

Full review comments:

- [P1] Sample the full length of every Dirichlet boundary — src\train_forward.py:163-169
  `sample_boundaries()` assigns edges using the row index modulo four, which is correlated with the Sobol coordinates. With the archived batch size of 512, I verified that every edge receives points on only one half of its length for all five seeds, even across refreshes. This leaves half of each edge out of the soft boundary loss while the hard-constraint model enforces it everywhere, biasing the baseline and Hard-BC/IC ablation comparisons. Draw points independently for each edge and regenerate the affected runs ([boundary conditions](docs/research_plan.md#L31-L33)).

- [P2] Benchmark MATLAB and the surrogate on the same output — src\train_parametric.py:19-25
  The reported single- and 16-query speedups divide MATLAB's full-trajectory solve-and-storage time by the surrogate's final-snapshot time. MATLAB must still advance every time step, but it need not allocate and write all 201 snapshots to answer a terminal-field query. Time both implementations returning the same `129 × 129` terminal field, or time both returning the full trajectory, before reporting the per-query speedup ([benchmark protocol](docs/research_plan.md#L42)).

- [P2] Exclude plotting code from the training resume fingerprint — src\train_forward.py:127-130
  The source glob includes `plot_figures.py`, so adding or editing a plotting script invalidates otherwise reusable training runs. I verified that `configure()` rejects the existing archive even when given its exact saved budget; the six training-source hashes still match. Fingerprint only files that affect the run artifacts so figure edits do not force a retrain.

- [P2] Validate reference hashes before publishing results — src\evaluate_stats.py:179-186
  `evaluate_stats.py` loads saved metrics and predictions but builds error maps against whichever references are currently in `data/`. If a same-shaped reference is replaced after training, the CSVs still report errors against the old reference while the new cache shows errors against the replacement. Verify the training archive's recorded reference hashes before writing any tables or plot arrays.

- [P2] Keep A-only outputs separate from the complete suite — src\evaluate_stats.py:269-274
  Running `--part-a-only` after a completed suite overwrites the shared statistics JSON and plot cache with A-only data but leaves the B CSVs intact. The default figure command can then read the remaining B tables but cannot render Figure 4 because its reference arrays are gone. Write partial outputs to a separate directory or refuse to replace a complete archive with a partial one.

- [P2] Create the MATLAB output directory before solving — matlab\generate_benchmark_B.m:3-4
  HEAD contains no tracked files under `data/`, so that directory does not exist in a clean checkout. The generator completes the grid checks and all 16 condition solves before `save` fails on the missing directory. Create `output` at startup so Benchmark B can be generated without relying on local setup.

- [P2] Ship the image input required to render Figure 1 — src\plot_figures.py:610-611
  `framework()` requires `fig1_ai_spreader_concept.png`, but the image is untracked and no committed step retrieves it. Even after rebuilding the Phase 1 cache, the documented all-figures command stops at Figure 1 in a clean checkout. Track the approved image or provide a pinned way to retrieve it ([Figure 1 asset requirement](docs/figure_contracts.md#L22-L23)).

- [P2] Provide the training configuration used for the committed results — src\train_forward.py:37-40
  The default budget runs 220 forward AdamW steps, 280 inverse steps, and 14 L-BFGS evaluations with batch size 256. The committed tables use 156, 164, and 12 with batch size 512, and the manifest that records those settings is ignored. A fresh run therefore does not reproduce the committed experiment even with the same seeds and inputs. Track a paper-results configuration or document the exact invocation ([reproducibility scope](docs/research_plan.md#L7)).