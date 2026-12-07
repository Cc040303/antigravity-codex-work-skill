---
name: antigravity-codex-work-skill
description: >-
  Orchestrates a CPU–GPU dual-agent research and engineering workflow between
  Antigravity (CPU: planning, literature verification, academic writing, and
  Word/PDF layout compilation) and Codex CLI (GPU: dataset processing, CUDA
  model training, MATLAB/OriginPro/desktop software automation, AI schematic
  generation, publication plotting, and independent code review). Use when the
  user wants Antigravity and Codex CLI to collaborate in a shared workspace on
  scientific computing, machine learning experiments, Nature/IEEE journal
  manuscripts, Origin/MATLAB plotting, or two-column IEEE Transactions Word
  (.docx) deliverables.
---

# Antigravity + Codex CLI Collaborative Workflow (`antigravity-codex-work-skill`)

This skill establishes a reliable, account-safe **CPU–GPU dual-agent division of labor** between **Antigravity (CPU)** and **Codex CLI (GPU)** inside a shared project workspace, with optional orchestration of installed `nature-*` scientific skills and publication-grade **IEEE Transactions two-column Word (`.docx`)** compilation.

---

## 1. Priority Hierarchy & Role Division

1. **Instruction Precedence (Strict Rule)**:
   - **Explicit user instructions ALWAYS override downstream skill defaults** (for example, IEEE Transactions two-column `.docx` formatting or rich multi-color dashed architectural diagrams override `nature-writing` / `nature-figure` single-column or muted-palette defaults).
2. **Antigravity = CPU (Planner, Verifier, Author, Typesetter)**:
   - Initializes the shared Git workspace, directory layout (`data/`, `src/`, `matlab/`, `origin/`, `results/`, `figures/`, `manuscript/`, `docs/`), terminology ledger, and figure contracts.
   - Writes self-contained markdown task briefs (`docs/codex_*.md`) and dispatches Codex CLI in low-frequency, serial batches.
   - Performs multi-source citation retrieval and metadata cross-verification (`published-print` DOI volume/year/pages).
   - Drafts, polishes, and statistically aligns the manuscript (`manuscript/manuscript.md`), compiles the target `.docx`/`.pdf` layout, and visually inspects every rendered page.
3. **Codex CLI = GPU (Compute, External Software Bridge, Plotter, Code Reviewer)**:
   - Executes data preprocessing, PyTorch/CUDA multi-seed training, and paired statistical aggregation (`evaluate_stats.py`).
   - Connects to host scientific/creative applications (`MATLAB`, `OriginPro`, Illustrator-editable `SVG`/`PDF`, and Codex's native image generation model `gpt-image` when conceptual artwork is needed).
   - Runs `codex exec review` to independently audit committed simulation, training, and plotting code; any `[P1]`/`[P2]` scientific or reproducibility defect uncovered must be fixed and re-verified before finalizing manuscript tables.

---

## 2. End-to-End Execution Pipeline

### Step 1: Shared Workspace & Skill Setup
1. Confirm or initialize a single shared workspace directory with Git initialized (`git init`) and `.gitignore` excluding `.venv/`, `__pycache__/`, large raw binary caches, and temporary staging folders.
2. Create `docs/research_plan.md`, `docs/terminology_ledger.md`, and `docs/figure_contracts.md` so Antigravity and Codex share identical variable names, method labels, random seeds, and metric definitions.
3. When combining with `nature-*` skills (`nature-writing`, `nature-polishing`, `nature-figure`, `nature-statistics`, `nature-ref-verifier`, `nature-paper2word`), instruct both agents to load the relevant skill files while explicitly listing any user-requested overrides at the top of each brief.

### Step 2: Safe Serial Dispatch to Codex CLI
Read [references/codex_cli_dispatch_and_safety.md](./references/codex_cli_dispatch_and_safety.md) before invoking Codex CLI.
- Always invoke Codex CLI via the helper [scripts/find_and_run_codex.ps1](./scripts/find_and_run_codex.ps1) (or equivalent UTF-8 stdin pipe) so `codex exec` never hangs on open `stdin`.
- **Account Safety**: Never read, copy, or modify `~/.codex/auth.json` or Antigravity credentials. Keep dispatches **serial and batched** (one comprehensive phase brief per phase rather than dozens of micro-calls).
- **Model & Reasoning Flags**: Respect user-requested Codex model/tier flags (default high-rigor research config: `-m gpt-6.2-sol -c model_reasoning_effort="high" -c service_tier="default"`).
- **Never Hijack User Desktop**: Explicitly forbid `node_repl` / `computer-use` mouse-and-keyboard automation inside Codex task briefs; all external app control must use non-interactive CLI or COM APIs.

### Step 3: External Desktop Software (MATLAB, OriginPro, AI Schematics)
When the workflow involves MATLAB, OriginPro, or AI-generated concept illustrations, read [references/desktop_apps_matlab_origin_com.md](./references/desktop_apps_matlab_origin_com.md).
- **Sandbox Selection**: Default `workspace-write` blocks Windows DCOM/AppContainer access to host desktop apps. Use `-s danger-full-access` on `codex exec` (or invoke the host binary from Antigravity's shell) when driving MATLAB `-batch` or OriginPro COM (`Origin.ApplicationSI` / `originpro`).
- **OriginPro Guardrails**:
  - Query LabTalk `@VB` upfront (`@VB == 0` = full unrestricted license; `@VB == 64` = Evaluation/Learning restricted mode that stamps cyan `d e m o` watermarks on exports). Never overwrite clean manuscript figures if `@VB == 64` watermarks are present unless the user explicitly requests a watermarked preview.
  - Consolidate worksheets into `1` shared Workbook + `1` shared Matrixbook and place Graph pages in separate Project Explorer subfolders (`<= 7` windows total), plus save standalone 2–3 window per-figure `.opju` files to prevent Origin's 12-window padlock screen and Windows GDI object exhaustion.
- **AI Schematic Disclosure**: Generate conceptual base artwork without embedded text via Codex's image model, overlay crisp vector callouts in Python/SVG, save provenance JSON, and disclose AI-generated conceptual graphics in both the figure caption and `ACKNOWLEDGMENT` per IEEE policy.

### Step 4: Independent Codex Code Review Loop
1. Stage and commit simulation, solver, statistical, and plotting scripts in Git.
2. Run non-interactive review via [scripts/find_and_run_codex.ps1](./scripts/find_and_run_codex.ps1) (`-Mode review`, wrapping `$null | & $codex exec -C $ws review --commit HEAD ... -o results/codex_code_review.md`).
3. Fix any substantive `[P1]`/`[P2]` numerical, sampling, or reproducibility bugs, selectively re-run affected experiments, and regenerate summary CSVs and figures before locking manuscript numbers.

### Step 5: Manuscript Authoring & IEEE Two-Column Word (`.docx`) Delivery
When producing an IEEE Transactions style `.docx` (and `.pdf` proof), read [references/ieee_nature_skill_manuscript_pipeline.md](./references/ieee_nature_skill_manuscript_pipeline.md).
1. Author `manuscript/manuscript.md` with verified `references.bib` and `ieee.csl`, keeping `%` and `{...}` set braces outside `$...$` inline math so `md-to-word` leaves zero unrendered `$` or `\` tokens.
2. Export single-column base `.docx` with `md-to-word` using [resources/ieee_transactions_format.txt](./resources/ieee_transactions_format.txt).
3. Convert to strict IEEE US Letter two-column `.docx` using [scripts/apply_ieee_twocolumn.py](./scripts/apply_ieee_twocolumn.py), which enforces:
   - 1-column spanned Title / Author / Affiliation header;
   - Balanced 2-column body (`3.54 in` columns, `0.17 in` gutter) with **two-English-character first-line indentation** (`11 pt` / `220 twips`) on all formal paragraphs (while keeping post-equation lowercase `where`/`with`/`subject to` continuations and Author Biography flush-left);
   - Single-line numbered OMML display equations (`8.5 pt` math, `2550`/`5100` twip center/right tabs) without shrinking `10 pt` body prose containing inline math;
   - Full-width continuous 1-column spans for double-column figures (`> 3.65 in`) and wide three-line tables (`>= 5` columns) with two-line `TABLE I` captions (`::` separator), repeating headers, continuous page numbers (`1..N`), balanced final-page columns, and an automatic zero-leak text audit.
4. Render exact Microsoft Word COM PDF + per-page PNG previews via [scripts/render_docx_previews.py](./scripts/render_docx_previews.py) and visually inspect pages with `read_file` before final delivery.
