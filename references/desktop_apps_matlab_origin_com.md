# Driving External Scientific & Creative Desktop Applications (MATLAB, OriginPro, Word COM, & AI Schematics)

## 1. Sandbox Mode Selection (`workspace-write` vs. `danger-full-access`)
- `codex exec` defaults to `-s workspace-write` (Windows AppContainer sandbox). Inside AppContainer:
  - Pure workspace Python / PyTorch CUDA training works normally.
  - Launching desktop COM servers (`Origin.ApplicationSI`, `Word.Application`) or MATLAB (`matlab.exe -batch`) often fails with `File system inconsistency` or COM activation errors because desktop apps access `%APPDATA%` / `%ProgramData%` / DCOM outside the workspace.
- **Sanctioned Resolution**:
  1. Either invoke host CLI batch jobs (such as `"<MATLAB_ROOT>\bin\matlab.exe" -batch "run('matlab/generate_data.m')"`) from Antigravity's host shell writing into the shared workspace `data/`, **OR**
  2. When the user explicitly asks Codex to drive installed desktop software (such as OriginPro), pass Codex CLI's documented `-s danger-full-access` flag to `codex exec`.

---

## 2. MATLAB (`-batch`) Best Practices
- Always create target output directories at the top of the `.m` script (`if ~exist(output_dir, 'dir'), mkdir(output_dir); end`) so clean checkouts never fail after long solves.
- Perform a small-grid warmup solve before recording `tic`/`toc` wall-clock latencies to exclude JIT compilation overhead.
- Export both `.mat` binary arrays (e.g., `-v7` or `-v7.3`) and a machine-readable JSON summary (`jsonencode`) recording MATLAB release, grid-refinement convergence order, linear solver residuals, and per-query solve times.

---

## 3. OriginPro (`originpro` / `Origin.ApplicationSI` COM) Playbook

### A. License & Watermark Pre-Check (`@VB`)
Before overwriting publication figures in `figures/`, query Origin's LabTalk license bitmask:
```python
import originpro as op
op.set_show(False)
vb = op.lt_int("@VB")
ver = op.lt_float("@V")
print(f"Origin @V={ver}, @VB={vb}")
```
- `@VB == 0`: Full unrestricted commercial/academic license — exports clean, watermark-free PDFs and PNGs.
- `@VB == 64`: Evaluation / Demo / Restricted Learning Edition — Origin's native `expGraph` engine automatically stamps cyan `d e m o` across plot areas.
  - **Rule**: Never attempt to tamper with licensing or post-strip watermarks. Save Origin exports in `origin/` alongside native `.opju` project files, visually inspect exported PNGs, and only overwrite `figures/fig*.{png,pdf}` when confirmed watermark-free (unless the user explicitly asks for a watermarked layout preview).

### B. Preventing the 12-Window Lock Screen & GDI Exhaustion
Restricted/Learning editions of Origin lock graph windows with a teal padlock screen (`由于项目中有太多的窗口，该窗口已被锁定`) when too many windows exist in one project or active folder, and exporting many multi-layer windows in an active GUI can hit Windows' 10,000 GDI object limit (`GDIObjectLeak`).
1. **7-Window Master `.opju` Architecture**:
   - Consolidate all figure tables as prefixed worksheet tabs (`F2_...`, `F3_...`) inside **1 shared Workbook (`PINN_Data`)** and all 2D grids inside **1 shared Matrixbook (`PINN_Maps`)**.
   - Place each Graph window (`Fig2_...` to `Fig6_...`) in its own Project Explorer subfolder (`/Folder1/Fig2_.../`). Total project windows = `1 + 1 + N_figs` (e.g., `7 <= 12`).
2. **Per-Figure Standalone `.opju` Files**:
   - Also build and save individual `origin/Fig2_*.opju` .. `origin/Fig6_*.opju` files containing only `2–3` windows (`1` Workbook, `0–1` Matrixbook, `1` Graph) so any single figure opens lightweight anywhere.
3. **Process Hygiene**:
   - **Headless build mode**: Snapshot existing `Origin64.exe` PIDs before starting `originpro`, call `op.lt_exec("doc -s;"); op.new(); op.exit()` inside `try ... finally`, and verify any newly spawned `-Embedding` automation PID terminates cleanly.
   - **Interactive attach mode (`op.attach()`)**: If attaching to a user's open Origin window, temporarily minimize the window (`SW_SHOWMINNOACTIVE`) during `expGraph` batch export to avoid GDI redraw spikes, restore window placement afterward, call `op.detach()`, and **never** call `op.exit()` on the user's interactive window.
   - Before starting a post-activation headless run, clear stale invisible `-Embedding` `Origin64.exe` zombie processes (`CommandLine LIKE '%-Embedding%'`) that may have cached an old pre-activation state, while checking `EnumDesktopWindows` so visible user windows are untouched.

### C. Publication Styling Inside Origin
- Suppress Origin's boxed legend frame (`legend.box = 0` or custom `\l(n)` text labels), remove top/right spines on 1D charts, use `Arial` `6.5–8 pt` fonts, position multi-panel layers explicitly (`layer.unit = 1` % of page computed from physical inches at `WIDTH = 7.16 in`), and export `600 DPI` PNG (`4296 px` wide) + embedded-font vector PDF (`tr2.PDF.Fonts.Embed:=1`).

---

## 4. AI Conceptual Schematic + Vector Composite (`Fig. 1`)
When the user asks Codex to use its image generation capability for physical/conceptual illustrations:
1. Generate **only** the clean isometric/3D physical concept artwork via Codex's native image model (`gpt-image`) with **zero embedded text, numbers, or logos** (avoiding garbled AI text), and record prompt/model metadata in `figures/fig1_ai_provenance.json`.
2. Composite the artwork as Panel `a` in Python (`Matplotlib`/SVG) with crisp vector callout lines and labels, paired with a rich multi-color vector architectural diagram in Panel `b` featuring:
   - Distinct semantic fill/stroke palettes per functional module;
   - Rounded **dashed grouping containers** (`linestyle="--"`) separating forward vs. optional/inverse branches;
   - **Dashed connectors and routed feedback loops** distinguishing optional conditioning, inverse regularization, and adaptive resampling from solid core forward flow;
   - Non-overlapping miniature vector glyphs (harmonic waves, 3-layer MLP node graphs, activation curves) placed in dedicated icon margins so `audit_figure_collisions.py` achieves `0 fail, 0 warn`.
3. Disclose AI generation of the conceptual base graphic in both the `Fig. 1` caption and the `ACKNOWLEDGMENT` section per IEEE Author Center policy.
