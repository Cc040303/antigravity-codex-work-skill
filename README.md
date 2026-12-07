# antigravity-codex-work-skill

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

An Antigravity Agent Skill that orchestrates a **CPU–GPU dual-agent collaborative research & engineering workflow** between **Google Antigravity (CPU)** and **OpenAI Codex CLI (GPU)** inside a shared Git workspace, featuring optional `nature-*` scientific skill orchestration, MATLAB / OriginPro desktop automation guardrails, independent `codex exec review` code audit loops, and publication-grade **IEEE Transactions two-column Word (`.docx`)** compilation.

---

## Showcase Preview / 完整实例效果预览

Included in [examples/ieee_pinn_heat_conduction/](./examples/ieee_pinn_heat_conduction/) is a full end-to-end IEEE Transactions research paper (*FMC-PINN for 2D Transient Heat Conduction Surrogate Modeling and Diffusivity Inversion*) collaboratively planned, executed across 175 CUDA runs + MATLAB R2025b, code-reviewed, plotted, and compiled into a 12-page two-column `.docx` & `.pdf`:

| AI Schematic + Vector Architecture (`Fig. 1`) | Multiscale PINNacle Benchmark (`Fig. 2`) |
| --- | --- |
| ![Fig. 1](./examples/ieee_pinn_heat_conduction/figures/fig1_framework.png) | ![Fig. 2](./examples/ieee_pinn_heat_conduction/figures/fig2_multiscale_benchmark.png) |

| IEEE Two-Column Page 1 (Title + 2-Col Body) | IEEE Two-Column Page 3 (OMML Equations `(1)`–`(7)`) | IEEE Two-Column Page 5 (Spanned `TABLE I`) |
| --- | --- | --- |
| ![Page 1](./examples/ieee_pinn_heat_conduction/manuscript/page_previews/page_01.png) | ![Page 3](./examples/ieee_pinn_heat_conduction/manuscript/page_previews/page_03.png) | ![Page 5](./examples/ieee_pinn_heat_conduction/manuscript/page_previews/page_05.png) |

> Browse the complete showcase (task briefs, PyTorch/MATLAB code, independent Codex code review report, 5-seed CSV tables, all 6 figures, 12 rendered page previews, and final `.docx`/`.pdf`) in [examples/ieee_pinn_heat_conduction/README.md](./examples/ieee_pinn_heat_conduction/README.md).

---

## Architecture / 协作分工

| Agent | Role | Responsibilities |
| --- | --- | --- |
| **Antigravity (CPU)** | Planner, Verifier, Author, Typesetter | Initializes shared Git workspace & contracts, dispatches serial phase briefs to Codex CLI, verifies citations/DOIs, authors & polishes manuscripts, compiles two-column IEEE `.docx`/`.pdf`, visually inspects every rendered page. |
| **Codex CLI (GPU)** | Compute, Desktop Bridge, Plotter, Reviewer | Runs dataset preprocessing, PyTorch/CUDA multi-seed training, statistical aggregation, MATLAB / OriginPro / AI schematic pipelines, and independent `codex exec review` code audits. |

---

## Repository Structure / 目录结构

```text
antigravity-codex-work-skill/
├── SKILL.md                                         # Antigravity Skill main definition
├── README.md                                        # Documentation & showcase overview
├── LICENSE                                          # MIT Open-Source License
├── .gitignore                                       # Blocks credentials, tokens, and local configs
├── config/
│   ├── codex_config.example.toml                    # Sanitized Codex CLI config template (no secrets)
│   └── requirements.txt                             # Python dependencies (md-to-word-docx, python-docx, pymupdf, pywin32)
├── references/
│   ├── codex_cli_dispatch_and_safety.md             # Safe serial Codex CLI dispatch & stdin hygiene
│   ├── desktop_apps_matlab_origin_com.md            # MATLAB / OriginPro COM & AI schematic playbook
│   └── ieee_nature_skill_manuscript_pipeline.md     # IEEE Transactions + nature-* manuscript pipeline
├── resources/
│   └── ieee_transactions_format.txt                 # md-to-word IEEE Transactions style config
├── scripts/
│   ├── find_and_run_codex.ps1                       # Windows Codex CLI resolver & non-hanging wrapper
│   ├── apply_ieee_twocolumn.py                      # OOXML IEEE US Letter two-column converter & auditor
│   └── render_docx_previews.py                      # Word COM / LibreOffice PDF + 180-DPI PNG renderer
└── examples/
    └── ieee_pinn_heat_conduction/                   # Full end-to-end showcase (code, briefs, 6 figures, 12-page IEEE .docx/.pdf & previews)
```

---

## Installation / 安装方法

### 1. Install the Skill into Antigravity

Clone or copy this repository into your Antigravity user skills directory:

- **Windows**: `%USERPROFILE%\.gemini\config\skills\antigravity-codex-work-skill\`
- **macOS / Linux**: `~/.gemini/config/skills/antigravity-codex-work-skill/`

```bash
git clone https://github.com/Cc040303/antigravity-codex-work-skill ~/.gemini/config/skills/antigravity-codex-work-skill
```

### 2. Install Prerequisites

- **Antigravity** (signed in with your own account)
- **OpenAI Codex CLI** (`codex` signed in locally via official login — never store `auth.json` or API keys inside this repo)
- **Python 3.10+** with script dependencies:
  ```bash
  pip install -r config/requirements.txt
  ```
- *(Optional)* **Microsoft Word** (recommended for exact Word COM PDF rendering) or **LibreOffice**, **MATLAB**, **OriginPro**, and companion `nature-*` scientific skills (`nature-writing`, `nature-polishing`, `nature-statistics`, `nature-figure`, `nature-ref-verifier`).

### 3. Configure Codex CLI (Optional Template)

Review [config/codex_config.example.toml](./config/codex_config.example.toml) and merge any desired defaults (`sandbox_mode`, `model`, `model_reasoning_effort`, `service_tier`) into your local `~/.codex/config.toml`. Replace all `<...>` placeholders with your own paths.

---

## Quick Usage / 快速使用

### Check Codex CLI Detection (Windows PowerShell)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/find_and_run_codex.ps1 -Mode check
```

### Dispatch a Phase Task Brief to Codex CLI

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/find_and_run_codex.ps1 `
  -Workspace "C:\path\to\my-project" `
  -Mode exec `
  -BriefFile "C:\path\to\my-project\docs\codex_phase1_task.md" `
  -OutputFile "C:\path\to\my-project\results\codex_phase1_report.md" `
  -Model "gpt-6.2-sol" `
  -ReasoningEffort "high" `
  -Sandbox "workspace-write"
```

> Pass `-Sandbox danger-full-access` only when explicitly driving host desktop COM software (e.g., OriginPro or MATLAB).

### Run Independent Codex Code Review on `HEAD`

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/find_and_run_codex.ps1 `
  -Workspace "C:\path\to\my-project" `
  -Mode review `
  -OutputFile "C:\path\to\my-project\results\codex_code_review.md"
```

### Compile IEEE Two-Column `.docx` & Page Previews

```powershell
md-to-word manuscript\manuscript.md -f resources\ieee_transactions_format.txt -o manuscript\Base_SingleCol.docx --json
python scripts\apply_ieee_twocolumn.py manuscript\Base_SingleCol.docx IEEE_Transactions_Final.docx
python scripts\render_docx_previews.py IEEE_Transactions_Final.docx IEEE_Transactions_Final.pdf manuscript\page_previews
```

---

## Security & Account Safety / 安全说明

- This repository contains **zero** API keys, OAuth tokens, credentials, personal emails, or machine-specific paths.
- Both Antigravity and Codex CLI authenticate independently through their official local login states. Never commit `~/.codex/auth.json`, `.env`, or local `config.toml` files.
- Always keep `codex exec` dispatches serial and batched per phase to maintain account safety and avoid rate-limit storms.

---

## License

Released under the [MIT License](./LICENSE).
