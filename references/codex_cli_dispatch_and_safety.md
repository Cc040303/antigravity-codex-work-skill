# Codex CLI Dispatch, Stdin Handling, Review Loop, & Account Safety

## 1. Locating `codex.exe` on Windows
On Windows, the OpenAI Codex desktop/CLI binary may not be in the default non-interactive `PATH`. Check in order:
1. `Get-Command codex -ErrorAction SilentlyContinue`
2. `$env:LOCALAPPDATA\OpenAI\Codex\bin\*\codex.exe` (sort by `LastWriteTime -Descending`, pick newest)

Use `scripts/find_and_run_codex.ps1` to resolve `codex.exe` automatically.

## 2. Preventing `Reading additional input from stdin...` Hangs
When `codex exec` is launched from a background PowerShell session where `stdin` remains open, it blocks indefinitely waiting for `stdin` EOF.
- **Task Brief Execution**: Always write the prompt to a UTF-8 markdown file (e.g., `docs/codex_phase1_task.md`) and pipe it explicitly into `-`:
  ```powershell
  Get-Content -Raw -Encoding UTF8 "$ws\docs\codex_phase1_task.md" | & $codex exec -C $ws -m gpt-6.2-sol -c model_reasoning_effort="high" -c service_tier="default" --trust -o "$ws\results\codex_phase1_report.md" -
  ```
- **Code Review Execution**: Pipe `$null` to close `stdin` immediately:
  ```powershell
  $null | & $codex exec -C $ws review --commit HEAD -m gpt-6.2-sol -c model_reasoning_effort="high" -c service_tier="default" --trust -o "$ws\results\codex_code_review.md"
  ```

## 3. Account Safety & Anti-Rate-Limit Hygiene
- **Zero Credential Touching**: Never read, print, copy, or modify `~/.codex/auth.json`, environment API keys, or Antigravity session tokens. Each CLI uses its own official local sign-in state.
- **Batched Serial Dispatches**: Do not spawn parallel `codex exec` storms or tight polling loops. Group coherent GPU/plotting work into 2–4 well-specified phase briefs:
  - *Phase 1*: Dataset preparation + external solver verification (e.g., MATLAB) + multi-seed CUDA experiments + statistical summary CSV/JSON export.
  - *Phase 2*: Publication figures + AI conceptual schematic + rendered PDF text/collision QA.
  - *Phase 3*: Independent `codex exec review` on the committed repository + targeted bug-fix re-runs if `[P1]`/`[P2]` issues are found.
- **Token Conservation on Follow-Ups**: For small targeted revisions (e.g., redesigning a single sub-panel or re-exporting from Origin), explicitly instruct Codex in line 1 of the brief *not* to re-read bulky skill reference manuals from scratch and restrict scope to the target function/file.

## 4. Forbidding Desktop Mouse/Keyboard Interference
Codex installations with MCP servers may expose `computer-use` / `node_repl` GUI automation. Always place this rule at the top of Codex briefs when running on a user's active workstation:
> **STRICT RULE**: Do NOT use `node_repl` or `computer-use` mouse/keyboard desktop tools. Use ONLY shell commands (`powershell.exe` / Python / CLI / COM APIs) so the user's cursor and active windows are never interrupted.

## 5. PowerShell Inline Python Quoting Pitfall
Windows PowerShell 5.1 does not support `&&` as a statement separator (use `; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }`) and mangles quotes/braces inside `python -c "..."`. Always pipe single-quoted PowerShell here-strings into Python:
```powershell
@'
import json
print("Clean execution without PowerShell quote mangling")
'@ | python -
```
