<#
.SYNOPSIS
  Locate OpenAI Codex CLI on Windows and execute a task brief or code review safely without stdin hangs.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/find_and_run_codex.ps1 `
    -Workspace "C:\path\to\my-project" `
    -Mode exec `
    -BriefFile "C:\path\to\my-project\docs\codex_phase1_task.md" `
    -OutputFile "C:\path\to\my-project\results\codex_phase1_report.md"

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/find_and_run_codex.ps1 `
    -Workspace "C:\path\to\my-project" `
    -Mode review `
    -OutputFile "C:\path\to\my-project\results\codex_code_review.md"
#>
param(
  [string]$Workspace = "",

  [ValidateSet("check", "exec", "review")]
  [string]$Mode = "exec",

  [string]$BriefFile = "",

  [string]$OutputFile = "",

  [string]$Model = "gpt-6.2-sol",

  [ValidateSet("low", "medium", "high")]
  [string]$ReasoningEffort = "high",

  [string]$ServiceTier = "default",

  [ValidateSet("read-only", "workspace-write", "danger-full-access")]
  [string]$Sandbox = "workspace-write",

  [string]$Commit = "HEAD"
)

$ErrorActionPreference = "Stop"

function Resolve-CodexExe {
  $cmd = Get-Command codex -ErrorAction SilentlyContinue
  if ($cmd -and $cmd.Source -and (Test-Path -LiteralPath $cmd.Source)) {
    return $cmd.Source
  }
  $candidates = Get-ChildItem "$env:LOCALAPPDATA\OpenAI\Codex\bin\*\codex.exe" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending
  if ($candidates) {
    return $candidates[0].FullName
  }
  throw "Could not locate codex.exe in PATH or %LOCALAPPDATA%\OpenAI\Codex\bin\."
}

$codexExe = Resolve-CodexExe
Write-Host "Using Codex CLI: $codexExe"

if ($Mode -eq "check") {
  & $codexExe --version
  exit $LASTEXITCODE
}

if (-not $Workspace -or -not $OutputFile) {
  throw "Both -Workspace and -OutputFile are required when -Mode is '$Mode'."
}

$outDir = Split-Path -Parent $OutputFile
if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
  New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}

if ($Mode -eq "exec") {
  if (-not $BriefFile -or -not (Test-Path -LiteralPath $BriefFile)) {
    throw "BriefFile is required and must exist when -Mode exec is used: $BriefFile"
  }
  Get-Content -Raw -Encoding UTF8 -LiteralPath $BriefFile |
    & $codexExe exec -C $Workspace -s $Sandbox -m $Model `
      -c "model_reasoning_effort=`"$ReasoningEffort`"" `
      -c "service_tier=`"$ServiceTier`"" `
      --trust -o $OutputFile -
  exit $LASTEXITCODE
}
else {
  $null |
    & $codexExe exec -C $Workspace review --commit $Commit -m $Model `
      -c "model_reasoning_effort=`"$ReasoningEffort`"" `
      -c "service_tier=`"$ServiceTier`"" `
      --trust -o $OutputFile
  exit $LASTEXITCODE
}
