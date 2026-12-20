# Cross-platform reproduction on the Windows Ryzen machine (no benchmarks; analytical pipeline only).
# Run from the project root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File bench\v2\windows_repro.ps1
# Output: htgl_windows_repro_<timestamp>.zip in your user folder plus a .sha256 file; send both back.
$ErrorActionPreference = "Continue"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$Stamp = Get-Date -Format "yyyyMMddTHHmm"
$Out = Join-Path $Root "windows_repro_$Stamp"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Log = Join-Path $Out "windows_repro.log"

function Invoke-Step([string]$Name, [scriptblock]$Block) {
  "--- $Name  $(Get-Date -Format o)" | Tee-Object -FilePath $Log -Append | Out-Host
  & $Block 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append | Out-Host
  $rc = $LASTEXITCODE
  "--- exit=$rc" | Tee-Object -FilePath $Log -Append | Out-Host
  return $rc
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
  "uv not found. Install it first (HTGL_Ryzen_Runbook.docx, step F3), open a new PowerShell, re-run." |
    Tee-Object -FilePath $Log -Append
  exit 1
}
Invoke-Step "uv and Python 3.12" { uv --version; uv python install 3.12 } | Out-Null
$Py = (uv python find 3.12).Trim()

# Archived raw sources are checked byte-for-byte: the project must come from the tarball, not git.
$null = Invoke-Step "create check venv" { & $Py -m venv .venv-win-check }
$null = Invoke-Step "install lock into check venv" {
  & .\.venv-win-check\Scripts\python.exe -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt }
$DigestRc = (Invoke-Step "1/2 archived source digests" {
  & .\.venv-win-check\Scripts\python.exe fetch_sources.py --verify })
$RunRc = (Invoke-Step "2/2 reproducibility runner (fresh locked venv, v1 digest + v2 manifest)" {
  & $Py run_experiment.py --venv .venv-win --record-dir "$Out\records" `
      --output-dir "$Out\run_data" --artifact-dir "$Out\run_art" --figure-dir "$Out\run_fig" })

Get-ComputerInfo -Property OsName,OsVersion,CsProcessors,CsTotalPhysicalMemory |
  Out-File (Join-Path $Out "system.txt")
& $Py --version 2>&1 | Out-File -Append (Join-Path $Out "system.txt")
"digest_check_exit=$DigestRc`r`nrunner_exit=$RunRc" | Out-File (Join-Path $Out "status.txt")

Remove-Item -Recurse -Force "$Out\run_data","$Out\run_art","$Out\run_fig" -ErrorAction SilentlyContinue
$Zip = Join-Path $HOME "htgl_windows_repro_$Stamp.zip"
Compress-Archive -Path $Out -DestinationPath $Zip -Force
((Get-FileHash $Zip -Algorithm SHA256).Hash.ToLower() + "  " + (Split-Path $Zip -Leaf)) |
  Out-File -Encoding ascii "$Zip.sha256"
"digest_check_exit=$DigestRc runner_exit=$RunRc (0 = passed)"
"Created $Zip and $Zip.sha256. Copy both to the laptop folder /home/gowher/Desktop/TSC/incoming/."
