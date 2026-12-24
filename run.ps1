param([switch]$TrackerOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Host 'Run setup.ps1 first.' -ForegroundColor Red
    exit 1
}
$version = if ($TrackerOnly) { 'v3.2.0' } else { 'v1.1.1' }
$app = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter "*$version.py")
if ($app.Count -ne 1) { throw "Expected exactly one $version application script." }
& $python $app[0].FullName
exit $LASTEXITCODE
