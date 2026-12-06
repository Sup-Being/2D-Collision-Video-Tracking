$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Host 'Run setup.ps1 first.' -ForegroundColor Red
    exit 1
}
# Locate the single application script without depending on console encoding.
$app = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*v3.0.2.py')
if ($app.Count -ne 1) { throw 'Expected exactly one v3.0.2 application script.' }
& $python $app[0].FullName
exit $LASTEXITCODE
