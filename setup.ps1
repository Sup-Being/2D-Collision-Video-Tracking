param(
    [string]$PythonExe = '',
    [switch]$Launch,
    [switch]$MultiDisc
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): $Exe" }
}

try {
    $venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPython)) {
        if ($PythonExe) {
            $basePython = (Resolve-Path -LiteralPath $PythonExe).Path
        } elseif (Get-Command py -ErrorAction SilentlyContinue) {
            $basePython = & py -3.12 -c 'import sys; print(sys.executable)'
            if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.12 with Tcl/Tk from https://www.python.org/downloads/windows/ first.' }
        } elseif (Get-Command python -ErrorAction SilentlyContinue) {
            $basePython = & python -c 'import sys; print(sys.executable)'
            if ($LASTEXITCODE -ne 0) { throw 'Python is unavailable. Install 64-bit Python 3.12 first.' }
        } else {
            throw 'Install 64-bit Python 3.12 with Tcl/Tk from https://www.python.org/downloads/windows/ first. Then run this script again.'
        }
        Invoke-Checked $basePython @('check_environment.py', '--python-only')
        Invoke-Checked $basePython @('-m', 'venv', '.venv')
    }
    Invoke-Checked $venvPython @('check_environment.py', '--python-only')
    $requirements = if ($MultiDisc) { 'requirements-multidisc.txt' } else { 'requirements.txt' }
    Invoke-Checked $venvPython @('-m', 'pip', 'install', '--only-binary=:all:', '-r', $requirements)
    Invoke-Checked $venvPython @('-m', 'pip', 'check')
    $checks = @('check_environment.py')
    $suffix = ''
    if ($MultiDisc) {
        $checks += '--multi-disc'
        $suffix = ' -MultiDisc'
    }
    Invoke-Checked $venvPython $checks
    Write-Host "Setup complete. Start with: powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1$suffix" -ForegroundColor Green
    if ($Launch) { & (Join-Path $PSScriptRoot 'run.ps1') -MultiDisc:$MultiDisc; exit $LASTEXITCODE }
} catch {
    Write-Host "Setup failed: $_" -ForegroundColor Red
    exit 1
}
