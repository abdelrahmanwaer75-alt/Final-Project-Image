[CmdletBinding()]
param(
    [switch]$InstallDependencies,
    [switch]$RunTests,
    [switch]$RunExperiments,
    [switch]$RunGeneralization,
    [switch]$DownloadData,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
Set-Location -LiteralPath $projectRoot

$venvDir = Join-Path $projectRoot '.venv'
$venvPython = Join-Path $venvDir 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    $pythonCommand = Get-Command 'py' -ErrorAction SilentlyContinue
    if ($pythonCommand) {
        & $pythonCommand.Source -3 -m venv $venvDir
    } else {
        $pythonCommand = Get-Command 'python' -ErrorAction SilentlyContinue
        if (-not $pythonCommand) {
            throw 'Python 3 was not found. Install Python 3, then run this script again.'
        }
        & $pythonCommand.Source -m venv $venvDir
    }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project virtual environment.' }
}

$webRequirements = Join-Path $projectRoot 'requirements-web.txt'
$fullRequirements = Join-Path $projectRoot 'requirements.txt'
$needsFullRequirements = $RunExperiments -or $RunGeneralization

function Test-ProjectImports([string]$Code) {
    & $venvPython -c $Code *> $null
    return $LASTEXITCODE -eq 0
}

$webReady = Test-ProjectImports 'import cv2, numpy, scipy'
if ($InstallDependencies -or -not $webReady) {
    Write-Host 'Installing image-processing dependencies…' -ForegroundColor Cyan
    & $venvPython -m pip install -r $webRequirements
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check your internet connection and try again.' }
}

if ($needsFullRequirements) {
    $analysisReady = Test-ProjectImports 'import pandas, matplotlib'
    if ($InstallDependencies -or -not $analysisReady) {
        Write-Host 'Installing experiment and notebook dependencies…' -ForegroundColor Cyan
        & $venvPython -m pip install -r $fullRequirements
        if ($LASTEXITCODE -ne 0) { throw 'Full project dependency installation failed.' }
    }
}

$imageDir = Join-Path $projectRoot 'data\dataset\images'
$maskDir = Join-Path $projectRoot 'data\dataset\masks'
$hasConcreteData = (Test-Path $imageDir) -and (Test-Path $maskDir) -and `
    ((Get-ChildItem $imageDir -File -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0) -and `
    ((Get-ChildItem $maskDir -File -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0)
if ($RunExperiments -and -not $hasConcreteData) {
    if ($DownloadData) {
        & $venvPython (Join-Path $projectRoot 'data\download_dataset.py')
        if ($LASTEXITCODE -ne 0) { throw 'Could not download the Concrete400 dataset.' }
    } else {
        throw 'Concrete400 data is missing. Re-run with -DownloadData to download it, or run data\download_dataset.py yourself.'
    }
}

$cfdImageDir = Join-Path $projectRoot 'data\generalization\cfd\images'
$cfdMaskDir = Join-Path $projectRoot 'data\generalization\cfd\masks'
$hasCfdData = (Test-Path $cfdImageDir) -and (Test-Path $cfdMaskDir) -and `
    ((Get-ChildItem $cfdImageDir -File -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0) -and `
    ((Get-ChildItem $cfdMaskDir -File -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0)
if ($RunGeneralization -and -not $hasCfdData) {
    if ($DownloadData) {
        & $venvPython (Join-Path $projectRoot 'data\download_generalization_dataset.py')
        if ($LASTEXITCODE -ne 0) { throw 'Could not download the CrackForest generalization dataset.' }
    } else {
        throw 'CrackForest data is missing. Re-run with -DownloadData to download it, or run data\download_generalization_dataset.py yourself.'
    }
}

if ($RunTests) {
    Write-Host "`nRunning project tests…" -ForegroundColor Cyan
    & $venvPython -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'At least one project test failed; the web app was not started.' }
}

if ($RunExperiments) {
    Write-Host "`nRunning Concrete400 experiments…" -ForegroundColor Cyan
    & $venvPython (Join-Path $projectRoot 'experiments\run_required_experiments.py')
    if ($LASTEXITCODE -ne 0) { throw 'The required experiment run failed; the web app was not started.' }
}

if ($RunGeneralization) {
    Write-Host "`nRunning the CrackForest generalization study…" -ForegroundColor Cyan
    & $venvPython -m experiments.run_generalization
    if ($LASTEXITCODE -ne 0) { throw 'The generalization experiment failed; the web app was not started.' }
}

$port = if ($env:PORT) { [int]$env:PORT } else { 8000 }
$url = "http://127.0.0.1:$port"
Write-Host "`nStarting the web app at $url …" -ForegroundColor Green
Write-Host 'Keep this PowerShell window open while using the project.' -ForegroundColor Green
Write-Host 'Stop the server with Ctrl+C in this window.'
Write-Host 'Optional switches: -RunTests, -RunExperiments, -RunGeneralization, -DownloadData.'
$previousOpenBrowser = $env:OPEN_BROWSER
if ($NoBrowser) {
    Remove-Item Env:OPEN_BROWSER -ErrorAction SilentlyContinue
} else {
    $env:OPEN_BROWSER = '1'
}
try {
    & $venvPython -u (Join-Path $projectRoot 'app\app.py')
    if ($LASTEXITCODE -ne 0) { throw 'The web server stopped with an error.' }
} finally {
    if ($null -eq $previousOpenBrowser) {
        Remove-Item Env:OPEN_BROWSER -ErrorAction SilentlyContinue
    } else {
        $env:OPEN_BROWSER = $previousOpenBrowser
    }
}
