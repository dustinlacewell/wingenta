[CmdletBinding()]
param(
    [string] $DataDir = (Join-Path $env:LOCALAPPDATA 'Wingenta'),
    [switch] $SkipAssets
)

$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string] $Program, [string[]] $Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE."
    }
}

foreach ($command in 'git', 'uv') {
    if (-not (Get-Command $command -CommandType Application -ErrorAction SilentlyContinue)) {
        throw "Install $command and reopen PowerShell so it is available on PATH."
    }
}

$project = Split-Path -Parent $PSScriptRoot
$DataDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DataDir)
$venv = Join-Path $DataDir '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
    Invoke-Checked uv @('venv', '--python', '3.12', $venv)
}

Write-Host 'Installing Wingenta and CUDA PyTorch'
Invoke-Checked uv @('pip', 'install', '--python', $python, '--index-url',
    'https://download.pytorch.org/whl/cu128', 'torch==2.9.1+cu128')
Invoke-Checked uv @('pip', 'install', '--python', $python, '--editable', $project)
Invoke-Checked uv @('pip', 'check', '--python', $python)

if (-not $SkipAssets) {
    $communityRevision, $modelRevision = Invoke-Checked $python @('-c',
        'from wingenta.inference import COMMUNITY_REVISION, MODEL_REVISION; print(COMMUNITY_REVISION); print(MODEL_REVISION)')
    $community = Join-Path $DataDir 'community'
    if (-not (Test-Path -LiteralPath $community)) {
        Write-Host 'Cloning the Magenta Community runtime'
        Invoke-Checked git @('clone', '--no-checkout', 'https://huggingface.co/spaces/magenta-community/magenta-rt3', $community)
        Invoke-Checked git @('-C', $community, 'checkout', '--detach', $communityRevision)
    }
    $installedRevision = Invoke-Checked git @('-C', $community, 'rev-parse', 'HEAD')
    if ($installedRevision -ne $communityRevision -or
        -not (Test-Path -LiteralPath (Join-Path $community 'mrt3_torch\engine.py') -PathType Leaf)) {
        throw "Expected the Magenta Community checkout at $community to contain revision $communityRevision."
    }

    Write-Host 'Downloading the pinned MRT3 model files'
    $assets = Join-Path $DataDir 'assets\magenta-rt-v3'
    Invoke-Checked uv @('tool', 'run', '--from', 'huggingface_hub', 'hf', 'download',
        'google/magenta-realtime-3', '--revision', $modelRevision, '--local-dir', $assets,
        '--include', 'checkpoints/mrt3_base.safetensors', '--include', 'resources/spectrostream/encoder.safetensors',
        '--include', 'resources/musiccoca/*')
}

$wingenta = Join-Path $venv 'Scripts\wingenta.exe'
if ($SkipAssets) {
    Write-Host "Wingenta installed at $wingenta"
} else {
    Write-Host 'Run this command to open Studio.'
    Write-Host "& `"$wingenta`" studio --assets `"$assets`" --community `"$community`""
}
