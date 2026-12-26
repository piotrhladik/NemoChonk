# Windows bootstrap. Run from a checkout, with Rust MSVC and the HIP SDK installed.
[CmdletBinding()]
param([string]$RawDir = "nemochonk_raw", [switch]$Verify)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (![IO.Path]::IsPathRooted($RawDir)) { $RawDir = Join-Path $PSScriptRoot $RawDir }
if (!$env:HIP_PATH) { $env:HIP_PATH = 'C:\Program Files\AMD\ROCm\7.1\' }
foreach ($f in 'hipcc.exe','amdhip64_7.dll','amd_comgr_3.dll') {
    if (!(Test-Path -LiteralPath (Join-Path $env:HIP_PATH "bin\$f"))) {
        throw "Missing $f. Install AMD HIP SDK 7.1 and set HIP_PATH to the SDK root."
    }
}
$env:AMD_LOG_LEVEL = '0'
$env:CARGO_TARGET_DIR = Join-Path $PSScriptRoot 'target'
$bin = Join-Path $env:CARGO_TARGET_DIR 'release'
$env:TMP = $env:TEMP = $env:TMPDIR = (New-Item -ItemType Directory -Force "$bin\hip_tmp").FullName
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed ($LASTEXITCODE)" }
}
Invoke-Checked cargo @('build','--release','--locked','--workspace','--exclude','bench-harness')
foreach ($dll in 'amdhip64_7.dll','amd_comgr_3.dll','nc_engine_kernels.dll') {
    if (!(Test-Path -LiteralPath "$bin\$dll")) { throw "Missing runtime library $dll" }
}
$model = 'models\nemochonk-nano-95b-fwht64.nchonk'
$packer = "$bin\nemochonk-pack.exe"
$cli = "$bin\nemochonk-cli.exe"
$tok = Join-Path $RawDir 'tekken.json'
if (!(Test-Path -LiteralPath $model) -or $Verify) {
    $required = @('consolidated.safetensors.index.json','tekken.json') +
        @(1..4 | ForEach-Object { 'consolidated-{0:d5}-of-00004.safetensors' -f $_ })
    foreach ($name in $required) {
        if (!(Test-Path -LiteralPath (Join-Path $RawDir $name) -PathType Leaf)) {
            throw "Missing $name in $RawDir. Complete the hf download in README.md first."
        }
    }
}
if (!(Test-Path -LiteralPath $model)) {
    if ((Get-PSDrive -Name (Get-Location).Drive.Name).Free -lt 42000000000) {
        throw 'Need at least 42 GB free on the output drive after downloading the shards.'
    }
    $partial = "$model.partial"
    if (Test-Path -LiteralPath $partial) { throw "Existing incomplete pack: $partial. Move it away before retrying." }
    Invoke-Checked $packer @('--input',$RawDir,'--output',$partial,'--cold-layout','fwht64-lm','--lm-head','mxfp4','--hot-experts','157','--rebalance','models\zipf_counts_2k.json')
    if ($Verify) { Invoke-Checked $packer @('--verify',$partial,'--raw',$RawDir) }
    Move-Item -LiteralPath $partial -Destination $model
} elseif ($Verify) {
    Invoke-Checked $packer @('--verify',$model,'--raw',$RawDir)
}
if (!(Test-Path models\tekken.json)) {
    Copy-Item -LiteralPath $tok -Destination models\tekken.json
}
Invoke-Checked $cli @('doctor','--model',$model)
Write-Host 'Ready. Run .\run.bat to start the local server.'
