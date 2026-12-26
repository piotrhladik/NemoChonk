$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $env:HIP_PATH = 'C:\Program Files\AMD\ROCm\7.1\'
    $env:AMD_LOG_LEVEL = '0'
    $env:TMP = $env:TEMP = $env:TMPDIR = (New-Item -ItemType Directory -Force target/release/hip_tmp).FullName
    foreach ($name in 'amdhip64_7.dll','amd_comgr_3.dll','nc_engine_kernels.dll','nemochonk-cli.exe') {
        if (!(Test-Path -LiteralPath "target/release/$name")) {throw "Missing $name. Build the release CLI first."}
    }
    $cliArgs = @($args)
    if ($cliArgs -notcontains '--model') { $cliArgs += @('--model','models/nemochonk-nano-95b-fwht64.nchonk') }
    if ($cliArgs -notcontains '--graph-segments') { $cliArgs += @('--graph-segments','8') }
    if ($cliArgs -notcontains '--reasoning-effort') { $cliArgs += @('--reasoning-effort','low') }
    if ($cliArgs -notcontains '--think-budget' -and $cliArgs -notcontains '--think' -and $cliArgs -notcontains '--direct' -and $cliArgs -notcontains '--max-new') {
        $cliArgs += @('--think-budget','512')
    }
    & .\target\release\nemochonk-cli.exe --chat @cliArgs
    if ($LASTEXITCODE -ne 0) {throw "Chat exited with code $LASTEXITCODE"}
} finally {
    Pop-Location
}
