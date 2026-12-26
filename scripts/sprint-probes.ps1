$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (Get-Process nemochonk-cli -ErrorAction Ignore) {throw 'Wait for the model process to finish.'}
    function Invoke-SprintProbe {
        & .\scripts\stage3c-run.ps1 @args
        if ($LASTEXITCODE -ne 0) {throw "Probe failed: $($args[0])"}
    }
    Invoke-SprintProbe trellisScreen2 10 node scripts/trellis-screen.cjs
    Invoke-SprintProbe cpuCompile 10 rustc --edition=2021 -O -C target-cpu=native scripts/trellis-cpu.rs -o target/release/trellis-cpu.exe
    Invoke-SprintProbe gpuCompile2 25 'C:\Program Files\AMD\ROCm\7.1\bin\hipcc.exe' -O3 --offload-arch=gfx1100 -std=c++17 -shared scripts/trellis-viterbi.hip -o target/release/trellis_viterbi.dll '-Wl,/implib:target/release/trellis_viterbi.lib'
    Invoke-SprintProbe gpuHost2 8 rustc --edition=2021 -O scripts/trellis-gpu.rs -L target/release -o target/release/trellis-gpu.exe
    Invoke-SprintProbe trellisCpu 15 .\target\release\trellis-cpu.exe
    Invoke-SprintProbe trellisGpu 15 .\target\release\trellis-gpu.exe
    Invoke-SprintProbe r2Plan 26 node scripts/r2-plan.cjs
    Invoke-SprintProbe r2Plan2 26 node scripts/r2-plan.cjs --shrink
} finally {
    Pop-Location
}
