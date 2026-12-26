param(
    [string]$Model = "models\nemochonk-nano-95b-fwht64.nchonk",
    [string]$Tokenizer = "",
    [int]$Port = 8080,
    [int]$MaxCtx = 131072,
    [switch]$Chat,
    [switch]$NoOpen
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
if (!$env:HIP_PATH) { $env:HIP_PATH = 'C:\Program Files\AMD\ROCm\7.1\' }
$env:AMD_LOG_LEVEL = '0'
$env:TMP = $env:TEMP = $env:TMPDIR = (New-Item -ItemType Directory -Force "$Root\target\release\hip_tmp").FullName

$Exe = Join-Path $Root "target\release\nemochonk-cli.exe"
if (-not (Test-Path $Exe)) {
    throw "Release binary not found at $Exe. Build with: cargo build --release -p nemochonk-cli"
}

if (!(Test-Path -LiteralPath $Model -PathType Leaf)) { throw "Model missing. Run setup.ps1 first." }
$TokArgs = @()
if ($Tokenizer -ne "") {
    $TokArgs = @("--tokenizer", $Tokenizer)
}

if ($Chat) {
    & $Exe --model $Model @TokArgs --chat --max-ctx $MaxCtx --block-tools --graph-segments 4 --turn-metrics
} else {
    $Url = "http://127.0.0.1:$Port/"
    Write-Host "Starting NemoChonk server on $Url (OpenAI API: ${Url}v1)"
    if (-not $NoOpen) {
        Start-Job -ScriptBlock {
            param($u)
            for ($i = 0; $i -lt 90; $i++) {
                try {
                    $r = Invoke-WebRequest "${u}health" -UseBasicParsing -TimeoutSec 2
                    if ($r.StatusCode -eq 200) {
                        Start-Process $u
                        break
                    }
                } catch {}
                Start-Sleep -Seconds 1
            }
        } -ArgumentList $Url | Out-Null
    }
    & $Exe serve --model $Model @TokArgs --host 127.0.0.1 --port $Port --max-ctx $MaxCtx --graph-segments 4
}
exit $LASTEXITCODE
