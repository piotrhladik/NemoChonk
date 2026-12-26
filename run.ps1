param(
    [string]$Model = "models\nemochonk-nano-95b-fwht64.nchonk",
    [string]$Tokenizer = "",
    [int]$Port = 8080,
    [int]$MaxCtx = 0,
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

$CtxArgs = @()
if ($MaxCtx -gt 0) {
    $CtxArgs = @("--max-ctx", "$MaxCtx")
}

if ($Chat) {
    $ChatCtx = if ($MaxCtx -gt 0) { $MaxCtx } else { 131072 }
    & $Exe --model $Model @TokArgs --chat --max-ctx $ChatCtx --block-tools --graph-segments 4 --turn-metrics
} else {
    $Url = "http://127.0.0.1:$Port/"
    Write-Host "Starting NemoChonk server on $Url (OpenAI API: ${Url}v1)"
    if (-not $NoOpen) {
        Start-Job -ScriptBlock {
            param($u)
            function Find-AppBrowser {
                foreach ($cmd in @("msedge.exe", "chrome.exe")) {
                    $found = Get-Command $cmd -ErrorAction SilentlyContinue
                    if ($found -and $found.Source) { return $found.Source }
                }
                $cands = @(
                    "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
                    "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
                    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
                    "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
                    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
                )
                foreach ($p in $cands) {
                    if ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) { return $p }
                }
                return $null
            }
            for ($i = 0; $i -lt 90; $i++) {
                try {
                    $r = Invoke-WebRequest "${u}health" -UseBasicParsing -TimeoutSec 2
                    if ($r.StatusCode -eq 200) {
                        $appBin = Find-AppBrowser
                        if ($appBin) {
                            Start-Process -FilePath $appBin -ArgumentList "--app=$u", "--window-size=1440,920"
                        } else {
                            Start-Process $u
                        }
                        break
                    }
                } catch {}
                Start-Sleep -Seconds 1
            }
        } -ArgumentList $Url | Out-Null
    }
    & $Exe serve --model $Model @TokArgs @CtxArgs --host 127.0.0.1 --port $Port --graph-segments 4
}
exit $LASTEXITCODE
