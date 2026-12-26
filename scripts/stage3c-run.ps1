$Label,$Seconds,$Program,$Arguments = $args
$Seconds = [double]$Seconds
$Program = (Get-Command $Program).Source
$ErrorActionPreference = 'Stop'
$env:TMP = $env:TEMP = $env:TMPDIR = (Resolve-Path target\release\hip_tmp).Path
$env:HIP_PATH = 'C:\Program Files\AMD\ROCm\7.1\'
foreach ($dll in 'amdhip64_7.dll','amd_comgr_3.dll','nc_engine_kernels.dll') { if (!(Test-Path "target/release/$dll")) {throw $dll} }
$env:AMD_LOG_LEVEL = '0'
$log = "target\$Label.stdout"
$err = "target\$Label.stderr"
$watch = [Diagnostics.Stopwatch]::StartNew()
$options = @{}
if ($Arguments) { $options.ArgumentList = $Arguments }
if ($env:NCE_CHAT_INPUT -and $Arguments -contains '--chat') {
    $options.RedirectStandardInput = (Resolve-Path -LiteralPath $env:NCE_CHAT_INPUT).Path
}
$process = Start-Process -FilePath $Program @options -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
$handle = $process.Handle
$offset=0
$estimate = $Seconds
do {
    $ended = $process.WaitForExit(5000)
    if (!$ended) {
        $process.Refresh()
        $peakWS = [Math]::Max([long]$peakWS, $process.PeakWorkingSet64)
        $peakCommit = [Math]::Max([long]$peakCommit, $process.PeakPagedMemorySize64)
    }
    $elapsed = $watch.Elapsed.TotalSeconds
    $lines = @(Get-Content -Encoding UTF8 $log | Select-Object -Skip $offset)
    $offset += $lines.Count
    foreach ($line in $lines) {
        Write-Output $line
        if ($line -match '\[load ETA\].*?([0-9.]+) GB/s') { $workRate = "$($Matches[1]) GB/s GPU upload" }
        if ($line -match '\[cold\] .*?([0-9.]+) GB/s') { $workRate = "$($Matches[1]) GB/s cold read" }
        if ($line -match 'prefill ETA\] (\d+)/(\d+) \(([0-9.]+) tok/s') {
            $workRate="$($Matches[3]) tok/s"
            $estimate=$elapsed+([double]$Matches[2]-[double]$Matches[1])/[double]$Matches[3]+3
        }
        if ($line -match 'COMPLETE in') { $workRate = $null }
        if ($line -match 'graph_ms=([0-9.]+)') { $workRate = '{0:F1} tok/s graph' -f (1000.0/[double]$Matches[1]) }
        if ($line -match 'rate=([0-9.]+) tok/s') { $workRate = "$($Matches[1]) tok/s" }
        if ($line -match 'graph_ms=([0-9.]+)') { $graphMs = [double]$Matches[1] }
        if ($line -match 'selected fast=' -and $graphMs) { $estimate=$elapsed + 1400*$graphMs/1000 + 5 }
        if ($line -match 'sanity=(\d+) prompt=' -and $graphMs) {
            $steps=@(0,1150,940,490)
            $estimate=$elapsed + $steps[[int]$Matches[1]]*$graphMs/1000 + 3
        }
        if ($line -match 'unseen=(\d+) n=128 .*? mean=([0-9.]+)') { $estimate=$elapsed + (3-[int]$Matches[1])*165*[double]$Matches[2]/1000 }
        if ($line -match 'tok_s=([0-9.]+)') { $workRate = "$($Matches[1]) tok/s held-out" }
        if ($line -match 'tensors=(\d+)/(\d+)' -and [double]$Matches[1] -gt 0) {
            $estimate = $elapsed * [double]$Matches[2] / [double]$Matches[1]
        }
        if ($line -match 'rate=([0-9.]+) tensors/s remaining_s=([0-9.]+)') {
            $workRate="$($Matches[1]) tensors/s"
            $estimate=$elapsed+[double]$Matches[2]
        }
        if ($line -match 'rate=([0-9.]+) layers/s remaining_s=([0-9.]+)') {
            $workRate="$($Matches[1]) layers/s"
            $estimate=$elapsed+[double]$Matches[2]+10
        }
        if ($line -match 'progress=(\d+)/(\d+) rate=([0-9.]+)' -and [double]$Matches[3] -gt 0) {
            $estimate = $elapsed + ([double]$Matches[2]-[double]$Matches[1]) / [double]$Matches[3]
        }
    }
    if (!$ended) {
        $rem = [Math]::Max(5.0, $estimate - $elapsed)
        $io = (Get-Item $log).Length + (Get-Item $err).Length
        $rate = '{0:F1} log B/s' -f ($io / $elapsed)
        if ($Label -like 'pack*' -and (Test-Path models\stage3c.nchonk)) {
            $rate = '{0:F1} MB/s' -f ((Get-Item models\stage3c.nchonk).Length / 1e6 / $elapsed)
        }
        if ($Label -like 'build*' -or $Label -like 'test*') {
            $rate = '{0:F2} crates/s' -f (@(Select-String 'Compiling ' $err).Count / $elapsed)
        }
        if ($workRate) { $rate=$workRate }
        Write-Output ('[ETA {0}] elapsed={1:F1}s | {2} | remaining {3:mm\:ss} | est. finish {4:HH:mm:ss}' -f $Label,$elapsed,$rate,[TimeSpan]::FromSeconds($rem),(Get-Date).AddSeconds($rem))
    }
} while (!$ended)
Write-Output "[measured] peak_ws=$peakWS peak_paged=$peakCommit"
Add-Content $log "[measured] peak_ws=$peakWS peak_paged=$peakCommit"
Get-Content -Encoding UTF8 $err
$process.WaitForExit()
$process.Refresh()
if ($null -eq $process.ExitCode) { throw 'No child exit status' }
exit $process.ExitCode
