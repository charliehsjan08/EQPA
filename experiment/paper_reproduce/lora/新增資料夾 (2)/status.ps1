$ErrorActionPreference = 'Stop'
$pidFile = Join-Path $PSScriptRoot 'training_process.json'
if (Test-Path -LiteralPath $pidFile) {
    $info = Get-Content -LiteralPath $pidFile -Raw | ConvertFrom-Json
    $process = Get-Process -Id $info.pid -ErrorAction SilentlyContinue
    $active = $process -and $process.StartTime.ToUniversalTime().ToString('o') -eq $info.started_utc
    Write-Output "PID $($info.pid); active: $active"
}
$summaryFile = Join-Path $PSScriptRoot 'runs\full\summary.json'
if (Test-Path -LiteralPath $summaryFile) { Get-Content -LiteralPath $summaryFile -Raw }
else {
    $progressFile = Join-Path $PSScriptRoot 'runs\full\progress.json'
    if (Test-Path -LiteralPath $progressFile) { Get-Content -LiteralPath $progressFile -Raw }
    if ($info) {
        $logFile = Join-Path $PSScriptRoot $info.stdout
        if (Test-Path -LiteralPath $logFile) { Get-Content -LiteralPath $logFile -Tail 5 }
    }
}
