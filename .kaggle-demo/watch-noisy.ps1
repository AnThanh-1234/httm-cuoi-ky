$ErrorActionPreference = 'Stop'
$ref = 'nguyenphanthanhan/titans-ttt-noisy-benchmark/1'
$root = Split-Path $PSScriptRoot
$destination = Join-Path $root 'result/noisy'
$log = Join-Path $PSScriptRoot 'noisy-progress.log'
$kaggle = (Get-Command kaggle -CommandType Application).Source

function Write-Status([string] $message) {
    Add-Content -LiteralPath $log -Value "$(Get-Date -Format s) $message"
}

try {
    $deadline = (Get-Date).AddHours(6)
    while ((Get-Date) -lt $deadline) {
        $status = (& $kaggle kernels status $ref 2>&1 | Out-String).Trim()
        Write-Status $status
        if ($LASTEXITCODE -eq 0) {
            if ($status -match 'KernelWorkerStatus\.(ERROR|CANCEL|FAILED)') {
                throw "Benchmark ended with $status"
            }
            if ($status -match 'KernelWorkerStatus\.COMPLETE') {
                $output = (& $kaggle kernels output $ref -q -p $destination 2>&1 | Out-String).Trim()
                $downloadOk = $LASTEXITCODE -eq 0
                foreach ($name in @('noisy_trials.json','noisy_summary.json','noisy_summary.csv','noisy_rank1.png')) {
                    $file = Get-Item -LiteralPath (Join-Path $destination $name) -ErrorAction SilentlyContinue
                    if (-not $file -or $file.Length -le 0) { $downloadOk = $false }
                }
                if ($downloadOk) {
                    Write-Status "Downloaded all benchmark outputs to $destination"
                    exit 0
                }
                Write-Status "Download will retry. $output"
            }
        }
        Start-Sleep -Seconds 45
    }
    throw 'Kaggle polling deadline elapsed'
} catch {
    Write-Status $_.ToString()
    exit 1
}
