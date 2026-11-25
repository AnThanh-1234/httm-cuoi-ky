$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$reference = 'nguynphanthnhanswd6/titans-factmix-retrieval-run/1'
$workspace = Split-Path $PSScriptRoot
$destination = Join-Path $workspace 'result/factmix-retrieval'
$models = Join-Path $PSScriptRoot 'factmix-fix/web/models'
$log = Join-Path $PSScriptRoot 'factmix-run-progress.log'
$kaggle = (Get-Command kaggle -CommandType Application).Source
$deadline = (Get-Date).AddHours(8)

function Write-Status([string] $message) {
    Add-Content -LiteralPath $log -Value "$(Get-Date -Format s) $message" -Encoding UTF8
}

try {
    $tokenLine = Get-Content -LiteralPath (Join-Path $workspace '.env') |
        Where-Object { $_ -match '^\s*(?:export\s+)?kaggle_key_2\s*=' } | Select-Object -First 1
    if (-not $tokenLine) { throw 'kaggle_key_2 missing' }
    $env:KAGGLE_API_TOKEN = ($tokenLine -split '=', 2)[1].Trim().Trim('"').Trim("'")
    while ((Get-Date) -lt $deadline) {
        $status = (& $kaggle kernels status $reference 2>&1 | Out-String).Trim()
        Write-Status $status
        if ($LASTEXITCODE -eq 0 -and $status -match 'KernelWorkerStatus\.(ERROR|CANCEL|FAILED)') {
            New-Item -ItemType Directory -Path $destination -Force | Out-Null
            & $kaggle kernels logs $reference | Set-Content -LiteralPath (Join-Path $destination 'job-error.log') -Encoding UTF8
            throw "Kaggle ended with $status"
        }
        if ($LASTEXITCODE -eq 0 -and $status -match 'KernelWorkerStatus\.COMPLETE') {
            $download = (& $kaggle kernels output $reference -q -p $destination 2>&1 | Out-String).Trim()
            $ok = $LASTEXITCODE -eq 0
            $required = @('titans_factmix_candidate.pt', 'eval_factmix_candidate.json', 'titans_factmix_candidate.log',
                          'web_case_731.csv', 'web_case_731.json', 'factmix_ab_trials.csv',
                          'factmix_ab_summary.csv', 'factmix_ab_summary.json')
            foreach ($name in $required) {
                $file = Get-Item -LiteralPath (Join-Path $destination $name) -ErrorAction SilentlyContinue
                if (-not $file -or $file.Length -le 0) { $ok = $false }
            }
            if ($ok) {
                $web = Get-Content -LiteralPath (Join-Path $destination 'web_case_731.json') -Raw -Encoding UTF8 | ConvertFrom-Json
                $benchmark = Get-Content -LiteralPath (Join-Path $destination 'factmix_ab_summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($web.results.Count -lt 80 -or $benchmark.results.Count -lt 20) {
                    throw 'The exported reports have fewer rows than expected'
                }
                Copy-Item -LiteralPath (Join-Path $destination 'titans_factmix_candidate.pt') -Destination $models -Force
                Write-Status "Downloaded and verified reports in $destination; installed the candidate in $models"
                exit 0
            }
            Write-Status "Download incomplete, will retry. $download"
        }
        Start-Sleep -Seconds 55
    }
    throw 'Kaggle polling deadline elapsed'
} catch {
    Write-Status $_.ToString()
    exit 1
}
