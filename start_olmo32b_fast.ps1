# Dedicated local experiment server; does not change global Ollama settings.
param([ValidateSet('f16','q8_0')][string]$CacheType='q8_0')
$ErrorActionPreference = 'Stop'
$serverUrl = 'http://127.0.0.1:11435'
try {
    $null = Invoke-RestMethod "$serverUrl/api/version" -TimeoutSec 2
    Write-Output "Experiment server already responds at $serverUrl"
    exit 0
} catch { }
$exe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw 'Ollama executable not found.' }
$logDir = Join-Path $PSScriptRoot 'results\olmo32b_speed_20261013'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$env:OLLAMA_HOST = '127.0.0.1:11435'
$env:OLLAMA_NUM_PARALLEL = '2'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_KEEP_ALIVE = '30m'
$env:OLLAMA_KV_CACHE_TYPE = $CacheType
$logPrefix = if ($CacheType -eq 'f16') { 'parallel_server' } else { 'parallel_q8_server' }
$process = Start-Process -FilePath $exe -ArgumentList 'serve' -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logDir "$logPrefix.stdout.log") `
    -RedirectStandardError (Join-Path $logDir "$logPrefix.stderr.log")
@{pid=$process.Id;url=$serverUrl;parallel=2;cache_type=$CacheType} | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $logDir 'parallel_server.json')
Write-Output "Started experiment server PID $($process.Id) at $serverUrl"
