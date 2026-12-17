# Pause all queued GPU work: stop the shell chains first (so nothing new starts), then the Python workers, then Ollama.
$chains = Get-CimInstance Win32_Process -Filter "Name='bash.exe'" | Where-Object { $_.CommandLine -match 'steer_resume\.sh|round2_chain\.sh|resume_all\.sh|round2_nowait\.sh|v160_then_rt\.sh|v160_ab\.sh|ragtruth_chain\.sh|resume_night\.sh' }
foreach ($c in $chains) { taskkill /PID $c.ProcessId /T /F | Out-Null; "stopped chain $($c.ProcessId)" }
Start-Sleep -Seconds 3
$py = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'gen_dev\.py|steer_vector\.py|steer_round\.py|judge_dev\.py|lock_ab\.py' }
foreach ($p in $py) { taskkill /PID $p.ProcessId /T /F | Out-Null; "stopped python $($p.ProcessId)" }
$ol = Get-Content 'C:\Users\psypc2\Documents\GitHub\agentic-law\results\olmo32b_speed_20261013\parallel_server.json' -Raw | ConvertFrom-Json
if (Get-Process -Id $ol.pid -ErrorAction SilentlyContinue) { taskkill /PID $ol.pid /T /F | Out-Null; "stopped experiment server $($ol.pid)" }
"paused at $(Get-Date -Format HH:mm)"
