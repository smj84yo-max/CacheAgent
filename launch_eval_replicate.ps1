$cmd = 'cmd.exe /c "cd /d F:\CacheAgent && F:\python3.10\python.exe lora_eval.py --seed 1797271000 --seeds 3 --out F:\CacheAgentTrain\lora_eval_replicate.json > F:\CacheAgentTrain\eval-v2-replicate.log 2>&1"'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd}
Write-Output ("ReturnValue=" + $r.ReturnValue + " ProcessId=" + $r.ProcessId)
