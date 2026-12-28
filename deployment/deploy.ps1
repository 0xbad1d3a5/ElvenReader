# Deploys this working tree's code (not deployment\ itself) to the ElvenReader VM: no .git, no data, no models. The VM keeps its own data
# (server\data), models and environments. Only files that differ are replaced, and the site stays up unless the change needs a restart:
#   - the page (server\elvenreader_server\web\) and files outside the server package (README, docs, scripts, engine-locks, tests) go live
#     without a restart; open pages show "ElvenReader was updated - tap to reload";
#   - Python code (server\elvenreader_server\) restarts only the server process (about 15-20 s down): the speech model's worker
#     keeps running and the restarted server takes it over, so no model reload (unless the engine code itself changed). server\
#     pyproject.toml also reinstalls the server's environment and restarts everything;
#   - -Restart forces a restart anyway (for instance after changing run-service.ps1).
# Run from an elevated PowerShell (or as a member of Hyper-V Administrators). Engine environments are not touched: after changing
# engine-locks\, run setup-engines.ps1 in the VM.
#   .\deploy.ps1
#   .\deploy.ps1 -Restart
#   .\deploy.ps1 -VMName ElvenReader -Credential D:\Hyper-V\ElvenReader\guest-credential.xml
param(
    [string]$VMName = "ElvenReader",
    [string]$Credential = "D:\Hyper-V\ElvenReader\guest-credential.xml",
    [int]$WaitSeconds = 600,
    [switch]$Restart
)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot
$cred = Import-Clixml $Credential
$tar = Join-Path $env:TEMP "elvenreader-deploy.tar"

Write-Host "Packing $repo (code only)..."
tar.exe -cf $tar -C $repo --exclude ./.git --exclude ./deployment --exclude ./models --exclude ./server/data --exclude ./server/.venv `
    --exclude ./.worktrees --exclude ./build.log --exclude "__pycache__" --exclude ".pytest_cache" --exclude "*.egg-info" .
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
Write-Host "  $([int]((Get-Item $tar).Length / 1MB)) MB"
Copy-VMFile -Name $VMName -SourcePath $tar -DestinationPath "C:\Transfer\deploy.tar" -CreateFullPath -FileSource Host -Force
Remove-Item $tar

$result = Invoke-Command -VMName $VMName -Credential $cred -ArgumentList $Restart.IsPresent -ScriptBlock {
    param($forceRestart)
    $ErrorActionPreference = "Stop"
    $root = "C:\ElvenReader"
    $stage = "C:\Transfer\deploy"
    if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
    New-Item -ItemType Directory $stage | Out-Null
    tar.exe -xf C:\Transfer\deploy.tar -C $stage
    if ($LASTEXITCODE -ne 0) { throw "tar -x failed" }
    Remove-Item C:\Transfer\deploy.tar

    # Relative paths of the code files under $dir, leaving out the VM's own state: models (and engine venvs), server\data,
    # server\.venv, the editable install's egg-info and Python's caches.
    function CodeFiles($dir) {
        $tops = Get-ChildItem $dir -Force | Where-Object { $_.Name -notin "models", "server", "deploy-pip.log" }
        $tops += Get-ChildItem "$dir\server" -Force -ErrorAction SilentlyContinue | Where-Object {
            $_.Name -notin "data", ".venv" -and $_.Name -notlike "data.before-*" -and $_.Name -notlike "*.egg-info" }
        $files = @{}
        foreach ($t in $tops) {
            $items = if ($t.PSIsContainer) { Get-ChildItem $t.FullName -Recurse -File -Force } else { $t }
            foreach ($f in $items) {
                $rel = $f.FullName.Substring($dir.Length + 1)
                if ($rel -notmatch '(^|\\)(__pycache__|\.pytest_cache)(\\|$)') { $files[$rel] = $f }
            }
        }
        $files
    }
    $new = CodeFiles $stage
    $old = CodeFiles $root
    $changed = @($new.Keys | Where-Object {
        -not $old.ContainsKey($_) -or $old[$_].Length -ne $new[$_].Length -or
        (Get-FileHash $old[$_].FullName).Hash -ne (Get-FileHash $new[$_].FullName).Hash } | Sort-Object)
    $removed = @($old.Keys | Where-Object { -not $new.ContainsKey($_) } | Sort-Object)

    $code = { param($p) $p -eq "server\pyproject.toml" -or
        ($p -like "server\elvenreader_server\*" -and $p -notlike "server\elvenreader_server\web\*") }
    $pip = $changed -contains "server\pyproject.toml" -or -not (Get-ChildItem "$root\server" -Filter "*.egg-info" -Directory)
    $running = (Get-ScheduledTask "ElvenReader server").State -eq "Running"
    $restart = $forceRestart -or $pip -or -not $running -or @(@($changed) + @($removed) | Where-Object { & $code $_ }).Count -gt 0
    # A code change restarts only the server process: run-service.ps1 starts it again 10 s later, and it takes over the
    # speech model's worker, still loaded (engines\manager.py). Reinstalling its environment, -Restart, or a stopped task
    # stop everything instead, workers too.
    $full = $forceRestart -or $pip -or -not $running
    if ($restart -and $running) {
        if ($full) { Stop-ScheduledTask "ElvenReader server" -ErrorAction SilentlyContinue }
        Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
            $_.CommandLine -match "elvenreader_server" -and ($full -or $_.CommandLine -notmatch "engines\.worker") } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Start-Sleep 1
    }
    # Each file is copied next to its target (so it inherits the folder's permissions) and renamed over it, so a request never
    # reads half a file.
    foreach ($rel in $changed) {
        $target = Join-Path $root $rel
        New-Item -ItemType Directory (Split-Path $target) -Force | Out-Null
        Copy-Item $new[$rel].FullName "$target.deploying" -Force
        for ($try = 1; ; $try++) {
            try { Move-Item "$target.deploying" $target -Force; break }
            catch { if ($try -ge 20) { throw }; Start-Sleep -Milliseconds 250 }  # the server may be reading it right now
        }
    }
    foreach ($rel in $removed) {
        Remove-Item (Join-Path $root $rel) -Force
        $d = Split-Path (Join-Path $root $rel)
        while ($d.Length -gt $root.Length -and -not (Get-ChildItem $d -Force)) { Remove-Item $d -Force; $d = Split-Path $d }
    }
    Remove-Item $stage -Recurse -Force
    if ($pip) {
        $p = Start-Process C:\Tools\uv\uv.exe -ArgumentList "pip", "install", "--python", "$root\server\.venv\Scripts\python.exe", "-e", "$root\server" `
            -Wait -PassThru -NoNewWindow -RedirectStandardError "$root\deploy-pip.log"
        if ($p.ExitCode -ne 0) { Write-Warning "pip install exit $($p.ExitCode) (see $root\deploy-pip.log)" }
    }
    if ($restart -and $full) { Start-ScheduledTask "ElvenReader server" }
    [pscustomobject]@{ Changed = $changed; Removed = $removed; Restarted = $restart; Pip = $pip; Git = (Test-Path "$root\.git") }
}

if (-not $result.Changed -and -not $result.Removed) { Write-Host "Nothing changed." }
$result.Changed | ForEach-Object { Write-Host "  updated  $_" }
$result.Removed | ForEach-Object { Write-Host "  removed  $_" }
if ($result.Pip) { Write-Host "Server environment reinstalled." }
if ($result.Git) { Write-Warning ".git exists in the VM's C:\ElvenReader" }
if (-not $result.Restarted) { Write-Host "Deployed without a restart: the site stayed up."; exit 0 }

Write-Host "Restarted the server; waiting for it..."
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt $WaitSeconds) {
    # Asked inside the VM: this PC's port 3950 is forwarded to the real VM, whichever one was deployed to.
    $v = Invoke-Command -VMName $VMName -Credential $cred -ErrorAction SilentlyContinue -ScriptBlock {
        try { (Invoke-RestMethod http://127.0.0.1:3950/api/ping -TimeoutSec 3).version } catch { }
    }
    if ($v) { Write-Host "Up ($v) after $([int]((Get-Date) - $t0).TotalSeconds) s."; exit 0 }
    Start-Sleep 3
}
throw "The server did not answer within $WaitSeconds s: check C:\ElvenReader\server\data\service.log in the VM."