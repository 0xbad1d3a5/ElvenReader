# Deploys this working tree's code (not deployment\ itself) to the ElvenReader VM: no .git, no data, no models. The VM keeps its own data
# (server\data), models and environments; its code (C:\ElvenReader) is replaced, the server's own environment is
# brought up to date and the server restarted. Run from an elevated PowerShell (or as a member of Hyper-V
# Administrators). Engine environments are not touched: after changing engine-locks\, run setup-engines.ps1 in the VM.
#   .\deploy.ps1
#   .\deploy.ps1 -VMName ElvenReader-Pilot -Credential E:\Hyper-V\ElvenReader-Pilot\guest-credential.xml
param(
    [string]$VMName = "ElvenReader-Pilot",
    [string]$Credential = "E:\Hyper-V\ElvenReader-Pilot\guest-credential.xml",
    [int]$WaitSeconds = 600
)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot
$cred = Import-Clixml $Credential
$tar = Join-Path $env:TEMP "elvenreader-deploy.tar"

Write-Host "Packing $repo (code only)..."
tar.exe -cf $tar -C $repo --exclude ./.git --exclude ./deployment --exclude ./models --exclude ./server/data --exclude ./server/.venv `
    --exclude ./.worktrees --exclude ./build.log --exclude "__pycache__" --exclude ".pytest_cache" .
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
Write-Host "  $([int]((Get-Item $tar).Length / 1MB)) MB"
Copy-VMFile -Name $VMName -SourcePath $tar -DestinationPath "C:\Transfer\deploy.tar" -CreateFullPath -FileSource Host -Force
Remove-Item $tar

Invoke-Command -VMName $VMName -Credential $cred -ScriptBlock {
    $ErrorActionPreference = "Continue"
    $root = "C:\ElvenReader"
    Stop-ScheduledTask "ElvenReader server" -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match "elvenreader_server" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep 3
    # Everything but the VM's own state: models (and engine venvs), server\data, server\.venv.
    Get-ChildItem $root -Force | Where-Object { $_.Name -notin "models", "server" } | Remove-Item -Recurse -Force
    Get-ChildItem "$root\server" -Force | Where-Object { $_.Name -notin "data", ".venv" -and $_.Name -notlike "data.before-*" } |
        Remove-Item -Recurse -Force
    tar.exe -xf C:\Transfer\deploy.tar -C $root
    Remove-Item C:\Transfer\deploy.tar
    $p = Start-Process C:\Tools\uv\uv.exe -ArgumentList "pip", "install", "--python", "$root\server\.venv\Scripts\python.exe", "-e", "$root\server" `
        -Wait -PassThru -NoNewWindow -RedirectStandardError "$root\deploy-pip.log"
    if ($p.ExitCode -ne 0) { "WARNING: pip install exit $($p.ExitCode) (see $root\deploy-pip.log)" }
    icacls $root /grant "elvenreader:(OI)(CI)M" /T /Q | Out-Null
    Start-ScheduledTask "ElvenReader server"
    "code deployed; .git in the VM: $(Test-Path "$root\.git")"
} | Write-Host

Write-Host "Waiting for the server..."
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt $WaitSeconds) {
    try { $v = (Invoke-RestMethod http://127.0.0.1:3950/api/ping -TimeoutSec 3).version; Write-Host "Up ($v) after $([int]((Get-Date) - $t0).TotalSeconds) s."; exit 0 }
    catch { Start-Sleep 3 }
}
throw "The server did not answer within $WaitSeconds s: check C:\ElvenReader\server\data\service.log in the VM."
