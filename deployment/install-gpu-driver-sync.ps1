# Installs the GPU driver sync (gpu-driver-sync.ps1) on the host: a SYSTEM task at boot and every 30 minutes. Run
# elevated. The VM's current driver is recorded as synced, so this changes nothing until the host's driver updates.
param([string]$StateFile = "E:\Hyper-V\ElvenReader\gpu-driver.txt")
$ErrorActionPreference = "Stop"
$dir = "C:\Program Files\ElvenReaderGpuSync"
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item (Join-Path $PSScriptRoot "gpu-driver-sync.ps1") "$dir\gpu-driver-sync.ps1" -Force
icacls $dir /inheritance:r /grant:r "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-32-545:(OI)(CI)RX" /Q | Out-Null
icacls "$dir\*" /reset /Q | Out-Null

if (-not (Test-Path $StateFile)) {
    $gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match "NVIDIA" } | Select-Object -First 1
    $pkg = Split-Path (Split-Path (($gpu.InstalledDisplayDrivers -split ",")[0])) -Leaf
    [IO.File]::WriteAllText($StateFile, $pkg)
    Write-Host "Recorded the VM's driver as $pkg"
}

$name = "ElvenReader GPU driver sync"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$dir\gpu-driver-sync.ps1`" -StateFile `"$StateFile`""
$boot = New-ScheduledTaskTrigger -AtStartup; $boot.Delay = "PT2M"
$every = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(5) -RepetitionInterval (New-TimeSpan -Minutes 30)
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
Register-ScheduledTask -TaskName $name -Action $action -Trigger $boot, $every -Settings $settings `
    -Principal (New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest) `
    -Description "Copies the host's NVIDIA driver into the ElvenReader VM after a driver update (GPU-P)." -Force | Out-Null
& "$dir\gpu-driver-sync.ps1" -StateFile $StateFile -DryRun
Write-Host "Installed '$name'. Log: C:\ProgramData\ElvenReaderGpuSync\gpu-driver-sync.log"
