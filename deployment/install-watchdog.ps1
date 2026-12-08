# Installs the WireGuard 170HX watchdog (wg-watchdog.ps1) on the host. Run elevated.
# The script runs as SYSTEM, so it is copied to Program Files where only administrators and SYSTEM can change it.
$ErrorActionPreference = "Stop"
$dir = "C:\Program Files\WireGuardWatchdog"
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item (Join-Path $PSScriptRoot "wg-watchdog.ps1") "$dir\wg-watchdog.ps1" -Force
# Folder: SYSTEM and Administrators full, Users read; the file inherits that (inheritance flags only on the folder).
icacls $dir /inheritance:r /grant:r "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-32-545:(OI)(CI)RX" /Q | Out-Null
icacls "$dir\*" /reset /Q | Out-Null

$name = "WireGuard 170HX watchdog"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$dir\wg-watchdog.ps1`""
$boot = New-ScheduledTaskTrigger -AtStartup; $boot.Delay = "PT30S"
$every = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 4) -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
Register-ScheduledTask -TaskName $name -Action $action -Trigger $boot, $every -Settings $settings `
    -Principal (New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest) `
    -Description "Keeps the 170HX WireGuard tunnel up (book analysis for ElvenReader)." -Force | Out-Null
sc.exe failure 'WireGuardTunnel$170HX' reset= 86400 actions= restart/30000/restart/60000/restart/300000 | Out-Null
Start-ScheduledTask $name
Write-Host "Installed '$name'. Log: C:\ProgramData\WireGuardWatchdog\watchdog.log"
