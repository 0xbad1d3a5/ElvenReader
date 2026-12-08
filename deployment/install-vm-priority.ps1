# Installs vm-priority.ps1 on the host: a SYSTEM task that runs it whenever a VM starts (Hyper-V-Worker event
# 18500), and runs it now. Run elevated.
$ErrorActionPreference = "Stop"
$dir = "C:\Program Files\ElvenReaderVmPriority"
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item (Join-Path $PSScriptRoot "vm-priority.ps1") "$dir\vm-priority.ps1" -Force
icacls $dir /inheritance:r /grant:r "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-32-545:(OI)(CI)RX" /Q | Out-Null
icacls "$dir\*" /reset /Q | Out-Null

$trigger = Get-CimClass -ClassName MSFT_TaskEventTrigger -Namespace Root/Microsoft/Windows/TaskScheduler | New-CimInstance -ClientOnly
$trigger.Enabled = $true
$trigger.Delay = "PT10S"  # vmmem appears as the VM starts
$trigger.Subscription = '<QueryList><Query Id="0" Path="Microsoft-Windows-Hyper-V-Worker-Admin">' +
    '<Select Path="Microsoft-Windows-Hyper-V-Worker-Admin">*[System[EventID=18500]]</Select></Query></QueryList>'
$name = "ElvenReader VM priority"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$dir\vm-priority.ps1`""
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 2) -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Principal (New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest) `
    -Description "Runs the ElvenReader VM below normal CPU priority, so the host goes first when it is busy." -Force | Out-Null
& "$dir\vm-priority.ps1"
Write-Host "Installed '$name' (runs when a VM starts)."
