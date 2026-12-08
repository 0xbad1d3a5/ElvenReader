# Makes the VM look after itself: Windows Update installs and restarts at night only and never installs drivers
# (an NVIDIA driver from Windows Update would replace the GPU-P one), and cloudflared updates itself
# (cloudflared-update.ps1, daily 04:30). Also locks the server account out of everything but its data and caches
# (lock-guest-acls.ps1), turns off local_admin, since cloudflared reaches the server on loopback, and tunes the VM
# for running headless (Defender, memory compression, desktop services). Run elevated on the host; safe to run
# again. local_admin takes effect when the server next restarts.
param(
    [string]$VMName = "ElvenReader",
    [string]$Credential = "E:\Hyper-V\ElvenReader\guest-credential.xml",
    [int]$UpdateHour = 3
)
$ErrorActionPreference = "Stop"
$cred = Import-Clixml $Credential
foreach ($f in "cloudflared-update.ps1", "lock-guest-acls.ps1") {
    Copy-VMFile -Name $VMName -SourcePath (Join-Path $PSScriptRoot $f) -DestinationPath "C:\Transfer\$f" -CreateFullPath -FileSource Host -Force
}

Invoke-Command -VMName $VMName -Credential $cred -ArgumentList $UpdateHour -ScriptBlock {
    param($hour)
    $ErrorActionPreference = "Stop"
    $wu = "HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate"
    New-Item "$wu\AU" -Force | Out-Null
    Set-ItemProperty $wu ExcludeWUDriversInQualityUpdate 1 -Type DWord
    # Restarts only outside 05:00-23:00, and updates are installed (then restarted) at $hour every night.
    Set-ItemProperty $wu SetActiveHours 1 -Type DWord
    Set-ItemProperty $wu ActiveHoursStart 5 -Type DWord
    Set-ItemProperty $wu ActiveHoursEnd 23 -Type DWord
    Set-ItemProperty "$wu\AU" NoAutoUpdate 0 -Type DWord
    Set-ItemProperty "$wu\AU" AUOptions 4 -Type DWord
    Set-ItemProperty "$wu\AU" ScheduledInstallDay 0 -Type DWord
    Set-ItemProperty "$wu\AU" ScheduledInstallTime $hour -Type DWord
    "Windows Update: drivers excluded; installs and restarts at ${hour}:00 (never 05:00-23:00)"

    # The updater runs as SYSTEM, so it lives where only administrators and SYSTEM can change it.
    $dir = "C:\Program Files\ElvenReaderMaint"
    New-Item -ItemType Directory -Force $dir | Out-Null
    icacls $dir /inheritance:r /grant:r "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-32-545:(OI)(CI)RX" /Q | Out-Null
    Move-Item C:\Transfer\cloudflared-update.ps1 "$dir\cloudflared-update.ps1" -Force
    Move-Item C:\Transfer\lock-guest-acls.ps1 "$dir\lock-guest-acls.ps1" -Force
    icacls "$dir\*" /reset /Q | Out-Null
    $action = New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$dir\cloudflared-update.ps1`""
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 20) -StartWhenAvailable -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName "cloudflared update" -Action $action -Trigger (New-ScheduledTaskTrigger -Daily -At "04:30") `
        -Settings $settings -Principal (New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest) `
        -Description "Updates cloudflared (the ElvenReader tunnel) to Cloudflare's latest signed release." -Force | Out-Null
    "cloudflared update task: daily 04:30"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$dir\cloudflared-update.ps1" -Check
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$dir\lock-guest-acls.ps1"
    # Edited with Python's json: Windows PowerShell's ConvertTo-Json turns one-item lists into plain values.
    & C:\ElvenReader\server\.venv\Scripts\python.exe -c ("import json, pathlib; p = pathlib.Path(r'C:\ElvenReader\server\data\config.json'); " +
        "c = json.loads(p.read_text(encoding='utf-8-sig')); c['local_admin'] = False; p.write_text(json.dumps(c, indent=2), encoding='utf-8')")
    "local_admin: off (from the server's next restart)"

    # Headless tuning: nobody logs on, the GPU does the work. Memory compression cost more CPU than the server (229 s
    # against 165 s in 10 h) with RAM to spare (it stops at the next restart); Defender scanning the models (weights,
    # Python environments, compiled kernels) cost more still (374 s) and slowed cold model loads. Uploads and data
    # are still scanned. The services are for a desktop: search index, prefetch, printing, sound, telemetry,
    # location, link tracking, Windows AI, themes.
    Add-MpPreference -ExclusionPath "C:\ElvenReader\models"
    Disable-MMAgent -MemoryCompression -ErrorAction SilentlyContinue
    foreach ($svc in "WSearch", "SysMain", "Spooler", "Audiosrv", "AudioEndpointBuilder", "DiagTrack", "lfsvc", "TrkWks",
                     "WSAIFabricSvc", "Themes") {
        if (-not (Get-Service $svc -ErrorAction SilentlyContinue)) { continue }
        sc.exe config $svc start= disabled | Out-Null
        if ($LASTEXITCODE -ne 0) { "  ${svc}: could not be disabled (sc exit $LASTEXITCODE)"; continue }
        Stop-Service $svc -Force -ErrorAction SilentlyContinue
    }
    "headless: Defender skips C:\ElvenReader\models; memory compression off (after a restart); desktop services off"
} | Write-Host
