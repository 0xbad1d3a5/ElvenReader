# Keeps the VM's GPU driver the same as the host's. GPU-P needs the host's NVIDIA driver package inside the VM
# (System32\HostDriverStore\FileRepository) plus its user-mode libraries (System32 / SysWOW64): after the host's driver
# updates (the NVIDIA app or Windows Update), the VM's copy no longer matches and speech stops working. Runs as SYSTEM
# at boot and every 30 minutes (scheduled task "ElvenReader GPU driver sync", install-gpu-driver-sync.ps1). When the
# host's driver package changed since the last sync, it shuts the VM down, copies the new package into its disk
# offline, and starts it again (a few minutes down; the speech model then reloads). Otherwise it does nothing.
#   -DryRun: only report what would happen (the VM keeps running).
param(
    [string]$VMName = "ElvenReader",
    [string]$StateFile = "E:\Hyper-V\ElvenReader\gpu-driver.txt",
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$LogDir = "C:\ProgramData\ElvenReaderGpuSync"
New-Item -ItemType Directory -Force $LogDir | Out-Null
function Log($m) {
    $f = Join-Path $LogDir "gpu-driver-sync.log"
    if ((Test-Path $f) -and (Get-Item $f).Length -gt 1MB) { Move-Item $f "$f.old" -Force }
    Add-Content $f "$(Get-Date -Format s) $m"
    Write-Host $m
}

# The host's driver package: the FileRepository folder the NVIDIA GPU's driver is loaded from.
$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match "NVIDIA" } | Select-Object -First 1
if (-not $gpu) { Log "no NVIDIA GPU on the host"; exit 1 }
$path = ($gpu.InstalledDisplayDrivers -split ",")[0]
$pkg = Split-Path (Split-Path $path) -Leaf
$src = "C:\Windows\System32\DriverStore\FileRepository\$pkg"
if ($pkg -notlike "nv_disp*" -or -not (Test-Path $src)) { Log "can't find the host's driver package ($path)"; exit 1 }
$synced = if (Test-Path $StateFile) { (Get-Content $StateFile -Raw).Trim() } else { "" }
if ($synced -eq $pkg -and -not $DryRun) { exit 0 }

Log "host driver $pkg ($($gpu.DriverVersion)); the VM has '$synced'"
# Only NVIDIA's own files: System32 also holds Microsoft files named nv* (NvAgent.dll, nvspinfo.exe).
$libs = foreach ($d in "System32", "SysWOW64") {
    Get-ChildItem "C:\Windows\$d" -Filter "nv*" -File | Where-Object { $_.VersionInfo.CompanyName -eq "NVIDIA Corporation" } |
        ForEach-Object { [pscustomobject]@{ Dir = $d; File = $_ } }
}
if ($DryRun) {
    Log "dry run: would copy $pkg and $(@($libs).Count) libraries ($((@($libs) | ForEach-Object { $_.File.Name }) -join ', '))"
    exit 0
}

$vm = Get-VM $VMName
$wasRunning = $vm.State -ne "Off"
if ($wasRunning) {
    Log "shutting the VM down"
    Stop-VM $VMName -Force:$false
    $t0 = Get-Date
    while ((Get-VM $VMName).State -ne "Off") {
        if (((Get-Date) - $t0).TotalMinutes -gt 10) { Log "the VM didn't shut down in 10 minutes; trying again later"; exit 1 }
        Start-Sleep 5
    }
}
$vhd = (Get-VMHardDiskDrive $VMName | Select-Object -First 1).Path
$mounted = $false
try {
    $disk = Mount-VHD -Path $vhd -Passthru | Get-Disk
    $mounted = $true
    Start-Sleep 2
    $win = Get-Partition -DiskNumber $disk.Number | Where-Object { $_.DriveLetter -and (Test-Path "$($_.DriveLetter):\Windows\System32") } |
        Select-Object -First 1
    if (-not $win) {
        $win = Get-Partition -DiskNumber $disk.Number | Sort-Object Size -Descending | Select-Object -First 1
        $win | Add-PartitionAccessPath -AssignDriveLetter
        $win = Get-Partition -DiskNumber $disk.Number -PartitionNumber $win.PartitionNumber
    }
    $W = "$($win.DriveLetter):"
    # The VM's disk is untrusted here: a junction or link planted in it (by anyone who took the VM over) could send
    # this SYSTEM script's deletes and copies onto the host. Every folder written to, and every file replaced, must
    # be a plain one; old driver folders are removed with rmdir, which deletes a junction without following it.
    $noLink = {
        param($p)
        if ((Test-Path -LiteralPath $p) -and ((Get-Item -LiteralPath $p -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "refusing to write through a link or junction in the VM's disk: $p"
        }
    }
    $store = "$W\Windows\System32\HostDriverStore\FileRepository"
    foreach ($p in "$W\Windows", "$W\Windows\System32", "$W\Windows\SysWOW64", "$W\Windows\System32\HostDriverStore", $store) {
        & $noLink $p
    }
    New-Item -ItemType Directory -Force $store | Out-Null
    Get-ChildItem -LiteralPath $store -Force | Where-Object Name -like "nv_disp*" | ForEach-Object {
        Log "removing $($_.Name)"; cmd.exe /c rmdir /s /q "`"$($_.FullName)`"" }
    if (Get-ChildItem -LiteralPath $store -Force | Where-Object Name -like "nv_disp*") { throw "couldn't remove the old driver folders" }
    foreach ($l in $libs) { & $noLink "$W\Windows\$($l.Dir)\$($l.File.Name)" }
    Copy-Item $src $store -Recurse -Force
    foreach ($l in $libs) { Copy-Item $l.File.FullName "$W\Windows\$($l.Dir)\" -Force }
    Log "copied $pkg and $(@($libs).Count) libraries into the VM"
    [IO.File]::WriteAllText($StateFile, $pkg)
} catch {
    Log "failed: $_"
} finally {
    if ($mounted) { Dismount-VHD -Path $vhd }
    if ($wasRunning) { Start-VM $VMName; Log "VM started" }
}
