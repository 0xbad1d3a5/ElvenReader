# Gives the host priority over the VM for CPU: the VM's processors run as threads of its vmmem process, scheduled
# by Windows itself (client Hyper-V's root scheduler, where Set-VMProcessor's weights and caps don't apply), so
# vmmem runs below normal priority. When the host is busy (a game) it goes first; when it isn't, the VM still gets
# every core it asks for. vmmem is made again each time the VM starts: install-vm-priority.ps1 runs this then.
param([string]$VMName = "ElvenReader", [string]$Priority = "BelowNormal")
$ErrorActionPreference = "Stop"
$id = (Get-VM -Name $VMName).Id.ToString()
# Get-Process can't read vmmem's user; CIM can: NT VIRTUAL MACHINE\<VM id>.
$pids = Get-CimInstance Win32_Process -Filter "Name = 'vmmem'" | Where-Object {
    (Invoke-CimMethod -InputObject $_ -MethodName GetOwner).User -eq $id } | ForEach-Object { $_.ProcessId }
$proc = $pids | ForEach-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue }
if (-not $proc) { Write-Output "$VMName isn't running"; return }
foreach ($p in $proc) {
    if ("$($p.PriorityClass)" -ne $Priority) { $p.PriorityClass = $Priority }
    $p.Refresh()
    Write-Output "$VMName (vmmem $($p.Id)): $($p.PriorityClass)"
}
