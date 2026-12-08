# Keeps the "170HX" WireGuard tunnel up (it carries book analysis to the inference server). Runs as SYSTEM at boot
# and every 5 minutes (scheduled task "WireGuard 170HX watchdog"). After a hard crash the tunnel's network adapter
# can be left behind and the tunnel then fails to start ("The object already exists"): orphaned WireGuard adapters
# are removed and the tunnel installed again. Log: C:\ProgramData\WireGuardWatchdog\watchdog.log.
$Tunnel  = "170HX"
$Probe   = @{ Host = "10.8.0.4"; Port = 7777 }      # the 170HX's llama-swap-queue
$Wg      = "C:\Program Files\WireGuard\wireguard.exe"
$Config  = "C:\Program Files\WireGuard\Data\Configurations\$Tunnel.conf.dpapi"
$Service = "WireGuardTunnel`$$Tunnel"
$LogDir  = "C:\ProgramData\WireGuardWatchdog"
$State   = Join-Path $LogDir "state.json"
New-Item -ItemType Directory -Force $LogDir | Out-Null
function Log($m) {
    $f = Join-Path $LogDir "watchdog.log"
    if ((Test-Path $f) -and (Get-Item $f).Length -gt 1MB) { Move-Item $f "$f.old" -Force }
    Add-Content $f "$(Get-Date -Format s) $m"
}
function Reachable { $c = New-Object Net.Sockets.TcpClient
    try { return $c.ConnectAsync($Probe.Host, $Probe.Port).Wait(4000) -and $c.Connected } catch { return $false } finally { $c.Dispose() } }
function Remove-Orphans {
    # A running tunnel's adapter is Up; a WireGuard adapter in any other state belongs to no running tunnel.
    $live = Get-NetAdapter | Where-Object { $_.InterfaceDescription -like "WireGuard Tunnel*" -and $_.Status -eq "Up" } |
        ForEach-Object InterfaceDescription
    Get-PnpDevice -Class Net -ErrorAction SilentlyContinue | Where-Object { $_.FriendlyName -like "WireGuard Tunnel*" -and $_.FriendlyName -notin $live } |
        ForEach-Object { Log "removing orphaned adapter '$($_.FriendlyName)' ($($_.InstanceId))"; pnputil /remove-device "$($_.InstanceId)" | Out-Null }
}
function Set-Recovery { sc.exe failure $Service reset= 86400 actions= restart/30000/restart/60000/restart/300000 | Out-Null }

$st = if (Test-Path $State) { Get-Content $State -Raw | ConvertFrom-Json } else { [pscustomobject]@{ fails = 0; last = "" } }
$svc = Get-Service $Service -ErrorAction SilentlyContinue
if ($svc -and $svc.Status -eq "Running") {
    if (Reachable) { $st.fails = 0 }
    else {
        $st.fails++
        # The server can be down by itself; restart the tunnel after 3 failed checks (15 min), then every hour at most.
        $since = if ($st.last) { ((Get-Date) - [datetime]$st.last).TotalMinutes } else { 999 }
        if ($st.fails -ge 3 -and $since -ge 60) {
            Log "tunnel up but $($Probe.Host):$($Probe.Port) unreachable for $($st.fails) checks: restarting it"
            Restart-Service $Service -Force -ErrorAction SilentlyContinue
            $st.last = (Get-Date).ToString("s")
        }
    }
} else {
    if (-not (Test-Path $Config)) { Log "no configuration for '$Tunnel' ($Config): nothing to do"; exit 1 }
    Log "tunnel service $(if ($svc) { $svc.Status } else { 'missing' }): bringing it up"
    if ($svc) { Start-Service $Service -ErrorAction SilentlyContinue; Start-Sleep 5; $svc.Refresh() }
    if (-not $svc -or $svc.Status -ne "Running") {
        & $Wg /uninstalltunnelservice $Tunnel 2>$null; Start-Sleep 3
        Remove-Orphans
        & $Wg /installtunnelservice $Config; Start-Sleep 8
    }
    $svc = Get-Service $Service -ErrorAction SilentlyContinue
    if ($svc -and $svc.Status -eq "Running") { Set-Recovery; Log "tunnel up; 170HX reachable: $(Reachable)" }
    else { Log "tunnel still down after reinstall" }
}
$st | ConvertTo-Json | Set-Content $State
