# Keeps the VM off the home network: rules on its Hyper-V network adapter (enforced by the host's virtual switch,
# so nothing inside the VM can change them) block every private address range both ways, except the two things the
# VM needs from the host: the host forwarding the site to it (TCP 3950 from the host) and the host forwarding analysis
# to the 170HX (TCP 7777 on the host). The internet stays reachable (Cloudflare, updates, models). Run elevated on the
# host; safe to run again (the rules are replaced). Without them, the VM reaches the router, the PC's shares and
# Remote Desktop, other devices at home and everything behind the PC's VPNs.
#   .\install-vm-network-acl.ps1
#   .\install-vm-network-acl.ps1 -Remove
param(
    [string]$VMName = "ElvenReader",
    [string]$HostIp = "192.168.250.1",  # the host on the VM's internal switch
    [int]$SitePort = 3950,
    [int]$AnalysisPort = 7777,
    [switch]$Remove
)
$ErrorActionPreference = "Stop"
Get-VMNetworkAdapterExtendedAcl -VMName $VMName | Remove-VMNetworkAdapterExtendedAcl
if ($Remove) { Write-Host "Removed the VM's network rules."; exit 0 }

$vm = @{ VMName = $VMName }
# Stateful: the replies come back through the deny rules below. An hour of idle time, because an analysis request
# waits silently while the 170HX loads a model.
Add-VMNetworkAdapterExtendedAcl @vm -Action Allow -Direction Outbound -RemoteIPAddress $HostIp -RemotePort $AnalysisPort `
    -Protocol TCP -Weight 200 -Stateful $true -IdleSessionTimeout 3600
Add-VMNetworkAdapterExtendedAcl @vm -Action Allow -Direction Inbound -RemoteIPAddress $HostIp -LocalPort $SitePort `
    -Protocol TCP -Weight 190 -Stateful $true -IdleSessionTimeout 3600
# ICMP from the gateway (path MTU discovery: "fragmentation needed").
Add-VMNetworkAdapterExtendedAcl @vm -Action Allow -Direction Inbound -RemoteIPAddress $HostIp -Protocol 1 -Weight 180
$private = "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10", "fc00::/7", "fe80::/10"
$w = 100
foreach ($range in $private) {
    Add-VMNetworkAdapterExtendedAcl @vm -Action Deny -Direction Outbound -RemoteIPAddress $range -Weight $w
    Add-VMNetworkAdapterExtendedAcl @vm -Action Deny -Direction Inbound -RemoteIPAddress $range -Weight $w
    $w++
}
Get-VMNetworkAdapterExtendedAcl -VMName $VMName | Sort-Object Direction, Weight -Descending |
    Format-Table Direction, Action, RemoteIPAddress, RemotePort, LocalPort, Protocol, Weight, Stateful -AutoSize | Out-String | Write-Host
