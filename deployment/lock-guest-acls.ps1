# Runs in the VM, as an administrator (configure-guest.ps1 installs and runs it). The server runs as the standard user
# `elvenreader`; this keeps a compromised server from changing anything an administrator or SYSTEM later runs: the
# code, its Python environments, uv and ffmpeg, and the folders deploys and updates are staged in. The server may
# write only to its data and the model caches. Safe to run again.
param([string]$Root = "C:\ElvenReader", [string]$Account = "elvenreader")
$ErrorActionPreference = "Stop"
$admins = New-Object Security.Principal.SecurityIdentifier "S-1-5-32-544"
$rule = {
    param($sid, $rights)
    New-Object Security.AccessControl.FileSystemAccessRule($sid, $rights, "ContainerInherit, ObjectInherit", "None", "Allow")
}
# A folder gets exactly these entries (nothing inherited from C:\, which lets every signed-in user change new
# folders), its contents only inherit them, and everything in it is owned by Administrators (an owner can always
# change a file's permissions).
function Set-Only([string]$path, [object[]]$grants) {
    New-Item -ItemType Directory -Force $path | Out-Null
    $acl = New-Object Security.AccessControl.DirectorySecurity
    $acl.SetAccessRuleProtection($true, $false)
    foreach ($g in $grants) { $acl.AddAccessRule((& $rule $g[0] $g[1])) }
    $acl.SetOwner($admins)
    Set-Acl -LiteralPath $path -AclObject $acl
    icacls "$path\*" /reset /T /C /Q 2>&1 | Out-Null
    icacls $path /setowner "*S-1-5-32-544" /T /C /Q 2>&1 | Out-Null
}
$system = New-Object Security.Principal.SecurityIdentifier "S-1-5-18"
$users = New-Object Security.Principal.SecurityIdentifier "S-1-5-32-545"
$server = (New-Object Security.Principal.NTAccount "$env:COMPUTERNAME\$Account").Translate([Security.Principal.SecurityIdentifier])
$full, $read, $modify = "FullControl", "ReadAndExecute", "Modify"

Set-Only $Root @(@($system, $full), @($admins, $full), @($users, $read))
Set-Only "$Root\server\data" @(@($system, $full), @($admins, $full), @($server, $modify))
foreach ($cache in "hf", "modelscope", "torch", "work") {
    Set-Only "$Root\models\$cache" @(@($system, $full), @($admins, $full), @($users, $read), @($server, $modify))
}
Set-Only "C:\Tools" @(@($system, $full), @($admins, $full), @($users, $read))
Set-Only "C:\Transfer" @(@($system, $full), @($admins, $full))
Set-Only "C:\ProgramData\cloudflared" @(@($system, $full), @($admins, $full))
"permissions: $Account reads the code and tools, and changes only server\data and models\{hf,modelscope,torch,work}"
