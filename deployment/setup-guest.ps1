# Prepares a VM made by build-vm.ps1 for deploy.ps1: network, runtimes, uv and ffmpeg, the standard account that runs
# the server, and its scheduled task. Run elevated on the host once Windows in the VM has started; safe to run again
# (the service account then gets a new password). Afterwards:
#   .\deploy.ps1                      the code, and the server's Python packages
#   .\setup-guest.ps1 -Engines       the speech engines and their weights (about 25 GB of downloads)
#   .\configure-guest.ps1            updates, permissions and headless tuning
#   .\install-vm-network-acl.ps1     keeps the VM off the home network
param(
    [string]$VMName = "ElvenReader",
    [string]$Dir = "D:\Hyper-V\ElvenReader",
    [string]$GuestIp = "192.168.250.10",
    [string]$HostIp = "192.168.250.1",
    [string]$SwitchName = "ElvenReader-NAT",
    [string]$UvVersion = "0.13.13",
    [switch]$Engines
)
$ErrorActionPreference = "Stop"
$cred = Import-Clixml (Join-Path $Dir "guest-credential.xml")

# PowerShell Direct answers once Windows has finished its first boot (a few minutes after build-vm.ps1).
$t0 = Get-Date
while ($true) {
    try { Invoke-Command -VMName $VMName -Credential $cred -ScriptBlock { 1 } | Out-Null; break }
    catch { if (((Get-Date) - $t0).TotalMinutes -gt 20) { throw "The VM doesn't answer: $_" }; Start-Sleep 10 }
}

if ($Engines) {
    # In a process of its own with its output in files: over remoting, uv's progress on stderr would count as errors.
    Invoke-Command -VMName $VMName -Credential $cred -ScriptBlock {
        $ErrorActionPreference = "Stop"
        foreach ($s in "setup-engines", "download-models") {
            $log = "C:\Transfer\$s.log"
            # Twice at most: both go on where they stopped, and one crashed build or dropped download is worth a retry.
            for ($try = 1; ; $try++) {
                "$(Get-Date -Format T) $s.ps1 (log: $log)"
                $p = Start-Process powershell.exe -PassThru -NoNewWindow -WorkingDirectory C:\ElvenReader\server `
                    -RedirectStandardOutput $log -RedirectStandardError "$log.err" `
                    -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "C:\ElvenReader\server\$s.ps1"
                $null = $p.Handle  # or ExitCode stays empty
                $p.WaitForExit()
                if ($p.ExitCode -eq 0) { break }
                $why = "$s.ps1 failed ($($p.ExitCode)): $((Get-Content "$log.err" -Tail 15) -join "`n")"
                if ($try -ge 2) { throw $why }
                "$why`nTrying once more."
            }
        }
        "$(Get-Date -Format T) engines ready"
    } | Write-Host
    return
}

# The internal network the VM shares with the host, with NAT to the internet.
if (-not (Get-VMSwitch -Name $SwitchName -ErrorAction SilentlyContinue)) {
    New-VMSwitch -Name $SwitchName -SwitchType Internal | Out-Null
    New-NetIPAddress -InterfaceAlias "vEthernet ($SwitchName)" -IPAddress $HostIp -PrefixLength 24 | Out-Null
}
if (-not (Get-NetNat -Name $SwitchName -ErrorAction SilentlyContinue)) {
    New-NetNat -Name $SwitchName -InternalIPInterfaceAddressPrefix ($HostIp -replace '\.\d+$', '.0/24') | Out-Null
}
Connect-VMNetworkAdapter -VMName $VMName -SwitchName $SwitchName

# The server's account: a random password, kept DPAPI-encrypted for this Windows user only.
$pw = -join ((48..57) + (65..90) + (97..122) | Get-Random -Count 24 | ForEach-Object { [char]$_ })
$svc = New-Object PSCredential("elvenreader", (ConvertTo-SecureString $pw -AsPlainText -Force))
$svc | Export-Clixml (Join-Path $Dir "service-credential.xml")

Invoke-Command -VMName $VMName -Credential $cred -ArgumentList $GuestIp, $HostIp, $UvVersion, $svc -ScriptBlock {
    param($ip, $gw, $uvVersion, $svc)
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

    # The first sign-in (automatic, from build-vm.ps1's unattend file) finishes Windows' own setup: until then Task
    # Scheduler queues tasks of ordinary accounts, for good. The file holds the administrator's password.
    $wl = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon"
    if ((Get-ItemProperty $wl).AutoAdminLogon -eq "1") {
        for ($i = 0; -not (Get-Process explorer -ErrorAction SilentlyContinue); $i++) {
            if ($i -ge 180) { throw "Windows didn't finish its first sign-in" }; Start-Sleep 5
        }
        Start-Sleep 20
        "first sign-in: done"
    }
    Remove-Item C:\Windows\Panther\unattend.xml -Force -ErrorAction SilentlyContinue
    # Windows expires passwords after 42 days by default, which would lock the host's scripts out.
    Set-LocalUser $env:USERNAME -PasswordNeverExpires $true

    $if = (Get-NetAdapter | Where-Object Status -eq "Up" | Select-Object -First 1).ifIndex
    if (-not (Get-NetIPAddress -InterfaceIndex $if -IPAddress $ip -ErrorAction SilentlyContinue)) {
        Set-NetIPInterface -InterfaceIndex $if -Dhcp Disabled
        Get-NetIPAddress -InterfaceIndex $if -AddressFamily IPv4 -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false
        Get-NetRoute -InterfaceIndex $if -DestinationPrefix "0.0.0.0/0" -ErrorAction SilentlyContinue | Remove-NetRoute -Confirm:$false
        New-NetIPAddress -InterfaceIndex $if -IPAddress $ip -PrefixLength 24 -DefaultGateway $gw | Out-Null
    }
    Set-DnsClientServerAddress -InterfaceIndex $if -ServerAddresses "1.1.1.1", "8.8.8.8"
    for ($i = 0; -not (Resolve-DnsName github.com -ErrorAction SilentlyContinue); $i++) {
        if ($i -ge 20) { throw "no internet in the VM" }; Start-Sleep 3
    }
    "network: $ip, gateway $gw"

    New-Item -ItemType Directory -Force C:\Transfer, C:\Tools\uv, C:\Tools\ffmpeg, C:\ElvenReader\server | Out-Null
    function Fetch($url, $out) { Invoke-WebRequest $url -OutFile $out -UseBasicParsing }
    function Assert-Hash($file, $expected) {
        if ((Get-FileHash $file).Hash -ne $expected) { throw "$file doesn't match its published checksum" }
    }

    # torch needs the Visual C++ runtime.
    if (-not (Test-Path C:\Windows\System32\msvcp140.dll) -or -not (Test-Path C:\Windows\System32\vcruntime140_1.dll)) {
        Fetch "https://aka.ms/vs/17/release/vc_redist.x64.exe" C:\Transfer\vc_redist.x64.exe
        $sig = Get-AuthenticodeSignature C:\Transfer\vc_redist.x64.exe
        if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "O=Microsoft Corporation") { throw "vc_redist.x64.exe isn't signed by Microsoft" }
        $p = Start-Process C:\Transfer\vc_redist.x64.exe -ArgumentList "/install", "/quiet", "/norestart" -Wait -PassThru
        if ($p.ExitCode -notin 0, 1638, 3010) { throw "vc_redist failed ($($p.ExitCode))" }
        Remove-Item C:\Transfer\vc_redist.x64.exe
    }
    "Visual C++ runtime: installed"

    if (-not (Test-Path C:\Tools\uv\uv.exe)) {
        $u = "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-x86_64-pc-windows-msvc.zip"
        Fetch $u C:\Transfer\uv.zip
        Fetch "$u.sha256" C:\Transfer\uv.sha256
        Assert-Hash C:\Transfer\uv.zip (((Get-Content C:\Transfer\uv.sha256 -Raw).Trim() -split "\s+")[0])
        Expand-Archive C:\Transfer\uv.zip C:\Tools\uv -Force
    }
    if (-not (Test-Path C:\Tools\ffmpeg\ffmpeg.exe)) {
        $u = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest"
        $zip = "ffmpeg-master-latest-win64-gpl.zip"
        Fetch "$u/$zip" "C:\Transfer\$zip"
        Fetch "$u/checksums.sha256" C:\Transfer\ffmpeg.sha256
        $line = Get-Content C:\Transfer\ffmpeg.sha256 | Where-Object { $_ -match "\s\*?$([regex]::Escape($zip))$" } | Select-Object -First 1
        Assert-Hash "C:\Transfer\$zip" (($line -split "\s+")[0])
        Expand-Archive "C:\Transfer\$zip" C:\Transfer\ffmpeg -Force
        Get-ChildItem C:\Transfer\ffmpeg -Recurse -Include ffmpeg.exe, ffprobe.exe | Copy-Item -Destination C:\Tools\ffmpeg
    }
    Remove-Item C:\Transfer\uv.*, C:\Transfer\ffmpeg* -Recurse -Force -ErrorAction SilentlyContinue
    [Environment]::SetEnvironmentVariable("UV_CACHE_DIR", "C:\Tools\uv\cache", "Machine")
    [Environment]::SetEnvironmentVariable("UV_PYTHON_INSTALL_DIR", "C:\Tools\uv\python", "Machine")
    $path = [Environment]::GetEnvironmentVariable("Path", "Machine")
    foreach ($d in "C:\Tools\uv", "C:\Tools\ffmpeg") { if (($path -split ";") -notcontains $d) { $path = "$($path.TrimEnd(';'));$d" } }
    [Environment]::SetEnvironmentVariable("Path", $path, "Machine")
    "tools: $(& C:\Tools\uv\uv.exe --version); $((& C:\Tools\ffmpeg\ffmpeg.exe -version)[0])"

    # The server's Python; deploy.ps1 installs the packages into it.
    $env:UV_CACHE_DIR = "C:\Tools\uv\cache"; $env:UV_PYTHON_INSTALL_DIR = "C:\Tools\uv\python"
    if (-not (Test-Path C:\ElvenReader\server\.venv\Scripts\python.exe)) {
        $p = Start-Process C:\Tools\uv\uv.exe -ArgumentList "venv", "--python", "3.12", "C:\ElvenReader\server\.venv" -Wait -PassThru -NoNewWindow `
            -RedirectStandardError C:\Transfer\venv.log
        if ($p.ExitCode -ne 0) { throw "uv venv failed: $(Get-Content C:\Transfer\venv.log -Raw)" }
    }

    if (Get-LocalUser $svc.UserName -ErrorAction SilentlyContinue) { Set-LocalUser $svc.UserName -Password $svc.Password }
    else { New-LocalUser $svc.UserName -Password $svc.Password -Description "Runs the ElvenReader server" | Out-Null }
    Set-LocalUser $svc.UserName -PasswordNeverExpires $true
    if (-not (Get-LocalGroupMember Users -Member $svc.UserName -ErrorAction SilentlyContinue)) { Add-LocalGroupMember Users -Member $svc.UserName }
    # Until lock-guest-acls.ps1 (configure-guest.ps1) narrows it, the server may change its folder: the first start fills it.
    icacls C:\ElvenReader /grant "$($svc.UserName):(OI)(CI)M" /Q | Out-Null

    # The right to run tasks with nobody signed in ("Log on as a batch job"): registering the task doesn't grant it.
    $sid = (Get-LocalUser $svc.UserName).SID.Value
    $inf = "C:\Transfer\rights.inf"
    secedit.exe /export /cfg $inf /areas USER_RIGHTS /quiet
    $rights = Get-Content $inf
    $names = "$sid|$([regex]::Escape($svc.UserName))"
    if (-not ($rights | Where-Object { $_ -match "^SeBatchLogonRight\s*=.*($names)(,|$)" })) {
        $rights -replace '^(SeBatchLogonRight\s*=.*)$', "`$1,*$sid" | Set-Content $inf -Encoding Unicode
        secedit.exe /configure /db C:\Transfer\rights.sdb /cfg $inf /areas USER_RIGHTS /quiet
        if ($LASTEXITCODE -ne 0) { throw "couldn't grant the batch logon right (secedit exit $LASTEXITCODE)" }
    }
    Remove-Item C:\Transfer\rights.* -Force -ErrorAction SilentlyContinue

    # Starts at boot with nobody signed in.
    $action = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory C:\ElvenReader\server `
        -Argument '-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "C:\ElvenReader\server\run-service.ps1"'
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -StartWhenAvailable `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
    Register-ScheduledTask -TaskName "ElvenReader server" -Action $action -Trigger (New-ScheduledTaskTrigger -AtStartup) -Settings $settings `
        -User "$env:COMPUTERNAME\$($svc.UserName)" -Password $svc.GetNetworkCredential().Password -Force `
        -Description "ElvenReader server, started at boot without anyone signing in." | Out-Null
    "task 'ElvenReader server': at startup, as $($svc.UserName)"

    Get-NetFirewallRule -DisplayName "ElvenReader from host" -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName "ElvenReader from host" -Direction Inbound -Protocol TCP -LocalPort 3950 -RemoteAddress $gw -Action Allow | Out-Null
    "firewall: TCP 3950 from $gw only"
} | Write-Host

function Restart-Guest {
    Write-Host "Restarting the VM..."
    $booted = { (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString("o") }
    $before = Invoke-Command -VMName $VMName -Credential $cred -ScriptBlock $booted
    Invoke-Command -VMName $VMName -Credential $cred -ScriptBlock { shutdown.exe /r /t 0 }
    $t0 = Get-Date
    do {
        if (((Get-Date) - $t0).TotalMinutes -gt 10) { throw "The VM didn't come back after its restart." }
        Start-Sleep 5
        $now = try { Invoke-Command -VMName $VMName -Credential $cred -ScriptBlock $booted } catch { $null }
    } until ($now -and $now -ne $before)
    Start-Sleep 20  # an automatic sign-in would show by then
}
$adminSignedIn = { [bool](Get-Process explorer -ErrorAction SilentlyContinue) }

# Nobody stays signed in from here on. Windows keeps the password for its automatic sign-ins as an LSA secret, and
# turns them back on while one is in progress, so this is done after a restart, and checked after another.
Restart-Guest
Invoke-Command -VMName $VMName -Credential $cred -ScriptBlock {
    $ErrorActionPreference = "Stop"
    $wl = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon"
    Set-ItemProperty $wl AutoAdminLogon "0"
    Remove-ItemProperty $wl DefaultPassword, AutoLogonCount -ErrorAction SilentlyContinue
    Add-Type @"
using System; using System.Runtime.InteropServices;
public static class Lsa {
    [StructLayout(LayoutKind.Sequential)] struct Str { public ushort Len, Max; public IntPtr Buf; }
    [StructLayout(LayoutKind.Sequential)] struct Attr { public int Len; public IntPtr Root, Name; public int Flags; public IntPtr Sd, Qos; }
    [DllImport("advapi32")] static extern uint LsaOpenPolicy(IntPtr system, ref Attr attr, int access, out IntPtr policy);
    [DllImport("advapi32")] static extern uint LsaStorePrivateData(IntPtr policy, ref Str key, IntPtr data);
    [DllImport("advapi32")] static extern uint LsaClose(IntPtr policy);
    public static uint Delete(string name) {
        var a = new Attr(); a.Len = Marshal.SizeOf(a); IntPtr h;
        uint r = LsaOpenPolicy(IntPtr.Zero, ref a, 0x20, out h); if (r != 0) return r;
        var k = new Str { Buf = Marshal.StringToHGlobalUni(name), Len = (ushort)(name.Length * 2), Max = (ushort)(name.Length * 2 + 2) };
        r = LsaStorePrivateData(h, ref k, IntPtr.Zero); Marshal.FreeHGlobal(k.Buf); LsaClose(h); return r;
    }
}
"@
    $r = [Lsa]::Delete("DefaultPassword")
    if ($r -notin 0, 3221225524) { throw "couldn't delete the saved sign-in password (0x$('{0:X}' -f $r))" }  # or there was none
}
Restart-Guest
if (Invoke-Command -VMName $VMName -Credential $cred -ScriptBlock $adminSignedIn) { throw "The administrator is still signed in automatically." }
Write-Host "automatic sign-in: off"
Write-Host "Ready. Next: .\deploy.ps1 -VMName $VMName -Credential `"$(Join-Path $Dir 'guest-credential.xml')`""
