# Puts the site on the internet through a Cloudflare Tunnel: installs cloudflared in the VM as a Windows service
# (starts at boot, nobody signs in) with the tunnel token from the Cloudflare dashboard, and adds the public URL to
# the server's links. Run elevated on the host. The token file is deleted afterwards (the service keeps the token).
#   .\install-cloudflared.ps1 -PublicUrl https://reader.example.com
param(
    [Parameter(Mandatory)][string]$PublicUrl,
    [string]$VMName = "ElvenReader-Pilot",
    [string]$Credential = "E:\Hyper-V\ElvenReader-Pilot\guest-credential.xml",
    [string]$TokenFile = "E:\Hyper-V\ElvenReader-Pilot\cloudflared-token.txt",
    [string]$Msi = "E:\Hyper-V\ElvenReader-Pilot\cloudflared-windows-amd64.msi"
)
$ErrorActionPreference = "Stop"
$raw = Get-Content $TokenFile -Raw
# The file may hold just the token or the dashboard's whole command ("cloudflared.exe service install eyJ...").
$m = [regex]::Match($raw, 'eyJ[A-Za-z0-9_\-=]{40,}')
if (-not $m.Success) { throw "$TokenFile doesn't hold a tunnel token (the eyJ... string)." }
$token = $m.Value
if ((Get-AuthenticodeSignature $Msi).Status -ne "Valid") { throw "$Msi is not validly signed." }
$cred = Import-Clixml $Credential
Copy-VMFile -Name $VMName -SourcePath $Msi -DestinationPath "C:\Transfer\cloudflared.msi" -CreateFullPath -FileSource Host -Force

Invoke-Command -VMName $VMName -Credential $cred -ArgumentList $token, $PublicUrl -ScriptBlock {
    param($token, $url)
    $ErrorActionPreference = "Continue"
    $p = Start-Process msiexec.exe -ArgumentList "/i", "C:\Transfer\cloudflared.msi", "/qn", "/norestart" -Wait -PassThru
    "msi exit $($p.ExitCode)"
    Remove-Item C:\Transfer\cloudflared.msi
    $exe = @("C:\Program Files (x86)\cloudflared\cloudflared.exe", "C:\Program Files\cloudflared\cloudflared.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    & $exe --version
    if (Get-Service cloudflared -ErrorAction SilentlyContinue) { & $exe service uninstall 2>&1 | Out-Null; Start-Sleep 3 }
    & $exe service install $token 2>&1 | Select-Object -Last 2
    Start-Sleep 10
    sc.exe failure cloudflared reset= 86400 actions= restart/10000/restart/30000/restart/60000 | Out-Null
    $s = Get-Service cloudflared
    "cloudflared service: $($s.Status) $($s.StartType)"

    $cfg = "C:\ElvenReader\server\data\config.json"
    $c = Get-Content $cfg -Raw | ConvertFrom-Json
    $c.extra_urls = @(@($c.extra_urls) + $url | Where-Object { $_ } | Select-Object -Unique)
    [IO.File]::WriteAllText($cfg, ($c | ConvertTo-Json -Depth 20))
    "extra_urls: $($c.extra_urls -join ', ')"
    Stop-ScheduledTask "ElvenReader server" -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match "elvenreader_server" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep 3
    Start-ScheduledTask "ElvenReader server"
} | Write-Host
Remove-Item $TokenFile
Write-Host "Token file deleted. $PublicUrl should answer within a minute."
