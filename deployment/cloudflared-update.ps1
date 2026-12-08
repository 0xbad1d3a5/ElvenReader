# Keeps cloudflared up to date in the VM: on Windows it doesn't update itself, and Cloudflare supports only versions
# from the last year. Runs as SYSTEM daily at 04:30 in the VM (scheduled task "cloudflared update", installed by
# configure-guest.ps1). When GitHub has a newer release, its MSI is downloaded, checked to be signed by Cloudflare,
# and installed; the tunnel is down for a few seconds. Log: C:\ProgramData\ElvenReaderMaint\cloudflared-update.log.
#   -Check: download and check the latest release without installing it.
param([switch]$Check)
$ErrorActionPreference = "Stop"
$LogDir = "C:\ProgramData\ElvenReaderMaint"
New-Item -ItemType Directory -Force $LogDir | Out-Null
function Log($m) {
    $f = Join-Path $LogDir "cloudflared-update.log"
    if ((Test-Path $f) -and (Get-Item $f).Length -gt 1MB) { Move-Item $f "$f.old" -Force }
    Add-Content $f "$(Get-Date -Format s) $m"
    Write-Host $m
}
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $exe = @("C:\Program Files (x86)\cloudflared\cloudflared.exe", "C:\Program Files\cloudflared\cloudflared.exe") |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    $current = [version]([regex]::Match((& $exe --version 2>&1 | Out-String), '\d+\.\d+\.\d+').Value)
    $release = Invoke-RestMethod https://api.github.com/repos/cloudflare/cloudflared/releases/latest -UseBasicParsing `
        -Headers @{ "User-Agent" = "ElvenReader-cloudflared-update" }
    $latest = [version]($release.tag_name -replace '^v', '')
    if ($latest -le $current -and -not $Check) { exit 0 }

    $msi = Join-Path $env:TEMP "cloudflared-$latest.msi"
    Invoke-WebRequest "https://github.com/cloudflare/cloudflared/releases/download/$($release.tag_name)/cloudflared-windows-amd64.msi" `
        -OutFile $msi -UseBasicParsing
    $sig = Get-AuthenticodeSignature $msi
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch 'O="?Cloudflare, Inc\.') {
        Remove-Item $msi; throw "the $latest MSI isn't validly signed by Cloudflare ($($sig.Status): $($sig.SignerCertificate.Subject))"
    }
    if ($Check) { Remove-Item $msi; Log "check: installed $current, latest $latest, signed by Cloudflare"; exit 0 }

    Log "updating cloudflared $current -> $latest"
    Stop-Service cloudflared
    $p = Start-Process msiexec.exe -ArgumentList "/i", "`"$msi`"", "/qn", "/norestart" -Wait -PassThru
    Remove-Item $msi
    Start-Service cloudflared
    $now = [regex]::Match((& $exe --version 2>&1 | Out-String), '\d+\.\d+\.\d+').Value
    Log "msiexec exit $($p.ExitCode); cloudflared $now, service $((Get-Service cloudflared).Status)"
} catch {
    Log "failed: $_"
    if ((Get-Service cloudflared -ErrorAction SilentlyContinue).Status -ne "Running") { Start-Service cloudflared -ErrorAction SilentlyContinue }
    exit 1
}
