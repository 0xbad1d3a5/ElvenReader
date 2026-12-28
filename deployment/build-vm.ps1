# Builds the ElvenReader VM (GPU-P). Run elevated after Hyper-V is enabled and the PC restarted.
# Windows is applied straight onto the VHDX (no installer UI), the host's NVIDIA driver is copied in the way GPU-P
# needs (HostDriverStore), and an unattend file makes a local account and skips OOBE. Logs to build-vm.log.
# Next: setup-guest.ps1. A second VM, to try a rebuild next to the real one:
#   .\build-vm.ps1 -Name ElvenReader-Test -Dir D:\Hyper-V\ElvenReader-Test -Iso <path>
param(
    [string]$Name = "ElvenReader",
    [string]$Dir = "D:\Hyper-V\ElvenReader",
    [string]$Iso = (Join-Path $Dir "Win11_26H2_x64_en-us.iso")  # from microsoft.com/software-download/windows11
)
$ErrorActionPreference = "Stop"
$Vhdx  = Join-Path $Dir "$Name.vhdx"
$User  = "eradmin"
$Computer = $Name.ToUpper()
if ($Computer.Length -gt 15) { $Computer = $Computer.Substring(0, 15).TrimEnd("-") }  # Windows' limit
New-Item -ItemType Directory -Force $Dir | Out-Null
Start-Transcript -Path (Join-Path $Dir "build-vm.log") -Force | Out-Null
try {
    if (-not (Get-Command New-VM -ErrorAction SilentlyContinue)) { throw "Hyper-V cmdlets missing: restart the PC first." }
    if (Get-VM -Name $Name -ErrorAction SilentlyContinue) { throw "VM $Name already exists." }
    if (-not (Test-Path $Iso)) { throw "No Windows ISO at $Iso." }
    # The NVIDIA driver package the host uses now (gpu-driver-sync.ps1 keeps the VM's copy matching it later).
    $gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match "NVIDIA" } | Select-Object -First 1
    $NvDir = Split-Path (Split-Path (($gpu.InstalledDisplayDrivers -split ",")[0])) -Leaf
    if ($NvDir -notlike "nv_disp*") { throw "can't find the host's NVIDIA driver package" }

    # Lets the (non-elevated) session manage this VM afterwards; takes effect at the next sign-in.
    $me = "$env:USERDOMAIN\$env:USERNAME"
    if (-not (Get-LocalGroupMember "Hyper-V Administrators" -ErrorAction SilentlyContinue | Where-Object Name -eq $me)) {
        Add-LocalGroupMember -Group "Hyper-V Administrators" -Member $me
    }
    "Partitionable GPUs:"; Get-VMHostPartitionableGpu | Format-List Name, ValidPartitionCounts, PartitionCount | Out-String

    # Guest account: random password, kept DPAPI-encrypted for this Windows user only.
    $pw = -join ((48..57) + (65..90) + (97..122) | Get-Random -Count 20 | ForEach-Object { [char]$_ })
    New-Object PSCredential("$Computer\$User", (ConvertTo-SecureString $pw -AsPlainText -Force)) |
        Export-Clixml (Join-Path $Dir "guest-credential.xml")

    # Disk: GPT with EFI, MSR and Windows partitions.
    New-VHD -Path $Vhdx -SizeBytes 200GB -Dynamic | Out-Null
    $disk = Mount-VHD -Path $Vhdx -Passthru | Get-Disk
    Initialize-Disk -Number $disk.Number -PartitionStyle GPT
    $efi = New-Partition -DiskNumber $disk.Number -Size 260MB -GptType "{c12a7328-f81f-11d2-ba4b-00a0c93ec93b}"
    Format-Volume -Partition $efi -FileSystem FAT32 -NewFileSystemLabel EFI -Confirm:$false | Out-Null
    New-Partition -DiskNumber $disk.Number -Size 16MB -GptType "{e3c9e316-0b5c-4db8-817d-f92df00215ae}" | Out-Null
    $win = New-Partition -DiskNumber $disk.Number -UseMaximumSize -AssignDriveLetter
    Format-Volume -Partition $win -FileSystem NTFS -NewFileSystemLabel Windows -Confirm:$false | Out-Null
    $efi | Add-PartitionAccessPath -AssignDriveLetter
    $efi = Get-Partition -DiskNumber $disk.Number -PartitionNumber $efi.PartitionNumber
    $W = "$($win.DriveLetter):"; $S = "$($efi.DriveLetter):"

    # Windows 11 Pro from the ISO.
    $isoVol = Mount-DiskImage -ImagePath $Iso -PassThru | Get-Volume
    $wim = Get-ChildItem "$($isoVol.DriveLetter):\sources" -Include install.wim, install.esd -Recurse | Select-Object -First 1
    $index = (Get-WindowsImage -ImagePath $wim.FullName | Where-Object ImageName -eq "Windows 11 Pro").ImageIndex
    "Applying $($wim.Name) index $index to $W"
    Expand-WindowsImage -ImagePath $wim.FullName -Index $index -ApplyPath "$W\" | Out-Null
    Dismount-DiskImage -ImagePath $Iso | Out-Null
    bcdboot "$W\Windows" /s $S /f UEFI | Out-Host

    # GPU-P: the guest loads the host's driver from HostDriverStore; the user-mode libraries go in System32.
    $store = "$W\Windows\System32\HostDriverStore\FileRepository"
    New-Item -ItemType Directory -Force $store | Out-Null
    Copy-Item "C:\Windows\System32\DriverStore\FileRepository\$NvDir" $store -Recurse -Force
    Get-ChildItem C:\Windows\System32 -Filter "nv*" -File | ForEach-Object {
        if (-not (Test-Path "$W\Windows\System32\$($_.Name)")) { Copy-Item $_.FullName "$W\Windows\System32\" }
    }
    Get-ChildItem C:\Windows\SysWOW64 -Filter "nv*" -File | ForEach-Object {
        if (-not (Test-Path "$W\Windows\SysWOW64\$($_.Name)")) { Copy-Item $_.FullName "$W\Windows\SysWOW64\" }
    }

    # Unattended first boot: computer name, a local admin, no OOBE, sign in automatically a few times (setup only:
    # afterwards delete C:\Windows\Panther\unattend.xml, which holds the password, and turn auto-logon off).
    $u = @"
<?xml version="1.0" encoding="utf-8"?>
<unattend xmlns="urn:schemas-microsoft-com:unattend" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
  <settings pass="specialize">
    <component name="Microsoft-Windows-Shell-Setup" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS">
      <ComputerName>$Computer</ComputerName>
      <TimeZone>Pacific Standard Time</TimeZone>
    </component>
  </settings>
  <settings pass="oobeSystem">
    <component name="Microsoft-Windows-International-Core" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS">
      <InputLocale>en-US</InputLocale><SystemLocale>en-US</SystemLocale><UILanguage>en-US</UILanguage><UserLocale>en-US</UserLocale>
    </component>
    <component name="Microsoft-Windows-Shell-Setup" processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS">
      <OOBE>
        <HideEULAPage>true</HideEULAPage><HideOnlineAccountScreens>true</HideOnlineAccountScreens>
        <HideWirelessSetupInOOBE>true</HideWirelessSetupInOOBE><HideLocalAccountScreen>true</HideLocalAccountScreen>
        <HideOEMRegistrationScreen>true</HideOEMRegistrationScreen><ProtectYourPC>3</ProtectYourPC>
      </OOBE>
      <UserAccounts>
        <LocalAccounts>
          <LocalAccount wcm:action="add">
            <Name>$User</Name><Group>Administrators</Group>
            <Password><Value>$pw</Value><PlainText>true</PlainText></Password>
          </LocalAccount>
        </LocalAccounts>
      </UserAccounts>
      <AutoLogon>
        <Enabled>true</Enabled><Username>$User</Username><LogonCount>3</LogonCount>
        <Password><Value>$pw</Value><PlainText>true</PlainText></Password>
      </AutoLogon>
    </component>
  </settings>
</unattend>
"@
    New-Item -ItemType Directory -Force "$W\Windows\Panther" | Out-Null
    Set-Content -Path "$W\Windows\Panther\unattend.xml" -Value $u -Encoding UTF8
    Dismount-VHD -Path $Vhdx

    # The VM: Gen 2, Secure Boot and a virtual TPM (Windows 11), static memory, no checkpoints (GPU-P can't save state).
    # 8 GB and 8 processors: the speech model works on the GPU and analysis runs on the 170HX. Analysing on this PC
    # (llm_backend "local") needs 24 GB: its model's experts are kept in RAM.
    New-VM -Name $Name -Generation 2 -MemoryStartupBytes 8GB -VHDPath $Vhdx -SwitchName "Default Switch" -Path $Dir | Out-Null
    Set-VM -Name $Name -ProcessorCount 8 -StaticMemory -CheckpointType Disabled -AutomaticStopAction ShutDown `
        -AutomaticStartAction Nothing -GuestControlledCacheTypes $true -LowMemoryMappedIoSpace 1GB -HighMemoryMappedIoSpace 32GB
    Set-VMFirmware -VMName $Name -SecureBootTemplate MicrosoftWindows
    Set-VMKeyProtector -VMName $Name -NewLocalKeyProtector
    Enable-VMTPM -VMName $Name
    Add-VMGpuPartitionAdapter -VMName $Name
    Enable-VMIntegrationService -VMName $Name -Name "Guest Service Interface"   # copies files in (deploy.ps1 uses it)
    "GPU partition:"; Get-VMGpuPartitionAdapter -VMName $Name | Format-List | Out-String
    Start-VM -Name $Name
    "STARTED"
} catch {
    "ERROR: $_"
    "$($_.ScriptStackTrace)"
    if ($Vhdx -and (Get-VHD $Vhdx -ErrorAction SilentlyContinue).Attached) { Dismount-VHD $Vhdx }
    Dismount-DiskImage -ImagePath $Iso -ErrorAction SilentlyContinue | Out-Null
} finally { Stop-Transcript | Out-Null }
