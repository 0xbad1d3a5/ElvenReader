# Deployment: ElvenReader in a Hyper-V VM

The site runs in a Windows 11 VM on this PC. The PC itself keeps only the git repo (code, tests) and the
scripts here. The VM has the books, voices, settings, models and engine environments; it has no git.

```
Browser ──> this PC :3950 ── port forward ──> VM 192.168.250.10:3950 (ElvenReader, RTX 5080 via GPU-P)
VM ──> 192.168.250.1:9292 ── port forward ──> 10.8.0.4:9292 (170HX, through the "170HX" WireGuard tunnel)
```

| Script | What it does |
|---|---|
| `deploy.ps1` | Copies this working tree's code (no `.git`, `deployment\`, data or models) into `C:\ElvenReader` in the VM, updates the server's environment and restarts it. Run elevated. |
| `build-vm.ps1` | How the VM was made: Windows 11 Pro applied from the official ISO onto a VHDX, the host's NVIDIA driver copied in for GPU-P, an unattended local account, Gen 2 + Secure Boot + vTPM, a GPU partition. Edit the paths and `$NvDir` (the driver folder under `DriverStore\FileRepository`) first. |
| `wg-watchdog.ps1`, `install-watchdog.ps1` | Keep the 170HX tunnel up: a SYSTEM task at boot and every 5 minutes restarts or reinstalls it, removing adapters a crash left behind (what took it down on Nov 20, 2026). |

**The VM** (`ElvenReader-Pilot`): 12 vCPU, 24 GB, 200 GB on `E:\Hyper-V\ElvenReader-Pilot`, starts and stops with
the PC. Network: an internal switch `ElvenReader-NAT` (host 192.168.250.1, VM 192.168.250.10, NAT
192.168.250.0/24). The host forwards `0.0.0.0:3950` to the VM and `192.168.250.1:9292` to the 170HX
(`netsh interface portproxy show v4tov4`); a host firewall rule lets only the VM reach that port.

**Inside the VM**: code in `C:\ElvenReader`, data in `C:\ElvenReader\server\data`, models in `C:\ElvenReader\models`,
uv and its Pythons in `C:\Tools\uv`, ffmpeg in `C:\Tools\ffmpeg` (both on the machine PATH). The server runs as the
standard user `elvenreader` from the scheduled task "ElvenReader server" at startup: nobody signs in. Its
`llm_remote_url` is `http://192.168.250.1:9292/v1`.

**Credentials**: `guest-credential.xml` (the VM's admin, `erpilot`) and `service-credential.xml` (`elvenreader`)
in `E:\Hyper-V\ElvenReader-Pilot`, encrypted for the host user who made them (DPAPI). Never in the repo.

**Maintenance**: Hyper-V Manager → Connect (sign in as `ER-PILOT\erpilot`), or
`Enter-PSSession -VMName ElvenReader-Pilot -Credential (Import-Clixml E:\Hyper-V\ElvenReader-Pilot\guest-credential.xml)`.
After a host NVIDIA driver update, copy the new `nv_dispig.inf_amd64_*` folder into the VM's
`C:\Windows\System32\HostDriverStore\FileRepository` (and the `nv*` files of System32) and restart the VM. After
changing `server\engine-locks\`, run `setup-engines.ps1` in the VM.
