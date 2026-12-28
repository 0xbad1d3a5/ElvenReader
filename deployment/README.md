# Deployment: ElvenReader in a Hyper-V VM

The site runs in a Windows 11 VM on this PC. The PC itself keeps only the git repo (code, tests) and the
scripts here. The VM has the books, voices, settings, models and engine environments; it has no git.
To install the server directly on a PC instead, see [docs/setup.md](../docs/setup.md).

```
Browser ──> this PC :3950 ── port forward ──> VM 192.168.250.10:3950 (ElvenReader, RTX 5080 via GPU-P)
VM ──> 192.168.250.1:7777 ── port forward ──> 10.8.0.4:7777 (170HX llama-swap-queue, through the "170HX" WireGuard tunnel)
```

| Script | What it does |
|---|---|
| `deploy.ps1` | Copies this working tree's code (no `.git`, `deployment\`, data or models) into `C:\ElvenReader` in the VM, replacing only the files that differ. The site stays up unless the change needs a restart: the page (`web\`) and files outside the server package go live at once ([how devices get it](#how-an-update-reaches-devices)). Python code restarts only the server process (about 15 s down): the speech model's worker keeps running, and the restarted server takes it over with the model still loaded (unless the engine code under `engines\` changed). `pyproject.toml` also reinstalls the server's environment and restarts everything, workers too, as does `-Restart`. Run elevated. |
| `build-vm.ps1` | How the VM was made: Windows 11 Pro applied from the official ISO onto a VHDX, the host's NVIDIA driver copied in for GPU-P, an unattended local account, Gen 2 + Secure Boot + vTPM, a GPU partition. `-Name`, `-Dir` and `-Iso` make another VM next to the real one. |
| `setup-guest.ps1` | Makes a new VM ready for `deploy.ps1`: fixed address, Visual C++ runtime, uv, ffmpeg, the server's account and its startup task. With `-Engines`, after the first deploy: the speech engines and their weights. |
| `wg-watchdog.ps1`, `install-watchdog.ps1` | Keep the 170HX tunnel up: a SYSTEM task at boot and every 5 minutes restarts or reinstalls it, removing adapters a crash left behind (what took it down on Nov 20, 2026). |
| `gpu-driver-sync.ps1`, `install-gpu-driver-sync.ps1` | Keep the VM's GPU driver matching the host's: a SYSTEM task at boot and every 30 minutes. After a host NVIDIA driver update it shuts the VM down, copies the new driver package and NVIDIA's libraries into its disk offline, and starts it again (`-DryRun` only reports). Log: `C:\ProgramData\ElvenReaderGpuSync\gpu-driver-sync.log`. |
| `configure-guest.ps1`, `cloudflared-update.ps1`, `lock-guest-acls.ps1` | Make the VM look after itself: Windows Update installs and restarts at 03:00 only and never installs drivers; cloudflared (which doesn't update itself on Windows) is updated daily at 04:30 to Cloudflare's latest signed release, when there is one. Also: the server account may change only `server\data` and the model caches (`models\hf`, `modelscope`, `torch`, `work`), not the code, its environments, `C:\Tools`, or the folders deploys and updates are staged in (so a compromised server can't plant something an administrator or SYSTEM runs later); and `local_admin` is turned off. Log in the VM: `C:\ProgramData\ElvenReaderMaint\cloudflared-update.log`. |
| `install-vm-network-acl.ps1` | Keep the VM off the home network: Hyper-V rules on its network adapter (enforced by the host, out of the VM's reach) block all private address ranges both ways, except the site forwarded from the host (TCP 3950) and analysis forwarded to the 170HX (TCP 7777 on the host). The internet stays reachable. `-Remove` takes them off. |
| `install-cloudflared.ps1`, `check-public.ps1` | Put the site on the internet through a Cloudflare Tunnel (below), and check it from outside. |

## Building the VM again

From an elevated PowerShell in `deployment\`, with Hyper-V on. It takes about 15 minutes to a running site, plus the
downloads. Tried from nothing on Dec 28, 2026.

1. Download the [Windows 11 ISO](https://www.microsoft.com/software-download/windows11) in a browser (Microsoft blocks
   scripts), and check its SHA-256 against the one on that page.
2. `.\build-vm.ps1 -Iso <path>`
3. `.\setup-guest.ps1`
4. `.\deploy.ps1`: the site answers now, without speech.
5. `.\setup-guest.ps1 -Engines`: about 25 GB of downloads. The first time the speech model loads it also fetches
   SenseVoice from ModelScope; if that hangs (a stalled `model.pt.incomplete` in `models\modelscope`), restart the
   server with `.\deploy.ps1 -Restart`.
6. `.\configure-guest.ps1`, then `.\install-vm-network-acl.ps1`. Before there is a tunnel, configure-guest.ps1's
   cloudflared check says "failed"; that is all right.
7. Put back `server\data` if you have a copy. Otherwise set `llm_backend`, `llm_remote_url`, `llm_remote_model` and
   `llm_remote_owner` in the VM's `config.json`, and restart with `.\deploy.ps1 -Restart`.
8. On the host, if they are gone: the port forwards and firewall rules, the tunnel (`install-cloudflared.ps1`), and
   the tasks (`install-*.ps1`), all listed under [Inventory](#inventory-everything-this-deployment-is-made-of).
   `Set-VM ElvenReader -AutomaticStartAction Start` starts the VM with the PC.

To try a rebuild next to the real VM, pass `-Name ElvenReader-Test -Dir D:\Hyper-V\ElvenReader-Test` to build-vm.ps1;
`-VMName`, `-Dir` and `-GuestIp 192.168.250.20` to setup-guest.ps1; and `-VMName` and `-Credential` to the others. The
site is then at `http://192.168.250.20:3950`, from the host only.

## How an update reaches devices

Devices open the site from their saved copy first ([offline-first](../docs/how-it-works.md#the-website-and-offline-reading)),
so a new version arrives in two steps: the browser fetches and saves the new page in the background, then the page
reloads itself once. Seeing the old version for a moment after a deploy is normal. While the server restarts, open
pages may switch to offline mode, and switch back by themselves.

## Public access: https://reader.example.com

A Cloudflare Tunnel: `cloudflared` runs in the VM as a Windows service and keeps an outbound connection to
Cloudflare, which serves `reader.example.com` over HTTPS with its own certificate and passes requests to
`http://localhost:3950` in the VM.
- **No dynamic DNS and no router port forwarding.** The DNS record is a CNAME to the tunnel
  (`<id>.cfargotunnel.com`), not to this home's IP. When the ISP changes the IP, the tunnel reconnects from the
  new one; nothing in DNS changes.
- **Nothing at home listens on the internet,** and the home IP isn't published.
- **Loopback isn't trusted at all:** the tunnel arrives on the VM's loopback, so the VM's `config.json` has
  `local_admin: false` (set by `configure-guest.ps1`). Nobody there gets the embedded admin token, the links page
  (`/`) or adding books by path, whether or not the proxy headers (`CF-Connecting-IP`, `X-Forwarded-For`) are there.

**Setup:**
1. In the Cloudflare dashboard, go to **Networking → Tunnels** (Ctrl K, "Tunnels"). Create a tunnel (Cloudflared)
   named `ElvenReader`. Save the `eyJ...` token from its install command (the whole command is fine) to
   `D:\Hyper-V\ElvenReader\cloudflared-token.txt`. Don't run the command on the host.
2. On the tunnel, go to **Routes → Add route → Published application**: `reader` / `example.com`, service
   `http://localhost:3950`. This creates the `reader` CNAME in DNS; don't add a DNS record by hand (a record
   without the route only gives errors).
3. On **example.com → SSL/TLS → Edge Certificates**, turn Always Use HTTPS on and set the minimum TLS to 1.2.
4. Run `.\install-cloudflared.ps1 -PublicUrl https://reader.example.com` elevated. It:
   - installs Cloudflare's signed MSI in the VM;
   - runs `cloudflared service install <token>` (a boot service that restarts itself if it fails);
   - adds the URL to `extra_urls` (used as the sole user link and QR address when `local_admin: false`, omitting the VM's internal NAT IP);
   - restarts the server and deletes the token file.
5. Run `.\check-public.ps1 -PublicUrl https://reader.example.com -Token <a user token>`. It checks: a valid
   certificate, HTTP redirected to HTTPS, no token in the page, `/` redirects to `/books`, the API refuses requests without a
   token, speech comes back as Opus, Cloudflare doesn't cache it, and the server's `X-ElvenReader` header gets through.

**Keep the `X-ElvenReader` header:** every response from the server has it, and the site takes an error or a web page
without it for an outage. That is how a Cloudflare error (1033 when the tunnel is down, 52x, a rate limit, a challenge)
becomes offline mode instead of an error page. Don't add a Cloudflare rule that removes response headers. If the site
always says it's offline while the server is up, check this first.

**Turn it off:** `Stop-Service cloudflared` in the VM (and `Set-Service cloudflared -StartupType Disabled`),
or delete the public hostname in the dashboard.

**New token:** in the dashboard, refresh the tunnel's token, then run step 4 again.

**Limits:**
- Cloudflare returns 524 for an answer that takes over 100 s; a line waiting behind a cold model load can hit
  this, and the reader asks again.
- Uploads through Cloudflare are limited to 100 MB (Free plan). The server itself takes up to 2 GB: add bigger files from
  the home network.

**The VM** (`ElvenReader`): 8 vCPU, 8 GB, 200 GB on `D:\Hyper-V\ElvenReader`, starts and stops with
the PC. 8 GB is enough with analysis on the 170HX. Measured during normal use (reading, two readers at once,
browsing, voice design): 4.1-5.2 GB free and no paging. The speech worker holds 2.2 GB of RAM after loading
(4.5 GB at its peak while loading) and Windows trims it to about 0.3 GB with no slowdown. Windows itself takes
about 2 GB. The heaviest moment is Whisper transcribing a voice clip: 3.5 GB for its process for about 15 s,
leaving 1.75 GB free. Analysing on this PC needs 24 GB (`Set-VMMemory`, with the VM off). The VM runs below
normal CPU priority on the host (`vm-priority.ps1`), so a game or anything else busy on the PC goes first.
Hyper-V's own weights and caps (`Set-VMProcessor`) do nothing here: client Windows uses the root scheduler, where
Windows runs the VM's processors as threads of its `vmmem` process. Network: an internal switch `ElvenReader-NAT` (host 192.168.250.1, VM 192.168.250.10, NAT
192.168.250.0/24). The host forwards `0.0.0.0:3950` to the VM and `192.168.250.1:7777` to the 170HX
(`netsh interface portproxy show v4tov4`); a host firewall rule lets only the VM reach that port.

**Inside the VM**: code in `C:\ElvenReader`, data in `C:\ElvenReader\server\data`, models in `C:\ElvenReader\models`,
uv and its Pythons in `C:\Tools\uv`, ffmpeg in `C:\Tools\ffmpeg` (both on the machine PATH). The server runs as the
standard user `elvenreader` from the scheduled task "ElvenReader server" at startup: nobody signs in. Its
`llm_remote_url` is `http://192.168.250.1:7777/v1`.

**Credentials**: `guest-credential.xml` (the VM's admin, `eradmin`) and `service-credential.xml` (`elvenreader`)
in `D:\Hyper-V\ElvenReader`, encrypted for the host user who made them (DPAPI). Never in the repo.

**Unattended:** nothing needs anyone signed in or watching.
- The PC never sleeps on AC power. The VM starts and stops with it, and the server and `cloudflared` start in the VM
  at boot (the server task restarts it if it stops; the service restarts itself if it fails).
- HTTPS: Cloudflare's edge certificate, renewed by Cloudflare. The home's changing IP doesn't matter (the tunnel
  dials out).
- The 170HX tunnel: the watchdog task. The host's NVIDIA driver updates: the GPU driver sync task.
- Updates: the VM's Windows at 03:00, cloudflared at 04:30. The PC's own Windows Update restarts it when Windows
  decides; set its active hours to keep that to the night.
- Not automatic: the server's code (`deploy.ps1`), the engines (`setup-engines.ps1`), and backups of
  `server\data` in the VM (books, voices, settings).

**Maintenance**: Hyper-V Manager → Connect (sign in as `ELVENREADER\eradmin`), or
`Enter-PSSession -VMName ElvenReader -Credential (Import-Clixml D:\Hyper-V\ElvenReader\guest-credential.xml)`.
A host NVIDIA driver update is copied into the VM by the GPU driver sync task (above). After
changing `server\engine-locks\`, run `setup-engines.ps1` in the VM.

## Inventory: everything this deployment is made of

**On the PC (host)**
| Piece | What it is |
|---|---|
| Hyper-V VM `ElvenReader` | `D:\Hyper-V\ElvenReader`; starts and stops with the PC; GPU partition of the RTX 5080 |
| Switch `ElvenReader-NAT` + NetNat | Internal network 192.168.250.0/24 (host .1, VM .10) |
| Port forwards (`iphlpsvc`) | `0.0.0.0:3950` → VM :3950 (the home network); `192.168.250.1:7777` → 10.8.0.4:7777 (170HX `llama-swap-queue`) |
| Firewall rules | "ElvenReader server (TCP 3950)" inbound; "ElvenReader VM to 170HX" (only the VM may reach :7777) |
| VM network rules | Hyper-V extended ACLs on the VM's adapter: no private addresses either way except TCP 3950 in and 7777 out to the host (`install-vm-network-acl.ps1`) |
| WireGuard tunnel `170HX` | Service `WireGuardTunnel$170HX`, to the 170HX at 10.8.0.4 |
| Task "WireGuard 170HX watchdog" | SYSTEM, boot + every 5 min; `C:\Program Files\WireGuardWatchdog`; log `C:\ProgramData\WireGuardWatchdog` |
| Task "ElvenReader GPU driver sync" | SYSTEM, boot + every 30 min; `C:\Program Files\ElvenReaderGpuSync`; log `C:\ProgramData\ElvenReaderGpuSync`; last synced driver in `D:\Hyper-V\ElvenReader\gpu-driver.txt` |
| Task "ElvenReader VM priority" | SYSTEM, whenever a VM starts (Hyper-V-Worker event 18500): the VM's `vmmem` below normal priority; `C:\Program Files\ElvenReaderVmPriority` (`install-vm-priority.ps1`) |
| Power | Never sleeps or hibernates on AC |
| Windows Update | Restarts the PC (and so the site) only outside its active hours (16:00-10:00) |
| The repo `D:\Dev\ElvenReader` | Code, tests (`server\.venv` is only for running the tests), `deployment\`. Pushed to GitHub (public) |

**In the VM**
| Piece | What it is |
|---|---|
| Windows 11 Pro 26H2 | Computer `ELVENREADER`; not activated (works, with a watermark) |
| Accounts | `eradmin` (administrator, for maintenance), `elvenreader` (standard user that runs the server; it can change only `server\data` and the model caches) |
| Task "ElvenReader server" | At boot as `elvenreader`, runs `server\run-service.ps1` (restarts the server if it stops); log `server\data\service.log` |
| Service `cloudflared` | The tunnel to Cloudflare; token in `C:\ProgramData\cloudflared\token`; restarts itself on failure |
| Task "cloudflared update" | SYSTEM, daily 04:30; `C:\Program Files\ElvenReaderMaint`; log `C:\ProgramData\ElvenReaderMaint` |
| Windows Update policy | Installs and restarts at 03:00, never 05:00-23:00; no drivers |
| Headless tuning (`configure-guest.ps1`) | Defender doesn't scan `C:\ElvenReader\models`; memory compression off; disabled: search index, prefetch (SysMain), print spooler, audio, telemetry (DiagTrack), location, link tracking, Windows AI fabric, themes |
| `C:\ElvenReader` | Code (from `deploy.ps1`), `server\data` (books, voices, users, settings: about 10 GB), `models` (about 43 GB: weights, VoxCPM2, Qwen3-TTS and OmniVoice environments, Whisper) |
| `C:\Tools` | uv (and its Pythons) and ffmpeg, on the machine PATH |
| Firewall rule | "ElvenReader from host" inbound |

**Elsewhere**
| Piece | What it is |
|---|---|
| Cloudflare: tunnel `ElvenReader` | Route `reader.example.com` → `http://localhost:3950`; created its DNS CNAME |
| Cloudflare: example.com | Always Use HTTPS, minimum TLS 1.2, edge certificate renewed by Cloudflare. Web Analytics injects a beacon that the page blocks (turning it off in the dashboard stops the injection) |
| The 170HX | `llama-swap-queue` at 10.8.0.4:7777 fronting llama-swap (:9292) for the analysis model (`llm_remote_model`); queues requests by model and honours calendar reservations and maintenance blocks |
| GitHub | `0xbad1d3a5/ElvenReader` (public: no secrets or tokens in the repo) |

**Secrets (where, never in the repo):** the admin token is `token` in the VM's `server\data\config.json`; users'
tokens are with their profiles in `server\data`; the tunnel token is in the VM's `C:\ProgramData\cloudflared`; the
VM's passwords are in `guest-credential.xml` / `service-credential.xml` (DPAPI, this PC's user only).

**Files in `D:\Hyper-V\ElvenReader`:** the VM, the two credential files, `gpu-driver.txt`, the cloudflared MSI, and
`deploy-run.ps1` (runs `deploy.ps1` elevated with a log). To rebuild it, see
[Building the VM again](#building-the-vm-again).

**Not automatic / open**
- **Backups:** none. `server\data` exists only in the VM's disk.
- Deploying code (`deploy.ps1`) and the engines (`setup-engines.ps1` in the VM).
- Analysis depends on the 170HX being free (see above). Its requests never time out: a book waits as long as the
  170HX is busy, unreachable or restarting (asking again after 10 s, 20 s, 40 s... up to every 15 minutes), and goes
  on when it's back.
- Cloudflare Access (Zero Trust) in front of the hostname would stop unauthenticated visitors at Cloudflare, before
  anything reaches the VM; it costs everyone an email code once a month. Not set up. With it, a device whose session
  ran out would show offline mode, and *Reload from the server* (the name menu) would bring up the login page.
