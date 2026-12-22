# Set up the server

How to install ElvenReader on a Windows PC (or inside a Windows VM), make it reachable, and configure it.

> **This project's own site runs in a Hyper-V VM** and is published through a Cloudflare Tunnel. That is
> described in [deployment/README.md](../deployment/README.md).

* [What you need](#what-you-need)
* [Install](#install)
* [First steps in the browser](#first-steps-in-the-browser)
* [Let other devices in](#let-other-devices-in)
* [Start automatically](#start-automatically)
* [Configuration](#configuration)
* [Voices](#voices)
* [Other engines](#other-engines)
* [Moving to another PC](#moving-to-another-pc)

## What you need

* Windows 10 or 11.
* An NVIDIA GPU with at least 16 GB and driver 570 or later (CUDA 12.8). Tested on an RTX 5080.
* [Git](https://git-scm.com/).
* [ffmpeg](https://ffmpeg.org/) on the PATH: `winget install Gyan.FFmpeg`. It compresses speech for the browser
  and reads the speech kept in book files. Without it every line is sent uncompressed and stored speech is made
  again.
* About 60 GB of free disk.

[`uv`](https://docs.astral.sh/uv/) is installed with winget if it's missing, and fetches the Python versions
needed.

The standard setup is three models:

| Model | For | Size |
|---|---|---|
| **VoxCPM2** | reading (the speech model), plus Whisper for the voice editor | ~5 GB + 1.6 GB |
| **Qwen3-TTS 1.7B** | designing character voices from descriptions | ~9 GB |
| **Qwen3.5-35B-A3B** (llama.cpp) | analysing books: who says what, how, the cast | 22 GB |

You can skip the last one if another machine analyses your books
([Where books are analysed](how-it-works.md#where-books-are-analysed)).

## Install

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # once: Windows blocks PowerShell scripts by default
git clone <your repository URL> ElvenReader
cd ElvenReader\server
.\setup-engines.ps1      # VoxCPM2 + Qwen3-TTS environments (exact versions from engine-locks\)
.\download-models.ps1    # their weights (and Whisper) into ..\models
.\download-llm.ps1       # llama.cpp and Qwen3.5-35B-A3B
.\run-server.ps1         # creates server\.venv and data\config.json (new token); prints the addresses
```

The first start takes about 5 minutes: VoxCPM2 fetches its helper models (SenseVoice, ZipEnhancer) from
ModelScope and compiles its kernels. Later starts take about 1 minute.

`run-server.ps1` takes these options:

| Option | What it does |
|---|---|
| `--port 3960`, `--host` | Listen somewhere else than port 3950 on all addresses. |
| `--engine fish_s2` | Default engine. |
| `--no-preload` | Don't load the engine at start-up. |
| `--show-links` | Print the library links and exit. |
| `--rotate-token` | Make a new admin token and exit. The admin's old links stop working. |
| `--import-voicestudio` | Copy VoiceStudio's voice profiles (it only reads them). |

## First steps in the browser

1. Open `http://127.0.0.1:3950/books` on the PC. It opens as the admin.
2. Go to **Voices → New voice** and describe a narrator. A new install has no voices, and nothing is read aloud
   until there is one. The first voice becomes the default narrator; **Settings** changes it.
3. Add a book: [user guide](user-guide.md#adding-books).

Optional: on **Settings**, make VoxCPM2 the voice designer too, for much quicker designs
([why](voice-models.md#choosing-a-model)).

## Let other devices in

### At home

Add the firewall rule once, from an elevated PowerShell:

```powershell
cd ElvenReader\server
.\allow-firewall.ps1        # TCP 3950 on Domain and Private networks
```

Your home network must be set to **Private** in Windows. Then open the **Users** page on the PC
(`http://127.0.0.1:3950/`) and open a user's link on their device, or scan its QR code
([Users](user-guide.md#users)).

### Away from home

There are two ways. **Don't port-forward 3950 on your router:** the server speaks plain HTTP, protected only by
its tokens.

| | Address | Offline reading |
|---|---|---|
| **Your own VPN** | `http://<PC's VPN address>:3950`; add it to `extra_urls` so the Users page shows a link for it. The VPN's adapter must be a *Private* network too. | No: browsers allow it only over HTTPS |
| **An HTTPS tunnel or reverse proxy**, such as a Cloudflare Tunnel | `https://reader.example.com`; add it to `extra_urls`, and set `local_admin` to `false` if the tunnel runs on the same machine | Yes |

[deployment/README.md](../deployment/README.md#public-access-httpsreaderexamplecom) sets up a Cloudflare Tunnel
step by step. Whatever proxy you use must pass on the server's `X-ElvenReader` response header, or the
site will think it is offline.

## Start automatically

```powershell
.\install-service.ps1             # runs the server in the background whenever you're logged on
.\install-service.ps1 -Uninstall  # stop it and remove it
```

This adds a scheduled task, **ElvenReader server**, for your account; it needs no administrator rights. It starts
at logon, runs hidden, and starts the server again 10 s after it stops for any reason.

* **Logs:** `data\service.log` (the task) and `data\server.log` (the server).
* **Pause it:** `Stop-ScheduledTask "ElvenReader server"`, then `Start-ScheduledTask "ElvenReader server"`.
* Don't also start `run-server.ps1` while it runs: both use port 3950.
* After logging on, the site answers in about 15–40 s. Speech is ready once the model has loaded, which takes a few
  minutes the first time after a reboot. A banner shows the progress.

Running without anyone logged on needs an administrator account; the
[VM deployment](../deployment/README.md) does that.

## Configuration

Settings are in `server\data\config.json`, which holds the admin's token and is git-ignored. Restart the server
after editing it. The common ones are on the site's **Settings** page, where no restart is needed.

### Server and access

| Key | Default | Meaning |
|---|---|---|
| `host`, `port` | `0.0.0.0`, `3950` | Where the server listens. |
| `token` | made at first start | The admin's token. Change it with `--rotate-token`. |
| `extra_urls` | `[]` | More addresses for the links and QR codes on the Users page, e.g. `["http://10.8.0.2:3950"]` for the PC on your VPN, or your HTTPS address. |
| `local_admin` | `true` | A browser on this PC itself (loopback, no reverse-proxy headers) opens as the admin without a token, gets the links page (`/`) and may add books by path. **Turn it off when a tunnel or reverse proxy on the same machine forwards visitors on loopback.** |
| `models_dir` | `models` (repo root) | Engine environments, model weights, compile caches, LLM files. |

### Speech

| Key | Default | Meaning |
|---|---|---|
| `default_engine` | `voxcpm` | The site's speech model (Settings page). |
| `default_voice` | first voice | Fallback voice for books not analysed yet and for previews. |
| `narrator_voice_male`, `narrator_voice_female` | `""` | Narrator voice IDs for the narrator audio made ahead, by the protagonist's gender. Empty: narrator voices named *The Storyteller* / *Narrator Myne*. |
| `tts_remote_url`, `tts_remote_model` | `""`, `omnivoice-batch` | OpenAI-compatible `/v1/audio/speech` server that makes the narrator audio ahead, after a book's analysis. Empty: `llm_remote_url` is used. See [Narrator audio made ahead](how-it-works.md#narrator-audio-made-ahead). |
| `preload` | `true` | Load the speech model at start-up. |
| `engine_options` | `{}` | Per engine, e.g. `{"omnivoice": {"num_step": 16}, "indextts": {"compile": true}}`. |
| `sentence_pause_ms`, `trim_silence`, `level_speech` | `300`, `true`, `true` | Pause between sentences; cut silence; bring every clip to one loudness. |
| `load_timeout_s`, `synth_timeout_s` | `900`, `180` | How long a model may take to load, and a passage to be made, before it counts as failed. |
| `park_speech_model` | `true` | When the site is idle, move VoxCPM2 to system RAM instead of unloading it. |
| `cache_max_mb` | `4096` | Size of the sentence audio cache (`data\cache`). |
| `book_file_sync_s` | `300` | How often each book's `.elvenbook` file takes in new speech and edits ([Book files](how-it-works.md#book-files-elvenbook)); `0` = only when asked. |

### Voice design

| Key | Default | Meaning |
|---|---|---|
| `voice_design_engine` | `qwen3tts` | Model that creates voices from descriptions (Settings page): `qwen3tts`, `voxcpm` or `breeze`. |
| `designer_idle_s` | `180` | Unload the designer after this many seconds without designs. |
| `cast_supporting_voices` | `12` | How many supporting characters (most lines first) get a designed voice of their own. Main characters and narrators always do; extras share generic voices. |
| `whisper_venv`, `whisper_model` | `voxcpm`, `whisper/large-v3-turbo.pt` | Transcribes clips in the voice editor. |

### Book analysis

| Key | Default | Meaning |
|---|---|---|
| `llm_backend` | `local` | Where books are analysed: this PC, or `remote`, an inference server (Settings page). |
| `llm_remote_url`, `llm_remote_model`, `llm_remote_label`, `llm_remote_owner` | empty (owner: `elvenreader`) | That server's OpenAI-compatible address, its model, its name on the Settings page, and who its queue should show as the owner. |
| `llm_model` | Qwen3.5-35B-A3B | The local model file. |
| `llm_url` | `http://127.0.0.1:3951/v1` | Where the local llama.cpp listens. |
| `llm_mode`, `idle_after_s`, `design_pause_s` | `adaptive`, `300`, `600` | [How analysis shares the GPU](how-it-works.md#how-analysis-shares-the-gpu) (Settings page). |
| `llm_cpu_moe_shared`, `llm_cpu_moe`, `llm_threads` | `32`, `20`, `12` | How many layers' experts stay in RAM next to the speech model, and alone; CPU threads. |
| `llm_context` | `12288` | Context size, in tokens, for labelling. |
| `llm_label_context_words`, `llm_label_recent_lines` | `600`, `12` | Story text and earlier attributions shown with each passage; `0`, `6` = the older, slightly faster pass ([measured](experiments.md#more-context-not-more-reasoning)). |
| `llm_label_after_words` | `300` | Story text shown after each passage. |
| `llm_label_profiles` | `true` | Note each speaker's [voice profile](how-it-works.md#voice-profiles) while labelling. |
| `llm_label_thinking`, `llm_reasoning_budget` | `false`, `-1` | Let the model reason before labelling, and for how many tokens (`-1` = no limit). It didn't help ([measured](experiments.md#more-context-not-more-reasoning)). |
| `llm_label_revise_window`, `llm_label_revise_unnamed` | `0`, `false` | Let later passages revise earlier lines. Off: it [didn't help](experiments.md#letting-later-passages-revise-earlier-lines). |
| `llm_dossier_model`, `llm_dossier_effort`, `llm_dossier_words`, `llm_dossier_context` | empty (off), `medium`, `3500`, `24576` | Optional first read by a reasoning model. Off: it [made attribution worse](experiments.md#character-dossiers). |

These environment variables override the file: `ELVENREADER_PORT`, `ELVENREADER_HOST`, `ELVENREADER_TOKEN`,
`ELVENREADER_DATA`, `ELVENREADER_MODELS`.

Every speech request is logged in `server\data\server.log` with its engine, audio length, time to first audio and
speed.

## Voices

Voices are in `server\data\voices`, each a WAV and a JSON file (name, transcript, language, seed). Every voice has
a reference clip and its transcript, so any engine can clone it and the speaker stays the same from sentence to
sentence. Add voices by:

* **designing one** from a description: **Voices → New voice**;
* **uploading a recording** in the [voice editor](user-guide.md#editing-voices);
* **importing from VoiceStudio**: `.\run-server.ps1 --import-voicestudio`;
* the API: `POST /api/voices` (WAV + transcript).

## Other engines

OmniVoice, Fish S2 Pro, IndexTTS 2.5 and Breeze TTS 2 are not installed by default.
[Voice models](voice-models.md#comparison) compares them; mind their licences. To add one:

```powershell
.\setup-engines.ps1 omnivoice      # or -All for every engine
.\download-models.ps1 omnivoice
```

Then choose it under **Settings → Speech model**.

The environments get the exact package versions in `server\engine-locks\`, a set known to work: newer releases have
broken the adapters before. `.\setup-engines.ps1 voxcpm -Latest` installs the newest instead and rewrites the
lock.

## Moving to another PC

* **Everything:** copy `server\data` (books, voices, pronunciations, users, settings). It holds the tokens, so
  users keep their access; their links change only if the address does.
* **Single books:** copy their `.elvenbook` files ([Book files](how-it-works.md#book-files-elvenbook)).
* **Models:** make `models\` again with the scripts above rather than copying it.
* **Saved offline copies** belong to a browser and an address. If the site's address changes, devices have to
  download their books again.
