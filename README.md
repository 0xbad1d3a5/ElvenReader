# ElvenReader

Listen to your EPUBs with a voice for every character, read by speech models running on **your own PC**. No
cloud speech service: a server on your PC, and a website you open on any device.

* **Every character has a voice.** A language model works out who says each line and how (*"Stop!" she shouted* → her
  voice, shouting), and each character gets a voice that stays the same through the whole series.
* **Read along.** The text follows the audio. Click any line to play from there, with the screen off too.
* **Works offline.** Save a book on your phone, with or without audio. The site opens even when your connection or
  the server is down.
* **Fix anything.** Change a speaker, a delivery, a voice or how a name is said. Your corrections always win.
* **Share it.** Each user has their own link, books and bookmarks.

```mermaid
flowchart LR
    B["Browser<br/>library + reader<br/>(books saved for offline)"] -- "home network, VPN<br/>or HTTPS tunnel" --> S
    subgraph PC [Your PC]
      S[Server<br/>port 3950] --> W[Speech model<br/>on the GPU]
      S --> L[Language model<br/>book analysis]
      S --> V[(books, voices,<br/>audio)]
    end
```

## Quick start

You need Windows 10 or 11, an NVIDIA GPU with 16 GB, [Git](https://git-scm.com/), [ffmpeg](https://ffmpeg.org/)
and about 60 GB of disk. In PowerShell:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
git clone <your repository URL> ElvenReader
cd ElvenReader\server
.\setup-engines.ps1
.\download-models.ps1
.\download-llm.ps1
.\run-server.ps1
```

Open `http://127.0.0.1:3950/books`, create a narrator under **Voices → New voice**, and press **+ Add book**.

The [setup guide](docs/setup.md) explains each step, and how to let other devices in.

## Documentation

| | |
|---|---|
| **[User guide](docs/user-guide.md)** | Adding books, listening, [offline reading](docs/user-guide.md#offline-reading), fixing lines and voices, [troubleshooting](docs/user-guide.md#troubleshooting) |
| **[Setup](docs/setup.md)** | Installing, access from other devices, start-up, every configuration key |
| **[Voice models](docs/voice-models.md)** | The speech models compared, and how VoxCPM2 was made to read well |
| **[How it works](docs/how-it-works.md)** | The analysis, GPU sharing, offline-first design, the `.elvenbook` format |
| **[Experiments](docs/experiments.md)** | What was tried for better analysis, with the numbers |
| **[API](docs/api.md)** | The server's routes |
| **[Deployment](deployment/README.md)** | Running it in a Hyper-V VM, published through a Cloudflare Tunnel |

## Development

```powershell
cd server
# tests: API, EPUB parsing, dramatization, offline (fake engine and LLM; no GPU needed)
.\.venv\Scripts\python.exe -m pytest

# engine benchmark (real models) and attribution accuracy (real LLM)
.\.venv\Scripts\python.exe scripts\bench_engines.py omnivoice fish_s2 indextts qwen3tts
.\.venv\Scripts\python.exe scripts\eval_attribution.py tests\gold\pride-ch1.json tests\gold\alice-ch7.json

# labelling variants on the gold excerpts (those of copyrighted books are git-ignored, in tests\gold\private)
.\.venv\Scripts\python.exe scripts\eval_reasoning.py --list
.\.venv\Scripts\python.exe scripts\eval_dossier.py --dossier-model gpt-oss-20b-MXFP4.gguf --roster tests\gold\sasaki10-roster.json tests\gold\private\sasaki10-ch8.json tests\gold\private\sasaki10-ch12.json
```

The website has no build step: edit `server\elvenreader_server\web\` and reload. [The pieces](docs/how-it-works.md#the-pieces)
says what lives where.

### The retired Android app

ElvenReader used to have an Android app. The website replaced it, and it is no longer maintained; git history has it
(`git show cded61d^:android`). Book and quotation IDs are unchanged, so nothing analysed with it is lost.
