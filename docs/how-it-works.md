# How it works

What happens inside: the processes, how a book is analysed and cast, how the GPU is shared, and the files.
For using the site see the [user guide](user-guide.md); for what was tried and measured, the
[experiments](experiments.md).

* [The pieces](#the-pieces)
* [How books are dramatized](#how-books-are-dramatized)
* [Where books are analysed](#where-books-are-analysed)
* [How analysis shares the GPU](#how-analysis-shares-the-gpu)
* [Voices, cast and speech](#voices-cast-and-speech)
* [The website and offline reading](#the-website-and-offline-reading)
* [Book files (`.elvenbook`)](#book-files-elvenbook)
* [Reading EPUBs](#reading-epubs)

## The pieces

```mermaid
flowchart LR
    B[Browser<br/>library + reader] -- "HTTP(S) + token" --> S
    subgraph PC [PC or its VM]
      S[elvenreader_server<br/>port 3950] --> W[engine worker<br/>one TTS model on the GPU]
      S --> V[(books, voices, pronunciations,<br/>audio cache)]
      S --> L[llama.cpp LLM<br/>book analysis]
    end
    S -. "optional" .-> R[inference server<br/>book analysis, narrator audio]
```

| Part | Where |
|---|---|
| HTTP server, users, permissions | `app.py`, `profiles.py`, `permissions.py` |
| Library: EPUBs, series, bookmarks, pronunciations, reports | `library.py`, `epub.py`, `series.py`, `bookmark.py`, `pronunciation.py`, `reports.py` |
| Analysis and casting | `dramatize.py`, `delivery.py`, `sounds.py`, `profile.py`, `roles.py`, `dossier.py` |
| Narrator audio made ahead | `narrator_voice.py` |
| Voices | `voices.py`, `voice_edit.py`, `voice_spec.py`, `transcribe_worker.py` |
| Speech engines | `engines/` (`manager.py`, `worker.py`, one adapter per model) |
| Audio, cache, book files | `audio.py`, `cache.py`, `bookfile.py`, `zipappend.py` |
| The website | `web/viewer.html` (the whole app: no build step, no libraries), `web/sw.js` (service worker) |

All in `server\elvenreader_server`.

Each model runs in its own **worker process**, which the server talks to over a local connection (127.0.0.1,
with a secret only the server knows). Workers outlive the server: when the server restarts (a code update),
the worker keeps its model loaded and the restarted server takes it over (the same engine, options and
engine code; otherwise it is replaced), so a restart doesn't cost a model load. Workers nothing takes over
are stopped once the server is up, and a worker that no server has connected to for 5 minutes exits on its
own. Their records and logs are in `data\workers`.

## How books are dramatized

When a book is added, the server analyses it in the background:

1. **Deterministic segmentation:** quotation marks split each paragraph into quotations
   (character voices) and narration, so *"Stop!" she shouted.* becomes the quotation and *she
   shouted.* (narrator). The text is never rewritten, so highlighting always matches the EPUB.
   An interrupted quotation (*"Yes," he said, "I will."*) is labelled once, as one turn, with one
   tag in the reader. That applies only when the narration between the two parts is short, ends on
   a comma or dash, contains no sentence end (*Mr.* and other titles don't count) and doesn't bring
   in someone else by name (*"Sh! sh!" and the Dormouse sulkily remarked, "If you can't be civil…"*;
   a pronoun, *then she asked,*, is still the same speaker). *"…Shall we go to bed now?"
   Asuna whispered. Right behind her ear, Kirito said, "Sounds good."* had been joined into one
   turn, so both lines went to Kirito, and every model gave the Dormouse's line to the Hatter or
   the March Hare. `scripts\fix_merged_quotes.py` relabels the passages with such pairs once.
2. **LLM pass per ~600-word chunk** (llama.cpp, JSON-schema constrained): for each numbered
   speaker turn, the speaker and its delivery as [approved tags](#approved-delivery-tags), using a rolling character
   roster and the last few attributions. The speaker's **confidence** is the model's own
   probability of the name it wrote, read from the token probabilities llama.cpp returns (not a
   number the model makes up), and the other names it could have started with become the line's
   alternatives. Every answer is kept in `data\books\<id>\llm-answers.jsonl`.
3. **Roster pass:** gender, apparent age (how old they look and sound, not their true age),
   accent, temperament and a voice description per main character, from their lines and the
   narration's descriptions of them.
4. **Cast:** after the lines, the LLM sorts the characters into three tiers ([Character tiers](#character-tiers)): **main**, **supporting** and **extras**. *Create missing voices* designs a voice
   (Qwen3-TTS VoiceDesign) for every main character and narrator and for up to
   `cast_supporting_voices` (12) supporting characters, most lines first. Each designed voice is
   locked as a cloned reference so it stays consistent. Extras share a small pool of voices by
   gender and age. Any character can be renamed, merged with an alias (*Lizzy* = *Elizabeth*),
   moved to another tier or given any voice.
5. Click a speaker tag in the reader to change the speaker or delivery. Corrections always win
   over the model.

Lines are voiced as soon as their chunk is analysed. Delivery is applied by engines that support
it (VoxCPM2 and Breeze: an instruction; Fish S2 Pro: inline tag; IndexTTS: emotion; OmniVoice: laughter/sigh
only); others read the line plainly in the character's voice. Voice and delivery are part of the cache key.

### Approved delivery tags

The schema lets the model give only these, and **at most two**: only when the situation and context call for
the voice to carry emotion or a special manner, and then the one or two that matter most. Ordinary
conversation, explanations and questions get `[]`, even in a tense scene. A question is already voiced as
one (*confused* is for real bewilderment), concern is *tender* rather than *afraid*, and *firm* is for
orders and stern warnings. An earlier version allowed five and labelled *"Urano, c'mon, that's dangerous.
Stay close to me."* as *afraid, loud, fast, clear, sigh*; it now gets *afraid*. Any delivery over the limit
is trimmed, keeping feeling, then volume, situation, sound and manner. A line may have one *feeling* (happy,
amused, tender, sad, crying, angry, cold, afraid, surprised, confused, embarrassed, firm, sarcastic, tired,
pained, disgusted; *slightly* or *very* may go before it), one *volume* (whisper, soft, loud, shout), one
*pace/manner* (slow, fast, breathless, flat, clear, hesitant, slurred), one *sound* not written in the text
(laugh, sigh, gasp, um, hmph, whoa, shh, sob, groan, cough, sniff, yawn, scream; for a sound the narration
mentions, *"she laughed"*) and one *situation* (thought, aside, reading, device, singing). The list
condenses the expressive-speech datasets' styles, the caption guides' sound and manner words (Netflix SDH,
DCMP, BBC), screenplay parentheticals and the 1,835 free-text deliveries the analysis had produced. The
prompt gives each tag with the words it covers (*angry*: furious, irritated, frustrated…). A delivery is
stored as the tags joined by ", " (*very angry, shout, laugh*). `scripts\approve_deliveries.py` rewrote
every existing delivery, corrections included, once: covered words map directly (61% of uses), and the model
mapped the remaining 1,615 words once each (*casual*, *polite* → none; *pleading* → …), kept in
`data\eval\delivery-mapping.json`. Each script was backed up to `script.before-tags.json`. A cached answer
from before is mapped the same way (covered words only).

### Delivery confidence

The tags are chosen in the same labelling call as the speaker, from the rules and tag list above, at
temperature 0.1 and constrained to the approved tags by the schema. Like the speaker's confidence, each
tag's confidence is the model's own probability of giving it, read from llama.cpp's token probabilities
(`delivery_odds`). That covers the choice to add a tag at all, rather than closing the list, through the
tag's last token. A tag is kept only at **70% or more** (`delivery.MIN_CONF`); every tag the model gave is
stored with its probability (`dodds`), so the line dialog can offer the left-out ones. On 115 sample
quotations (`scripts\delivery_conf_probe.py`) the doubtful tags scored low (*"Great! I feel a lot better."*
→ *tired* 9%; *"Oh, okay. That's a relief."* → *happy* 1%) and clear ones high (*"H-how dare you!"* →
*angry* 88%, *shout* 95%). About half of the 50–70% band was doubtful, and 0.7 kept 37 of 88 tags. Books
labelled before this get their deliveries scored again by a background pass between analyses
(`score_deliveries`, about 9 s a passage, books listened to last first). It asks only for the deliveries,
gives the model the known speakers, and leaves speakers and your corrections alone. On the same passages
this shorter prompt kept the same number of tags, and 90 of 115 lines came out identical. `delivery_scored`
in the script marks a book done. Reasoning models give no token probabilities, so their tags are kept as
they are.

### Sounds written in the text

For each quotation the model also lists the non-verbal sounds it writes out and their kind (`"sounds":
[{"written": "Ahaha", "sound": "laugh"}]`); they are marked in the line's `say` as `{laugh|Ahaha}` for the
speech engine ([how each engine renders them](voice-models.md#sounds-written-in-the-text)).

### Words spelled the way they sound

For each quotation the model also names any word written the way it sounds (`"respell": [{"written":
"whaaaaaaat", "said": "what"}]`) and puts the drawing-out in the delivery (*shout, slow*). Speech models
can't read such spellings: VoxCPM2 turned *"Wh…whaaaaaaat?!"* into 13.6 s of whistling, and garbled it for
most seeds even as *"whaaat"*, while *"Wh…what?!"* comes out right. The page keeps the book's text; the
line's `say` (the quotation with just those words swapped) is what the speech model gets. The model names
words rather than rewriting the line: asked for the whole line, it "tidied" ordinary lines (stutters,
ellipses) and cut the end off a long one. A word that isn't in the quotation, more than one word, a stutter
flattened (*Y-yeah* → *Yeah*) or a word made longer (*plea—*, cut off, "completed" to *please*) is ignored.
Books labelled before this get a quick pass that asks only for these words and the written sounds (about 30
s per 60 quotations), between analyses, books listened to last first; `spoken_forms` in the script marks a
book done (2 since the sounds were added, so every book gets the pass again).

### Names and aliases

A speaker the model hasn't seen joins an existing character only when it gives that character's own name as
an alias (*Kazuto Kirigaya*, also called *Kirito*), never through a title two people share: in *Moon Cradle*
Asuna once picked up *Commander*, then *Fanatio* (also called *Commander*) was folded into her, the cast
list told the model "Asuna, also called Fanatio", and Fanatio's lines went to Asuna for the rest of the book
and the series. An alias that shares no word with the name (*Commander*, *Urano* for Myne) must be reported
by two passages before it sticks (it still resolves its own passage's lines); the cast list shown to the
model leaves out aliases another character answers to, and pronouns are never names.

### Character tiers

* **Main:** the protagonists and core recurring cast, plus anyone who narrates.
* **Supporting:** recurring, named characters with a real presence.
* **Extras:** walk-ons, meaning anyone unnamed ("a prisoner") or a named character seen in only
  one chapter.

The model gets per-character evidence: line count and share, chapters where they speak or are
mentioned, first and last appearance, named or not, narrating, and the description. Rules back
it up:
* A narrator is always main.
* An unnamed character is an extra unless they speak at least 5% of the lines.
* Nobody with at least 5% of the lines is an extra.
* An answer far from the line counts is flagged (⚠ in the reader).

Your choice always wins. The series memory keeps tiers: a character who was main in an earlier
volume stays at least main in the next one, and your choices carry over.

Books analysed before tiers existed get rule-based tiers when opened; `POST /api/books/{id}/roles` asks the LLM, in about 45 seconds, without re-labelling.
On *Sasaki and Peeps* v10:
* **Main:** Sasaki, Yingling, Futarishizuka, Captain Mason, Suiran, Hoshizaki, Type Twelve,
  Peeps and the Neighbor.
* **Supporting:** Akutsu, Prince Lewis, Lady Elsa, Abaddon, Count Müller, Miss Inukai and
  Magical Pink.
* **Extras:** the prisoner, robber, guard, driver and other walk-ons, plus Nick, Mr. Joseph and
  Michael, who speak in only one chapter.

Two runs agreed except on Magical Pink (supporting or extra). The labelling prompt already lists
the roster by line count, so it was not changed.

### Quoted terms are narration

Words in quotation marks inside a sentence (*Chinese for “cat.”*, *all the “inspections” we did*, *labelled
“DRINK ME,”*) are not dialogue. The prompt says so explicitly. In first-person books the model used to give
them to the narrating character: 11–13 of 18 right in *Sasaki and Peeps* v10, 16–17 with the new wording. A
rule backs it up: a short quote straight after a word, with no punctuation inside and no speech verb before
it ("then said “The fourth.”" stays dialogue). Such quotes stay inside the narration: the whole sentence is
read in one go, in the narrator's voice, and the reader shows them as plain text (dotted underline);
double-click one to give it to a speaker. The rule can't catch everything: *how to say “paper” in this
place's language* has a speech verb before it, so it stayed a clip of its own and sounded cut out of its
sentence. The line dialog's **Not dialogue: read as part of the narration** turns any quote into this. It's
kept as your correction, reported as `mention`, and can be unticked to make it a line of its own again.
Books analysed earlier are fixed when the server opens them. Quotations given to the narrator (signs, notes)
are also read in the narration's voice, so in first-person passages they no longer switch to a different
voice mid-sentence.

### First-person books

Many novels (and most light novels) are told by "I". The model reports each passage's narrator, the next
passage is told who "I" was, and a point-of-view heading such as *(The Neighbor's POV)* starts a new passage
with an explicit "the narrator changes here" (a scene break says the narrator *may* change). Who narrates
each section (split at chapters, point-of-view headings and scene breaks) comes from the lines tagged "…," I
said; a section without such a line is read in the book's narrator voice when it is told in the third person
(no "I/me/my" in the narration, or fewer than 0.8 "I/me/my/we/us/our" per 100 words of it: prologues,
epilogues, the chapters about someone else; a first-person scene can be carried by "we": 0.89 in *Unital
Ring I* ch. 8, against 0.74 at most for the third-person scenes), goes on with the narrator of the scene
before when it follows a scene break (a flashback or time skip is usually told by the same "I"), and
otherwise keeps the book's main narrator. The labelling prompt only marks the break and asks the model to
work out who narrates the new scene, without suggesting either way. The model also reports nicknames
("Makeup", "Robot Girl"), which are merged into the character they belong to. On a hand-labelled excerpt of
*Sasaki and Peeps* vol. 10 (108 quotations: Sasaki's first-person prison scene, then the neighbor's POV with
her nicknames for everyone) this raised accuracy from 36% to 88%. The remaining misses are group banter in
the neighbor's chapter; fix them in the reader. That excerpt is copyrighted, so it lives in the git-ignored
`server\tests\gold\private\`.

### Two narrators in different tenses

Some books switch narrator without marking the way back.
In *Sasaki and Peeps* the neighbor's sections start with *(The Neighbor's POV)*, are told in the
present tense and end at an unmarked scene break. Sasaki narrates in the past tense, and the table
of contents gives the heading as the title of chapters that actually open with Sasaki. When the
narration alternates between tenses, the server:

* finds the switches from the narration itself (dialogue removed);
* splits passages there and ignores POV chapter titles;
* tells the model who narrated earlier passages in the same tense;
* afterwards moves any "…," I said line to the narrator of its tense.

The same switches decide whose voice reads the narration. Single-narrator and third-person books
are unaffected.

On the full *Sasaki and Peeps* vol. 10, the hand-labelled excerpt spans one of the neighbor's
sections. There, wrong speakers fell from 15 to 7 (93.5%). The other 12 misses are Nick's lines
before he gives his name, which are labelled "a prisoner".

### Series memory

A book's series is detected from its title (*Sasaki and Peeps, Vol. 10* → *Sasaki and Peeps*; change it in its [Book settings](user-guide.md#series)). After casting, and whenever you edit a character, the main cast is
stored per series: names, aliases, apparent gender and age, dossier and voice. A new volume of the series
starts its analysis with the cast of its *earlier* volumes, so the characters keep the voices you chose,
including your corrections. It is never told of characters who only appear later in the series (no spoilers,
and none of a later volume's walk-ons). An extra comes along only when they appeared in two or more earlier
volumes: the Scarecrow of *Kiss and Fly*'s Oz quest isn't expected in other volumes. When the analysis ends,
characters who speak in the book take the series' voice and profile from any volume (the labeller found them
in the text), and those who don't speak are dropped. Until then, the reading page's cast leaves out series
characters who haven't spoken yet. A character's panel shows where they *first appear* in the series (*Vol.
19*, or *this book*) and in how many of its books. *Sasaki and Peeps* is seeded from vol. 10's corrected
cast (Futarishizuka as a girl's voice with an old woman's manner, the Neighbor as a teenage girl, Peeps as
an elderly sage, and so on).

### Voice profiles

Each character has a short profile that exists only to design their voice:
* **Gender**
* **Apparent age** (what a listener should hear)
* **Physical appearance** ("young girl in a kimono", "Java sparrow")
* **Speech style** (how they talk, verbal tics)
* **Important characteristics** (true age or nature, temperament, accent)

The labelling pass fills it as it reads: each passage's answer may include `profile_updates` with
what that passage shows about its speakers, and only that. The server merges them:
* Gender and apparent age go by majority over the passages, so a disguise or role-play doesn't stick.
* Appearance is replaced only by a more specific version.
* Speech style and characteristics accumulate.
* At the end of the analysis, entries that grew too long are compacted in one short LLM call.
* The roster step fills whatever is still empty from the appearance evidence it gathers.
* Your edits (character panel → *Profile (for voice design)*) always win.

The profile is used to design voices (casting, *Design voice from profile*) and is carried to
later volumes by the series memory. It is not given to attribution, so it never changes who says
what. `"llm_label_profiles": false` turns the reading-time notes off, so the profile then comes
only from the roster step. Books analysed before profiles existed are converted when opened. The
old dossier fields map over: form becomes appearance; speech style is kept; true nature,
personality, temperament and accent become characteristics. Your earlier edits stay yours.

### The analysis model

`download-llm.ps1` fetches llama.cpp and **Qwen3.5-35B-A3B** (Q4_K_M, 22 GB, Apache-2.0; a mixture of
experts with about 3B parameters active per token, run with thinking off). `-Alternative` adds the previous
default, Qwen3-30B-A3B-Instruct-2507. The server starts and stops llama.cpp itself, and frees its memory
when idle.

How it was chosen, and how accurate it is: [experiments](experiments.md#choosing-the-analysis-model).

### Order of work

**Books are always processed in series + numerical volume order by default** (for both text analysis and
narrator-only pre-voicing, grouping series together and sorting volumes numerically — including multi-part
and half-volumes — followed by standalones) unless manually reordered on the Queue page. Once a manually
ordered waiting queue drains empty, future uploads default back to series order. Even when reordered by hand (▶, ⤓, or a restart), a book added for analysis queues ahead of later volumes of
its series that are waiting, an earlier volume preempts a later volume of the same series, and the next book
taken is always the earliest volume of its series that's waiting so each volume is labelled knowing the
characters of the volumes before it.

## Where books are analysed

`"local"` (default) runs `llm_model` on this PC as below; `"remote"` sends every analysis request to an
OpenAI-compatible server, `llm_remote_model` at `llm_remote_url` (named `llm_remote_label` in Settings),
here llama-swap-queue on an inference PC with 2× CMP 170HX (it gets `X-Queue-Owner` from `llm_remote_owner`). The requests are the same (JSON schema, logprobs,
thinking off), but nothing waits for this PC's GPU, so books are analysed while people read; switching to it
stops a local LLM at once and its step is redone on the server. llama-swap loads the model with the first
request (about 4 minutes), then answers in about 10 s a passage. Its vLLM fails schema-constrained requests
with speculative decoding (HTTP 500), so after the first such answer the schema goes into the prompt and the
JSON is taken from the reply. On our benchmark it labelled 338 of 345 gold quotations against 317 for the
local Qwen3.5-35B. The server is shared, so a request never times out, and nothing it does fails an
analysis. When it is down, busy (429), swapping models (502–504) or drops the connection mid-answer, the
request is asked again after 10 s, each wait twice as long up to 15 minutes, then every 15 minutes. Any
other failure, from the server or the model, restarts the analysis with the same backoff, from the passage
where it stopped. While it waits, the book shows the reason and still counts as running. Books that failed
under older versions go back into the queue at the next start. The Queue page shows how long the current
book has been analysed (since it last started: a restart or ▶ starts the count again) and how
many of its requests failed and were tried again, with the last reason.

## How analysis shares the GPU

Settings → *Book analysis*, `llm_mode`; this applies when books are analysed on this PC. `"adaptive"` (the default)
follows what the site is used for:

| You are… | On the GPU | Book analysis | New books' voices |
|---|---|---|---|
| **reading or listening** (a page in use, or audio playing) | speech model, plus the LLM next to it (experts of 32 layers in RAM, `llm_cpu_moe_shared`, and one more per 0.5 GB the speech model needs beyond 4 GB) | runs, about 1.5× slower (37 instead of 60 tokens/s next to VoxCPM2) | wait |
| **two or more people listening to new speech** (each asked for a passage not made yet within a minute) | the speech model only | stops at once; continues 3 minutes after there's been one such listener | wait |
| **designing voices** (and for `design_pause_s`, 10 min, after the last design) | speech model + voice designer (8.5 GB together) | paused | — |
| **away** (nobody has used the site for `idle_after_s`, 5 min) | the LLM on the whole GPU (VoxCPM2 waits in system RAM), or the designer | full speed | created, one book at a time between analysis steps |

Moving between them is quick: when you open a page after being away, the analysis LLM is stopped at once and
the speech model comes back. VoxCPM2 doesn't unload when the site goes idle (`park_speech_model`): it moves
its loaded, compiled model to system RAM in about 1.5 s and back in a few seconds. Before, it was stopped
and loaded again from scratch, about a minute plus up to 80 s compiling on the first line. The parked worker
still holds about 2 GB of VRAM (its CUDA context and graphs), so the LLM keeps 4 more layers in RAM then (24
instead of 20). After being away, the first line comes back in about 11 s and the next in under 2 s. The LLM
restarts next to the speech model only once that first speech is made (at most 30 s later): starting both at
once doubled the first line's time. Engines that can't park are stopped and reloaded as before.

When you start designing, the LLM stops and the voice designer loads next to the speech model (10–30 s). A
banner at the top of every page shows these loads with a progress bar and confirms when the model is ready.
The estimate is the slowest of the last three loads of that model, kept in `data\load-times.json` across
restarts: the first load after a reboot reads from a cold disk cache (VoxCPM2: 150–250 s, against about 50 s
warm).

The banner only mentions pausing book analysis when analysis runs on this PC (`/api/gpu` reports the `backend`):
analysis on the inference server never waits for this GPU. A designer load that is cancelled (the speech
model switched under it) goes back to idle rather than staying "loading".

While both the speech model and the LLM work, speech stays faster than real time (OmniVoice at 0.5–0.6 RTF
instead of 0.2–0.35) and VRAM peaks around 13.3 of 16 GB. A step stopped by a change of state is retried,
never lost. Things you ask for (sorting the cast into tiers, *Create missing voices*) run at once. Fixed
alternatives: `"shared"` (always next to the speech model), `"auto"` (the whole GPU after two minutes
without speech, otherwise the CPU), `"gpu"`, `"cpu"`.

### Loading and parking VoxCPM2

`scripts\voxcpm_load_probe.py` times a VoxCPM2 load step by step (with warm caches: weights 9 s, reference
denoiser 7 s, torch.compile set-up 9 s, normaliser and SenseVoice 6 s). `scripts\voxcpm_park_probe.py`
checks parking. SenseVoice used to set PyTorch's thread count when it loaded, which made torch.compile
compile again on the first line after every load (8 s). It is now given the current count.

VoxCPM2 is loaded leaner than its own loader does it: its layers are built without weights and its bfloat16
checkpoint goes from disk straight to the GPU (`voxcpm_engine._lean_from_local`). Its own loader built the
model on the CPU in float32 first, and PyTorch kept that memory: 16.6 GB committed for good, against 5.7 GB
now (2.2 GB in RAM), and the warm load went from 55–80 s to 51 s. The same speech to the byte.

## Voices, cast and speech

* **A voice's fingerprint** (its reference clip, transcript, language, seed and design description) is part of the
  audio cache key, not only its ID. An edited voice is never served from old audio, and undoing the edit finds the
  old clips again. Pronunciation fixes, delivery and the line's own settings are part of the key too.
* **Voice designs** come from structured traits, the `voice_spec` (`voice_spec.py`, `GET /api/voice-spec`). The
  analysis and *Design voice from profile* produce the same thing. It holds only what can be heard; appearance,
  clothing and lore stay in the profile.
* **The generic pool** has 18 voices: Female and Male *Elderly*, *Adult*, *Adult - Strong*, *Adult - Soft*,
  *Adult - Young*, *Teen*, *Teen - Strong*, *Teen - Soft* and *Child*. The LLM picks the best fit from the
  character's profile (`pool_pick`), and the same character in a later volume keeps the pick.
* **History:** each voice keeps its last 5 versions. *Past voices* shows a character's 3 most recent, from those and
  from the book's reports of voice changes.
* **Clean-up:** at start-up, voices made for characters (`source: "character"`) that nothing reaches any more are
  deleted. Kept are voices a book's character uses, the series' memories, the default voice, the generic voices and
  those a book's reports name. Your own, imported and external voices are never deleted.
* **External voices** (`source: "external"`) belong to other programs using this server's API. They aren't offered
  as narrators.
* **Recordings:** VoxCPM2 can carry on from a clip (its sound, accent and manner) or take only its sound.
  *Automatic* carries on unless the clip's transcript is in another script than the line. Measured with a Japanese
  clip reading English (Whisper's language detection on two lines): carrying on sounded 9–13% Japanese, only its
  sound 0–1%. Lines with a delivery always take only the sound.
* **Names:** after labelling, a character the model named by description ("Urano's mother", "Dad") takes a proper
  name it was also called (Effa, Gunther), and anyone takes an alias the book uses at least three times as often
  ("Myne" over "Urano"). The old names stay aliases. A voice made for a character follows the rename, unless you named
  it yourself or it still voices someone with the old name. Names you type are kept exactly.

### Narrator audio made ahead

Every analysed book gets a **base narrator**: a narrator voice matching the protagonist's gender
(`narrator_voice_male` / `narrator_voice_female`), or the one chosen in Book settings. Between analyses, the
whole book is read in that voice and kept in its book file (`.base.opus`).

It is made only by an inference server (`tts_remote_url`, else `llm_remote_url`), through an OpenAI-compatible
`/v1/audio/speech` that also accepts a list of texts: 64 passages a batch, 2 batches in flight, sorted by length
within windows of 512 passages, 8 encodes at once. A server that takes only single texts works too, more slowly.
**Without such a server there is no narrator audio to download**, and books can be saved as text only.

It is used:

* to listen offline;
* with Characterization off;
* for plain narration in the same voice with Characterization on, so the PC doesn't make it again;
* as the fallback when a character's line takes over 30 seconds to make.

### Playing

* The reader asks for the next 10 passages ahead, also into the next chapter, and cancels the ones it no longer
  needs after a jump. The PC makes the passage needed soonest first, whoever is listening.
* VoxCPM2 makes speech about 1.1–1.3× faster than real time, so two people listening to new passages get pauses.
  OmniVoice is about 3.7× real time.
* Speech is encoded once, to mono Ogg Opus at 64 kbit/s (about 29 MB an hour), and served from the cache or the book
  file as it is. Browsers without Opus get MP3.
* The page adds the pauses: 120 ms within a paragraph, 450 ms between paragraphs, 1.2 s at scene breaks.
* **Screen off:** Chrome on Android keeps a page running only while it plays media, and counts only clips of 5 s or
  more, so a loop of silence plays beside the passages.
* **Screen on:** the Screen Wake Lock API over HTTPS; elsewhere a hidden video with a silent track.

### Places and reports

* A place is a chapter, paragraph and character offset, so it survives a new analysis. Places are in
  `data\books\<id>\bookmarks.json` and in the book file; an import keeps each user's newer one.
* Users and their tokens are in `data\profiles.json`. Who added a book is in its `meta.json` (`users`). The server
  checks every change (`permissions.py`).
* Corrections and flags are in `data\books\<id>\reports.jsonl`: the text, what the analysis said and the fix.

## The website and offline reading

The site is **offline-first**: it opens from what the browser saved and talks to the server afterwards. A server
that is slow, unreachable or replaced by an error page can't keep it from opening.

```mermaid
flowchart LR
    P[Page<br/>viewer.html] <--> W[Service worker<br/>sw.js]
    P <--> D[(IndexedDB<br/>books, audio, profile, places)]
    W <--> C[(Cache Storage<br/>the page itself)]
    W <--> D
    W -- "X-ElvenReader?" --> N[Internet, tunnel, proxy] --> S[Server]
```

The page runs only the site's own code: a Content-Security-Policy blocks other scripts, such as an analytics beacon a
proxy adds.

### Telling our server from everything in between

When the server is down, the browser often still gets an answer: a Cloudflare error (1033, 52x), a rate limit, a
"prove you're human" page, or a maintenance page with status 200. So the server marks every response, errors
included, with **`X-ElvenReader: 1`**.

* **No mark, and an error or a web page:** it came from something in between. The server counts as unreachable.
* **Marked error:** our server is up and said no. It's shown as an error. A crashed speech engine (502–504 from
  us) must not look like an outage.

A proxy that strips the header makes the site think it is always offline
(`deployment\check-public.ps1` checks this).

### Loading the page

* The service worker answers page loads from its cache, whatever the network does.
* The cache is named after a hash of the page, the worker and the site's version. A change to any of them makes a new
  worker, which fetches and keeps the new page **before** it takes over. It refuses to keep an unmarked response.
* An open page that sees a newer version reloads itself, at most once per version and only when the new page is
  already saved. That prevents a reload loop.
* **On the PC itself** the page contains the admin's token, so it isn't served from the cache first
  (`X-ElvenReader-Local`): there it asks the server first.
* **Reload from the server** sends the worker a one-time message (`open-fresh`): the next page load skips the cache.
  Nothing is stored or put in the address, so a refresh is back to normal.

### Deciding whether we're online

* Only the small `/api/ping` has a short time limit (5 s). Speech and voice design may take much longer.
* While another request waits, the page keeps checking `/api/ping`. If the server is gone, waiting reads and speech
  requests are dropped instead of hanging.
* The state is remembered for the tab (`sessionStorage`), so the next page doesn't wait again.
* The profile and library are shown from IndexedDB first and refreshed afterwards.
* A marked 401 makes the device forget the saved profile, so a revoked link stops opening the library from memory.

Measured in desktop Edge with a server that hangs: library shown in about 0.06 s, offline after about 5.5 s, a saved
book open in about 1.6 s once offline, saved speech playing after about 7.5 s.

### Saved books

* **Text only** saves the book, its analysis, cover and pictures. **Narrator voiced** adds all of the narrator
  audio made ahead.
* `offline-manifest` lists every part with a hash. An update fetches only what differs; when only the cast or a voice's
  description changed, no audio is fetched.
* A first narrator download is one file, `offline-bundle`, which supports byte ranges and goes on where it stopped.
  Updates fetch single passages in batches with `offline-clips`.
* In Chrome on Android it runs as a Background Fetch, which survives leaving the page. Elsewhere the page downloads,
  so it stops with the page and is resumed later.
* A bundle cut short counts as failed, never as complete.
* The site asks for persistent storage (`navigator.storage.persist()`) when a book is saved. The browser may refuse,
  and may then delete books when space runs out.
* `format_version` guards the layout: a copy the page can't read asks to be downloaded again.
* Places saved offline are sent when the server is back.

## Book files (`.elvenbook`)

Each book is also kept as one file, `server\data\books\<id>\book.elvenbook`, with everything a reader
needs: the text and pictures, the analysis (cast, who says each line, narration), the voices it uses, its
pronunciations and every passage of speech made so far. Copy it to another ElvenReader and the book comes with
it as it is: `process_book.py`, or `POST /api/library/import`. Voices the other PC already has under the same
id stay as they are there; the other PC's pronunciations for its series stay the series', and its user-wide
ones apply to this book only. Browsers never get the file itself: offline downloads are made from it, with only
what the reader needs ([Saved books](#saved-books)).

The server brings each book's file up to date every 5 minutes (`book_file_sync_s`; not while the book
is being analysed): new speech is added, and passages whose words, speaker, delivery or voice changed
lose their old speech. Speech made with another speech model is kept until the new model has read the
passage. The sentence cache (`data\cache`) holds a few GB of single-encoded 64 kbit/s Opus clips (and
PCM for streaming/custom requests) and forgets old speech; the book file keeps the same 64 kbit/s Opus
bytes permanently, and the server serves them directly from there (`X-Cache: file`) without decoding or
re-encoding.

Inside, it is a zip that is only ever appended to: new speech is written after the end of the file in
batches, with a fresh table of contents, and the bytes before never change, so an interrupted write
loses only that batch. Replaced and dropped parts stay behind as dead bytes until more than a quarter
of the file is dead; then it is rewritten without them, which bumps its `generation`. Read it with any
zip library that uses the central directory (Python's `zipfile`, libzip, zip.js, Android's
`ZipFile`), not one that reads front to back (Java's `ZipInputStream`). Contents:

| Entry | What |
|---|---|
| `mimetype` | `application/x-elvenbook` (stored, first) |
| `manifest.json` | `format` (`elvenbook`), `format_version` (1), `id`, `title`, `author`, `language`, `series`, `volume`, `engine`, `segments`, `voiced` (distinct voiced passages), `voiced_characterized`, `voiced_base`, `cover`, `images` (EPUB path → entry), `created`, `updated` |
| `text/book.json` | Chapters: `title`, `paragraphs`, `quotes` (`[id, paragraph, start, end]`), `images` (paragraph → EPUB paths, shown before it), `end_images` |
| `images/…` | The pictures, and `images/cover.jpg` |
| `analysis/script.json` | `characters` (name, aliases, role, profile, `voice`…), `lines` (quote id → `speaker`, `delivery` (approved tags, `delivery.py`), `conf`, `alts`, `dodds` (each delivery tag the model gave with its probability), `say`: how the quotation is read when it has words spelled the way they sound or written sounds, marked `{kind\|written}`), `narration` (`[chapter, paragraph, character]`: who narrates from there) |
| `analysis/segments.jsonl` | The spoken passages in reading order, as the reader plays them: `id`, `chapter`, `paragraph`, `start`/`end` in the paragraph, `kind` (`narration`/`quote`), `text` (as spoken: a quotation's `say` when it has one), `speaker`, `voice`, `delivery`, `pause_ms` (silence after it), `speakable` |
| `analysis/pronunciations.json` | The pronunciation fixes that apply to the book |
| `voices/<id>.json`, `.wav` | Each voice the book uses: name, description, transcript, seed, reference clip |
| `audio/index.json` | Passage id → `entry`, `duration`, `rate`, `bitrate` (`64k`), `voice`, `engine`, `key` (the cache key), `content`; plus `<id>:base` (with `segment`, `variant: "base"`) when a passage also has base-narrator audio (Characterization disabled) that differs from its characterized audio |
| `audio/c<chapter>/<id>.opus` | Speech, Ogg Opus mono 64 kbit/s, one file per passage (about 29 MB per hour, single-encoded and served directly without transcoding); optional `<id>.base.opus` alongside it for base-narrator playback when it differs |
| `source/book.epub` | The original EPUB |
| `x-server/…` | The server's own records, so importing loses nothing; readers ignore `x-*` (`script.json`, `meta.json`, `bookmarks.json`: each user's place) |

The trailing zip comment is JSON with the `generation` and the `dead` bytes. Readers ignore keys and
entries they don't know.

## Reading EPUBs

Book IDs are the first 16 hex digits of the EPUB file's SHA-1, and each quotation's ID is
`c<chapter>p<paragraph>q<offset>`. The parser (`elvenreader_server/epub.py`) is a port of the retired
Android app's parser and gives identical chapters, paragraphs, quotation IDs and pictures. Chapters follow
the book's own table of contents: a chapter that a publisher split into several files (often at every
illustration) is joined back into one. Pictures are attached to the paragraph after them, so they never
shift the text.

### Scene breaks

Scene breaks (the blank line or ornament between two scenes of a chapter) are kept as that paragraph's
`breaks` entry in `book.json`, again without adding a paragraph: 3,237 across the library. EPUB has no
standard mark for one, so the parser takes any of the ways our publishers use: a class on the paragraph
after the break (Yen On's `space-break`, `space-break1`/`2`/`3`; Gollancz's `spacebreak` on an empty
paragraph; J-Novel Club's `section-break`), a paragraph of separator signs (`* * *`, `◇◇◇`, `⁂`), an
`img.ornament`, a small picture standing alone between paragraphs (at most 240×48 pixels, no text with it:
Way of Kings' 14×12 glyph, and Yen On's ornament where the class is missing; letters and dashes drawn as
pictures inside a sentence don't count), or `<hr>`. They matter: in *Unital Ring I* chapter 9, Asuna's
third-person scene ends at one and Kirito tells the next as "I", with nothing else to say so. A break is
shown in the reader (the book's own ornament, or ⁂ where it has none), gets a 1.2 s pause in the audio,
starts a new narration section, and is marked `~~~ SCENE BREAK ~~~` on a line of its own in every passage
the LLM reads (labelling, its context and the dossier).

### Wordless lines

Wordless lines (`“…?”`, `“……”`: someone reacts without words) were dropped as unspeakable; they are kept the
same way (`silent`, before the next paragraph), shown in grey and given to the LLM, but not numbered or read
aloud. Books added before this got both with `scripts\add_scene_breaks.py --narration`.
