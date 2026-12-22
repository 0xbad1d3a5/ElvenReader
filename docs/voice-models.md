# Voice models

Which speech models ElvenReader can use, how they compare, and what was measured and worked around to make
VoxCPM2 read books well. You only need the first two sections to choose a model.

* [Choosing a model](#choosing-a-model)
* [Comparison](#comparison)
* [Notes on the other models](#notes-on-the-other-models)
* [VoxCPM2 in detail](#voxcpm2-in-detail)
* [Finishing the audio](#finishing-the-audio)

## Choosing a model

The site reads with one **speech model**, chosen by the admin on the **Settings** page. The default is
**VoxCPM2**. Every request uses it (naming another engine is refused), and it makes way only for book
analysis on this PC while nobody uses the site
(see [How analysis shares the GPU](how-it-works.md#how-analysis-shares-the-gpu)).

Character voices are made by the **voice designer**, Qwen3-TTS by default. It runs as a separate,
design-only worker next to the speech model (about 4 GB) while you design, and is unloaded after three
minutes without designs. Only models that follow a whole description can design: Qwen3-TTS, VoxCPM2 and
Breeze. (OmniVoice only takes fixed tags such as "male, low pitch".)

**VoxCPM2 can do both jobs**, and then nothing extra loads to design: a design takes 4–7 s instead of
Qwen3-TTS's 27–47 s. On seven real cast descriptions (`scripts\design_compare.py`) both read cleanly
(0% WER) with fitting pitch: children and women ~250–270 Hz, Deusolbert's "deep baritone" 103 Hz against
Qwen3-TTS's 155 Hz.

The standard setup installs only VoxCPM2 and Qwen3-TTS; see
[Other engines](setup.md#other-engines) to add more.

## Comparison

Measured on an RTX 5080 (16 GB) with `scripts\bench_engines.py`: five sentences, two with a delivery, the
imported voice *The Documentarian*, after one warm-up sentence. *RTF* is generation time ÷ audio length, so
below 1.0 is faster than real time. *WER* is Whisper-turbo's word error rate on the output (intelligibility).

| Engine (id) | Why it's here | Delivery control | Phonemes | RTF | First audio | Load | VRAM | WER | Licence |
|---|---|---|---|---|---|---|---|---|---|
| **VoxCPM2** (`voxcpm`, default) | OpenBMB, 2B, 48 kHz; the only model found that clones **and** follows a free-text delivery in one call; also designs voices | delivery as a style instruction, `(shouting, furious)Stop!` | – | 0.61–0.67 (torch.compile) | **0.2 s** (streams) | ~1 min (5 min the very first time: compiling) | 5.9 GB | 0% | Apache-2.0 |
| **Qwen3-TTS 1.7B** (`qwen3tts`) | Base model for cloning plus **VoiceDesign** to create character voices from a description | – (VoiceDesign only) | – | 1.76 | 6.1 s | 15 s | 4.4 GB | 0% | Apache-2.0 |
| **OmniVoice** (`omnivoice`) | VoiceStudio's model, so imported voices sound the same; 600+ languages; 32-step quality preset | non-verbal tags only (`[laughter]`, `[sigh]`) | CMU `[B EY1 S]` | 0.27 | 0.9 s | 9 s | 4.0 GB | 0% | Apache-2.0 |
| **Breeze TTS 2** (`breeze`) | BreezeBlue, #1 open-weight on the Artificial Analysis TTS leaderboard; clones and follows a free-text instruction (the line's delivery), designs voices | delivery as an instruction (*Very angry, speaking loudly.*), CFG 4 | – | **0.41–0.50** (per-token stages compiled) | 0.4–0.8 s | 50 s (several minutes the very first time: compiling) | 9.6 GB | 0–7%* | BreezeBlue research & non-commercial |
| **Fish Audio S2 Pro** (`fish_s2`) | Best-rated open model for clarity and expressiveness; free-form inline tags | `[shouting, urgent]` tags | – | 0.60 | 2.0 s | ~3 min | 13.8 GB | 0% | Fish Audio Research (non-commercial) |
| **IndexTTS 2.5** (`indextts`) | Expressive cloning; emotion from a delivery text | emotion text → emotion vector | CMU `<word\|PH>` | 0.54 plain, ~1.5–2.7 on short lines with a delivery | 2.8 s | 1 min | 6.8 GB | 0% | bilibili (non-commercial) |

\* The Breeze errors are Whisper writing "8 o'clock" and "Roni", not misread words.

Whisper transcribes *"Stop!" she shouted* with an exclamation mark only for the two engines that received
the delivery (Fish S2 Pro, IndexTTS); OmniVoice and Qwen3-TTS read it as *"Stop,"*. Speaker similarity to
the reference wasn't measured objectively; listen to `server\data\bench\<engine>-<voice>.wav` to compare.

## Notes on the other models

### Fish S2 Pro and IndexTTS

Fish S2 Pro and IndexTTS use `torch.compile` (via `triton-windows`), which roughly doubles their speed
(Fish: RTF 1.8 → 0.6) but makes loading slow. If you read with one of them, let it load at start-up (`preload`).

Fish S2 Pro's context is capped at 4k tokens and its codec runs in bf16; otherwise it needs ~21 GB and
spills out of a 16 GB card at a third of the speed.

IndexTTS spends ~1.5 s per line analysing a delivery text, so short dramatized lines are slower than real
time; the reader's look-ahead absorbs it.

### Qwen3-TTS

Qwen3-TTS is slower than real time on Windows (Python-bound, no FlashAttention) and slower still while the
LLM runs on the CPU. It is the **voice-design** engine; for continuous listening prefer one of the others.

### Breeze TTS 2

Install it with `.\setup-engines.ps1 breeze`, then choose it under *Settings → Speech model*.

It runs on Windows though its README says Linux: its own environment (torch 2.9.1 for CUDA 12.8,
`triton-windows` 3.5) and BreezeBlue's code in `models\src\breeze-tts`. Measured on this PC: eager 9.0 GB at
RTF 2.0–2.5, too slow; the README's `--fast-all` 15.9 GB (the whole GPU, CUDA graphs for every prompt
length) at 0.7–0.9; and the mode used, only the stages that run for every sound token compiled (backbone
decode, depth decoder, codec), 9.6 GB at 0.41–0.50, faster than VoxCPM2 (0.58–0.67, 7.1 GB). It said every word of the test lines and follows deliveries as strongly as VoxCPM2: shouting +8 dB and pitch 91 → 236 Hz, whispering 10% voiced. Windows
needs `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` (the adapter sets it): PyTorch's static CUDA launcher
passes GPU addresses as a 32-bit C long there. English and Chinese only. With OmniVoice narrating next to it
the two take 14 GB, so book analysis waits while someone reads (`dramatize.shared_fits`); alone it leaves
room.

### Not included on purpose

Speed/lightweight models (Kokoro, Piper, Chatterbox Turbo), VibeVoice 7B (~19 GB of weights, doesn't fit),
Higgs Audio v2 (needs 24 GB).

## VoxCPM2 in detail

### Reading lines correctly

#### Following a delivery

**VoxCPM2** follows deliveries where OmniVoice can't: the same line asked for *shouting, furious* comes out
3 dB louder with its pitch up from 90 to 116 Hz, *tearful* slows from 4.2 to 3.2 words a second, while
OmniVoice gives the identical clip for every delivery but *laughing* (`server\data\bench\deliveries-*.wav`;
`delivery_showcase` measures it).

#### Two ways to clone

It clones two ways: lines without a delivery continue the reference clip and its transcript (closest
likeness), lines with one use the clip for timbre only, steered by the delivery (`mode`: `auto` (default),
`reference` for one way throughout, `continuation`, which ignores deliveries: given one, it reads the
instruction aloud).

#### Speed and memory

It needs torch.compile (Triton, installed by `setup-engines.ps1`; PyTorch 2.8's static CUDA launcher is
turned off, it overflows on Windows) to be faster than real time (RTF 2.0 without). Next to it the analysis
LLM keeps 6 more layers' experts in RAM in shared mode (each 0.5 GB a speech model needs beyond 4 GB costs
one layer; VoxCPM2 is counted at 7 GB with the SenseVoice that hears short lines back), so the two still fit
in 16 GB.

#### Knowing when to stop

Pronunciation fixes use respellings (no phoneme input). VoxCPM2 stops when its stop head says the speech is
over; for some text and seed it misses (one of Kirito's lines trailed off into 5.8 s of near-silence and a
click, every time, since a voice always uses its own seed), and its own retry for over-long output works
only without streaming and above six times the text's length. The adapter ends the generation after 1.2 s of
silence once at least half the text's expected time has been spoken (natural pauses inside lines measured up
to 0.74 s).

#### Long lines

Each engine has its own piece size (`max_chunk_chars`): text longer than it is made piece by piece, and
every piece starts its delivery afresh, so the tone could change halfway through a line (one of Ronie's, 305
characters, at "Sir Nergius…"). VoxCPM2 makes up to 2,000 characters in one go (1,342 measured: steady
pitch, every word said); other engines keep 280. It also takes brackets anywhere in the text as style
instructions ("Volumes 1 and 2 (Aincrad)" lost the word), so the adapter reads them as asides between
commas. Only lines these change get new cache keys.

#### Runaway speech

A generation that runs past 3× its text's expected length + 2 s (at least 4 s) without going quiet has run
away (a steady whistle, once): it is cut there, and a short line (up to 4 s expected; it is made whole
before it is sent) is made again with another seed, up to twice. Text ending on a comma or semicolon
(narration that leads into a quotation: *"…Ronie always said,"*) is given a colon (a period for a quotation)
for VoxCPM2 only: its stop head took the comma to mean more was coming and ran on after the last word into
made-up speech in another language (*"Apustinye, Urshokova, Shefen"*) for 2 of 5 seeds; with a colon or a
period, 0 of 5. The page keeps the book's punctuation.

#### Hearing every line back

Its stop head can also miss after a complete short sentence (*"Kirito murmured."* ran on into *"barely
beaked anto"*, 3.5 s), so lines are heard back with SenseVoice-Small (FunASR, ~1 GB of VRAM, ~0.1–0.2 s a
line; `check_endings`, default on): every line the client takes whole (the website asks for compressed
audio, so all of its lines) and short streamed ones (up to 4 s expected); long lines streamed as PCM are
sent as they are made. Six or more letters heard after the text's last word (made-up speech), or 15+ letters
and a quarter of the text not heard (dropped words: at guidance 1.5 the narrator's seed left out the first
sentence of a 189-character passage, 72 of 149 letters; one of Kirito's lines stopped before *"Anyway, let's
hurry and get to that inn"*, 30 of 85 letters, which the earlier limit of 40 let through. Over Vol. 20's 522
clips no other reached a quarter with more than 13, all short lines with a misheard name, and no long one
missed more than 31, 11%: numbers heard as digits and names; stutters spelled with "uh" are compared as the
word), and the line is made again with another seed, up to twice, keeping the best take.

#### Short and silent lines

**Short lines** (under 15 letters: *"Yes."*, *"Huh?!"*, a quoted *"paper"*) can never reach those limits, so
they are judged by their own length: half the letters not heard, or extra syllables (*"paper"* came out
*"tap heaper"*), is a fault. A word of one or two letters only has to be heard whole (*"No"*, *"Ah"*). **A
take with no sound at all** is always the worst fault, with or without a recogniser. Before this, an empty
take passed silently: the check skipped takes with no audio. Clips made before a check was made stricter
stay as they are: `POST /api/books/{id}/file/forget` drops a passage's speech so it is made again, also
speech only in the cache so far. `scripts\recheck_short_lines.py` heard every stored short line back once
and forgot the 14 that failed (*"No. Nothing."* said *"number nothing"*, *"Sounds good."* said *"yeah"*).
For run-ons, letters, not words, so a name heard as two words (*Kirito* → *cury toe*) isn't extra: over Vol.
20's 319 clips that line scored 13 and no other more than 3.

#### Stutters

Stutters written as consonants and a hyphen are spelled as they sound for VoxCPM2 (*R-right* → *Ruh-right*,
*Wh-what* → *Whuh-what*, *S-s-sorry* → *Suh-suh-sorry*): it read the letter, *"Alright"* for 3 of 3 seeds;
with "uh", about 14 of 18 lines over 6 words came out stuttered (8 as written; a syllable instead,
*Ri-right*, came out *"rewrite"*). Fragments with a vowel (*I-I*, *Wha-what*) read fine as they are.

#### Quotation marks

The adapter drops them before the model; the page keeps them. Given `"paper"` or `"Yes."` (one-word
quotations), VoxCPM2 made nothing at all, on every seed, while `paper` and `Yes.` were said, and that
silence was served. Longer lines came out the same with or without marks (8 lines × 2 seeds, SenseVoice).
Double marks always go; single ones only where they surely open or close a quotation, never as apostrophes
(*didn't*, *'em*, *girls' room*).

#### "No." is not "number"

VoxCPM2's normaliser reads a capitalised *No.* as the abbreviation: *"No. It looks terrible."* came out
*"number, it looks terrible"* (171 times in the library). The word is given to it as *no.*; *No. 5* still
becomes *Number five*. Lines with *No.* got a new cache key (`EngineSpec.reread`), so they are made again.

#### Numbers and abbreviations

VoxCPM2's own normaliser (`normalize`, on) reads numbers and abbreviations out: "70%" → "seventy percent",
"30" → "thirty", "Vol. 20" → "Volume twenty", "Dr." → "doctor". The adapter runs it on the words alone (not
the style instruction), so the checks compare what was heard with what was said, and first puts right what
it gets wrong: "2nd-year" ("two nd-year") is given as "2nd year" ("second year"), and numbers with thousands
commas, which lose their "one" ("1,342" → "thousand three hundred…"), are spelled out first. Still read
wrong, and rare in these books: "$5.50" ("five point five dollars"), "3/14" ("three fourteenths").

### Guidance and temperature

The line dialog has a slider for each per-line setting the speech model takes (`EngineSpec.tuning`; VoxCPM2:
both). *Guidance* (1–4, VoxCPM2's `cfg_value`, default 2): how strongly the model follows the line's text
and delivery; lower if a line is overacted, higher if its delivery doesn't come through (lower also follows
the text less closely: one passage lost a sentence at 1.5, which the check below catches). *Temperature*
(0.7–1.3, default 1): the noise each patch of speech starts from in VoxCPM2's diffusion decoder, which takes
it but is never given it (the adapter wraps the decoder; only its estimator is compiled). Measured on one
line, two seeds: 0.6 came out silent for one seed and at −35 dB for the other; 0.75–1.25 said every word,
quieter and slightly clearer below 1 (−25 to −27 dB), louder and a little breathier above (−21 to −23); no
clear change in pitch range. The defaults are set in Settings → *Speech defaults* (saved as
`engine_options.voxcpm.cfg_value` / `temperature` in the config; changing one makes every line again as it
is played, and applies at once: each request carries the values, as the engine read its options when it
loaded). A line with its own settings gets its own clip; they tune the speech only, so they are not a
correction or a report. Measured on 15 lines of 6 voices, guidance 3 did *not* make voices clearer
(harmonics-to-noise 1.3–2.2 dB vs 1.8–2.2 at 2): what makes lines with a delivery sound husky or unlike the
voice is that they are made from the reference clip's timbre only (4.7 dB without a delivery, read on from
the clip).

### Which deliveries VoxCPM2 can do

VoxCPM2 publishes no list of styles it is good at. Candidates came from the style words of the
expressive-speech datasets such models learn from (EARS: 22 emotions and 7 reading styles; Expresso: 26
styles; ParaSpeechCaps: 59 tags), and each was measured. `scripts/style_probe.py` makes the clips through
the server, and `scripts/style_score.py` scores them with emotion2vec+ large, loudness, voicing and rate.
That was about 1,600 clips: 4 voices × 2 neutral sentences at guidance 1.75, rerun at 3.0 and on emotional
sentences. Its style control while cloning is real but subtle. Most emotion words aren't rendered
distinctly; they fall into a few acoustic groups (quiet and sad-sounding, higher-pitched, warmer), so one
word per group is kept. And much of a line's feeling comes from its words: on emotional sentences an
instruction added little. *Works* means recognised as that emotion; *acoustic* means a clear change in
loudness, pitch or pace.

| Slot | Works | Acoustic | Weak | Dropped (no distinct effect) |
|---|---|---|---|---|
| emotion | neutral (no instruction), angry, sad | crying (−5.9 dB, pitch ×1.30, slower), tender (warmer; = calm, sympathetic), happy (+1.5 dB, ×1.16), confused (pitch ×1.20; = amazed, sarcastic), sleepy (−4 dB, slower; = tired, bored) | playful, nervous | excited, cheerful, frightened, scared, anxious, surprised, disgusted, tearful, guilty, proud, determined, cold… (each with what to use instead) |
| intensity | normal, strong (*very*) | | | slight (*slightly* = the plain word) |
| manner | | breathless (−4.1 dB), monotonous (flat, −3.8 dB), enunciated (slower) | | stammering, hesitant, laughing, sobbing, gasping, screaming |
| volume | whisper (−3.6 dB, breathy), soft (−3.2 dB), loud (*speaking loudly*, +1.4 dB, pitch ×1.25) | | | shout (*shouting* came out no louder) |
| pace | slow (*slowly*, ×0.82) | | fast (*speaking quickly*, ×1.07) | |
| sound (tag before the line, 12 takes) | sigh `[sigh-hah]` 11/12, surprise `[Surprise-wa]` 10/12, hesitate `[Uhm]` 8/12, displeasure `[Dissatisfaction-hnn]` 8/12 | | laugh `[laugh-haha]` 5/12 (`[laugh-hehe]` 3, `[laughing]` 2), gasp `[gasp-hah]` 6/12, hush `[Shh]` 5/12 | `[Laughter]`, `[cough]`, `[crying]`, `[gasp]`, `[groan]`, `[yawn]`, `[scream]`, `[breath]`, `[sniff]` and spelled-out ones (`[cry-huhuhu]`, `[groan-ugh]`…) |

"Angry" is the one emotion clearly recognised (anger 0.43 against 0.21 read neutral; told apart from the
others 56–69%, chance 6%). Guidance 3 didn't make any of them clearer. Only tag families VoxCPM2 learned do
anything (laugh-, sigh-, Surprise-, Dissatisfaction-, Question-, Uhm, Shh); any other tag is silently
ignored. `instruction()` builds the words (*very angry, speaking loudly*), and an all-neutral line gets
none, so it carries on from the voice's own clip.

The analysis labels lines with the [approved delivery tags](how-it-works.md#approved-delivery-tags), and `render()` turns each into
what VoxCPM2 measurably follows: *amused* → *playful*, *afraid* → *nervous*, *surprised* → *amazed*, *cold*
and *flat* → *monotonous*, *tired* → *sleepy*, *shout* and *loud* → *speaking loudly*, *soft*, *thought* and
*aside* → *speaking softly*, *fast* → *speaking quickly*, *clear* → *enunciated*; *slightly* is dropped (it
did nothing) and *very* kept. Sounds become a tag before the line (*laugh* `[laugh-haha]`, *sigh*
`[sigh-hah]`, *gasp* `[gasp-hah]`, *um* `[Uhm]`, *hmph* `[Dissatisfaction-hnn]`, *whoa* `[Surprise-wa]`)
unless the text has its own sound tag. Tags with nothing that works (*firm*, *hesitant*, *reading*, *sob*,
*cough*…) give no instruction, so a line with only those carries on from the voice's clip. Words a reader
types that aren't approved tags are passed on as they are. Lines with a delivery got a new cache key with
this (`styles`).

### Sounds written in the text

The books write sounds into their dialogue rather than describing them: over the library's 47,304
quotations, *Ummm* ×135, *Mmm* ×102, *Huh?* ×128 as a whole line, *Haaah* ×34, *Ngh* ×31, *Hmph*, *Tch*,
*Eheheh*, *Ahahaha*, *Kyaaah*, *Gyaaah*, *Eek*, *Shhh*, and creature noises (*Krrrr*, *Kyurrr*, *Quack*); no
`*sigh*` or `(laughs)` forms. The analysis marks them in the line's spoken form as **`{kind|written}`**,
e.g. `{laugh|Ahaha}, that's fine.`, with 16 kinds: laugh, sigh, gasp, um, hmph, whoa, huh, shh, sob, groan,
cough, sniff, yawn, scream, yell (battle cries) and growl (creatures). The format is ours, not an engine's.
Braces occur in none of the books, and any that do turn into parentheses before speech, so a mark is never
mistaken. Each engine renders marks its own way (`EngineSpec.sound_tags`): a kind it has a tag for becomes
the tag, with the punctuation right after the sound dropped; any other is read as written; a line that is
nothing but sounds (*"Kyaaah!"*) is always read as written. Engines without tags read every sound as
written, as before. `scripts/sound_probe.py` measured VoxCPM2 on 15 of the library's own lines (3 voices × 2
takes, SenseVoice), each read as written, with the tag instead, and with both:

| Kind | As written | Tag instead | VoxCPM2 gets |
|---|---|---|---|
| laugh (*Ahaha*, *Eheheh*) | heard as laughter 8/12 (*Eheheh* mostly not) | `[laugh-haha]` 11/12 | the tag |
| sigh (*Haaah*) | read as a syllable, *ha* | `[sigh-hah]`: an exhale (11/12 earlier) | the tag |
| hmph | 4/6 | `[Dissatisfaction-hnn]` 5/6 | the tag |
| um (*Ummm*, *Um*) | 12/12 | `[Uhm]` 12/12 | as written |
| huh (*Huh?!*, *Bwuh?*) | *huh* 6/6 | `[Question-*]` ran into the next word (*"ammyal"*) | as written |
| shh (*Shhh!*) | 5/6 | `[Shh]` 2/6 | as written |
| scream (*Kyaaah*, *Gyaaah*) | 5/6, no runaways | `[scream-aaah]` 2/6 | as written |
| whoa | 6/6 | `[Surprise-wa]` says *wah* | as written |

The tag and the written sound together always came out doubled and longer.

### Hum and hiss in a voice

VoxCPM2 copies everything in a reference clip, background included, where OmniVoice smoothed it over: a
reference whose pauses sit less than 25 dB under its speech hums or hisses through every line read with it
(17 voices measured under 20 dB; one VoxCPM2 had designed itself, 16 dB, gave its lines pauses at -42 dBFS,
mostly at 150-225 Hz). The adapter cleans such references once with VoxCPM2's speech enhancer (ZipEnhancer,
kept in `data\voices\.by-sha\.clean`): that voice's lines went from 16 to 51 dB, and from -28.5 to -17.6
dBFS since the enhancer also evens out the loudness; clean references are used as they are. A quiet clip is
measured as if it were spoken at an ordinary level (its loudest 5% of 40 ms frames at 0.15 RMS): measured as
it was, its softer words fell under the fixed speech threshold and counted as noise. Miyuki's recording
(peak 0.14) measured 16 dB that way and 30 dB levelled, and was "cleaned" into a 16 kHz copy that doesn't
sound like her; 16 of this PC's 284 voices were cleaned for that reason only. A cleaned copy made under the
old measure is no longer used for a clip that now measures clean. A recording you uploaded is cleaned only
under 20 dB: the cleaned copy is 16 kHz and costs a real voice its likeness. Miyuki's recording (24.7 dB, a
faint background) cloned at 0.45 speaker similarity (CAM++) from the cleaned copy and 0.56 from the
recording itself, better in 8 of 9 lines and seeds. Designed and imported voices keep the 25 dB rule
(designs' hum is the model's). New designs are measured too: VoxCPM2's ranged from 6 to 67 dB with the seed
alone, so a design under 25 dB is made again with another seed (up to 4 tries, the cleanest kept; 4-7 s
each; 12 for the generic voices, which hundreds of characters share). Designs run at VoxCPM2's own guidance
2.0 and temperature 1.0, not your reading tuning: at 1.75 / 0.95 every design came out at 10-13 dB, and the
same description and seed went back to 25.6 dB at 2.0 / 1.0 (`scripts\voxcpm_park_noise_probe.py --server`).
Cloned speech is unaffected (46 dB either way). Wordy descriptions hum too: "in her seventies… slightly
wavering" stayed under 12 dB over 12 seeds. `scripts\artifact_probe.py` measured that the rest isn't the
cause: streaming decode differs from whole decode by 0.0001% of the energy, and more diffusion steps or
lower guidance changed nothing.

## Finishing the audio

These apply to every engine.

### Silence and clicks

Every finished line, and every cached or stored one as it is served, goes through `tighten`: silence at
either end is cut to a short lead and tail, gaps inside longer than 1 s are shortened to 1 s, and a click
after the speech is dropped with the silence before it.

### Even loudness from line to line

Each take comes out of the model at its own level, and nothing evened them out. In *Moon Cradle II* Vol. 20
the narration ranged from −31 to −16 dB, and short lines were quieter (median −20.9 dB under 60 characters,
−18.7 over 150). *"One year, three months, and sixteen days, in fact."* came out at −25.3 dB between lines
at −20, an audible drop. Every whole clip (cached, from the book file, or made for the website) now has its
speech, pauses left out, brought to −19 dBFS. Gain is at most ±10 dB and never past a 0.95 peak; running it
twice changes nothing. Deliveries meant to stand out keep an offset: *whisper* −6 dB, *soft* and *aside* −3,
*thought* −2, *loud* +2, *shout* +3. Clips already cached are levelled as they are served, so nothing is
made again. Speech streamed as raw PCM while it is made (not the website, which takes whole clips) can't be
levelled until it is replayed from the cache.

### Even loudness inside a line

Levelling a clip as a whole left the loudness drifting inside it: in Vol. 20 the narration swelled or faded
by a median 4 LU over a clip of 8 s or more (90th percentile 6.3, up to 10.1). A slow gain rider now
measures loudness as the ear hears it (ITU-R BS.1770 K-weighting) over each second, every 0.1 s, and brings
it towards −20.5 LUFS (what levelled clips averaged). Pauses take the gain of the speech around them and are
never boosted on their own; the gain glides over 1.2 s, so words don't pump, at most ±10 dB; peaks are held
under 0.95. On the same clips the drift fell to a median 1.4 LU (90th percentile 2.1, worst 3.0); in
*Ascendance of a Bookworm* Vol. 1 from 2.9 to 1.6 LU. The odd clip that sounded quieter as a whole (down to
−23.2 LUFS) now matches the rest (quietest −20.8). Lines with delivery tags keep the whole-clip levelling
above, so a whisper stays under the rest and a shout over it, with the dynamics the model gave them. Cached
and stored clips get it as they are served.
