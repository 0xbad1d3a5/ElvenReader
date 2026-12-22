# User guide

Using the site: signing in, adding books, reading and listening, reading offline, and fixing voices, speakers and
pronunciations.

* [Users](#users)
* [Adding books](#adding-books)
* [Series](#series)
* [Reading and listening](#reading-and-listening)
* [Offline reading](#offline-reading)
* [The cast](#the-cast)
* [Fixing lines](#fixing-lines)
* [Book settings](#book-settings)
* [Editing voices](#editing-voices)
* [Pronunciations](#pronunciations)
* [Troubleshooting](#troubleshooting)

## Users

Everyone has their own link, which signs a device in as them. Open your link on a device, or scan its QR code, and
that device stays signed in. Without a link, the site shows **Sign in** and asks for an **access code**: the part
of your link after `#token=`.

* **The PC itself** always opens as the admin at `http://127.0.0.1:3950/books` (unless `local_admin` is off).
* **Switch users:** tap 👤 *name* in the library, **Sign out**, then open the other user's link.
* **Add or manage users (admin):** the **Users** page has each user's link and QR code. **New link** makes their
  old one stop working on every device. Deleting a user forgets their bookmarks; the books they added stay.

### Who can do what

| | Admin | Everyone else | Tester |
|---|---|---|---|
| Read and listen | every book | every book | only their own books |
| Add books | yes | yes | no |
| Change a book, its cast and voices | every book | the books they added | the books they added |
| Settings, Voices, Queue, Users; rename and merge series | yes | no | no |

* **Your library** holds the books you added. **Site library**, folded until you open it, has everyone else's.
  Those are marked 🔒 *Read-only*: you can read, listen, save them offline and report a wrong line.
* **Adding a book someone else already has** gives you your own copy, with its analysis and cast, so nothing is
  analysed again. Your changes stay in your copy.
* **A voice counts as yours** when only your books' characters use it. To change a shared one, the voice editor
  offers to make a copy.
* **Testers** can't tell that other people's books exist, and only the admin sees theirs.

The page itself holds no token, so it can be served to anyone; books, scripts and audio all need one.

## Adding books

Press **+ Add book** in the library and choose one or more EPUB files. DRM-protected files can't be read. If you
know the **series**, pick it; otherwise it's detected from the title, and you can correct it after the upload.

The server then:

1. **Analyses the text:** who says each line, and how. About an hour per 100,000 words while nobody uses the
   site, longer while someone does. You can read and listen while it works.
2. **Sorts the cast** into main, supporting and extras.
3. **Creates the cast's voices** (untick *Create the cast's voices* to skip this).
4. **Makes the narrator audio** for the whole book, if an [inference server](how-it-works.md#narrator-audio-made-ahead) is
   set up. You need this to [listen offline](#offline-reading).

Adding a book that's already in your library keeps its analysis.

### The library

* **Continue Reading** shows the last 10 books you opened.
* Below it, each series is one row in volume order: use **‹ ›**, or swipe on a phone. A series opens at the book you
  read last.
* Each card shows the book's progress and where you are in it (🔖 42% · *chapter*).
* On a narrow screen the header's links move into the menu button.

### The queue (admin)

**Queue** shows the book being analysed, what's next with a rough time for each, and the books waiting for voices
or narrator audio.

* **▶** starts a book now. The current one stops, keeps what it finished, and goes next.
* **Drag** a book, or use **⤒ ↑ ↓ ⤓**, to change the order.
* **✕** takes a book out and keeps what's done. **Continue analysis** on its card puts it back.

By default books are processed by series, in volume order, so each volume is analysed knowing the characters of
the ones before it. The order survives a restart.

### From the command line

On the PC, `process_book.py` adds a book by its path, prints progress until it's done, and lists the cast:

```powershell
.\.venv\Scripts\python.exe scripts\process_book.py "E:\...\Book.epub"
```

It takes `--no-cast`, `--engine qwen3tts` and `--reanalyze`. It also takes a
[book file](how-it-works.md#book-files-elvenbook) from another ElvenReader (`--replace` if you already have the book).

## Series

Books in a series share their cast, voices and pronunciations.

* **Change a book's series** on its **Book settings** page: a series you have, *Detect from title*, or *New
  series…*. It gets that series' cast at once: matching characters take the series' voices, profiles and tiers.
  Voices you picked yourself are kept, and no line is labelled again.
* **Volume order** follows the title: the number after *Vol.*, *Volume*, *V*, *Book* or *Part* (*Part 2 Volume 3*
  sorts as 2, 3), or a number at the very end. A book without one is listed last, marked *(no volume number)*.
  Rename it to fix that, e.g. *Sword Art Online 19: Moon Cradle* → *Sword Art Online, Vol. 19: Moon Cradle*.
* The **Series** page lists each series with its books. The admin can **rename** a series or **merge** it into
  another: the same characters become one, and the other series' voices win.
* **🗑** deletes a book you added: its text, analysis, cast, recorded speech, bookmarks, reports and
  pronunciations, and the voices only its characters used. The series keeps its memory. If someone else added the
  book too, it only leaves your library; the admin's 🗑 deletes it for everyone. A book whose voices are being
  created can't be deleted until that's done.

## Reading and listening

**Click any line to play from there.** Each character has their own voice, and playback carries on into the next
chapter. The buttons at the bottom of the text are:

| Button | What it does |
|---|---|
| **▶ / ■** | Play from where you are, or stop. A spinning ring means the PC is still making the next passage. |
| **Person** | Choose who narrates this book, and turn **Characterization** on or off. |
| **⛶** (or F) | Reading mode: full screen, just the text. The buttons fade when you don't move. Esc leaves. |

* **Characterization off** means one narrator reads the whole book, and the colours and speaker tags turn grey.
  It's remembered per browser. If a passage takes over 30 seconds to make, the reader turns it off by itself, says
  so, and carries on with narrator audio made ahead.
* **Your place is saved by itself,** about a second after you stop scrolling or as the passages play, and follows
  you to your other devices. A place survives the book being analysed again.
* **Screen off:** playback goes on. The lock screen has play/pause and next/previous chapter. While audio plays,
  the screen stays on by itself.
* **Sleep timer** (the moon, top right): a tap stops at the end of the next chapter. Tap again for one more
  chapter, 15 more minutes, another length, or off. A timed one fades out over its last 15 seconds.
* **Chapters and cast:** ☰ shows or hides them.
* **Pictures:** click one to see it full size.
* **Listening again is instant:** speech is kept once it's made.

In a first-person book, a *Narrated by …* line starts each chapter, point-of-view heading and scene break. Click
it to change who narrates from there to the next one. *As the analysis found* undoes it.

## Offline reading

Save a book on a device to read or listen without a connection, or while the server is down.

**You need:**

* the site's **HTTPS** address (or the PC itself). Browsers don't allow this on plain `http://` addresses, such as
  `http://192.168.…`;
* to have opened the site once on that device while it was online.

### Save a book

Press **Offline** (the download arrow) on a book's card or in its header, and choose:

| Choice | What you get |
|---|---|
| **Text only** | The text, pictures, cast and your place. Small. |
| **Narrator voiced (~size)** | The same, plus the whole book read by its narrator. Greyed out until the server has made that audio. |

Offline, the book is always read by the narrator: the characters' voices need the server.

You can leave the page while it downloads. In Chrome on Android it goes on in the background, with a notification.
On iPhone and iPad it pauses when you leave the site; tap **Resume offline** when you're back. An interrupted
download goes on where it stopped.

### What the button says

Tapping it opens a menu with what you can do next. These are the labels on the library's cards; in a book's header it is
an icon, with the same text when you hover over it.

| Button | Meaning |
|---|---|
| **Offline** | Not saved on this device |
| **42%** | Downloading. The menu has *Cancel download* |
| **✓ Text** / **✓ Narrator** | Saved |
| **↻ Update (Text)** / **↻ Update (Narrator)** | The book changed on the server: its text, cast, corrections, voices or audio. *Update offline copy* fetches only what changed. Your copy still works until then |
| **↻ Resume offline** | The download didn't finish. *Update offline copy* continues it |
| **⚠ Update req.** | The site changed how it saves books. Download it again |
| **Not saved offline** | You're offline and this book isn't on the device |

A saved book's menu also switches between text and narrator audio, and has **Remove offline copy**.

### When the connection or the server goes away

The site opens from what's saved on the device and checks the server in the background. If there's no answer within
about 5 seconds, it switches to offline mode by itself, and back when the server returns. It makes no difference
whether your connection, the tunnel or the PC is the problem.

* **Saved books** open and play.
* **A book you haven't saved** says so, and opens by itself when the server is back.
* **Your place** is kept on the device and synced later. Everything else that changes a book needs the server.
* **If the server stops answering while you listen,** the reader switches to the saved narrator audio.

Tap 👤 *name* in the library to see whether you're online and how much is saved. While you're offline, it also has:

* **Check connection now:** try right away instead of waiting.
* **Reload from the server:** skip the saved page once. You need it only if something in front of the site wants
  you to do something first, such as a "prove you're human" page. It deletes nothing: if the server can't be
  reached, refresh the page and you're back in offline mode.

### Good to know

* Saved books belong to **one browser on one device**, and to the address you used.
* The site asks the browser to keep them, but a browser may still delete them when space runs out. Clearing the
  site's data deletes them too.
* **Site updates** install by themselves; the page may reload once.
* If the admin gives you a new link, a device with the old one asks you to sign in again the next time it reaches
  the server.
* You can install the site as an app: *Add to Home screen* or *Install* in the browser's menu.

## The cast

The panel next to the text lists the characters as **Main**, **Supporting** and **Extras**, each with their line
count and **▶** to hear their voice. *Find a character* filters it. The **⋯** next to *Cast* can dim everyone else's
lines.

Click a character to open them:

* **Overview:** their tier (*use automatic* gives the choice back to the analysis), where they first appear in the
  series, and their other names, which help to recognise them in the text.
* **Voice:** hear it, choose a generic voice, or *Edit voice…* ([below](#editing-voices)).
* **Profile (for voice design):** gender, apparent age, appearance, speech style and important characteristics.
  *Design voice from profile* makes a voice from it. It doesn't change who said what.
* **Lines:** the line count opens a page with every line they speak. ▶ plays one, ↗ opens the book there.
* **⋯:** rename them, merge them into another character, or fix how their name is said.

A voice belongs to a character **across the series**: change it in one volume and the others follow, unless you
gave them a different voice there.

**Generic voices** are shared by characters without a voice of their own. There are 18, by gender and age, some
also *Strong* (loud, commanding) or *Soft* (quiet, gentle). Editing one for a character makes a copy, so nobody
else changes.

## Fixing lines

Each quotation has a tag with its speaker and delivery (*Asuna · angry*). The small dot meters show how sure the
analysis was: more dots, more sure. Below 60% the tag is dashed amber.

**Click a tag** to change it:

* **Speaker:** pick from the cast, or type a new name. *Also possible* lists the analysis's other guesses.
* **Delivery:** add or remove tags. Typing suggests the ones the voices know; other words are passed on as you wrote
  them. *Left out, unsure* shows the ones the analysis wasn't sure enough about.
* **Voice:** hear or edit the voice that reads the line.
* **Guidance and temperature:** how strongly this one line follows its text and delivery, and how much it varies
  ([details](voice-models.md#guidance-and-temperature)).
* **Not dialogue: read as part of the narration:** for a quoted word or title that nobody says aloud. To do the
  opposite, double-click a quoted term in the text and give it a speaker.

✎ marks your corrections. They always win over the analysis, also when the book is analysed again.

**⚑ Incorrect analysis** flags a line without fixing it. You can do that in read-only books too. Every fix is also
kept as a report, so the analysis can be improved later.

## Book settings

The book icon in a book's header opens a page with everything about the book except reading it:

* **Title** and **Series**.
* **Base narrator (pre-voiced read):** who reads the narrator audio that's made ahead and saved offline. Changing it
  makes that audio again. The person button in the reader doesn't: it changes who narrates while reading, for everyone
  if you can change the book, otherwise only in your browser.
* **Pronunciations** for the series, and for this book only.
* **Cast and voices in this book,** with **Create missing voices** and **Design voices for supporting characters**
  when there's something to do.
* **The series' cast:** everyone from all its volumes in your library.
* **Recorded speech:** how much of the book has been made. **Delete all recorded speech…** has it all read again.
  Use it if a book still sounds like voices you've since changed.
* **Analysis:** **Re-label lines…** works out the speakers again; **Re-analyse…** starts from scratch. Both keep your
  corrections.

## Editing voices

Open **Edit voice…** in a character's panel, or the admin's **Voices** page. It lists *Narrator voices*, the
*Generic Voice Pool*, *Character voices* and, if there are any, *External Voices* (added by other programs through the
API; they aren't offered as narrators, and are never deleted automatically).

**To make a new voice:**

1. Set **Gender**, **Age** and the sliders: **Pitch**, **Texture**, **Pace**, **Intonation**, **Refinedness**. *Style &
   traits* has more, such as an accent.
2. Press **Generate Voice** and listen to the three options. They all say the same passage, so they're easy to
   compare. It takes about a minute.
3. Press **Use this** on the one you like. Until then, nothing changes.

**Other ways to change it:**

* **Upload a recording.** Trim it, press *Fill in what is said*, and correct the text: the voice needs the exact
  words. 5–20 seconds of one clear speaker works best. *How the recording is used* chooses between its sound and
  accent, or only its sound. *Automatic* takes only the sound when the clip is in another language.
* **Use another character's voice,** for one person under two names.
* **Past voices** brings back one of the last three.
* **Test the current voice** says any text with any delivery.

If several characters share the voice, only this character's changes, unless you tick *Also change it for N other
characters*.

## Pronunciations

When a name or word is said wrong:

1. **Select it** in the text and press **🗣 Pronunciation…** (at the bottom of the screen on a phone).
2. Type how it sounds, such as `MY-nuh` or `BEN-oh`. Capitals mark the stressed part.
3. Press **▶ Listen** to hear it in its sentence, then **Save**.

It then applies to every book of the series. *More options* changes that to **only this book** or **all my
books**. For the same word, book wins over series, and series over all my books.

* The match is on whole words, and covers possessives and plurals (*Hermione's*). Tick *Match case* to tell *May*
  from *may*.
* A fix follows the book: whoever listens hears the fixes of the book's owner.
* *More options* also takes CMU/ARPAbet phonemes (`HH ER0 M AY1 AH0 N IY0`), for OmniVoice and IndexTTS.
* The **Pronunciations** page lists every fix you can see.

You can change the fixes of your own books, and those of a series when you added all its books.

## Troubleshooting

### Opening the site

* **It asks for an access code:** open your link again, or scan your QR code from the Users page. If it says *Invalid
  access code*, your link was replaced; ask the admin for the new one.
* **Another device can't open it at home:** is the server running? Was `allow-firewall.ps1` run? Is the network set
  to *Private*? `http://<pc>:3950/api/ping` should answer with JSON.
* **Away from home on your VPN:** is the VPN connected, and are you using the PC's VPN address?

### Offline

* **It says offline, but my internet works:** then the server, or something in between, isn't answering. Tap
  👤 *name* → **Check connection now**. If it stays offline, try **Reload from the server**: a check or an error page
  from Cloudflare shows itself there.
* **I get an error page instead of the site:** the site was never opened on that browser while online, its storage
  was cleared, or you used *Reload from the server* while the server was down. In the last case, refresh.
* **There's no Offline button that works, or saved books are missing:** use the HTTPS address, in the browser you
  saved them with. Private windows don't keep anything.
* **Narrator voiced is greyed out:** that audio isn't made yet. The admin's **Queue** page shows its progress. It
  needs an [inference server](how-it-works.md#narrator-audio-made-ahead).
* **A download is stuck or incomplete:** tap the percentage, **Cancel download**, then start it again.
* **"Update" appears although I changed nothing:** someone changed the book, or a voice it uses. Such updates are
  usually small.

### Listening

* **The first sentence is slow:** the speech model is loading. The banner shows how long it usually takes.
* **It pauses between lines:** the speech model is slower than real time for this text, or two people are listening
  to passages that weren't made yet. The PC makes one passage at a time, whichever is needed soonest. Passages that
  are already made play at once.
* **A speech error is shown:** the speech model failed on that passage. Press play to try again. If it keeps
  happening, the admin finds the reason in `server\data\server.log`.
* **Wrong speaker or voice:** [fix the line](#fixing-lines) or the [character](#the-cast).

### Changing things

* **"You can only change books you added":** the book is someone else's. Add the EPUB yourself to get your own copy, or
  ask the admin.
* **An EPUB won't add:** the message says why: it isn't an EPUB, has no readable text, or is too big (2 GB, or 100 MB
  through Cloudflare's free plan).
