"use strict";

const CACHE = "elvenreader-shell-__HASH__";
const SHELL_URLS = ["/books", "/manifest.webmanifest", "/icon.svg"];

const OFFLINE_SCHEMA_VERSION = 1;
const SUPPORTED_BOOK_FORMAT_VERSION = 1;
const OFFLINE_DB_NAME = "elvenreader-offline";
const OFFLINE_CLIP_BATCH = 50;

// The server marks every response. Without the mark it came from something in between (Cloudflare, a login portal).
const genuine = (res) => !!res && res.headers.has("X-ElvenReader");
const fromElsewhere = (res) => !genuine(res) && (!res.ok || (res.headers.get("Content-Type") || "").includes("html"));

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    await Promise.all(SHELL_URLS.map(async (url) => {
      const res = await fetch(url, { cache: "reload" });
      if (!res.ok || !genuine(res)) throw new Error("Not from ElvenReader: " + url);  // keep the worker we have
      await cache.put(url, res);
    }));
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys.filter((k) => k.startsWith("elvenreader-shell-") && k !== CACHE).map((k) => caches.delete(k))
      ))
      .then(() => self.clients.claim())
  );
});

/* The page comes from the cache at once, so a slow or missing server can't hold it up. Updates arrive with a new
   worker (its CACHE name changes with the page), which the browser looks for whenever a page opens. After an
   "open-fresh" message the next page is asked of the server itself, whatever it answers: the way through a challenge
   page. Only that one, so a refresh brings the saved page back. */
let freshOnce = false;
async function openPage(req) {
  const fresh = freshOnce;
  freshOnce = false;
  const cache = await caches.open(CACHE);
  const saved = await cache.match("/books");
  if (saved && !fresh && !saved.headers.has("X-ElvenReader-Local")) return saved;
  const res = await fetch(req).catch(() => null);
  if (res && res.type === "opaqueredirect") return res;
  if (!genuine(res) || res.status >= 500) return (fresh && res && res.status < 500 ? res : saved) || res || Response.error();
  if (res.ok) await cache.put("/books", res.clone()).catch(() => {});
  return res;
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/api/") || url.pathname === "/sw.js") return;

  if ((req.mode === "navigate" && url.pathname === "/") || url.pathname === "/books" || url.pathname.startsWith("/books/")) {
    event.respondWith(openPage(req));
    return;
  }

  if (url.pathname === "/manifest.webmanifest" || url.pathname === "/icon.svg") {
    event.respondWith(
      caches.open(CACHE).then((c) =>
        c.match(url.pathname).then((cached) => {
          const fresh = fetch(req).then((res) => {
            if (res.ok && genuine(res)) c.put(url.pathname, res.clone());
            return res;
          }).catch(() => cached);
          return cached || fresh;
        })
      )
    );
  }
});

/* ------------------------------------------------------ IndexedDB offline store */

let dbPromise = null;
function openDB() {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    const req = indexedDB.open(OFFLINE_DB_NAME, OFFLINE_SCHEMA_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains("meta")) db.createObjectStore("meta", { keyPath: "key" });
      if (!db.objectStoreNames.contains("books")) db.createObjectStore("books", { keyPath: "id" });
      if (!db.objectStoreNames.contains("assets")) {
        const s = db.createObjectStore("assets", { keyPath: "k" });
        s.createIndex("by_book", "book_id", { unique: false });
      }
      if (!db.objectStoreNames.contains("clips")) {
        const s = db.createObjectStore("clips", { keyPath: "k" });
        s.createIndex("by_book", "book_id", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => { dbPromise = null; reject(req.error); };
  });
  return dbPromise;
}

const reqP = (r) => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const txP = (tx) => new Promise((res, rej) => {
  tx.oncomplete = () => res();
  tx.onerror = () => rej(tx.error);
  tx.onabort = () => rej(tx.error || new Error("Transaction aborted"));
});

async function deleteByBook(storeName, bookId) {
  const db = await openDB();
  const tx = db.transaction(storeName, "readwrite");
  const idx = tx.objectStore(storeName).index("by_book");
  await new Promise((res, rej) => {
    const cur = idx.openKeyCursor(IDBKeyRange.only(bookId));
    cur.onsuccess = () => {
      const c = cur.result;
      if (!c) { res(); return; }
      tx.objectStore(storeName).delete(c.primaryKey);
      c.continue();
    };
    cur.onerror = () => rej(cur.error);
  });
  await txP(tx);
}

const DB = {
  async getMeta(key) {
    const db = await openDB();
    const r = await reqP(db.transaction("meta", "readonly").objectStore("meta").get(key));
    return r ? r.value : null;
  },
  async putMeta(key, value) {
    const db = await openDB();
    const tx = db.transaction("meta", "readwrite");
    tx.objectStore("meta").put({ key, value, updated: Date.now() });
    await txP(tx);
  },
  async deleteMeta(key) {
    const db = await openDB();
    const tx = db.transaction("meta", "readwrite");
    tx.objectStore("meta").delete(key);
    await txP(tx);
  },
  async getBook(id) {
    const db = await openDB();
    return (await reqP(db.transaction("books", "readonly").objectStore("books").get(id))) || null;
  },
  async putBook(rec) {
    const db = await openDB();
    const tx = db.transaction("books", "readwrite");
    tx.objectStore("books").put(rec);
    await txP(tx);
  },
  async deleteBook(id) {
    await deleteByBook("clips", id);
    await deleteByBook("assets", id);
    const db = await openDB();
    const tx = db.transaction("books", "readwrite");
    tx.objectStore("books").delete(id);
    await txP(tx);
  },
  async clearClips(id) { await deleteByBook("clips", id); },
  async putAsset(bookId, path, hash, blob) {
    const db = await openDB();
    const tx = db.transaction("assets", "readwrite");
    tx.objectStore("assets").put({ k: bookId + "\0" + path, book_id: bookId, path, hash, blob });
    await txP(tx);
  },
  async deleteAssets(bookId, paths) {
    if (!paths.length) return;
    const db = await openDB();
    const tx = db.transaction("assets", "readwrite");
    const s = tx.objectStore("assets");
    for (const p of paths) s.delete(bookId + "\0" + p);
    await txP(tx);
  },
  async listAssets(bookId) {
    const db = await openDB();
    const out = new Map();
    const tx = db.transaction("assets", "readonly");
    const idx = tx.objectStore("assets").index("by_book");
    await new Promise((res, rej) => {
      const cur = idx.openCursor(IDBKeyRange.only(bookId));
      cur.onsuccess = () => {
        const c = cur.result;
        if (!c) { res(); return; }
        const v = c.value;
        out.set(v.path, { hash: v.hash, size: v.blob ? v.blob.size : 0 });
        c.continue();
      };
      cur.onerror = () => rej(cur.error);
    });
    return out;
  },
  async putClips(items) {
    if (!items.length) return;
    const db = await openDB();
    const tx = db.transaction("clips", "readwrite");
    const s = tx.objectStore("clips");
    for (const it of items) s.put(it);
    await txP(tx);
  },
  async deleteClips(bookId, segIds) {
    if (!segIds.length) return;
    const db = await openDB();
    const tx = db.transaction("clips", "readwrite");
    const s = tx.objectStore("clips");
    for (const sid of segIds) s.delete(bookId + "\0" + sid);
    await txP(tx);
  },
  async listClips(bookId) {
    const db = await openDB();
    const out = new Map();
    const tx = db.transaction("clips", "readonly");
    const idx = tx.objectStore("clips").index("by_book");
    await new Promise((res, rej) => {
      const cur = idx.openCursor(IDBKeyRange.only(bookId));
      cur.onsuccess = () => {
        const c = cur.result;
        if (!c) { res(); return; }
        const v = c.value;
        out.set(v.seg_id, { content: v.content, size: v.blob ? v.blob.size : 0 });
        c.continue();
      };
      cur.onerror = () => rej(cur.error);
    });
    return out;
  },
};

function parseClipFrames(buffer) {
  const view = new DataView(buffer);
  const dec = new TextDecoder();
  const out = [];
  let off = 0;
  while (off + 4 <= buffer.byteLength) {
    const hlen = view.getUint32(off, false);
    off += 4;
    if (off + hlen > buffer.byteLength) break;
    const hdr = JSON.parse(dec.decode(new Uint8Array(buffer, off, hlen)));
    off += hlen;
    const size = Number(hdr.size) || 0;
    if (off + size > buffer.byteLength) break;
    const blob = new Blob([buffer.slice(off, off + size)], { type: hdr.mime || "audio/ogg" });
    off += size;
    out.push({ id: hdr.id, content: hdr.content || "", blob });
  }
  return out;
}

/* ------------------------------------------------------ SW offline download manager */

const JOBS = new Map(); // bookId -> { bookId, mode, done, total, pct, label, bgId, ctrl }

function publicJobs() {
  return [...JOBS.values()].map((j) => ({
    bookId: j.bookId,
    mode: j.mode,
    done: j.done,
    total: j.total,
    pct: j.pct,
    label: j.label,
    background: !!j.bgId,
  }));
}

async function broadcast(msg) {
  const clients = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
  for (const c of clients) {
    try { c.postMessage(msg); } catch (_) {}
  }
}

async function broadcastJobs() {
  await broadcast({ type: "offline-progress", jobs: publicJobs() });
}

async function swFetch(path, token, opts = {}) {
  const headers = { Authorization: "Bearer " + token, ...(opts.headers || {}) };
  const r = await fetch(path, { cache: "no-cache", ...opts, headers });
  if (fromElsewhere(r)) throw new Error("Server unreachable");
  if (!r.ok) {
    let msg = "HTTP " + r.status;
    try {
      const ct = r.headers.get("Content-Type") || "";
      if (ct.includes("json")) {
        const d = await r.json();
        if (d && d.error) msg = d.error;
      }
    } catch (_) {}
    throw new Error(msg);
  }
  return r;
}

async function computeBookBytes(bookId, book, script) {
  const [assets, clips] = await Promise.all([DB.listAssets(bookId), DB.listClips(bookId)]);
  let bytes = new Blob([JSON.stringify(book || {}), JSON.stringify(script || {})]).size;
  for (const a of assets.values()) bytes += a.size;
  for (const c of clips.values()) bytes += c.size;
  return { bytes, clipCount: clips.size };
}

async function refreshStoredBytes(bookId) {
  const rec = await DB.getBook(bookId);
  if (!rec) return;
  const { bytes, clipCount } = await computeBookBytes(bookId, rec.book, rec.script);
  await DB.putBook({ ...rec, bytes, voiced_base: clipCount });
}

async function commitCompletedBook({ bookId, userId, mode, audioFormat, manifest, book, script, summary, existing }) {
  const { bytes, clipCount } = await computeBookBytes(bookId, book, script);
  await DB.putBook({
    id: bookId,
    user_id: userId,
    mode,
    schema_version: OFFLINE_SCHEMA_VERSION,
    format_version: manifest.format_version || 1,
    generation: manifest.generation || 0,
    script_hash: manifest.script_hash || "",
    audio_hash: manifest.audio_hash || "",
    base_narrator_voice: manifest.base_narrator_voice || "",
    segments: manifest.segments || 0,
    voiced_base: mode === "narrator" ? clipCount : 0,
    audio_format: audioFormat,
    complete: true,
    book,
    script,
    summary: summary || (existing && existing.summary) || { id: bookId, title: book.title, author: book.author },
    bytes,
    saved_at: Date.now(),
  });
}

async function swReport(token, kind, data) {
  if (!token) return;
  try {
    await fetch("/api/client-log", {
      method: "POST",
      headers: { Authorization: "Bearer " + token, "Content-Type": "application/json" },
      body: JSON.stringify({ kind, sw: CACHE, ...data }),
    });
  } catch (_) {}
}

function attachBgProgress(bg, job, expectedBytes = 0) {
  const sync = () => {
    if (!JOBS.has(job.bookId)) return;
    const denom = expectedBytes || bg.downloadTotal || 0;
    if (denom > 0 && bg.downloaded > 0) {
      job.pct = Math.min(99, Math.round((bg.downloaded / denom) * 100));
    }
    const mb = bg.downloaded > 0 ? `${(bg.downloaded / (1024 * 1024)).toFixed(1)} MB` : "";
    job.label = mb ? `Background download (${mb})\u2026` : "Background download\u2026";
    broadcastJobs();
  };
  bg.addEventListener("progress", sync);
  sync();
}

async function reconcileBgJobs() {
  if (!self.registration || !self.registration.backgroundFetch) return;
  try {
    const ids = await self.registration.backgroundFetch.getIds();
    for (const bgId of ids) {
      const meta = await DB.getMeta("bgjob:" + bgId);
      if (!meta || !meta.bookId) continue;
      const bg = await self.registration.backgroundFetch.get(bgId);
      if (!bg) continue;
      const denom = meta.expectedBytes || bg.downloadTotal || 0;
      const pct = denom > 0 ? Math.min(99, Math.round((bg.downloaded / denom) * 100)) : 0;
      const existing = JOBS.get(meta.bookId);
      if (existing) {
        existing.pct = pct;
        if (bg.downloaded > 0) {
          existing.label = `Background download (${(bg.downloaded / (1024 * 1024)).toFixed(1)} MB)\u2026`;
        }
        continue;
      }
      const job = {
        bookId: meta.bookId,
        mode: meta.mode,
        done: 0,
        total: 100,
        pct,
        label: "Background download\u2026",
        bgId,
        ctrl: null,
      };
      JOBS.set(meta.bookId, job);
      attachBgProgress(bg, job, meta.expectedBytes || 0);
    }
  } catch (_) {}
}

async function startDownload({ bookId, mode, token, userId, audioFormat, summary }) {
  if (!bookId || !token) return;
  if (JOBS.has(bookId)) {
    await broadcastJobs();
    return;
  }
  const ctrl = new AbortController();
  const job = { bookId, mode, done: 0, total: 1, pct: 0, label: "Checking manifest\u2026", bgId: null, ctrl };
  JOBS.set(bookId, job);
  await broadcastJobs();

  let handedToBgFetch = false;
  try {
    const existing = await DB.getBook(bookId);
    const fmt = mode === "narrator" ? (audioFormat === "mp3" ? "mp3" : "opus") : "";
    let manifest, book, script;

    for (let pass = 0; pass < 2; pass++) {
      job.label = pass === 0 ? "Fetching book\u2026" : "Syncing new clips\u2026";
      await broadcastJobs();

      const [mRes, bRes, sRes] = await Promise.all([
        swFetch(`/api/books/${bookId}/offline-manifest`, token, { signal: ctrl.signal }),
        pass === 0 ? swFetch(`/api/books/${bookId}`, token, { signal: ctrl.signal }) : Promise.resolve(null),
        swFetch(`/api/books/${bookId}/script`, token, { signal: ctrl.signal }),
      ]);
      manifest = await mRes.json();
      if (pass === 0) book = await bRes.json();
      script = await sRes.json();

      if ((manifest.format_version || 1) > SUPPORTED_BOOK_FORMAT_VERSION) {
        throw new Error("Server book format is newer \u2014 reload ElvenReader first.");
      }

      if (pass === 0) {
        swFetch("/api/voices?all=1", token, { signal: ctrl.signal })
          .then((r) => r.json())
          .then((v) => userId && DB.putMeta("voices:" + userId, v))
          .catch(() => {});
        const { bytes: initBytes } = await computeBookBytes(bookId, book, script);
        await DB.putBook({
          ...(existing || {}),
          id: bookId,
          user_id: userId,
          mode,
          schema_version: OFFLINE_SCHEMA_VERSION,
          format_version: manifest.format_version || 1,
          generation: existing ? existing.generation : 0,
          script_hash: existing ? existing.script_hash : "",
          audio_hash: existing ? existing.audio_hash : "",
          base_narrator_voice: manifest.base_narrator_voice || "",
          audio_format: fmt,
          complete: false,
          bytes: initBytes,
          book,
          script,
          summary: summary || (existing && existing.summary) || { id: bookId, title: book.title, author: book.author },
          saved_at: Date.now(),
        });
      }

      // 1. Diff cover & chapter illustrations
      const localAssets = await DB.listAssets(bookId);
      const wantAssets = new Map();
      if (manifest.assets && manifest.assets.cover) {
        wantAssets.set("__cover__", {
          hash: manifest.assets.cover.hash,
          size: manifest.assets.cover.size || 0,
          url: `/api/books/${bookId}/cover?w=512`,
        });
      }
      for (const [p, info] of Object.entries((manifest.assets && manifest.assets.pictures) || {})) {
        wantAssets.set(p, {
          hash: info.hash,
          size: info.size || 0,
          url: `/api/books/${bookId}/picture?path=${encodeURIComponent(p)}`,
        });
      }
      const dropAssets = [...localAssets.keys()].filter((k) => !wantAssets.has(k));
      if (dropAssets.length) await DB.deleteAssets(bookId, dropAssets);
      const fetchAssets = [...wantAssets.entries()].filter(([k, w]) => {
        const cur = localAssets.get(k);
        return !cur || cur.hash !== w.hash;
      });

      // 2. Diff narrator clips
      let toFetchClips = [];
      const manifestClips = manifest.clips || {};
      if (mode === "text") {
        await DB.clearClips(bookId);
      } else {
        if (existing && existing.audio_format && existing.audio_format !== fmt) {
          await DB.clearClips(bookId);
        }
        const localClips = await DB.listClips(bookId);
        const dropClips = [...localClips.keys()].filter((sid) => !(sid in manifestClips));
        if (dropClips.length) await DB.deleteClips(bookId, dropClips);
        toFetchClips = Object.entries(manifestClips)
          .filter(([sid, info]) => {
            const cur = localClips.get(sid);
            return !cur || cur.content !== (info[0] || "");
          })
          .map(([sid]) => sid);
      }

      // 3. In-Service-Worker download loop (survives in-app page navigation on every browser)
      job.total = Math.max(1, fetchAssets.length + toFetchClips.length);
      job.done = 0;
      job.pct = 0;
      await broadcastJobs();

      for (const [k, w] of fetchAssets) {
        if (ctrl.signal.aborted) throw new DOMException("Cancelled", "AbortError");
        job.label = `Images (${job.done + 1}/${fetchAssets.length})\u2026`;
        await broadcastJobs();
        const r = await swFetch(w.url, token, { signal: ctrl.signal });
        const blob = await r.blob();
        if (blob) await DB.putAsset(bookId, k, w.hash, blob);
        job.done++;
        job.pct = Math.min(99, Math.round((job.done / job.total) * 100));
        await broadcastJobs();
      }

      let drifted = false;
      if (mode === "narrator" && toFetchClips.length) {
        let fetchedClips = 0;
        for (let i = 0; i < toFetchClips.length; i += OFFLINE_CLIP_BATCH) {
          if (ctrl.signal.aborted) throw new DOMException("Cancelled", "AbortError");
          const batch = toFetchClips.slice(i, i + OFFLINE_CLIP_BATCH);
          job.label = `Audio ${fetchedClips}/${toFetchClips.length}\u2026`;
          await broadcastJobs();
          const r = await swFetch(`/api/books/${bookId}/offline-clips`, token, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ segments: batch, format: fmt }),
            signal: ctrl.signal,
          });
          const respGen = Number(r.headers.get("X-Elvenbook-Generation") || 0);
          const respAudioHash = r.headers.get("X-Elvenbook-Audio-Hash") || "";
          if (
            (respGen && manifest.generation && respGen !== manifest.generation)
            || (respAudioHash && manifest.audio_hash && respAudioHash !== manifest.audio_hash)
          ) {
            drifted = true;
          }
          const frames = parseClipFrames(await r.arrayBuffer());
          await DB.putClips(frames.map((f) => ({
            k: bookId + "\0" + f.id,
            book_id: bookId,
            seg_id: f.id,
            content: f.content,
            blob: f.blob,
          })));
          fetchedClips += batch.length;
          job.done += batch.length;
          job.pct = Math.min(99, Math.round((job.done / job.total) * 100));
          await broadcastJobs();
        }
      }
      if (!drifted) break;
    }

    await commitCompletedBook({ bookId, userId, mode, audioFormat: fmt, manifest, book, script, summary, existing });
    job.pct = 100;
    JOBS.delete(bookId);
    await swReport(token, "offline-done", { bookId, mode, via: "sw" });
    await broadcast({ type: "offline-done", bookId, jobs: publicJobs() });
  } catch (err) {
    JOBS.delete(bookId);
    await refreshStoredBytes(bookId).catch(() => {});
    if (err && err.name === "AbortError") {
      await broadcastJobs();
    } else {
      const msg = (err && err.message) || String(err);
      await swReport(token, "offline-error", { bookId, mode, via: "sw", error: msg });
      await broadcast({ type: "offline-error", bookId, error: msg, jobs: publicJobs() });
    }
  } finally {
    if (!handedToBgFetch && JOBS.get(bookId) === job) {
      JOBS.delete(bookId);
      await broadcastJobs();
    }
  }
}

async function cancelDownload(bookId) {
  const job = JOBS.get(bookId);
  if (!job) {
    await reconcileBgJobs();
  }
  const active = JOBS.get(bookId);
  if (!active) {
    await broadcastJobs();
    return;
  }
  if (active.bgId && self.registration && self.registration.backgroundFetch) {
    try {
      const bg = await self.registration.backgroundFetch.get(active.bgId);
      if (bg) await bg.abort();
    } catch (_) {}
    await DB.deleteMeta("bgjob:" + active.bgId).catch(() => {});
  }
  if (active.ctrl) active.ctrl.abort();
  JOBS.delete(bookId);
  await broadcastJobs();
}

self.addEventListener("message", (event) => {
  const msg = event.data || {};
  if (msg.type === "open-fresh") {
    freshOnce = true;
    if (event.ports && event.ports[0]) event.ports[0].postMessage({ ok: true });
    return;
  }
  if (msg.type === "offline-ping") {
    if (event.ports && event.ports[0]) {
      event.ports[0].postMessage({ ok: true, cache: CACHE });
    }
    return;
  }
  if (msg.type === "offline-status" || msg.type === "offline-bg-attached") {
    event.waitUntil(reconcileBgJobs().then(broadcastJobs));
  } else if (msg.type === "offline-start") {
    event.waitUntil(startDownload(msg));
  } else if (msg.type === "offline-cancel") {
    event.waitUntil(cancelDownload(msg.bookId));
  } else if (msg.type === "offline-remove") {
    event.waitUntil(
      cancelDownload(msg.bookId)
        .then(() => DB.deleteBook(msg.bookId))
        .then(() => broadcast({ type: "offline-removed", bookId: msg.bookId, jobs: publicJobs() }))
    );
  }
});

/* ------------------------------------------------------ Background Fetch handlers */

async function unpackBundleStream(res, meta, onProgress) {
  const dec = new TextDecoder();
  const clipBatch = [];
  const flushClips = async () => {
    if (!clipBatch.length) return;
    const batch = clipBatch.splice(0, clipBatch.length);
    await DB.putClips(batch);
  };

  let state = 0; // 0 = read 4-byte hlen, 1 = read header JSON, 2 = read payload
  let need = 4;
  let hdr = null;
  const chunks = [];
  let buffered = 0;
  let bytesRead = 0;
  let lastReported = 0;
  const totalBytes = meta.expectedBytes || Number(res.headers.get("Content-Length") || 0);

  const take = (n) => {
    const out = new Uint8Array(n);
    let pos = 0;
    while (pos < n) {
      const head = chunks[0];
      const grab = Math.min(head.byteLength, n - pos);
      out.set(head.subarray(0, grab), pos);
      pos += grab;
      if (grab === head.byteLength) chunks.shift();
      else chunks[0] = head.subarray(grab);
    }
    buffered -= n;
    return out;
  };

  const processBuffer = async () => {
    while (buffered >= need) {
      if (state === 0) {
        const b = take(4);
        need = new DataView(b.buffer, b.byteOffset, 4).getUint32(0, false);
        state = 1;
      } else if (state === 1) {
        hdr = JSON.parse(dec.decode(take(need)));
        need = Number(hdr.size) || 0;
        state = 2;
      } else {
        const payload = need > 0 ? take(need) : new Uint8Array(0);
        const blob = new Blob([payload], { type: hdr.mime || "application/octet-stream" });
        if (hdr.kind === "asset" && hdr.path) {
          await DB.putAsset(meta.bookId, hdr.path, hdr.hash || "", blob);
        } else if (hdr.id) {
          clipBatch.push({
            k: meta.bookId + "\0" + hdr.id,
            book_id: meta.bookId,
            seg_id: hdr.id,
            content: hdr.content || "",
            blob,
          });
          if (clipBatch.length >= 100) await flushClips();
        }
        hdr = null;
        state = 0;
        need = 4;
      }
    }
  };

  if (res.body && typeof res.body.getReader === "function") {
    const reader = res.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        chunks.push(value);
        buffered += value.byteLength;
        bytesRead += value.byteLength;
        await processBuffer();
        if (onProgress && totalBytes > 0 && bytesRead - lastReported >= 4 * 1024 * 1024) {
          lastReported = bytesRead;
          onProgress(Math.min(99, Math.round((bytesRead / totalBytes) * 100)));
        }
      }
    }
  } else {
    const buf = new Uint8Array(await res.arrayBuffer());
    chunks.push(buf);
    buffered += buf.byteLength;
    await processBuffer();
  }
  await flushClips();
  if (state !== 0 || buffered) throw new Error("The download ended early");
}

async function saveBgRecords(bg, meta, strict, onStep) {
  const records = await bg.matchAll();
  const assetUrls = meta.assetUrls || {};
  let saved = 0, badStatus = 0;
  for (let i = 0; i < records.length; i++) {
    const record = records[i];
    let res;
    try {
      res = await record.responseReady;
    } catch (err) {
      if (strict) throw err;
      continue;
    }
    if (!res || !res.ok || fromElsewhere(res)) {
      if (!badStatus && res) badStatus = res.status;
      if (strict) throw new Error(res && res.ok ? "Server unreachable" : `HTTP ${res ? res.status : 0}`);
      continue;
    }
    const url = record.request.url;
    if (url.includes("/offline-bundle")) {
      await unpackBundleStream(res, meta, (pct) => {
        if (onStep) onStep(pct, 100, true);
      });
    } else if (url in assetUrls) {
      const info = assetUrls[url];
      const blob = await res.blob();
      if (blob) await DB.putAsset(meta.bookId, info.key, info.hash, blob);
    } else if (url.includes("/offline-clips")) {
      const frames = parseClipFrames(await res.arrayBuffer());
      await DB.putClips(frames.map((f) => ({
        k: meta.bookId + "\0" + f.id,
        book_id: meta.bookId,
        seg_id: f.id,
        content: f.content,
        blob: f.blob,
      })));
    }
    saved++;
    if (onStep && !url.includes("/offline-bundle") && (i % 4 === 0 || i === records.length - 1)) {
      onStep(i + 1, records.length, false);
    }
  }
  return { saved, total: records.length, badStatus };
}

self.addEventListener("backgroundfetchsuccess", (event) => {
  const bg = event.registration;
  event.waitUntil((async () => {
    const meta = await DB.getMeta("bgjob:" + bg.id);
    if (!meta) return;
    const job = JOBS.get(meta.bookId) || {
      bookId: meta.bookId, mode: meta.mode, done: 0, total: 100, pct: 99, label: "Saving to device\u2026", bgId: bg.id, ctrl: null,
    };
    JOBS.set(meta.bookId, job);
    try {
      await saveBgRecords(bg, meta, true, (done, total, isPct) => {
        job.pct = 99;
        job.label = isPct ? `Saving to device (${done}%)\u2026` : `Saving to device (${done}/${total})\u2026`;
        broadcastJobs();
      });
      const existing = await DB.getBook(meta.bookId);
      await commitCompletedBook({
        bookId: meta.bookId,
        userId: meta.userId,
        mode: meta.mode,
        audioFormat: meta.audioFormat,
        manifest: meta.manifest,
        book: meta.book,
        script: meta.script,
        summary: meta.summary,
        existing,
      });
      await DB.deleteMeta("bgjob:" + bg.id);
      JOBS.delete(meta.bookId);
      await swReport(meta.token, "offline-done", { bookId: meta.bookId, mode: meta.mode, via: "bgfetch", downloaded: bg.downloaded });
      await event.updateUI({ title: `Saved offline: ${(meta.book && meta.book.title) || meta.bookId}` }).catch(() => {});
      await broadcast({ type: "offline-done", bookId: meta.bookId, jobs: publicJobs() });
    } catch (err) {
      await DB.deleteMeta("bgjob:" + bg.id).catch(() => {});
      JOBS.delete(meta.bookId);
      const msg = (err && err.message) || String(err);
      await swReport(meta.token, "offline-error", { bookId: meta.bookId, via: "bgfetch-save", error: msg });
      await event.updateUI({ title: `Download failed: ${(meta.book && meta.book.title) || meta.bookId}` }).catch(() => {});
      await broadcast({ type: "offline-error", bookId: meta.bookId, error: msg, jobs: publicJobs() });
    }
  })());
});

self.addEventListener("backgroundfetchfail", (event) => {
  const bg = event.registration;
  event.waitUntil((async () => {
    const meta = await DB.getMeta("bgjob:" + bg.id);
    if (!meta) return;
    const stats = await saveBgRecords(bg, meta, false).catch(() => ({ saved: 0, total: 0, badStatus: 0 }));
    await refreshStoredBytes(meta.bookId).catch(() => {});
    await DB.deleteMeta("bgjob:" + bg.id).catch(() => {});
    JOBS.delete(meta.bookId);
    const reason = bg.failureReason || "unknown";
    await swReport(meta.token, "offline-bg-fail", {
      bookId: meta.bookId, reason, downloaded: bg.downloaded, downloadTotal: bg.downloadTotal,
      saved: stats.saved, total: stats.total, badStatus: stats.badStatus,
    });
    const detail = stats.badStatus ? `${reason} (HTTP ${stats.badStatus})` : reason;
    await event.updateUI({ title: `Download failed (${detail}): ${(meta.book && meta.book.title) || meta.bookId}` }).catch(() => {});
    await broadcast({
      type: "offline-error",
      bookId: meta.bookId,
      error: `Background download failed (${detail}) \u2014 tap Resume offline to retry.`,
      jobs: publicJobs(),
    });
  })());
});

self.addEventListener("backgroundfetchabort", (event) => {
  const bg = event.registration;
  event.waitUntil((async () => {
    const meta = await DB.getMeta("bgjob:" + bg.id);
    if (!meta) return;
    await saveBgRecords(bg, meta, false).catch(() => {});
    await refreshStoredBytes(meta.bookId).catch(() => {});
    await DB.deleteMeta("bgjob:" + bg.id).catch(() => {});
    JOBS.delete(meta.bookId);
    await broadcastJobs();
  })());
});

self.addEventListener("backgroundfetchclick", (event) => {
  const bg = event.registration;
  event.waitUntil((async () => {
    const meta = await DB.getMeta("bgjob:" + bg.id);
    const target = meta && meta.bookId ? `/books/${meta.bookId}` : "/books";
    const clients = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    if (clients.length) {
      await clients[0].focus();
      return;
    }
    await self.clients.openWindow(target);
  })());
});
