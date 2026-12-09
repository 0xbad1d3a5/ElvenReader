"""On-disk cache of synthesized sentences.

The key covers everything that changes the sound: engine and its options,
voice fingerprint, language, delivery, seed and the *final* text after
pronunciation corrections. Editing a pronunciation therefore changes the key
and stale clips are never reused. Clips are stored untrimmed-of-pauses at
natural speed; tempo and sentence pauses are applied when serving.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from pathlib import Path

_MAGIC = b"ARPC"
_OPUS_MAGIC = b"AROP"
_OPUS_HEADER = struct.Struct("<Id")  # sample_rate, duration_s


def cache_key(**parts) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class AudioCache:
    def __init__(self, root: Path, max_bytes: int):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._size: int | None = None
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.pcm"

    def _opus_path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.opus"

    def get(self, key: str, *, count_miss: bool = True) -> tuple[int, bytes] | None:
        path = self._path(key)
        try:
            data = path.read_bytes()
        except OSError:
            if count_miss:
                self.misses += 1
            return None
        if len(data) < 8 or data[:4] != _MAGIC:
            if count_miss:
                self.misses += 1
            return None
        self.hits += 1
        try:
            os.utime(path)  # LRU by modification time
        except OSError:
            pass
        (rate,) = struct.unpack("<I", data[4:8])
        return rate, data[8:]

    def get_opus(self, key: str, *, count_miss: bool = True) -> tuple[int, float, bytes] | None:
        path = self._opus_path(key)
        try:
            data = path.read_bytes()
        except OSError:
            if count_miss:
                self.misses += 1
            return None
        head = 4 + _OPUS_HEADER.size
        if len(data) < head or data[:4] != _OPUS_MAGIC:
            if count_miss:
                self.misses += 1
            return None
        self.hits += 1
        try:
            os.utime(path)  # LRU by modification time
        except OSError:
            pass
        rate, duration_s = _OPUS_HEADER.unpack_from(data, 4)
        return rate, duration_s, data[head:]

    def has(self, key: str) -> bool:
        return self._opus_path(key).exists() or self._path(key).exists()

    def has_opus(self, key: str) -> bool:
        return self._opus_path(key).exists()

    def peek(self, key: str) -> tuple[int, bytes] | None:
        """Like get, without counting a hit or refreshing the clip's place in the LRU (book file syncs)."""
        try:
            data = self._path(key).read_bytes()
        except OSError:
            return None
        if len(data) < 8 or data[:4] != _MAGIC:
            return None
        (rate,) = struct.unpack("<I", data[4:8])
        return rate, data[8:]

    def peek_opus(self, key: str) -> tuple[int, float, bytes] | None:
        """Like get_opus, without counting a hit or refreshing the clip's place in the LRU (book file syncs)."""
        try:
            data = self._opus_path(key).read_bytes()
        except OSError:
            return None
        head = 4 + _OPUS_HEADER.size
        if len(data) < head or data[:4] != _OPUS_MAGIC:
            return None
        rate, duration_s = _OPUS_HEADER.unpack_from(data, 4)
        return rate, duration_s, data[head:]

    def _write(self, path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        tmp.write_bytes(payload)
        with self._lock:
            try:
                old_size = path.stat().st_size
            except OSError:
                old_size = 0
            try:
                tmp.replace(path)
            except OSError:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            if self._size is None:
                self._size = self._scan()
            else:
                self._size = max(0, self._size - old_size + len(payload))
            if self._size > self.max_bytes:
                self._prune(keep=path)

    def put(self, key: str, sample_rate: int, pcm: bytes) -> None:
        if not pcm or self.max_bytes <= 0:
            return
        self._write(self._path(key), _MAGIC + struct.pack("<I", sample_rate) + pcm)

    def put_opus(self, key: str, sample_rate: int, duration_s: float, opus: bytes) -> None:
        if not opus or self.max_bytes <= 0:
            return
        self._write(self._opus_path(key), _OPUS_MAGIC + _OPUS_HEADER.pack(sample_rate, float(duration_s)) + opus)

    def discard(self, key: str) -> None:
        """Forget one clip (PCM and/or Opus) so it is made again when next played."""
        removed = 0
        for path in (self._path(key), self._opus_path(key)):
            try:
                size = path.stat().st_size
                path.unlink()
                removed += size
            except OSError:
                pass
        if removed:
            with self._lock:
                if self._size is not None:
                    self._size = max(0, self._size - removed)

    def _entries(self) -> list[Path]:
        return [*self.root.glob("*/*.pcm"), *self.root.glob("*/*.opus")]

    def _scan(self) -> int:
        total = 0
        for p in self._entries():
            try:
                total += p.stat().st_size
            except OSError:
                pass
        return total

    def _prune(self, keep: Path | None = None) -> None:
        items: list[tuple[float, int, Path]] = []
        for p in self._entries():
            try:
                st = p.stat()
                items.append((st.st_mtime, st.st_size, p))
            except OSError:
                pass
        items.sort(key=lambda t: t[0])
        size = sum(s for _, s, _ in items)
        target = int(self.max_bytes * 0.8)
        for _, s, p in items:
            if size <= target:
                break
            if p == keep:
                continue
            try:
                p.unlink()
                size -= s
            except OSError:
                pass
        self._size = size

    def stats(self) -> dict:
        with self._lock:
            if self._size is None:
                self._size = self._scan()
            return {"bytes": self._size, "max_bytes": self.max_bytes, "hits": self.hits, "misses": self.misses}
