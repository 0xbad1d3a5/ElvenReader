"""Engine worker process: ``python -m elvenreader_server.engines.worker --module M --port P --secret S``.

Loads one model and synthesizes what the server asks for over a connection to 127.0.0.1:P (frames: protocol.py).
The worker outlives the server: when the server restarts (a deploy), its connection drops, whatever was being made
is dropped, and the model stays loaded until the restarted server connects again (with the same secret) and takes
it over (EngineManager), so a restart doesn't cost a model load. A new connection replaces the old one. Libraries
print freely; stdout and stderr go to the worker's log file (the manager opens it).
"""
from __future__ import annotations

import argparse
import hmac
import importlib
import json
import os
import queue
import socket
import sys
import threading
import time
import traceback

from . import protocol

ALONE_S = 300.0  # with no server connected this long, the worker exits


def _prepare_environment(models_dir: str) -> None:
    if models_dir:
        os.environ["ELVENREADER_MODELS"] = models_dir
        os.environ.setdefault("HF_HOME", os.path.join(models_dir, "hf"))
        os.environ.setdefault("MODELSCOPE_CACHE", os.path.join(models_dir, "modelscope"))
        os.environ.setdefault("TORCH_HOME", os.path.join(models_dir, "torch"))
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(models_dir, "torch", "inductor"))
        os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(models_dir, "torch", "triton"))
        # numba (librosa's cached functions) otherwise writes next to the package in the engine's environment, which
        # the server's account may not change; there, Windows' tempfile retries its "access denied" endlessly.
        os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(models_dir, "work", "numba"))
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


class Worker:
    def __init__(self, engine_module: str, options: dict):
        self.engine_module = engine_module
        self.options = options
        self.out = None  # the server's connection (a binary file), while there is one
        self.sock: socket.socket | None = None
        self.conn_id = 0  # the current connection (requests are tagged with theirs)
        self.alone_since: float | None = time.monotonic()  # no server connected since then
        self.out_lock = threading.Lock()
        self.engine = None
        self.cancelled: set[str] = set()
        self.inbox: queue.Queue = queue.Queue()

    @property
    def connected(self) -> bool:
        return self.out is not None

    def send(self, obj: dict) -> None:
        self._write(protocol.encode_json(obj))

    def send_audio(self, rid: str, pcm: bytes) -> None:
        self._write(protocol.encode_audio(rid, pcm))

    def _write(self, frame: bytes) -> None:
        with self.out_lock:
            if self.out is None:
                return  # nobody to tell: the server went away
            try:
                self.out.write(frame)
                self.out.flush()
            except OSError:
                self.out = None

    def serve(self, server: socket.socket, secret: str) -> None:
        """Accepts the server's connections: each must start with {"secret": ...}; a new one replaces the old."""
        while True:
            conn, _ = server.accept()
            try:
                conn.settimeout(10)
                body = protocol.read_frame_sync(conn.makefile("rb", buffering=0))
                _, msg = protocol.decode(body) if body else ("json", {})
                if not hmac.compare_digest(str(msg.get("secret", "")).encode(), secret.encode()):
                    conn.close()
                    continue
                conn.settimeout(None)
            except (OSError, ValueError):
                conn.close()
                continue
            with self.out_lock:
                if self.sock is not None:
                    try:
                        self.sock.close()
                    except OSError:
                        pass
                self.conn_id += 1
                self.sock, self.out = conn, conn.makefile("wb")
                self.alone_since = None
                cid = self.conn_id
            self.send({"type": "hello", "pid": os.getpid(), "python": sys.version.split()[0],
                       "loaded": self.engine is not None})
            threading.Thread(target=self.reader, args=(conn, cid), daemon=True).start()

    def watch(self) -> None:
        """A worker no server has connected to for ALONE_S exits: a restarted server takes it over within seconds,
        so nobody is coming back for it (and it would hold the GPU)."""
        while True:
            time.sleep(5)
            since = self.alone_since
            if since is not None and time.monotonic() - since > ALONE_S:
                print(f"no server for {ALONE_S:.0f} s: exiting", file=sys.stderr, flush=True)
                os._exit(0)

    def current(self, cid: int) -> bool:
        """Whether connection `cid` is still the server's (what it asked for is still wanted)."""
        return cid == self.conn_id and self.out is not None

    def reader(self, conn: socket.socket, cid: int) -> None:
        """Reads one connection's requests; cancels are applied immediately, others are queued (tagged with the
        connection). When it drops, everything it asked for is dropped (the model stays loaded for the next one)."""
        stream = conn.makefile("rb", buffering=0)
        while True:
            try:
                body = protocol.read_frame_sync(stream)
            except Exception:  # noqa: BLE001
                body = None
            if body is None:
                with self.out_lock:
                    if self.sock is conn:
                        self.sock = self.out = None
                        self.alone_since = time.monotonic()
                return
            _, msg = protocol.decode(body)
            if msg.get("op") == "cancel":
                self.cancelled.add(str(msg.get("id")))
            else:
                self.inbox.put({**msg, "_conn": cid})

    def load(self, announce: bool = False) -> None:
        """Loads the model (once). `announce`: say "loaded" (the server's "load" asks; a server taking over a
        worker that already has its model hears it at once)."""
        t0 = time.perf_counter()
        if self.engine is None:
            module = importlib.import_module(self.engine_module)
            self.engine = module.Engine(self.options)
            self.engine.load()
        if not announce:
            return
        self.send({
            "type": "loaded",
            "sample_rate": self.engine.sample_rate,
            "load_s": round(time.perf_counter() - t0, 2),
            "vram_mb": self.engine.vram_mb(),
        })

    def _stream(self, rid: str, chunks, cid: int) -> None:
        t0 = time.perf_counter()
        samples = 0
        started = False
        for chunk in chunks:
            if not started:
                started = True
                self.send({"type": "start", "id": rid, "sample_rate": self.engine.sample_rate})
            if rid in self.cancelled or not self.current(cid):
                self.cancelled.discard(rid)
                self.send({"type": "cancelled", "id": rid})
                return
            pcm = chunk if isinstance(chunk, (bytes, bytearray)) else _to_pcm16(chunk)
            if pcm:
                samples += len(pcm) // 2
                self.send_audio(rid, bytes(pcm))
        if not started:
            self.send({"type": "start", "id": rid, "sample_rate": self.engine.sample_rate})
        rate = self.engine.sample_rate
        gen_s = time.perf_counter() - t0
        self.cancelled.discard(rid)
        self.send({
            "type": "done",
            "id": rid,
            "gen_s": round(gen_s, 3),
            "audio_s": round(samples / rate, 3),
            "vram_mb": self.engine.vram_mb(),
        })

    def handle(self, msg: dict) -> bool:
        op = msg.get("op")
        rid = str(msg.get("id") or "")
        cid = msg.get("_conn", 0)
        if not self.current(cid):
            return True  # asked over a connection that has gone (the server restarted): nobody wants it now
        try:
            if op == "shutdown":
                return False
            if op == "ping":
                self.send({"type": "pong"})
            elif op == "load":
                self.load(announce=True)
            elif op == "park":
                # Step aside for something else on the GPU without being rebuilt (BaseEngine.park).
                ok = self.engine is not None and getattr(self.engine, "can_park", False)
                if ok:
                    self.engine.park()
                self.send({"type": "parked", "ok": bool(ok)})
            elif op == "unpark":
                self.engine.unpark()
                self.send({"type": "unparked"})
            elif op == "synth":
                self.load()
                if rid in self.cancelled:
                    self.cancelled.discard(rid)
                    self.send({"type": "cancelled", "id": rid})
                else:
                    self._stream(rid, self.engine.synthesize(msg, lambda: rid in self.cancelled or not self.current(cid)),
                                 cid)
            elif op == "design":
                self.load()
                self._stream(rid, self.engine.design_voice(msg.get("description", ""), msg.get("text", ""),
                                                           msg.get("seed")), cid)
            else:
                self.send({"type": "error", "id": rid, "detail": f"unknown op {op!r}"})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            self.send({"type": "error", "id": rid, "op": op, "detail": f"{type(exc).__name__}: {exc}"})
        return True


def _to_pcm16(samples) -> bytes:
    import numpy as np

    if hasattr(samples, "detach"):
        samples = samples.detach().to("cpu").float().numpy()
    arr = np.asarray(samples)
    while arr.ndim > 1:
        arr = arr.mean(axis=int(np.argmin(arr.shape))) if arr.dtype != np.int16 else arr.reshape(-1)
    if arr.dtype == np.int16:
        return arr.astype("<i2").tobytes()
    arr = arr.astype(np.float32)
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument("--options", default="{}")
    parser.add_argument("--models-dir", default="")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--secret", required=True)
    parser.add_argument("--ready", default="")  # a file to create once listening (the manager waits for it)
    args = parser.parse_args(argv)
    _prepare_environment(args.models_dir)
    sys.stdin = open(os.devnull, "r")  # importing torch probes stdin
    server = socket.create_server(("127.0.0.1", args.port))
    if args.ready:
        open(args.ready, "w").close()
    worker = Worker(args.module, json.loads(args.options))
    threading.Thread(target=worker.serve, args=(server, args.secret), daemon=True).start()
    threading.Thread(target=worker.watch, daemon=True).start()
    while worker.handle(worker.inbox.get()):
        pass
    # Skip interpreter finalisation (and CUDA teardown) and leave immediately.
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
