"""Silent conversation mode.

  ./silent chat                       mouth a message, a local AI (Ollama) replies on screen
  ./silent chat --speak               ...and says the reply out loud (in your headphones)
  ./silent chat --listen 7777 --peer 192.168.1.20:7777 --assistant none
                                      two people, two Macs: each mouthed message appears on the
                                      other person's screen ("a conversation across the room")

Push-to-talk works exactly like `live`. Nothing is typed into other apps in this mode.
"""
from __future__ import annotations

import json
import queue
import socket
import socketserver
import subprocess
import sys
import threading
import time
import textwrap

import cv2
import numpy as np

from silentspeech.app import Live, draw_overlay

MAX_MSG = 500
MAX_HISTORY = 300       # messages kept for the panel
MAX_PEERS = 4           # simultaneous peer connections
MAX_PER_CONNECTION = 200
SPEAK_QUEUE = 5         # pending things to say; extra ones are dropped, never piled up
SYSTEM = ("You are chatting with someone who mouths words silently at a webcam. Their messages come "
          "from a lip-reading model, so some words may be wrong (lip shapes that look alike: p/b/m, "
          "f/v, t/d/n, and short words get dropped). Always answer your best guess of what they meant, "
          "directly, as if they had said it clearly; never comment on the wording. Reply in one or two "
          "short sentences of plain text, no lists, no emoji, no dashes. Only when the message has no "
          "recognizable meaning at all, ask them to mouth it again.")


def ascii_text(text: str) -> str:
    """OpenCV's Hershey fonts only draw ASCII: map typographic characters, drop the rest."""
    import unicodedata
    for a, b in (("\u2014", ", "), ("\u2013", "-"), ("\u2018", "'"), ("\u2019", "'"),
                 ("\u201c", '"'), ("\u201d", '"'), ("\u2026", "...")):
        text = text.replace(a, b)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def add_chat_args(sp):
    sp.add_argument("--assistant", default="qwen3:4b-instruct",
                    help="Ollama model that replies, or 'none' (default qwen3:4b-instruct)")
    sp.add_argument("--speak", action="store_true", help="say replies and incoming messages out loud (macOS say)")
    sp.add_argument("--listen", type=int, default=None, help="receive messages from a peer on this TCP port")
    sp.add_argument("--peer", default=None, help="send your messages to host:port (another silentspeech chat)")
    sp.add_argument("--name", default=socket.gethostname().split(".")[0], help="your name shown to the peer")
    sp.set_defaults(type=False)


class Chat(Live):
    def __init__(self, args):
        args.type = False
        super().__init__(args)
        self.msgs: list[tuple[str, str]] = []   # (who, text): who in you / ai / peer name / system
        self.msg_lock = threading.Lock()
        self.panel_cache = (None, None)
        self.server = None
        self.speech: queue.Queue = queue.Queue(maxsize=SPEAK_QUEUE)
        if args.peer:
            host, _, port = args.peer.rpartition(":")
            if not host or not port.isdigit():
                sys.exit(f"--peer must look like host:port, got {args.peer!r}")
        if args.speak:
            threading.Thread(target=self.speaker, daemon=True).start()
        if args.listen:
            self.server = start_listener(args.listen, self.receive)
            self.add("system", f"listening for a peer on port {args.listen}")

    # ------------------------------------------------------------ conversation
    def add(self, who: str, text: str):
        text = ascii_text(text)
        with self.msg_lock:
            self.msgs.append((who, text))
            del self.msgs[:-MAX_HISTORY]
        print(f"[chat] {who}: {text}", flush=True)

    def ready_status(self) -> str:
        return f"hold {self.args.key.replace('_', ' ')} and mouth a message"

    def on_text(self, text: str):
        self.text = text
        self.add("you", text)
        if self.args.peer:
            try:
                send(self.args.peer, self.args.name, text)
            except OSError as e:
                self.add("system", f"could not reach {self.args.peer}: {e.__class__.__name__}")
        if self.args.assistant and self.args.assistant != "none":
            self.status = "thinking..."
            reply = self.reply()
            if reply:
                self.add("ai", reply)
                self.say(reply)

    def reply(self) -> str | None:
        with self.msg_lock:
            convo = [m for m in self.msgs if m[0] in ("you", "ai")][-12:]
        messages = [{"role": "system", "content": SYSTEM}]
        messages += [{"role": "user" if who == "you" else "assistant", "content": text} for who, text in convo]
        try:
            import ollama
            r = ollama.Client(timeout=60).chat(model=self.args.assistant, messages=messages,
                                               options={"temperature": 0})
            return r["message"]["content"].strip()
        except Exception as e:
            self.add("system", f"assistant offline ({e.__class__.__name__}): run `ollama serve` and "
                               f"`ollama pull {self.args.assistant}`")
            return None

    def receive(self, who: str, text: str):
        self.add(who, text)
        self.say(text)

    def say(self, text: str):
        if self.args.speak:
            try:
                self.speech.put_nowait(text)
            except queue.Full:
                pass  # flooded: drop rather than queue up minutes of speech

    def speaker(self):
        """One `say` at a time. The text goes in on stdin, never as an argument, so text from a
        peer can't be read as a `say` option (e.g. -o FILE or -f FILE)."""
        while True:
            text = self.speech.get()
            if text is None:
                return
            try:
                subprocess.run(["say"], input=text.encode(), stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=60)
            except (OSError, subprocess.TimeoutExpired) as e:
                print(f"[chat] say failed: {e.__class__.__name__}", flush=True)

    def close(self):
        if self.args.speak:
            try:
                self.speech.put_nowait(None)
            except queue.Full:
                pass
        if self.server:
            self.server.shutdown()
            self.server.server_close()

    # ------------------------------------------------------------ drawing
    def render(self, view: np.ndarray, recording: bool, rec_secs: float = 0.0) -> np.ndarray:
        left = draw_overlay(view, self.status, "", recording, rec_secs)
        h = left.shape[0]
        with self.msg_lock:
            msgs = tuple(self.msgs)
        key = (msgs, h)
        if self.panel_cache[0] != key:
            self.panel_cache = (key, chat_panel(msgs, h, max(380, int(h * 0.95))))
        return np.hstack([left, self.panel_cache[1]])


# ---------------------------------------------------------------- panel
COLORS = {"you": ((90, 60, 20), (255, 255, 255)), "ai": ((48, 48, 48), (235, 235, 235)),
          "system": ((22, 22, 22), (150, 150, 150))}
PEER = ((35, 85, 35), (255, 255, 255))


def chat_panel(msgs, h: int, w: int) -> np.ndarray:
    """Message bubbles, newest at the bottom: yours on the right, replies on the left (BGR)."""
    img = np.full((h, w, 3), 18, np.uint8)
    cv2.putText(img, "silent conversation", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    scale, lh, pad = 0.48, 19, 7
    chars = max(16, int((w * 0.75 - 2 * pad) / 9.5))
    y = h - 10
    for who, text in reversed(msgs):
        lines = textwrap.wrap(text, chars) or [""]
        label = {"you": "you (lip-read)", "ai": "assistant"}.get(who, who)
        bw = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for l in lines + [label]) + 2 * pad
        bh = lh * len(lines) + lh + pad
        top = y - bh
        if top < 40:
            break
        bg, fg = COLORS.get(who, PEER)
        x0 = w - bw - 10 if who == "you" else 10
        if who == "system":
            x0 = (w - bw) // 2
        cv2.rectangle(img, (x0, top), (x0 + bw, y), bg, -1)
        cv2.putText(img, label, (x0 + pad, top + lh - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 200, 255) if who != "you" else (200, 230, 255), 1, cv2.LINE_AA)
        for i, line in enumerate(lines):
            cv2.putText(img, line, (x0 + pad, top + lh * (i + 2) - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)
        y = top - 8
    return img


# ---------------------------------------------------------------- peer link
def send(peer: str, name: str, text: str):
    host, port = peer.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=3) as s:
        s.sendall((json.dumps({"from": name, "text": text[:MAX_MSG]}) + "\n").encode())


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_listener(port: int, on_message, host: str = "0.0.0.0"):
    slots = threading.BoundedSemaphore(MAX_PEERS)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            if not slots.acquire(blocking=False):
                return  # too many open connections: close this one
            try:
                self.connection.settimeout(5)
                self.read_messages()
            except OSError:
                pass  # timeout or reset: just drop the connection
            finally:
                slots.release()

        def read_messages(self):
            for _ in range(MAX_PER_CONNECTION):
                raw = self.rfile.readline(16384)  # bounded read
                if not raw or not raw.endswith(b"\n"):
                    return  # closed, or an over-long line: drop the connection
                try:
                    msg = json.loads(raw.decode("utf-8", "replace"))
                    who = " ".join(str(msg.get("from", "peer")).split())[:24] or "peer"
                    if who in ("you", "ai", "system"):  # a peer can't pose as you or the assistant
                        who = f"peer ({who})"
                    text = " ".join(str(msg.get("text", "")).split())[:MAX_MSG]
                except (ValueError, AttributeError):
                    continue
                if text:
                    on_message(who, text)

    server = _Server((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
