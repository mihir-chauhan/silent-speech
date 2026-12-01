"""silentspeech: Wispr Flow, but silent.

  live   hold Right-Option, mouth words at the webcam (no sound), release: the text appears in the
         overlay and is typed into the app that has focus.
  file   read the lips of someone in a video file; prints timed text, optional .srt and a
         subtitled video.
"""
from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from types import SimpleNamespace

from silentspeech import cleanup
from silentspeech.engine import LipReader, read_video, resample, limit_size, MODEL_FPS

MIN_SECONDS = 1.0     # shorter holds are almost always accidental key taps
MAX_SECONDS = 30.0    # a forgotten --toggle stops itself here (a 640x480 frame is ~0.9 MB)
LONG_SECONDS = 8.0    # longer recordings are decoded in ~5 s pieces, like file mode
MIN_FACE_RATIO = 0.6  # below this the model mostly hallucinates: show it, don't type it


# ---------------------------------------------------------------- overlay drawing
def wrap(text: str, width_px: int, scale: float = 0.6) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width_px and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def draw_overlay(frame: np.ndarray, status: str, text: str, recording: bool, rec_secs: float = 0.0,
                 mouth: np.ndarray | None = None) -> np.ndarray:
    """frame is BGR. Draws a status pill, the last transcript and (optionally) the mouth crop."""
    out = frame.copy()
    h, w = out.shape[:2]
    # status pill
    label = f"REC {rec_secs:4.1f}s  - mouth your words" if recording else status
    color = (40, 40, 220) if recording else (60, 60, 60)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(out, (12, 12), (12 + tw + 36, 12 + th + 18), color, -1)
    if recording:
        cv2.circle(out, (28, 12 + (th + 18) // 2), 7, (255, 255, 255), -1)
    cv2.putText(out, label, (42 if recording else 24, 12 + th + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    # mouth crop inset (what the model sees)
    if mouth is not None:
        m = cv2.resize(mouth, (120, 120), interpolation=cv2.INTER_NEAREST)
        m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR) if m.ndim == 2 else m
        out[12:132, w - 132:w - 12] = m
        cv2.rectangle(out, (w - 132, 12), (w - 12, 132), (255, 255, 255), 1)
    # transcript box
    if text:
        lines = wrap(text, w - 48)[-3:]
        box_h = 20 + 28 * len(lines)
        shade = out[h - box_h - 12:h - 12, 12:w - 12]
        out[h - box_h - 12:h - 12, 12:w - 12] = (shade * 0.35).astype(np.uint8)
        for i, line in enumerate(lines):
            cv2.putText(out, line, (24, h - box_h + 16 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- push-to-talk
HOTKEYS = {"right_option": "alt_r", "left_option": "alt_l", "right_cmd": "cmd_r",
           "right_ctrl": "ctrl_r", "f13": "f13"}  # (caps lock only fires on toggle on macOS)


class PushToTalk:
    """Global hotkey via pynput. Hold to record (or press once to start/stop with --toggle)."""

    def __init__(self, key_name: str, toggle: bool, on_change):
        from pynput import keyboard
        self.key = getattr(keyboard.Key, HOTKEYS.get(key_name, key_name))
        self.toggle, self.on_change, self.down = toggle, on_change, False
        self.listener = keyboard.Listener(on_press=self._press, on_release=self._release)

    def start(self):
        self.listener.start()

    def stop(self):
        self.listener.stop()

    def _press(self, key):
        if key != self.key or self.down:
            return
        self.down = True
        self.on_change(None if self.toggle else True)

    def _release(self, key):
        if key != self.key:
            return
        self.down = False
        if not self.toggle:
            self.on_change(False)


class Typist:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.ctrl = None
        if enabled:
            from pynput import keyboard
            self.ctrl = keyboard.Controller()

    def type(self, text: str):
        text = " ".join(text.split())  # never press Return/Tab in someone's app
        if self.enabled and text:
            self.ctrl.type(text + " ")


# ---------------------------------------------------------------- live mode
class Live:
    def __init__(self, args):
        self.args = args
        self.recording = False
        self.frames: list[np.ndarray] = []
        self.t_start = 0.0
        self.jobs: queue.Queue = queue.Queue()
        self.status = "loading model..."
        self.text = ""
        self.lock = threading.Lock()
        self.reader = None
        self.ready = threading.Event()
        self.pending = 0  # recordings queued or being decoded
        self.typist = Typist(args.type)
        self.history: list[dict] = []
        self.file_fps = None  # set when a video file stands in for the webcam
        self.load_error = None
        self.writer = None  # cv2.VideoWriter when --record is set

    def set_recording(self, on):
        with self.lock:
            on = (not self.recording) if on is None else on
            if on and not self.recording:
                self.frames, self.t_start, self.recording = [], time.time(), True
            elif not on and self.recording:
                self.recording = False
                secs = time.time() - self.t_start
                if self.file_fps:  # a video file as camera: its own rate, not the (loaded) wall clock
                    secs = len(self.frames) / self.file_fps
                if secs >= MIN_SECONDS and len(self.frames) > 5:
                    fps = self.file_fps or len(self.frames) / secs
                    self.pending += 1
                    self.jobs.put((np.stack(self.frames), fps))
                    self.status = "reading lips..."
                else:
                    self.status = "too short - hold the key while you mouth"

    def add_frame(self, rgb: np.ndarray):
        if max(rgb.shape[:2]) > 960:  # e.g. a 1080p camera: keep memory per frame bounded
            scale = 960 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (int(rgb.shape[1] * scale), int(rgb.shape[0] * scale)),
                             interpolation=cv2.INTER_AREA)
        with self.lock:
            if not self.recording:
                return
            self.frames.append(rgb)
            n = len(self.frames)
        secs = n / self.file_fps if self.file_fps else time.time() - self.t_start
        if secs >= MAX_SECONDS:
            self.set_recording(False)

    def worker(self):
        try:
            self.reader = LipReader(beam_size=self.args.beam, lm_weight=self.args.lm_weight,
                                    device=self.args.device)
            self.status = "warming up the GPU..."
            self.reader.warmup()
        except Exception as e:
            self.load_error = f"{type(e).__name__}: {e}"
            self.status = "model failed to load - see terminal"
            print(f"[silentspeech] model failed to load: {self.load_error}", file=sys.stderr, flush=True)
            self.ready.set()
            return
        self.status = self.ready_status()
        print(self.status, flush=True)
        self.ready.set()
        while True:
            item = self.jobs.get()
            if item is None:
                return
            try:
                self.handle(*item)
            except Exception as e:  # keep the app alive; show the problem instead of dying silently
                self.status = f"error: {type(e).__name__}: {e}"[:80]
                print(f"[silentspeech] decode failed: {e!r}", file=sys.stderr, flush=True)
            finally:
                with self.lock:
                    self.pending -= 1

    def transcribe(self, frames, fps):
        """Short phrases in one decode; long recordings cut at still-mouth moments like file mode."""
        if len(frames) / fps <= LONG_SECONDS:
            return self.reader.transcribe_frames(frames, fps)
        t0 = time.time()
        crops, found, n = self.reader.mouth_crops(frames, fps)
        if crops is None:
            return SimpleNamespace(text="", frames=n, face_frames=0, seconds=time.time() - t0, face_ratio=0.0)
        text = " ".join(self.reader.decode_crops(crops[a:b]) for a, b in segment_by_motion(crops))
        return SimpleNamespace(text=text.strip(), frames=n, face_frames=found,
                               seconds=time.time() - t0, face_ratio=found / n)

    def handle(self, frames, fps):
        res = self.transcribe(frames, fps)
        if not res.text:
            self.status = "no face / no words found - face the camera"
            print(f"[silentspeech] nothing read (faces in {res.face_frames}/{res.frames} frames)",
                  flush=True)
            return
        text = cleanup.llm(res.text, self.args.llm) if self.args.llm else cleanup.basic(res.text)
        self.history.append(dict(raw=res.text, text=text, secs=round(res.seconds, 2),
                                 frames=res.frames, fps=round(fps, 1), face_ratio=round(res.face_ratio, 2)))
        print(f"[silentspeech] RAW: {res.text}\n[silentspeech] TEXT: {text}   "
              f"({res.seconds:.1f}s for {res.frames / MODEL_FPS:.1f}s of video, "
              f"face in {res.face_ratio:.0%} of frames)", flush=True)
        if res.face_ratio < MIN_FACE_RATIO:
            self.text = f"(face lost in {1 - res.face_ratio:.0%} of frames, not used) {text}"
            self.status = "keep your face in view - try again"
            return
        self.on_text(text)
        if self.pending <= 1:
            self.status = self.ready_status()

    def ready_status(self) -> str:
        return f"ready - hold {self.args.key.replace('_', ' ')} and mouth words"

    def on_text(self, text: str):
        """What to do with a lip-read phrase. Live: show it and type it. (Chat mode overrides.)"""
        self.text = text
        self.typist.type(text)

    def render(self, view: np.ndarray, recording: bool, rec_secs: float = 0.0) -> np.ndarray:
        return draw_overlay(view, self.status, self.text, recording, rec_secs)

    def run(self):
        a = self.args
        source = a.camera if a.camera else int(a.camera_index)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            sys.exit(f"cannot open camera {source} (on macOS give the terminal Camera permission)")
        if not a.camera:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
        threading.Thread(target=self.worker, daemon=True).start()
        if a.camera:  # a file stands in for the camera: start "filming" once the model is ready
            try:
                self.ready.wait()
            except KeyboardInterrupt:
                cap.release()
                sys.exit(1)
            if self.load_error:
                sys.exit(f"model failed to load: {self.load_error}")
        ptt = None
        if a.script is None:
            ptt = PushToTalk(a.key, a.toggle, self.set_recording)
            ptt.start()
            print("tip: if the hotkey does nothing, allow your terminal under System Settings > Privacy & "
                  "Security > Input Monitoring (and Accessibility for typing), then restart it.", flush=True)
        script = parse_script(a.script) if a.script else []
        file_fps = self.file_fps = cap.get(cv2.CAP_PROP_FPS) if a.camera else None
        try:
            self.loop(cap, file_fps, script)
        except KeyboardInterrupt:
            print("\n[silentspeech] stopping", flush=True)
        finally:
            if self.writer is not None:
                self.writer.release()
            if ptt:
                ptt.stop()
            cap.release()
            self.jobs.put(None)
            self.close()
            cv2.destroyAllWindows()
        if self.load_error:
            sys.exit(f"model failed to load: {self.load_error}")

    def loop(self, cap, file_fps, script):
        a = self.args
        t0, idx, misses, view = time.time(), 0, 0, None
        while True:
            if self.load_error:
                return
            ok, frame = cap.read()
            if not ok:
                if file_fps:
                    break  # end of the video file
                misses += 1  # webcams drop the odd frame; give up only after ~3 s of nothing
                if misses > 100:
                    print("[silentspeech] camera stopped sending frames", file=sys.stderr, flush=True)
                    break
                time.sleep(0.03)
                continue
            misses = 0
            # a video file stands in for the webcam: play it at its real speed so the
            # recording shows the true decode latency
            now = idx / file_fps if file_fps else time.time() - t0
            idx += 1
            if file_fps:
                lag = t0 + now - time.time()
                if lag > 0:
                    time.sleep(lag)
            if script:
                want = any(s <= now < e for s, e in script)
                if want != self.recording:
                    self.set_recording(want)
            if self.recording:
                self.add_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            view = frame if a.camera else cv2.flip(frame, 1)
            rec_secs = (len(self.frames) / file_fps if file_fps else time.time() - self.t_start)
            shown = self.render(view, self.recording, rec_secs)
            if a.record:
                if self.writer is None:
                    h, w = shown.shape[:2]
                    self.writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                                  file_fps or 25, (w, h))
                self.writer.write(shown)
            if a.preview:
                cv2.imshow("silentspeech", shown)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        if self.recording:
            self.set_recording(False)
        # let the last decode finish (keep filming the last frame), then hold the text for 2 s
        fps_out = file_fps or 25
        tail = 0
        while view is not None and (not self.idle() or tail < fps_out * 2):
            tail = tail + 1 if self.idle() else 0
            if self.writer is not None:
                self.writer.write(self.render(view, False))
            if self.writer is None and self.idle():
                break
            time.sleep(1 / fps_out)

    def idle(self) -> bool:
        return self.ready.is_set() and self.pending == 0

    def close(self):
        pass


def parse_script(s: str):
    out = []
    for part in s.split(","):
        try:
            a, b = part.split("-")
            out.append((float(a), float(b)))
        except ValueError:
            sys.exit(f"bad --script part {part!r}: use start-end seconds, e.g. '1.0-4.2,6-9.5'")
    return out


# ---------------------------------------------------------------- file mode
def segment_by_motion(crops: np.ndarray, target: float = 5.0, slack: float = 1.5) -> list[tuple[int, int]]:
    """Cut a long video into ~target-second pieces at the stillest mouth moment near each cut."""
    n = len(crops)
    step = int(target * MODEL_FPS)
    if n <= step + slack * MODEL_FPS:
        return [(0, n)]
    motion = np.abs(np.diff(crops.astype(np.float32), axis=0)).mean(axis=(1, 2))
    motion = np.convolve(motion, np.ones(5) / 5, mode="same")
    cuts, pos = [0], 0
    while n - pos > step + slack * MODEL_FPS:
        lo, hi = pos + int((target - slack) * MODEL_FPS), min(n - 1, pos + int((target + slack) * MODEL_FPS))
        cut = lo + int(np.argmin(motion[lo:hi]))
        cuts.append(cut)
        pos = cut
    cuts.append(n)
    return list(zip(cuts[:-1], cuts[1:]))


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def run_file(args):
    reader = LipReader(beam_size=args.beam, lm_weight=args.lm_weight, device=args.device)
    frames, fps = read_video(args.video, args.start, args.end)
    t0 = time.time()
    crops, found, n = reader.mouth_crops(frames, fps)
    if crops is None:
        sys.exit("no face found in the video")
    print(f"face found in {found}/{n} frames", file=sys.stderr)
    pieces = []
    for a, b in segment_by_motion(crops, args.segment):
        raw = reader.decode_crops(crops[a:b])
        text = cleanup.llm(raw, args.llm) if args.llm else cleanup.basic(raw)
        start = (args.start or 0) + a / MODEL_FPS
        end = (args.start or 0) + b / MODEL_FPS
        pieces.append((start, end, raw, text))
        print(f"[{start:6.2f}-{end:6.2f}] {text}", flush=True)
    print(f"decoded {n / MODEL_FPS:.1f}s of video in {time.time() - t0:.1f}s", file=sys.stderr)
    if args.srt:
        with open(args.srt, "w") as f:
            for i, (s, e, _, t) in enumerate(pieces, 1):
                f.write(f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{t}\n\n")
    if args.out:
        write_subtitled(args.out, frames, fps, crops, pieces, args.start or 0)
    return pieces


def write_subtitled(out_path, frames, fps, crops, pieces, offset):
    frames = limit_size(resample(frames, fps), 720)
    h, w = frames.shape[1:3]
    tmp = out_path + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), MODEL_FPS, (w, h))
    for i, f in enumerate(frames):
        t = offset + i / MODEL_FPS
        text = " ".join(p[3] for p in pieces if p[1] <= t + 1e-6)[-160:]  # text so far
        cur = [p for p in pieces if p[0] <= t < p[1]]
        status = "reading lips (silent video)" if cur else "done"
        mouth = crops[min(i, len(crops) - 1)]
        vw.write(draw_overlay(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), status, text, False, mouth=mouth))
    vw.release()
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-an", out_path], check=True)
        os.remove(tmp)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        os.replace(tmp, out_path)  # still a playable mp4v file, just bigger
        print(f"ffmpeg unavailable ({e.__class__.__name__}); wrote mp4v video instead. "
              f"brew install ffmpeg for H.264.", file=sys.stderr)


# ---------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(prog="silentspeech", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beam", type=int, default=int(os.environ.get("SS_BEAM", 10)),
                   help="beam size (default 10: same accuracy as 40 on our dev set, ~3x faster)")
    p.add_argument("--lm-weight", type=float, default=0.3, help="language model weight (0 = off)")
    p.add_argument("--device", default="auto",
                   help="auto = encoder, decoder and LM on the Apple GPU, beam search on CPU (fastest); or cpu")
    p.add_argument("--llm", default=None, help="optional Ollama model for punctuation/fixes, e.g. qwen3:4b-instruct")
    sub = p.add_subparsers(dest="cmd", required=True)

    def camera_args(sp):
        sp.add_argument("--key", default="right_option", help=f"hotkey: {', '.join(HOTKEYS)}")
        sp.add_argument("--toggle", action="store_true", help="press once to start, again to stop")
        sp.add_argument("--no-preview", dest="preview", action="store_false", help="no camera window")
        sp.add_argument("--camera-index", default="0")
        sp.add_argument("--camera", default=None, help="use a video file as the camera (demo/testing)")
        sp.add_argument("--script", default=None,
                        help="simulate the hotkey with the camera file, e.g. '1.0-4.2,6-9.5' (seconds)")
        sp.add_argument("--record", default=None, help="save what the window shows to this .mp4")

    lv = sub.add_parser("live", help="webcam push-to-talk dictation")
    camera_args(lv)
    lv.add_argument("--no-type", dest="type", action="store_false", help="only show text, don't type it")

    ch = sub.add_parser("chat", help="silent conversation: mouth a message, get a reply on screen")
    camera_args(ch)
    from silentspeech.chat import add_chat_args
    add_chat_args(ch)

    fl = sub.add_parser("file", help="lip-read a video file")
    fl.add_argument("video")
    fl.add_argument("--start", type=float, default=None)
    fl.add_argument("--end", type=float, default=None)
    fl.add_argument("--segment", type=float, default=5.0, help="target seconds per decoded piece")
    fl.add_argument("--srt", default=None, help="write subtitles here")
    fl.add_argument("--out", default=None, help="write a subtitled silent video here")

    args = p.parse_args(argv)
    if args.cmd == "live":
        Live(args).run()
    elif args.cmd == "chat":
        from silentspeech.chat import Chat
        Chat(args).run()
    else:
        run_file(args)


if __name__ == "__main__":
    main()
