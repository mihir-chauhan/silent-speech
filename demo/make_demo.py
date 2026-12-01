"""Stitch the demo video: title card, live-mode recording, file-mode on the reel, results card.

Inputs come from the app itself (no editing of what the model output):
  work/demo_live_raw.mp4  ./silent live --camera work/demo_camera.mp4 --script ... --record ...
  work/demo_reel_raw.mp4  ./silent file <reel> --start 48.2 --end 66.5 --out ... --srt work/reel.srt
The "actually said" lines are the Whisper transcript of the muted audio, shown for comparison.
"""
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS = 960, 540, 25
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def text_block(img, xy, text, size=22, color=(255, 255, 255), width=40, bold=False, spacing=6):
    import textwrap
    d = ImageDraw.Draw(img)
    y = xy[1]
    for line in textwrap.wrap(text, width) or [""]:
        d.text((xy[0], y), line, font=font(size, bold), fill=color)
        y += size + spacing
    return y


def card(lines, secs, y=120):
    img = Image.new("RGB", (W, H), (18, 18, 22))
    for text, size, color, bold in lines:
        y = text_block(img, (70, y), text, size, color, width=int(1500 / size), bold=bold) + 14
    frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return [frame] * int(secs * FPS)


def banner(frame_bgr, top, said=None, note=None):
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    # right-aligned boxes only as wide as their text, so the app's own status pill stays visible
    tw = d.textlength(top, font=font(17))
    d.rectangle([W - tw - 24, 0, W, 34], fill=(0, 0, 0, 170))
    d.text((W - 12, 8), top, font=font(17), fill=(255, 220, 120), anchor="ra")
    if said or note:
        line = f"actually said (muted): {said}" if said else note
        tw = d.textlength(line, font=font(16))
        d.rectangle([W - tw - 24, 34, W, 64], fill=(0, 0, 0, 150))
        d.text((W - 12, 40), line, font=font(16), fill=(170, 230, 170), anchor="ra")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def read(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def live_part():
    holds = [(1.0, 4.6, "It's, I want you to change the way you write that report."),
             (5.5, 9.3, "Or I want you to use these new inputs in your demand forecast."),
             (10.1, 13.8, "Or sometimes, I want you to meet with your manager more often."),
             (17.4, 21.2, "It's people asking other people to do things differently.")]
    frames = []
    for i, f in enumerate(read(os.path.join(ROOT, "work", "demo_live_raw.mp4"))):
        t = i / FPS
        said = None
        for s, e, txt in holds:
            if s <= t:
                said = txt
        f = cv2.resize(f, (W, H))
        frames.append(banner(f, "1) push-to-talk app, audio muted (file stands in for the webcam)", said))
    return frames


def reel_part():
    srt = open(os.path.join(ROOT, "work", "reel.srt")).read().strip().split("\n\n")
    pieces = []
    for block in srt:
        _, times, text = block.split("\n", 2)
        a, b = [sum(float(x) * m for x, m in zip(t.replace(",", ".").split(":"), (3600, 60, 1)))
                for t in times.split(" --> ")]
        pieces.append((a, b, text))
    wh = json.load(open(os.path.join(ROOT, "work", "testset", "whisper_reel.json")))
    words = [w for s in wh["segments"] for w in s["words"]]
    start = 48.2
    frames = []
    for i, f in enumerate(read(os.path.join(ROOT, "work", "demo_reel_raw.mp4"))):
        t = start + i / FPS
        h, w = f.shape[:2]
        vid = cv2.resize(f, (int(w * H / h), H))
        canvas = np.full((H, W, 3), 22, np.uint8)
        canvas[:, :vid.shape[1]] = vid
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        x0 = vid.shape[1] + 30
        y = text_block(img, (x0, 84), "Model read (no audio):", 18, (255, 220, 120), bold=True)
        done = [p[2] for p in pieces if p[1] <= t + 1e-6]
        y = text_block(img, (x0, y + 4), " ".join(done)[-260:] or "...", 20, (255, 255, 255), width=46)
        said = " ".join(w["word"].strip() for w in words if start <= w["start"] < min(t, 66.5))
        y = text_block(img, (x0, max(y + 24, 300)), "Actually said (Whisper on the muted audio):", 16,
                       (170, 230, 170), bold=True)
        text_block(img, (x0, y + 2), said[-230:], 16, (170, 230, 170), width=58)
        frames.append(banner(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR),
                             "2) someone else's lips, from a video file (the reel)",
                             note="the reel's own captions are burned in; the model sees only the mouth inset"))
    return frames


def chat_part():
    """./silent chat recording: crop the empty studio background so the chat panel stays readable."""
    holds = [(0.3, "Why do some asks succeed when other asks fail?"),
             (5.4, "What's the secret to getting the people you work with to change?")]
    frames = []
    for i, f in enumerate(read(os.path.join(ROOT, "work", "chat_demo_A.mp4"))):
        t = i / FPS
        said = None
        for s, txt in holds:
            if s <= t:
                said = txt
        cam_w = f.shape[1] - int(f.shape[0] * 0.95) if f.shape[1] > 1000 else f.shape[1]
        x0 = max(0, (cam_w - 540) // 2)
        cropped = np.hstack([f[:, x0:x0 + 540], f[:, cam_w:]])
        canvas = np.full((H, W, 3), 18, np.uint8)
        scale = min(W / cropped.shape[1], H / cropped.shape[0])
        small = cv2.resize(cropped, (int(cropped.shape[1] * scale), int(cropped.shape[0] * scale)))
        canvas[:small.shape[0], :small.shape[1]] = small
        frames.append(banner(canvas, "3) silent conversation: ./silent chat", said))
    return frames


def main():
    res = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    frames = card([("Silent speech", 54, (255, 255, 255), True),
                   ("Hold a key, mouth words with no sound: it types them, or answers you.", 28, (220, 220, 220), False),
                   ("Lip-reading model: Auto-AVSR (LRS3) via Chaplin, running locally on the Mac. "
                    "The audio in every clip is muted: the model only sees the mouth.", 22, (170, 170, 170), False)],
                  4)
    frames += live_part()
    frames += reel_part()
    frames += card([("Silent conversation mode", 44, (255, 255, 255), True),
                    ("Mouth a message, a local AI (Qwen3 4B in Ollama) answers on screen.", 26, (220, 220, 220), False),
                    ("A second Mac can join: each person's lip-read messages pop up on the other's screen. "
                     "Here the reel guy's 'hey Robert, what are you doing' arrives from across the room. "
                     "Optional: replies read aloud into headphones.", 22, (170, 170, 170), False)], 4)
    frames += chat_part()
    frames += card([("Measured, not claimed", 40, (255, 255, 255), True)] +
                   [(line, 20, (220, 220, 220), False) for line in res.get("lines", [])], 8, y=50)
    tmp = os.path.join(ROOT, "work", "demo_tmp.mp4")
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    out = os.path.join(ROOT, "demo", "silentspeech_demo.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)
    os.remove(tmp)
    print(out, len(frames) / FPS, "s")


if __name__ == "__main__":
    main()
