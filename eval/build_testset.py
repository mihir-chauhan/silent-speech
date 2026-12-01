"""Build the lip-reading test set from real talking-head video.

Sources (all after the LRS3 training data was collected, so the model never saw them):
  - 5 TED talks uploaded 2025-26 (work/ted/<id>.mp4)
  - the reel Mihir shared (inbox/instagram/ig_DgOAR1kKsz6.mp4)

Reference text = Whisper large-v3-turbo on the audio (word timestamps). The model only ever
sees the silent video. A clip is kept only if a face is found in >= 95% of its frames, the face
is reasonably large and there is no shot cut (face box jump). Split by talk, fixed in advance:
dev talks are for tuning, test talks are scored once at the end.

Output: work/testset/manifest.jsonl and silent 25 fps clips in work/testset/clips/.
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from silentspeech.engine import read_video, resample, limit_size  # noqa: E402

WORK = os.path.join(ROOT, "work")
OUT = os.path.join(WORK, "testset")
REEL = os.path.join(os.path.dirname(ROOT), "inbox", "instagram", "ig_DgOAR1kKsz6.mp4")

SOURCES = {
    # id: (path, split)
    "VgOm8nqPlD4": (os.path.join(WORK, "ted", "VgOm8nqPlD4.mp4"), "dev"),
    "tu6tF-lVDJI": (os.path.join(WORK, "ted", "tu6tF-lVDJI.mp4"), "dev"),
    "Zsc9B3-1kTI": (os.path.join(WORK, "ted", "Zsc9B3-1kTI.mp4"), "test"),
    "g3_TqjSLyLk": (os.path.join(WORK, "ted", "g3_TqjSLyLk.mp4"), "test"),
    "39-b_QsTfjU": (os.path.join(WORK, "ted", "39-b_QsTfjU.mp4"), "test"),
    "reel": (REEL, "reel"),
}
PER_TALK = 12
MIN_DUR, MAX_DUR, PAD = 1.8, 6.0, 0.15


def whisper(path, cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    import mlx_whisper
    r = mlx_whisper.transcribe(path, path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                               word_timestamps=True, language="en")
    json.dump(r, open(cache, "w"))
    return r


def norm(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z' ]+", " ", text)
    return " ".join(text.split())


def chunks(result):
    """Group Whisper words into utterances that stay inside one segment and last <= MAX_DUR."""
    out = []
    for seg in result["segments"]:
        cur = []
        for w in seg.get("words", []):
            if cur and w["end"] - cur[0]["start"] > MAX_DUR:
                out.append(cur)
                cur = []
            cur.append(w)
        if cur:
            out.append(cur)
    keep = []
    for c in out:
        raw = "".join(w["word"] for w in c).strip()
        dur = c[-1]["end"] - c[0]["start"]
        if dur < MIN_DUR or len(c) < 4 or re.search(r"\d", raw):
            continue
        keep.append(dict(start=c[0]["start"], end=c[-1]["end"], raw=raw, ref=norm(raw)))
    return keep


def face_check(detector, frames):
    """Fraction of frames with a face, median face width (px at <=960 side), max centre jump."""
    import cv2  # noqa: F401
    det = detector.full_range_detector
    boxes = []
    for f in frames:
        r = det.process(f)
        if not r.detections:
            boxes.append(None)
            continue
        b = max((d.location_data.relative_bounding_box for d in r.detections),
                key=lambda b: b.width * b.height)
        h, w = f.shape[:2]
        boxes.append((b.xmin * w + b.width * w / 2, b.ymin * h + b.height * h / 2, b.width * w))
    found = [b for b in boxes if b is not None]
    if not found:
        return 0.0, 0.0, 1e9
    width = float(np.median([b[2] for b in found]))
    jumps = [np.hypot(a[0] - b[0], a[1] - b[1]) / max(width, 1)
             for a, b in zip(boxes, boxes[1:]) if a is not None and b is not None]
    return len(found) / len(boxes), width, float(max(jumps) if jumps else 0.0)


def main():
    from pipelines.detectors.mediapipe.detector import LandmarksDetector
    detector = LandmarksDetector()
    os.makedirs(os.path.join(OUT, "clips"), exist_ok=True)
    rows = []
    for sid, (path, split) in SOURCES.items():
        res = whisper(path, os.path.join(OUT, f"whisper_{sid}.json"))
        cands = chunks(res)
        eligible = []
        for c in cands:
            frames, fps = read_video(path, max(0.0, c["start"] - PAD), c["end"] + PAD)
            frames = limit_size(resample(frames, fps))
            ratio, width, jump = face_check(detector, frames)
            c.update(face_ratio=round(ratio, 3), face_px=round(width, 1), max_jump=round(jump, 3))
            if ratio >= 0.95 and width >= 60 and jump < 0.5:
                eligible.append(c)
        # spread the picks evenly across the talk (deterministic)
        if split != "reel" and len(eligible) > PER_TALK:
            idx = np.round(np.linspace(0, len(eligible) - 1, PER_TALK)).astype(int)
            eligible = [eligible[i] for i in idx]
        for i, c in enumerate(eligible):
            cid = f"{sid}_{i:02d}"
            clip = os.path.join(OUT, "clips", cid + ".mp4")
            if not os.path.exists(clip):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0.0, c['start'] - PAD):.3f}",
                                "-to", f"{c['end'] + PAD:.3f}", "-i", path, "-an", "-vf",
                                "fps=25,scale='min(960,iw)':-2", "-c:v", "libx264", "-crf", "18", clip],
                               check=True)
            rows.append(dict(id=cid, source=sid, split=split, clip=os.path.relpath(clip, ROOT), **c))
        print(f"{sid:12s} {split:5s} candidates={len(cands):3d} kept={len(eligible)}", flush=True)
    with open(os.path.join(OUT, "manifest.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for s in ("dev", "test", "reel"):
        rs = [r for r in rows if r["split"] == s]
        print(s, len(rs), "clips,", sum(len(r["ref"].split()) for r in rs), "words")


if __name__ == "__main__":
    main()
