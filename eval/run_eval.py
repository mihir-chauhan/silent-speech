"""Score the lip reader on the test set: word error rate (WER) with a bootstrap 95% CI.

  .venv/bin/python eval/run_eval.py --split dev --beam 10 --tag beam10

WER = (substitutions + deletions + insertions) / reference words, pooled over all clips.
Word accuracy is reported as 1 - WER (it can go negative in theory, never did here).
"""
import argparse
import json
import os
import re
import sys
import time

import jiwer
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from silentspeech.engine import LipReader, read_video, resample  # noqa: E402
import cv2  # noqa: E402

MANIFEST = os.path.join(ROOT, "work", "testset", "manifest.jsonl")
RESULTS = os.path.join(ROOT, "eval", "results")


def norm(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z' ]+", " ", text)
    return " ".join(text.split())


def chaplin_capture(frames, fps):
    """Replay a clip the way upstream Chaplin records the webcam: 1/3 resolution, JPEG quality 25,
    grayscale, 16 fps written to a file that is then decoded as if it were 25 fps."""
    out = []
    for f in resample(frames, fps, 16):
        h, w = f.shape[:2]
        small = cv2.resize(f, (w * 213 // 640, h * 213 // 640), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 25])
        g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        out.append(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
    return np.stack(out), 25.0  # the 16 fps frames are treated as 25 fps downstream


def score(rows, n_boot=2000, seed=0):
    refs = [r["ref"] for r in rows]
    hyps = [r["hyp"] or "<empty>" for r in rows]
    out = jiwer.process_words(refs, hyps)
    errs = np.array([0] * len(rows))
    lens = np.array([len(r.split()) for r in refs])
    for i, (ref, hyp) in enumerate(zip(refs, hyps)):
        o = jiwer.process_words(ref, hyp)
        errs[i] = o.substitutions + o.deletions + o.insertions
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(rows), len(rows))
        boots.append(errs[idx].sum() / lens[idx].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(wer=out.wer, ci=(float(lo), float(hi)), words=int(lens.sum()), clips=len(rows),
                sub=out.substitutions, dele=out.deletions, ins=out.insertions,
                exact=sum(r["ref"] == r["hyp"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "reel"])
    ap.add_argument("--beam", type=int, default=10)  # shipped setting (Chaplin used 40)
    ap.add_argument("--lm-weight", type=float, default=0.3)
    ap.add_argument("--ctc-weight", type=float, default=0.1)
    ap.add_argument("--penalty", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--capture", default="clean", choices=["clean", "chaplin", "chaplin_fps"],
                    help="chaplin = simulate upstream Chaplin's webcam recording settings; "
                         "chaplin_fps = only its frame-rate mismatch (16 fps read as 25)")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(MANIFEST)]
    rows = [r for r in rows if r["split"] == a.split]
    if a.limit:
        rows = rows[:a.limit]
    reader = LipReader(beam_size=a.beam, lm_weight=a.lm_weight, ctc_weight=a.ctc_weight,
                       penalty=a.penalty, device=a.device)
    reader.warmup()
    os.makedirs(RESULTS, exist_ok=True)
    out_path = os.path.join(RESULTS, f"{a.tag}_{a.split}.jsonl")
    done = []
    t0 = time.time()
    with open(out_path, "w") as f:
        for r in rows:
            frames, fps = read_video(os.path.join(ROOT, r["clip"]))
            if a.capture == "chaplin":
                frames, fps = chaplin_capture(frames, fps)
            elif a.capture == "chaplin_fps":
                frames, fps = resample(frames, fps, 16), 25.0
            res = reader.transcribe_frames(frames, fps)
            rec = dict(id=r["id"], source=r["source"], ref=r["ref"], hyp=norm(res.text),
                       secs=round(res.seconds, 2), video_secs=round(res.frames / 25, 2))
            f.write(json.dumps(rec) + "\n")
            done.append(rec)
            print(f"{r['id']:16s} REF: {rec['ref']}\n{'':16s} HYP: {rec['hyp']}", flush=True)
    s = score(done)
    s.update(split=a.split, tag=a.tag, settings=reader.settings, capture=a.capture,
             decode_secs_per_video_sec=round(sum(d["secs"] for d in done) / sum(d["video_secs"] for d in done), 3),
             wall=round(time.time() - t0, 1))
    per = {}
    for src in sorted({d["source"] for d in done}):
        per[src] = round(score([d for d in done if d["source"] == src], n_boot=10)["wer"], 3)
    s["per_source_wer"] = per
    with open(os.path.join(RESULTS, "summary.jsonl"), "a") as f:
        f.write(json.dumps(s) + "\n")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
