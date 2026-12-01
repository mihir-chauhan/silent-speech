"""Score file mode on the reel's seated, face-to-camera stretch (48.2-66.5 s).

Reference = Whisper words whose start time falls in the window. Writes
eval/results/reel_file_48-66.json. Run: .venv/bin/python eval/score_reel.py
"""
import json
import os
import sys
from types import SimpleNamespace

import jiwer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
from run_eval import norm  # noqa: E402
from silentspeech.app import run_file  # noqa: E402

REEL = os.path.join(os.path.dirname(ROOT), "inbox", "instagram", "ig_DgOAR1kKsz6.mp4")
START, END = 48.2, 66.5

args = SimpleNamespace(video=REEL, start=START, end=END, segment=5.0, srt=None, out=None,
                       beam=10, lm_weight=0.3, device="auto", llm=None)
pieces = run_file(args)
wh = json.load(open(os.path.join(ROOT, "work", "testset", "whisper_reel.json")))
ref = norm(" ".join(w["word"] for s in wh["segments"] for w in s["words"] if START <= w["start"] < END))
hyp = norm(" ".join(p[2] for p in pieces))
o = jiwer.process_words(ref, hyp)
out = dict(window=[START, END], ref=ref, hyp=hyp, words=len(ref.split()), wer=round(o.wer, 3),
           sub=o.substitutions, dele=o.deletions, ins=o.insertions,
           pieces=[dict(start=round(a, 2), end=round(b, 2), raw=r) for a, b, r, _ in pieces])
json.dump(out, open(os.path.join(ROOT, "eval", "results", "reel_file_48-66.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("words", "wer", "sub", "dele", "ins")}))
