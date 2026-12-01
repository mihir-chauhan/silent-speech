"""Does the optional LLM cleanup (--llm) fix lip-reading mistakes or add new ones?

Re-scores an existing results file after passing every raw hypothesis through cleanup.llm.
  .venv/bin/python eval/llm_eval.py eval/results/auto_b10_dev.jsonl --model qwen3:4b
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
from silentspeech import cleanup  # noqa: E402
from run_eval import norm, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--model", default="qwen3:4b-instruct")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.results)]
    fixed = []
    for r in rows:
        out = cleanup.llm(r["hyp"].upper(), a.model)
        fixed.append(dict(r, hyp=norm(out), cleaned=out))
        print(f"{r['id']:16s} RAW: {r['hyp']}\n{'':16s} LLM: {norm(out)}\n{'':16s} REF: {r['ref']}", flush=True)
    before, after = score(rows), score(fixed)
    tag = os.path.basename(a.results).replace(".jsonl", "")
    out = dict(results=tag, model=a.model, wer_raw=before["wer"], wer_llm=after["wer"],
               ci_llm=after["ci"])
    with open(os.path.join(ROOT, "eval", "results", f"{tag}_llm_{a.model.replace(':', '-')}.jsonl"), "w") as f:
        for r in fixed:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(ROOT, "eval", "results", "summary.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
