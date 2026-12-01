#!/bin/bash
# One-time setup: Python env + model weights (~1.2 GB from Hugging Face).
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "install uv first: brew install uv"; exit 1; }
command -v ffmpeg >/dev/null || echo "note: ffmpeg not found (brew install ffmpeg); needed only for 'file --out'"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
B=chaplin/benchmarks/LRS3
# download to .part and rename, so an interrupted download is retried instead of kept
get() { [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; echo "downloading $2"; curl -fL --progress-bar "$1" -o "$2.part" && mv "$2.part" "$2"; }; }
HF=https://huggingface.co/Amanvir
get $HF/LRS3_V_WER19.1/resolve/main/model.json  $B/models/LRS3_V_WER19.1/model.json
get $HF/LRS3_V_WER19.1/resolve/main/model.pth   $B/models/LRS3_V_WER19.1/model.pth
get $HF/lm_en_subword/resolve/main/model.json   $B/language_models/lm_en_subword/model.json
get $HF/lm_en_subword/resolve/main/model.pth    $B/language_models/lm_en_subword/model.pth
echo "done. run: ./silent live   (or ./silent chat)"
