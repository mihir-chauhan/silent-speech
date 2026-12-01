# Silent Speech (Wispr Flow, but you only mouth the words)

## Goal
Hold a key, mouth words at the webcam without sound, and the app lip-reads them and types the text
into whatever app is focused. The same model also reads a video file of someone else's face.
Measure the word error rate (WER) honestly on real clips nobody trained on.

## Stack (boring, local, free)
- Visual speech recognition: Auto-AVSR VSR model `LRS3_V_WER19.1` (Ma et al., Imperial College; Apache 2.0)
  plus its subword RNN language model, through the Chaplin code (amanvirparhar/chaplin, MIT).
  Patched to run on current torch/torchvision and on Apple Silicon.
- Face/mouth crop: MediaPipe face detection (0.10.21), then the Auto-AVSR mouth ROI crop (96x96, grayscale).
- App: Python 3.12 (uv venv), OpenCV window with a live text overlay, pynput global push-to-talk hotkey,
  pynput keyboard typing into the focused app.
- Optional cleanup: local LLM for casing/punctuation only if one is installed (Ollama); off by default.
- Eval: 5 recent TED talks (2024-25, after the LRS3 cut-off) + the reel's own footage, audio stripped,
  references from Whisper large-v3-turbo; WER with jiwer.

## Steps
1. Get the model running on this Mac (done: torchvision `read_video` removal, MPS device fix).
2. Build the test set: Whisper-aligned utterances, keep only clips with a face in every frame.
   Split by talk: dev talks (tuning) and locked test talks (scored once).
3. Baseline WER + speed; hillclimb decode settings (beam size, LM weight) and the webcam capture
   settings on dev only, then score test once.
4. App `silentspeech`: `live` (webcam, hold Right-Option, overlay, types text) and `file` (video file -> text,
   optional subtitled output video).
5. Demo clip, README, tests, report PDF.
