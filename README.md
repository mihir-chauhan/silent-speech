# silentspeech: Wispr Flow, but silent

Hold a key, mouth words at your webcam without making a sound, let go. The app reads your lips
and types the text into whatever app has focus. A **silent conversation** mode answers you on screen
(local AI) or links two Macs so two people can talk across a room without a sound. It also lip-reads
a video file of someone else (the "point a camera at someone" part of the reel).

Everything runs locally on the Mac (Apple Silicon GPU). Nothing is uploaded.

Demo (84 s): `demo/silentspeech_demo.mp4`. It shows the push-to-talk app on a muted talk video,
the reel itself read as a file, the conversation mode, then the measured numbers below.
`demo/silent_conversation_demo.mp4` is just the conversation part (28 s). The videos are not in the
git repo because they contain third-party footage (a TED talk and the reel); `demo/make_demo.py` rebuilds
them from the app's own recordings.

## Quick start

```bash
./setup.sh            # Python 3.12 env (uv) + model weights (~1.2 GB from Hugging Face)
./silent live         # hold Right Option, mouth a sentence, release
```

The first time, macOS asks to give your terminal three permissions (System Settings > Privacy & Security):
**Camera** (webcam), **Input Monitoring** (the global hotkey) and **Accessibility** (typing into other apps).
Restart the terminal after granting them.

Tips that matter for accuracy (see the numbers below):
- Face the camera with your mouth big in frame (arm's length from a laptop webcam is fine). Small faces fail.
- Say whole phrases of 2 to 6 seconds, like you would to Wispr Flow. Single words are harder.
- Articulate as if speaking normally. The model was trained on people talking out loud.

### Live mode options

```bash
./silent live --key right_cmd      # other hotkeys: left_option, right_ctrl, f13, caps_lock
./silent live --toggle             # tap once to start, tap again to stop
./silent live --no-type            # only show the text in the window
./silent live --no-preview         # no camera window, hotkey + typing only
./silent --llm qwen3:4b-instruct live   # punctuation/fix-up by a local Ollama model (see results: it hurts)
```

The window shows REC while you hold the key, "reading lips..." while it decodes, then the text.
The terminal prints the raw model output and the decode time for every phrase.

### Silent conversation

```bash
brew install ollama && ollama serve &         # once: local LLM server
ollama pull qwen3:4b-instruct                 # once: 2.5 GB
./silent chat                                 # mouth a message, the AI replies in the side panel
./silent chat --speak                         # replies are also read aloud (put headphones on)
```

Two people, two Macs on the same Wi-Fi, a conversation across the room:

```bash
# Mac A (192.168.1.10)                         # Mac B (192.168.1.20)
./silent chat --assistant none \               ./silent chat --assistant none \
   --listen 7777 --peer 192.168.1.20:7777         --listen 7777 --peer 192.168.1.10:7777 --speak
```

Each mouthed message is lip-read locally and appears on the other screen (and in the other person's
headphones with `--speak`). Keep the assistant on as well if you want both. Chat mode never types into
other apps. The peer link is plain unencrypted TCP on your local network, meant for a demo: anyone who can
reach the port can post a message to your screen. Messages are text only (500 characters max), at most
4 peer connections are accepted at once, and spoken text goes to `say` on stdin (never as an argument), so
a message can't act as a command or option.

About the assistant: Qwen3-4B is small. It answers clear questions well. On a garbled phrase it sometimes
second-guesses ("you might mean...") instead of answering. Gemma 3 4B was more fluent but invented facts
(it gave a weather report it can't know), so it isn't the default. Any Ollama model works via `--assistant`.

### Reading someone else's lips from a video

```bash
./silent file talk.mp4                          # timed text to stdout
./silent file talk.mp4 --start 48 --end 66 --srt out.srt --out subtitled.mp4
```

Long videos are cut into ~5 s pieces at the moment the mouth is stillest (live mode does the same for
holds over 8 s). `--out` writes a silent video with the transcript and the mouth crop the model sees
(needs `brew install ffmpeg` for H.264).

### Safety rails

- If the face was visible in under 60% of the recorded frames, the text is shown but **not typed**
  (that's when the model hallucinates confidently).
- Typed text never contains Return or Tab. A forgotten `--toggle` recording stops itself after 30 s.
- If the model can't load (missing or partial download), the app says so and exits instead of hanging.

## How it works

1. Frames are resampled to 25 fps, the rate the model was trained on.
2. MediaPipe finds the face (largest face if several); the mouth is cut out as a 96x96 grayscale
   crop aligned to a mean face (Auto-AVSR preprocessing).
3. **Auto-AVSR VSR model `LRS3_V_WER19.1`** (Ma et al., ICASSP 2023; conformer encoder + transformer
   decoder, 19.1% WER on the LRS3 benchmark) encodes the mouth video,
   then a beam search (beam 10) with CTC and a 16-layer transformer language model decodes words.
4. The encoder, decoder and language model run on the Apple GPU (MPS); the beam-search bookkeeping
   stays on the CPU. Token-identical output to the all-CPU path, 3.4x faster.
5. Deterministic casing and punctuation, then pynput types it into the focused app.

The model code is vendored from [Chaplin](https://github.com/amanvirparhar/chaplin) (MIT; commit in
`UPSTREAM_CHAPLIN_COMMIT`), which packages [Auto-AVSR](https://github.com/mpc001/auto_avsr) (Apache 2.0).

### What was changed vs upstream Chaplin (and why)

| Change | Why |
|---|---|
| Record at the camera's real rate and resample to 25 fps | Chaplin records 16 fps and feeds it as if it were 25 fps (speech plays 1.56x too fast). On our dev clips that alone takes WER from 17.5% to 36.2%. |
| Record at 640x480, no JPEG squeeze | Chaplin's capture (1/3 resolution, JPEG quality 25, plus the fps mismatch) gives 69.9% WER on the same clips. |
| GPU encoder + GPU decoder/LM scorers, beam 10 | Beam 40 on CPU: 1.38 s of compute per second of video. Now 0.41 s, same WER. |
| `torchvision.io.read_video` replaced with OpenCV | Removed in current torchvision; upstream crashes. |
| CTC scorer device fix | Upstream hard-codes cuda/cpu; crashes on MPS. |
| Largest-face fix in the MediaPipe detector | Upstream reset the "largest" tracker per face, so it took the last face, not the biggest. |
| MediaPipe pinned to 0.10.21 | MediaPipe 1.x removed `mp.solutions`. |

## Measured accuracy (honest version)

Test material: 5 TED talks uploaded in 2025-26 (after the model's training data was collected) and the
reel. Utterances were cut at Whisper word timestamps; a clip was kept only if a face is visible in
>= 95% of frames with no camera cut. **The model only ever sees the silent video.** The reference text
is Whisper large-v3-turbo on the audio (a near-perfect transcript for TED audio, but not hand-checked).
Talks were split before any tuning: 2 dev talks (all tuning) and 3 test talks (scored once at the end).

| Set | Clips / words | Word error rate (95% CI) |
|---|---|---|
| Dev: 2 studio close-up talks (webcam-like) | 24 / 229 | **17.5%** (10.3 to 26.6%) |
| **Locked test: 3 stage talks, scored once** | 36 / 323 | **37.8%** (26.3 to 51.1%) |
| ...per test talk | 12 each | 17.3%, 40.8%, 54.7% |
| The reel, 48-66 s, file mode (handheld phone) | 50 words | 62% (one 5 s piece with the face half lost was pure hallucination; `eval/score_reel.py`) |

- Accuracy depends mostly on how big and frontal the mouth is. Across all 60 clips: faces under
  100 px wide 54.8% WER, 100-120 px 23.7%, over 120 px 19.8%. A laptop webcam at arm's length is in the
  good bucket; a phone filming someone across a restaurant is not.
- The published number for this model is 19.1% on the LRS3 benchmark; our close-up result (17.5%)
  matches it, the wide stage shots don't.
- **Not measured: real silent mouthing.** Every clip here is someone speaking out loud with the audio
  removed. Silent mouthing usually moves the lips less than speaking, so expect it to be worse until it
  is measured. The next step is to record 20 of your own mouthed sentences and score them the same way.

An independent QA pass recomputed every number in this section from the per-clip result files in
`eval/results/` and reproduced them, and confirmed the test clips carry no audio track.

Settings tried on dev (one change at a time, kept only if it did not get worse):

| Setting | Dev WER | Compute per second of video |
|---|---|---|
| Chaplin default: beam 40, CPU | 18.3% | 1.38 s |
| beam 10, CPU | 17.5% | 1.15 s |
| beam 10, encoder on GPU | 17.5% | 1.04 s |
| beam 5, encoder on GPU | 17.9% | 0.91 s |
| **beam 10, encoder + decoder + LM on GPU (shipped)** | **17.5%** | **0.41 s** |
| same, no language model | 18.3% | 0.29 s |
| face detection on 640 px, crop from 1280 px | 19.7% (reverted) | |
| + Ollama qwen3:4b-instruct cleanup | 20.5% (off by default) | +0.4 s |

Speed numbers were taken while other jobs were loading this Mac, so treat them as relative; the locked
test run measured 0.85 s per second of video under heavier load. A typical 3-4 s phrase comes back
in 1.5-3 s after you release the key.

### Reproduce

```bash
uv pip install --python .venv/bin/python -r requirements-eval.txt
# downloads the 5 talks into work/ted first (see eval/build_testset.py for the ids)
.venv/bin/python eval/build_testset.py                     # Whisper + face checks -> work/testset
.venv/bin/python eval/run_eval.py --split dev --tag mytry  # WER + CI + speed (beam 10 = shipped), appends eval/results/summary.jsonl
.venv/bin/python eval/score_reel.py                         # the reel number
.venv/bin/python -m pytest -q tests
```

## Limits and next steps

- English only, sentence-level; vocabulary is what TED speakers say (LRS3). Names and rare words fail.
- It needs a mostly frontal face. Side views and small faces produce confident nonsense, so the app prints
  the raw output next to the typed text.
- I did not benchmark other lip-reading models here. The biggest likely gain is fine-tuning this one on
  your own silent mouthing (roughly an hour of recorded, labelled video).
