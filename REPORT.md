# Silent speech: what got built and how well it works

*Dec 1, 2026. Built from the reel @realrobertgutierrez DgOAR1kKsz6 ("Wispr Flow without talking").*

## What you get

Code: https://github.com/mihir-chauhan/silent-speech (setup: `./setup.sh`, then `./silent live`).

- **`./silent live`**: hold Right Option, mouth a sentence at the webcam, release. The text shows in the camera window and is typed into whatever app has focus (Docs, Messages, a terminal).
- **`./silent chat`** (silent conversation): mouth a message, a local AI answers in a chat panel next to the camera (`--speak` reads it into your headphones). Two Macs can link up (`--listen` / `--peer`) so each person's mouthed messages pop up on the other's screen: the "conversation across the room".
- **`./silent file video.mp4`**: reads the lips of anyone in a video file, with timestamps, `.srt` subtitles and an optional subtitled video. This is the "point a camera at someone" part.
- Runs fully on the Mac's own GPU. Model: Auto-AVSR (Imperial College, 19.1% error on the LRS3 lip-reading benchmark), the same one the open-source Chaplin app uses, with seven fixes (see README).
- Demo video (84 s) attached: the app reading a muted talk video, the reel itself, the conversation mode, then the numbers. A 28 s clip of just the conversation mode is also attached.

## How accurate is it (measured, not claimed)

All clips are real people talking, **with the audio removed**; the model sees only the mouth. None of the talks existed when the model was trained. Reference text is Whisper on the audio.

| What | Word error rate | In plain terms |
|---|---|---|
| Close-up faces, webcam-like (24 clips) | **17.5%** | about 4 of 5 words right; 7 of 24 sentences perfect |
| Locked test: 3 stage talks (36 clips, scored once) | **37.8%** | 17% to 55% depending on the speaker |
| The reel, handheld phone, 18 s | 62% | the end ("hey Robert, what are you doing") came out almost word for word |

- **Face size is the big lever.** Faces under 100 px wide: 55% errors; over 120 px: 20%. A laptop webcam at arm's length is the good case. Pointing a phone at someone across a restaurant is the bad case.
- **Not yet measured: real silent mouthing.** Every test clip is speech with the sound removed. Mouthing without sound moves the lips less, so expect worse until we test it on you.

## Things found along the way

1. **Upstream Chaplin has a frame-rate bug that halves its accuracy.** It records at 16 fps and feeds the video to a 25 fps model, so your lips look 1.56x too fast. On the same clips: 17.5% error with correct timing, 36.2% with Chaplin's timing, 69.9% with its full low-res capture. This app records properly.
2. **The "LLM cleanup" step makes it worse.** A local Qwen3-4B fix-up pass raised errors from 17.5% to
   20.5% by rewording sentences. It is off by default (`--llm` turns it on).
3. **Speed:** moving the model to the Mac GPU cut compute from 1.38 s to 0.41 s per second of video with identical output. A 3-4 s phrase returns in about 1.5-3 s.
4. Upstream also crashes on current PyTorch/MediaPipe and picks the wrong face when two are visible; fixed.
5. **Conversation mode:** the 4B local model answers clear lip-read questions well ("What's the secret to getting the people you work with to change?" got a sensible answer), but on a garbled phrase it sometimes asks you to clarify instead of guessing. Gemma 3 4B was chattier but made up facts (a weather report), so Qwen stays the default.
6. An independent QA agent recomputed every number here from the per-clip results and ran the app end to end: PASS. A separate code review of the chat mode found one real security bug (a peer message could act as an option to the speech command); fixed, re-reviewed and approved. Its warnings for real-webcam use (hang on a failed model load, typing hallucinations when the face is lost, Ctrl-C cleanup, long holds, etc.) are fixed and covered by 29 tests. Two minor ones are left: file mode capitalizes each 5 s piece, and a very long file is loaded into memory at once (use `--start/--end`).

## Next steps

1. Run `./silent live` (or `./silent chat`) on your laptop and mouth 20 sentences; I can score them and tell you the real silent-speech number.
2. If that's much worse than 17.5%, fine-tune on ~1 hour of your own mouthing (the only route to big gains for one person).
3. For the "across the room" use, a zoom lens or a 4K camera matters more than any model change.
