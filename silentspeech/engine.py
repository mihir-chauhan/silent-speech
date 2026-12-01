"""Lip reading engine: RGB frames (any fps) -> text.

Wraps the Auto-AVSR visual speech recognition model (LRS3_V_WER19.1) through the
vendored Chaplin code in ../chaplin. The model was trained on 25 fps video, so every
input is resampled to 25 fps before the mouth crop.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHAPLIN = os.path.join(ROOT, "chaplin")
if CHAPLIN not in sys.path:
    sys.path.insert(0, CHAPLIN)

MODEL_DIR = os.path.join(CHAPLIN, "benchmarks", "LRS3")
MODEL_FPS = 25.0


@dataclass
class Result:
    text: str
    frames: int          # frames fed to the model (25 fps)
    face_frames: int     # frames where a face was found
    seconds: float       # wall time for crop + decode

    @property
    def face_ratio(self) -> float:
        return self.face_frames / self.frames if self.frames else 0.0


def read_video(path: str, start: float | None = None, end: float | None = None):
    """Return (frames RGB uint8 [T,H,W,3], fps) for path, optionally a [start, end) window in seconds."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or MODEL_FPS
    if start:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if end is not None and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 > end:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"no frames read from {path} (start={start}, end={end})")
    return np.stack(frames), fps


def resample(frames: np.ndarray, fps: float, target: float = MODEL_FPS) -> np.ndarray:
    """Nearest-frame resampling to the model frame rate (keeps the real speaking speed)."""
    if abs(fps - target) < 0.5:
        return frames
    n_out = max(1, int(round(len(frames) * target / fps)))
    idx = np.clip(np.round(np.arange(n_out) * fps / target).astype(int), 0, len(frames) - 1)
    return frames[idx]


def limit_size(frames: np.ndarray, max_side: int = 960) -> np.ndarray:
    """Downscale big frames (phone video is 1440x2560) so face detection and warping stay fast."""
    h, w = frames.shape[1:3]
    scale = max_side / max(h, w)
    if scale >= 1:
        return frames
    size = (int(w * scale), int(h * scale))
    return np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames])


class OnDevice:
    """Run a beam-search scorer (decoder or language model) on another device.

    Beam search bookkeeping stays on the CPU; only the heavy scorer forward passes move.
    Tested to give token-identical hypotheses to the all-CPU run on our dev clips.
    """

    def __init__(self, scorer, device):
        self.scorer, self.device = scorer.to(device), device

    def __getattr__(self, name):
        return getattr(self.scorer, name)

    def batch_init_state(self, x):
        return self.scorer.batch_init_state(x.to(self.device))

    def batch_score(self, ys, states, xs):
        scores, states = self.scorer.batch_score(ys.to(self.device), states, xs.to(self.device))
        return scores.cpu(), states


class LipReader:
    def __init__(self, beam_size: int = 40, lm_weight: float = 0.3, ctc_weight: float = 0.1,
                 penalty: float = 0.0, device: str = "cpu"):
        import torch
        from pipelines.model import AVSR
        from pipelines.detectors.mediapipe.detector import LandmarksDetector
        from pipelines.detectors.mediapipe.video_process import VideoProcess
        from pipelines.data.transforms import VideoTransform

        torch.set_grad_enabled(False)
        m = os.path.join(MODEL_DIR, "models", "LRS3_V_WER19.1")
        lm = os.path.join(MODEL_DIR, "language_models", "lm_en_subword")
        for f in ("model.pth", "model.json"):
            if not os.path.isfile(os.path.join(m, f)):
                raise FileNotFoundError(f"missing {m}/{f}: run ./setup.sh to download the weights")
        use_lm = lm_weight > 0
        # "auto": the big conformer encoder runs on the Apple GPU (12x faster than CPU on an M1 Pro,
        # same output to 1e-4), the many small beam-search steps stay on the CPU where they are faster.
        mps = torch.backends.mps.is_available()
        self.enc_device = torch.device("mps" if device == "auto" and mps else
                                       ("cpu" if device == "auto" else device))
        beam_device = torch.device("cpu" if device == "auto" else device)
        self.model = AVSR("video", os.path.join(m, "model.pth"), os.path.join(m, "model.json"),
                          os.path.join(lm, "model.pth") if use_lm else None,
                          os.path.join(lm, "model.json") if use_lm else None,
                          penalty, ctc_weight, lm_weight, beam_size, beam_device)
        self.beam_device = beam_device
        self.model.model.encoder.to(self.enc_device)
        if self.enc_device.type == "mps" and beam_device.type == "cpu":
            bs = self.model.beam_search
            for k in ("decoder", "lm"):
                if bs.full_scorers.get(k) is not None:
                    bs.full_scorers[k] = bs.scorers[k] = OnDevice(bs.full_scorers[k], self.enc_device)
        self.detector = LandmarksDetector()
        self.crop = VideoProcess(convert_gray=True)
        self.transform = VideoTransform(speed_rate=1)
        self.settings = dict(beam_size=beam_size, lm_weight=lm_weight, ctc_weight=ctc_weight,
                             penalty=penalty, device=device)

    def warmup(self, lengths=(40, 75, 110)):
        """The Apple GPU compiles kernels for each new shape; do that before the first real use."""
        rng = np.random.default_rng(0)
        for n in lengths:
            self.decode_crops(rng.integers(0, 255, (n, 96, 96), dtype=np.uint8))

    def landmarks(self, frames: np.ndarray):
        lms = self.detector.detect(frames, self.detector.full_range_detector)
        if all(l is None for l in lms):
            lms = self.detector.detect(frames, self.detector.short_range_detector)
        return lms

    def mouth_crops(self, frames: np.ndarray, fps: float):
        """Resample to 25 fps, find the face in each frame, return (96x96 gray mouth crops, faces found).

        (Tried: detect on a 640 px copy and crop from 1280 px frames. Dev WER went 17.5% -> 19.7%,
        coarser landmarks make the crop jitter, so detection and crop share one <=960 px copy.)
        """
        frames = limit_size(resample(np.asarray(frames), fps))
        lms = self.landmarks(frames)
        found = sum(l is not None for l in lms)
        if found == 0:
            return None, 0, len(frames)
        return self.crop(frames, list(lms)), found, len(frames)

    def decode_crops(self, crops: np.ndarray) -> str:
        import torch
        from espnet.asr.asr_utils import add_results_to_json
        x = self.transform(torch.tensor(crops))
        with torch.no_grad():
            enc, _ = self.model.model.encoder(x.unsqueeze(0).to(self.enc_device), None)
            enc = enc.squeeze(0).to(self.beam_device)
            hyps = self.model.beam_search(enc)
        if not hyps:
            return ""
        text = add_results_to_json([hyps[0].asdict()], self.model.token_list)
        return text.replace("▁", " ").replace("<eos>", "").strip()

    def transcribe_frames(self, frames: np.ndarray, fps: float) -> Result:
        t0 = time.time()
        crops, found, n = self.mouth_crops(frames, fps)
        if crops is None:
            return Result("", n, 0, time.time() - t0)
        return Result(self.decode_crops(crops), n, found, time.time() - t0)

    def transcribe_file(self, path: str, start: float | None = None, end: float | None = None) -> Result:
        frames, fps = read_video(path, start, end)
        return self.transcribe_frames(frames, fps)
