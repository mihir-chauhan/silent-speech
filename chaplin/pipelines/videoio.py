import cv2
import numpy as np


def read_video_rgb(filename):
    """Read every frame of a video as an RGB uint8 array (T, H, W, 3).

    torchvision.io.read_video was removed in torchvision 0.22+, so use OpenCV.
    """
    cap = cv2.VideoCapture(filename)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"no frames could be read from {filename}")
    return np.stack(frames)
