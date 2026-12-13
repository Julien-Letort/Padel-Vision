"""Lecture et écriture vidéo image par image (pas de chargement complet en mémoire)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir la vidéo : {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 1 or fps > 1000:  # métadonnée absente ou aberrante
            fps = 30.0
        return VideoInfo(
            fps=fps,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def iter_frames(
    path: str | Path, start_s: float = 0.0, end_s: float | None = None, step: int = 1
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Renvoie (indice d'image, temps en secondes, image BGR).

    `step` permet de n'analyser qu'une image sur N (pour aller plus vite).
    """
    info = probe(path)
    cap = cv2.VideoCapture(str(path))
    try:
        idx = 0
        if start_s > 0:
            idx = int(round(start_s * info.fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / info.fps
            if end_s is not None and t > end_s:
                break
            if (idx % step) == 0:
                yield idx, t, frame
            idx += 1
    finally:
        cap.release()


def read_frame(path: str | Path, time_s: float = 0.0) -> np.ndarray:
    for _, _, frame in iter_frames(path, start_s=time_s):
        return frame
    raise ValueError(f"Aucune image lisible à t={time_s}s dans {path}")


class VideoWriter:
    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._w.isOpened():
            raise RuntimeError(f"Impossible d'écrire la vidéo : {path}")

    def write(self, frame: np.ndarray) -> None:
        self._w.write(frame)

    def close(self) -> None:
        self._w.release()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
