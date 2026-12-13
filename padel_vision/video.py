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

    Le temps est l'horodatage réel de l'image dans le fichier : les enregistrements d'écran
    et beaucoup de vidéos de téléphone ont une cadence irrégulière, et calculer t = indice / fps
    fausserait les vitesses. `step` permet de n'analyser qu'une image sur N.
    """
    info = probe(path)
    cap = cv2.VideoCapture(str(path))
    try:
        # Lecture séquentielle depuis le début : la recherche directe (par image ou par temps)
        # décale la numérotation quand la cadence est irrégulière. `grab` avance sans décoder
        # complètement l'image, ce qui rend les images sautées peu coûteuses.
        idx = -1
        while cap.grab():
            idx += 1
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = ms / 1000.0 if (ms > 0 or idx == 0) else idx / info.fps  # repli si horodatage absent
            if end_s is not None and t > end_s:
                break
            if t < start_s - 1e-6 or (idx % step) != 0:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield idx, t, frame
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
