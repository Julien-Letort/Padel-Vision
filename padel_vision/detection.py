"""Détection des personnes dans une image.

`YoloPersonDetector` utilise Ultralytics (importé seulement à l'usage, pour que
le reste du projet fonctionne sans installer PyTorch).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 en pixels
    confidence: float
    track_id: int | None = None  # identifiant du suivi image à image (ByteTrack), si disponible

    @property
    def foot_point(self) -> tuple[float, float]:
        """Milieu du bas de la boîte : approximation du point de contact au sol."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2, y2)


class PersonDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class YoloPersonDetector:
    PERSON_CLASS = 0  # classe « person » du jeu COCO

    def __init__(self, model: str = "yolo11m.pt", confidence: float = 0.25, device: str | None = None,
                 imgsz: int = 1280, track: bool = True):
        from ultralytics import YOLO  # import tardif volontaire

        self.model = YOLO(model)
        self.confidence = confidence
        self.device = device
        # Une résolution élevée aide pour les joueurs du fond, qui paraissent petits.
        self.imgsz = imgsz
        # Avec le suivi (ByteTrack), chaque personne garde un identifiant d'une image à l'autre :
        # cela permet de repérer les spectateurs immobiles (voir players.py).
        self.track = track

    def detect(self, frame: np.ndarray) -> list[Detection]:
        kwargs = dict(conf=self.confidence, classes=[self.PERSON_CLASS], imgsz=self.imgsz, device=self.device,
                      verbose=False)
        if self.track:
            result = self.model.track(frame, persist=True, tracker="bytetrack.yaml", **kwargs)[0]
        else:
            result = self.model.predict(frame, **kwargs)[0]
        ids = result.boxes.id.int().tolist() if result.boxes.id is not None else [None] * len(result.boxes)
        out: list[Detection] = []
        for box, conf, tid in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), ids):
            out.append(Detection(tuple(box), float(conf), tid))
        return out
