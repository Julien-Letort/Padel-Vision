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

    @property
    def foot_point(self) -> tuple[float, float]:
        """Milieu du bas de la boîte : approximation du point de contact au sol."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2, y2)


class PersonDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class YoloPersonDetector:
    PERSON_CLASS = 0  # classe « person » du jeu COCO

    def __init__(self, model: str = "yolo11m.pt", confidence: float = 0.3, device: str | None = None,
                 imgsz: int = 1280):
        from ultralytics import YOLO  # import tardif volontaire

        self.model = YOLO(model)
        self.confidence = confidence
        self.device = device
        # Une résolution élevée aide pour les joueurs du fond, qui paraissent petits.
        self.imgsz = imgsz

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            frame,
            conf=self.confidence,
            classes=[self.PERSON_CLASS],
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        out: list[Detection] = []
        for box, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            out.append(Detection(tuple(box), float(conf)))
        return out
