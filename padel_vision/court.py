"""Géométrie d'un terrain de padel et calibration caméra -> terrain.

Repère terrain (en mètres), vu de dessus :
  - x : largeur, de 0 (gauche) à 10 (droite)
  - y : longueur, de 0 (fond côté A) à 20 (fond côté B) ; le filet est en y = 10

« Gauche/droite » et « côté A/B » sont définis une fois pour toutes lors de la
calibration de chaque court : le côté A est le fond qu'on choisit comme y = 0.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

COURT_WIDTH = 10.0
COURT_LENGTH = 20.0
NET_Y = COURT_LENGTH / 2
# Distance entre le filet et la ligne de service (règlement FIP : 6,95 m).
SERVICE_LINE_FROM_NET = 6.95
SERVICE_LINE_A_Y = NET_Y - SERVICE_LINE_FROM_NET  # 3.05
SERVICE_LINE_B_Y = NET_Y + SERVICE_LINE_FROM_NET  # 16.95
CENTER_X = COURT_WIDTH / 2

# Points de référence au sol, utilisables pour la calibration.
# Les coins sont la jonction sol / vitre du fond ; les points « net_* » sont
# au sol, à l'aplomb des poteaux du filet.
KEYPOINTS: dict[str, tuple[float, float]] = {
    "corner_a_left": (0.0, 0.0),
    "back_a_center": (CENTER_X, 0.0),  # pied de la vitre du fond A, dans l'axe de la ligne centrale
    "corner_a_right": (COURT_WIDTH, 0.0),
    "service_a_left": (0.0, SERVICE_LINE_A_Y),
    "service_a_center": (CENTER_X, SERVICE_LINE_A_Y),
    "service_a_right": (COURT_WIDTH, SERVICE_LINE_A_Y),
    "net_left": (0.0, NET_Y),
    "net_right": (COURT_WIDTH, NET_Y),
    "service_b_left": (0.0, SERVICE_LINE_B_Y),
    "service_b_center": (CENTER_X, SERVICE_LINE_B_Y),
    "service_b_right": (COURT_WIDTH, SERVICE_LINE_B_Y),
    "corner_b_left": (0.0, COURT_LENGTH),
    "back_b_center": (CENTER_X, COURT_LENGTH),
    "corner_b_right": (COURT_WIDTH, COURT_LENGTH),
}

# Segments tracés pour visualiser le terrain (contour, filet, lignes de service).
COURT_LINES: list[tuple[tuple[float, float], tuple[float, float]]] = [
    ((0, 0), (COURT_WIDTH, 0)),
    ((COURT_WIDTH, 0), (COURT_WIDTH, COURT_LENGTH)),
    ((COURT_WIDTH, COURT_LENGTH), (0, COURT_LENGTH)),
    ((0, COURT_LENGTH), (0, 0)),
    ((0, SERVICE_LINE_A_Y), (COURT_WIDTH, SERVICE_LINE_A_Y)),
    ((0, SERVICE_LINE_B_Y), (COURT_WIDTH, SERVICE_LINE_B_Y)),
    ((CENTER_X, SERVICE_LINE_A_Y), (CENTER_X, SERVICE_LINE_B_Y)),
]
NET_LINE = ((0.0, NET_Y), (COURT_WIDTH, NET_Y))


@dataclass
class CourtCalibration:
    """Correspondance pixels de l'image <-> mètres sur le terrain pour une caméra fixe.

    `image_points` associe le nom d'un point de `KEYPOINTS` à sa position (x, y)
    en pixels dans l'image. Il en faut au moins 4, non alignés.
    """

    image_points: dict[str, tuple[float, float]]
    name: str = "court"
    image_size: tuple[int, int] | None = None  # (largeur, hauteur) de la vidéo calibrée
    _h: np.ndarray = field(init=False, repr=False)
    _h_inv: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        unknown = set(self.image_points) - set(KEYPOINTS)
        if unknown:
            raise ValueError(f"Points inconnus : {sorted(unknown)}. Points valides : {list(KEYPOINTS)}")
        if len(self.image_points) < 4:
            raise ValueError("Il faut au moins 4 points pour calibrer le terrain.")
        names = list(self.image_points)
        src = np.array([self.image_points[n] for n in names], dtype=np.float64)
        dst = np.array([KEYPOINTS[n] for n in names], dtype=np.float64)
        method = cv2.RANSAC if len(names) > 4 else 0
        h, _ = cv2.findHomography(src, dst, method, 0.3)
        if h is None:
            raise ValueError("Calibration impossible : points alignés ou incohérents.")
        self._h = h
        self._h_inv = np.linalg.inv(h)

    # --- conversions -----------------------------------------------------
    def image_to_court(self, points: np.ndarray | list) -> np.ndarray:
        """Pixels (N, 2) -> mètres (N, 2)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._h).reshape(-1, 2)

    def court_to_image(self, points: np.ndarray | list) -> np.ndarray:
        """Mètres (N, 2) -> pixels (N, 2)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._h_inv).reshape(-1, 2)

    def reprojection_error(self) -> float:
        """Erreur moyenne (en mètres) entre les points cliqués et leur position théorique."""
        names = list(self.image_points)
        projected = self.image_to_court([self.image_points[n] for n in names])
        expected = np.array([KEYPOINTS[n] for n in names])
        return float(np.linalg.norm(projected - expected, axis=1).mean())

    @staticmethod
    def is_on_court(court_xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Masque booléen : points à l'intérieur du terrain (avec une marge en mètres)."""
        p = np.asarray(court_xy).reshape(-1, 2)
        return (
            (p[:, 0] >= -margin)
            & (p[:, 0] <= COURT_WIDTH + margin)
            & (p[:, 1] >= -margin)
            & (p[:, 1] <= COURT_LENGTH + margin)
        )

    # --- fichiers ----------------------------------------------------------
    def to_dict(self) -> dict:
        d: dict = {"name": self.name,
                   "image_points": {k: [round(v[0], 1), round(v[1], 1)] for k, v in self.image_points.items()}}
        if self.image_size:
            d["image_size"] = list(self.image_size)
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "CourtCalibration":
        d = json.loads(Path(path).read_text())
        size = d.get("image_size")
        return cls(
            image_points={k: (float(v[0]), float(v[1])) for k, v in d["image_points"].items()},
            name=d.get("name", Path(path).stem),
            image_size=tuple(size) if size else None,
        )

    def scaled_to(self, width: int, height: int) -> "CourtCalibration":
        """Adapte la calibration si la vidéo a une autre résolution que celle calibrée."""
        if not self.image_size or tuple(self.image_size) == (width, height):
            return self
        sx, sy = width / self.image_size[0], height / self.image_size[1]
        pts = {k: (x * sx, y * sy) for k, (x, y) in self.image_points.items()}
        return CourtCalibration(pts, self.name, (width, height))
