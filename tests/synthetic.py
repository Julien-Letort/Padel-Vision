"""Données synthétiques pour les tests : caméra fictive derrière le fond B, joueurs simulés."""

from __future__ import annotations

import cv2
import numpy as np

from padel_vision.court import KEYPOINTS, CourtCalibration
from padel_vision.detection import Detection

IMG_W, IMG_H = 1280, 720
# Caméra en hauteur derrière la vitre du fond B : le fond A apparaît en haut, plus étroit.
CORNERS_PX = {
    "corner_a_left": (430.0, 150.0),
    "corner_a_right": (850.0, 150.0),
    "corner_b_left": (80.0, 700.0),
    "corner_b_right": (1200.0, 700.0),
}


def true_calibration() -> CourtCalibration:
    return CourtCalibration(dict(CORNERS_PX), name="synthetic", image_size=(IMG_W, IMG_H))


def all_keypoints_px() -> dict[str, tuple[float, float]]:
    calib = true_calibration()
    names = list(KEYPOINTS)
    px = calib.court_to_image([KEYPOINTS[n] for n in names])
    return {n: (float(x), float(y)) for n, (x, y) in zip(names, px)}


def player_positions(t: float) -> dict[str, tuple[float, float]]:
    """Trajectoires simulées (mètres) : chaque joueur oscille dans sa moitié de terrain."""
    return {
        "A1": (2.5 + 1.0 * np.sin(1.3 * t), 6.5 + 2.5 * np.sin(0.7 * t)),
        "A2": (7.5 + 1.0 * np.sin(1.1 * t + 1), 6.0 + 2.5 * np.sin(0.6 * t + 2)),
        "B1": (2.5 + 1.2 * np.sin(0.9 * t + 2), 14.0 + 2.5 * np.sin(0.8 * t)),
        "B2": (7.5 + 1.2 * np.sin(1.2 * t), 14.5 + 2.0 * np.sin(0.5 * t + 1)),
    }


def bbox_for(calib: CourtCalibration, court_xy: tuple[float, float]) -> tuple[float, float, float, float]:
    """Boîte d'une personne dont les pieds sont en `court_xy` ; taille selon la perspective."""
    fx, fy = calib.court_to_image([court_xy])[0]
    # Hauteur apparente ~ 1,8 m mesurée via la largeur locale d'un mètre au sol.
    a, b = calib.court_to_image([court_xy, (court_xy[0] + 1.0, court_xy[1])])
    m_px = float(np.linalg.norm(b - a))
    h = 1.8 * m_px * 1.6
    w = h * 0.4
    return (fx - w / 2, fy - h, fx + w / 2, fy)


def detections_at(t: float, rng: np.random.Generator | None = None, noise_px: float = 0.0,
                  drop: set[str] | None = None, spectators: bool = True) -> list[Detection]:
    calib = true_calibration()
    dets = []
    for slot, xy in player_positions(t).items():
        if drop and slot in drop:
            continue
        x1, y1, x2, y2 = bbox_for(calib, xy)
        if rng is not None and noise_px:
            dx, dy = rng.normal(0, noise_px, 2)
            x1, x2, y1, y2 = x1 + dx, x2 + dx, y1 + dy, y2 + dy
        dets.append(Detection((x1, y1, x2, y2), 0.9))
    if spectators:
        # Spectateurs hors terrain (derrière la vitre latérale et sur le court voisin).
        for xy in [(-3.0, 8.0), (13.5, 12.0)]:
            dets.append(Detection(bbox_for(calib, xy), 0.8))
    return dets


class FakeDetector:
    """Détecteur qui renvoie les boîtes simulées correspondant à l'instant de l'image."""

    def __init__(self, fps: float, noise_px: float = 2.0, seed: int = 0):
        self.fps = fps
        self.frame = 0
        self.rng = np.random.default_rng(seed)
        self.noise_px = noise_px

    def detect(self, frame: np.ndarray) -> list[Detection]:
        t = self.frame / self.fps
        self.frame += 1
        return detections_at(t, self.rng, self.noise_px)


def render_court_frame() -> np.ndarray:
    """Image d'un terrain vu par la caméra fictive (sol bleu, lignes blanches)."""
    from padel_vision.drawing import draw_court_overlay

    img = np.full((IMG_H, IMG_W, 3), (40, 40, 40), np.uint8)
    calib = true_calibration()
    quad = calib.court_to_image([(0, 0), (10, 0), (10, 20), (0, 20)]).astype(np.int32)
    cv2.fillConvexPoly(img, quad, (150, 90, 30))
    return draw_court_overlay(img, calib)


def write_synthetic_video(path: str, seconds: float = 3.0, fps: float = 30.0) -> None:
    base = render_court_frame()
    calib = true_calibration()
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (IMG_W, IMG_H))
    for i in range(int(seconds * fps)):
        frame = base.copy()
        for xy in player_positions(i / fps).values():
            x1, y1, x2, y2 = map(int, bbox_for(calib, xy))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), -1)
        bx, by = ball_px(i / fps)
        cv2.circle(frame, (int(bx), int(by)), 3, (60, 230, 230), -1)  # ~6 px, comme une vraie balle en 720p
        writer.write(frame)
    writer.release()


# --- balle simulée -----------------------------------------------------------
STATIC_FALSE_BALL_PX = (100.0, 100.0)  # ex. un projecteur détecté à tort comme une balle


def ball_court_xyz(t: float) -> tuple[float, float, float]:
    """Balle qui fait des allers-retours entre les deux fonds, avec des rebonds."""
    period = 2.0
    phase = (t % (2 * period)) / period
    y = 3.0 + 14.0 * (phase if phase <= 1 else 2 - phase)
    x = 5.0 + 3.0 * np.sin(0.9 * t)
    z = 0.2 + 2.5 * abs(np.sin(np.pi * t / 1.0))
    return x, y, z


def ball_px(t: float) -> tuple[float, float]:
    """Projection approximative : point au sol, remonté de z mètres à l'échelle locale."""
    calib = true_calibration()
    x, y, z = ball_court_xyz(t)
    a, b = calib.court_to_image([(x, y), (x + 1.0, y)])
    m_px = float(np.linalg.norm(b - a))
    return float(a[0]), float(a[1] - z * m_px)


class FakeBallDetector:
    """Rate la balle 20 % du temps, voit un faux positif fixe et des faux positifs aléatoires."""

    def __init__(self, fps: float, seed: int = 0, miss_rate: float = 0.2, random_fp_rate: float = 0.1,
                 blackout: tuple[float, float] | None = None):
        self.fps = fps
        self.frame = 0
        self.rng = np.random.default_rng(seed)
        self.miss_rate = miss_rate
        self.random_fp_rate = random_fp_rate
        self.blackout = blackout  # intervalle (s) où la balle n'est jamais vue

    def detect(self, frame):
        from padel_vision.ball import BallCandidate

        t = self.frame / self.fps
        self.frame += 1
        out = []
        hidden = self.blackout and self.blackout[0] <= t < self.blackout[1]
        if not hidden and self.rng.random() > self.miss_rate:
            x, y = ball_px(t)
            out.append(BallCandidate(x + self.rng.normal(0, 1.5), y + self.rng.normal(0, 1.5),
                                     float(self.rng.uniform(0.3, 0.9))))
        if self.rng.random() < 0.9:
            out.append(BallCandidate(*STATIC_FALSE_BALL_PX, 0.35))
        if self.rng.random() < self.random_fp_rate:
            out.append(BallCandidate(float(self.rng.uniform(0, IMG_W)), float(self.rng.uniform(0, IMG_H)), 0.25))
        return out
