"""Rendu visuel : boîtes des joueurs, lignes du terrain projetées, mini-terrain vu de dessus."""

from __future__ import annotations

import cv2
import numpy as np

from .court import COURT_LENGTH, COURT_LINES, COURT_WIDTH, KEYPOINTS, NET_LINE, CourtCalibration
from .players import TrackedPlayer

# Couleurs BGR : équipe A en tons bleus, équipe B en tons orange.
SLOT_COLORS = {
    "A1": (235, 140, 40),
    "A2": (255, 200, 120),
    "B1": (30, 110, 240),
    "B2": (100, 180, 255),
}
LINE_COLOR = (255, 255, 255)
NET_COLOR = (60, 60, 230)


def draw_court_overlay(frame: np.ndarray, calib: CourtCalibration, with_keypoints: bool = False) -> np.ndarray:
    """Dessine sur l'image les lignes du terrain projetées : sert à vérifier la calibration."""
    for (p, q), color in [(seg, LINE_COLOR) for seg in COURT_LINES] + [(NET_LINE, NET_COLOR)]:
        a, b = calib.court_to_image([p, q]).astype(int)
        cv2.line(frame, tuple(a), tuple(b), color, 2, cv2.LINE_AA)
    if with_keypoints:
        for name, (px, py) in calib.image_points.items():
            cv2.circle(frame, (int(px), int(py)), 6, (0, 255, 255), -1)
            cv2.putText(frame, name, (int(px) + 8, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                        cv2.LINE_AA)
    return frame


def draw_players(frame: np.ndarray, players: list[TrackedPlayer]) -> np.ndarray:
    for p in players:
        x1, y1, x2, y2 = map(int, p.detection.bbox)
        color = SLOT_COLORS.get(p.slot, (0, 255, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = p.slot
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return frame


BALL_COLOR = (0, 255, 255)  # jaune


def draw_ball(frame: np.ndarray, ball: tuple[float, float, str] | None, trail=None) -> np.ndarray:
    """Balle (x, y, source) et sa traînée récente. Cercle plein = détectée, vide = interpolée."""
    if trail:
        pts = [p for p in trail if p is not None]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), BALL_COLOR, 2, cv2.LINE_AA)
    if ball is not None:
        x, y, source = ball
        thickness = -1 if source == "detection" else 2
        cv2.circle(frame, (int(x), int(y)), 7, BALL_COLOR, thickness, cv2.LINE_AA)
        cv2.circle(frame, (int(x), int(y)), 8, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


class MiniCourt:
    """Terrain vu de dessus, dessiné à l'échelle dans un coin de la vidéo."""

    def __init__(self, height_px: int = 360, margin_px: int = 20):
        self.scale = (height_px - 2 * margin_px) / COURT_LENGTH  # pixels par mètre
        self.margin = margin_px
        self.w = int(COURT_WIDTH * self.scale + 2 * margin_px)
        self.h = height_px
        self._background = self._make_background()

    def to_px(self, x: float, y: float) -> tuple[int, int]:
        return int(self.margin + x * self.scale), int(self.margin + y * self.scale)

    def _make_background(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), (70, 110, 40), np.uint8)  # vert foncé
        cv2.rectangle(img, self.to_px(0, 0), self.to_px(COURT_WIDTH, COURT_LENGTH), (160, 90, 30), -1)  # sol bleu
        for p, q in COURT_LINES:
            cv2.line(img, self.to_px(*p), self.to_px(*q), LINE_COLOR, 1, cv2.LINE_AA)
        cv2.line(img, self.to_px(*NET_LINE[0]), self.to_px(*NET_LINE[1]), NET_COLOR, 2, cv2.LINE_AA)
        cv2.putText(img, "A", self.to_px(COURT_WIDTH / 2 - 0.3, -0.1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, LINE_COLOR, 1)
        return img

    def render(self, players: list[TrackedPlayer]) -> np.ndarray:
        img = self._background.copy()
        for p in players:
            c = self.to_px(*p.court_xy)
            cv2.circle(img, c, 6, SLOT_COLORS.get(p.slot, (0, 255, 0)), -1, cv2.LINE_AA)
            cv2.circle(img, c, 6, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(img, p.slot, (c[0] + 7, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1,
                        cv2.LINE_AA)
        return img

    def paste(self, frame: np.ndarray, players: list[TrackedPlayer], pad: int = 16) -> np.ndarray:
        mini = self.render(players)
        h, w = mini.shape[:2]
        if h + pad > frame.shape[0] or w + pad > frame.shape[1]:
            return frame
        x0 = frame.shape[1] - w - pad
        roi = frame[pad:pad + h, x0:x0 + w]
        frame[pad:pad + h, x0:x0 + w] = cv2.addWeighted(mini, 0.85, roi, 0.15, 0)
        return frame

    def heatmap_image(self, heat: np.ndarray, title: str = "") -> np.ndarray:
        """Carte de chaleur (sortie de stats.heatmap) superposée au mini-terrain."""
        img = self._background.copy()
        x0, y0 = self.to_px(0, 0)
        x1, y1 = self.to_px(COURT_WIDTH, COURT_LENGTH)
        heat_u8 = (np.clip(heat, 0, 1) * 255).astype(np.uint8)
        heat_u8 = cv2.GaussianBlur(cv2.resize(heat_u8, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR), (0, 0), 4)
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
        alpha = (heat_u8.astype(np.float32) / 255.0)[..., None] * 0.85
        roi = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = (roi * (1 - alpha) + colored.astype(np.float32) * alpha).astype(np.uint8)
        for p, q in COURT_LINES:
            cv2.line(img, self.to_px(*p), self.to_px(*q), LINE_COLOR, 1, cv2.LINE_AA)
        cv2.line(img, self.to_px(*NET_LINE[0]), self.to_px(*NET_LINE[1]), NET_COLOR, 2, cv2.LINE_AA)
        if title:
            cv2.putText(img, title, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return img


__all__ = ["MiniCourt", "draw_court_overlay", "draw_players", "SLOT_COLORS", "KEYPOINTS"]
