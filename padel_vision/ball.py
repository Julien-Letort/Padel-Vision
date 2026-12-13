"""Détection et suivi de la balle.

La balle est petite, rapide, souvent floue ou cachée : le détecteur seul se trompe
(balles qui traînent au sol, projecteurs, reflets) et en rate. On travaille donc
sur toute la séquence après coup, en trois temps :

1. **Candidats statiques supprimés** : une détection qui reste au même endroit
   pendant longtemps n'est pas la balle en jeu (balle au sol, lampe...).
2. **Morceaux de trajectoire** (« tracklets ») : on relie les candidats d'image en
   image avec une prédiction à vitesse constante.
3. **Sélection** : on garde la combinaison de morceaux, sans recouvrement dans le
   temps, qui a le meilleur score (programmation dynamique), puis on comble les
   petits trous par interpolation.

Les positions sont en **pixels** : la balle est en l'air, on ne peut donc pas la
projeter sur le terrain comme les pieds des joueurs. Seuls les rebonds au sol
(étape 3 du projet) pourront être placés sur la vue de dessus.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass
class BallCandidate:
    x: float
    y: float
    confidence: float


class BallDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[BallCandidate]: ...


class YoloBallDetector:
    """Détecteur YOLO entraîné sur la balle de padel (classe 0 = balle)."""

    def __init__(self, model: str, confidence: float = 0.05, device: str | None = None, imgsz: int = 1280,
                 max_candidates: int = 5):
        from ultralytics import YOLO  # import tardif volontaire

        self.model = YOLO(model)
        self.confidence = confidence  # seuil bas : le suivi fera le tri
        self.device = device
        self.imgsz = imgsz
        self.max_candidates = max_candidates

    def detect(self, frame: np.ndarray) -> list[BallCandidate]:
        r = self.model.predict(frame, conf=self.confidence, imgsz=self.imgsz, device=self.device,
                               verbose=False, max_det=self.max_candidates)[0]
        out = []
        for (x1, y1, x2, y2), conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            out.append(BallCandidate((x1 + x2) / 2, (y1 + y2) / 2, float(conf)))
        return out


class MotionBallDetector:
    """Détecteur de balle **sans apprentissage**, fondé sur le mouvement et la couleur.

    Une petite tache qui a changé par rapport aux deux images précédentes (différence sur
    trois images, ce qui évite les « fantômes ») et dont la couleur tire vers le jaune.
    Moins fiable qu'un modèle entraîné, mais utilisable tout de suite sur n'importe quelle
    vidéo : il sert de point de départ et à pré-annoter des images pour l'entraînement.

    Il garde en mémoire les images précédentes : l'appeler dans l'ordre de la vidéo.
    """

    # Couleur d'une balle de padel (jaune fluo) en HSV OpenCV (teinte 0-180). Mesuré sur une vraie
    # vidéo de club : teinte 26-33, saturation 150-190 ; la peau et le rouge sont sous 15.
    BALL_HUE = (22, 45)
    MIN_SATURATION = 120
    MIN_VALUE = 110

    def __init__(self, diff_threshold: int = 18, min_area: float = 2, max_area: float = 60, max_side: float = 12,
                 ignore_regions: list[tuple[int, int, int, int]] | None = None, reference_width: int = 1280):
        self.diff_threshold = diff_threshold
        self.ignore_regions = ignore_regions or []  # rectangles (x1, y1, x2, y2) : incrustations, bordures...
        self._ref = reference_width
        self._sizes = (min_area, max_area, max_side)
        self._prev: list[np.ndarray] = []

    def detect(self, frame: np.ndarray) -> list[BallCandidate]:
        import cv2

        scale = frame.shape[1] / self._ref
        min_area, max_area, max_side = (self._sizes[0] * scale ** 2, self._sizes[1] * scale ** 2,
                                        self._sizes[2] * scale)
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.int16)
        prev, self._prev = self._prev, (self._prev + [g])[-2:]
        if len(prev) < 2:
            return []
        moving = (np.abs(g - prev[1]) > self.diff_threshold) & (np.abs(g - prev[0]) > self.diff_threshold)
        for x1, y1, x2, y2 in self.ignore_regions:
            moving[max(y1, 0):y2, max(x1, 0):x2] = False
        n, labels, stats, centers = cv2.connectedComponentsWithStats(moving.astype(np.uint8))
        out = []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if not (min_area <= area <= max_area and w <= max_side and h <= max_side):
                continue
            # Couleur : on regarde la tache un peu élargie (le flou de bougé délave les bords).
            x0, y0 = max(x - 1, 0), max(y - 1, 0)
            patch = np.ascontiguousarray(frame[y0:y + h + 1, x0:x + w + 1])
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
            ball_colored = ((hsv[:, 0] >= self.BALL_HUE[0]) & (hsv[:, 0] <= self.BALL_HUE[1])
                            & (hsv[:, 1] >= self.MIN_SATURATION) & (hsv[:, 2] >= self.MIN_VALUE))
            color_ratio = ball_colored.mean()
            if ball_colored.sum() < 2 or color_ratio < 0.15:
                continue
            fill = area / (w * h)  # une balle est compacte
            conf = float(min(color_ratio * 2, 1.0) * min(fill * 1.4, 1.0))
            out.append(BallCandidate(float(centers[k][0]), float(centers[k][1]), conf))
        return out


def exclude_candidates_in_boxes(candidates: list[BallCandidate], exclude: list[tuple], keep: list[tuple],
                                pad: float = 0.1) -> list[BallCandidate]:
    """Retire les candidats situés dans une boîte de `exclude` (ex. spectateurs), sauf s'ils sont
    aussi dans une boîte de `keep` (ex. joueurs : la balle passe souvent près d'eux)."""
    def inside(c, boxes):
        for x1, y1, x2, y2 in boxes:
            px, py = (x2 - x1) * pad, (y2 - y1) * pad
            if x1 - px <= c.x <= x2 + px and y1 - py <= c.y <= y2 + py:
                return True
        return False

    return [c for c in candidates if inside(c, keep) or not inside(c, exclude)]


@dataclass
class BallTrackerConfig:
    # Distances exprimées en fraction de la diagonale de l'image, pour ne pas dépendre de la résolution.
    static_radius: float = 0.004  # ~9 px en 1080p
    static_window_s: float = 2.0
    static_min_ratio: float = 0.5  # présent dans plus de 50 % des images de la fenêtre -> statique
    link_gate: float = 0.03  # écart toléré par rapport à la position prédite (par image)
    link_speed_factor: float = 1.5  # + 1,5 x le déplacement précédent (changements de direction aux frappes)
    max_missed_frames: int = 3  # images sans détection avant de clore un morceau
    min_tracklet_len: int = 3  # morceaux plus courts ignorés (souvent du bruit)
    max_overlap: int = 3  # chevauchement toléré entre deux morceaux successifs (en images)
    # Vitesse médiane minimale d'un morceau (fraction de la diagonale par image analysée) :
    # écarte les « trajectoires » lentes formées par un spectateur qui remue (~3 px/image en 720p).
    min_tracklet_speed: float = 0.002
    max_interp_gap_s: float = 0.3  # trous comblés par interpolation
    max_interp_jump: float = 0.15  # ... si le saut n'est pas aberrant


@dataclass
class _Tracklet:
    samples: list[int] = field(default_factory=list)  # indices d'échantillon
    points: list[tuple[float, float]] = field(default_factory=list)
    confs: list[float] = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.samples[0]

    @property
    def end(self) -> int:
        return self.samples[-1]

    def predict(self, sample: int) -> np.ndarray:
        p = np.array(self.points[-1])
        if len(self.points) >= 2:
            ds = self.samples[-1] - self.samples[-2]
            v = (p - np.array(self.points[-2])) / max(ds, 1)
            return p + v * (sample - self.samples[-1])
        return p

    def last_step(self) -> float:
        if len(self.points) < 2:
            return 0.0
        ds = max(self.samples[-1] - self.samples[-2], 1)
        return float(np.linalg.norm(np.subtract(self.points[-1], self.points[-2]))) / ds


class BallTracker:
    def __init__(self, image_size: tuple[int, int], config: BallTrackerConfig | None = None):
        self.cfg = config or BallTrackerConfig()
        self.diag = float(np.hypot(*image_size))

    # --- 1. candidats statiques -------------------------------------------
    def remove_static(self, candidates: list[list[BallCandidate]], rate: float) -> list[list[BallCandidate]]:
        r = self.cfg.static_radius * self.diag
        half_window = max(int(self.cfg.static_window_s * rate / 2), 1)
        cell = max(r, 1.0)
        grid: dict[tuple[int, int], list[tuple[int, float, float]]] = {}
        for i, cands in enumerate(candidates):
            for c in cands:
                grid.setdefault((int(c.x // cell), int(c.y // cell)), []).append((i, c.x, c.y))
        out = []
        n = len(candidates)
        for i, cands in enumerate(candidates):
            lo, hi = max(0, i - half_window), min(n - 1, i + half_window)
            span = hi - lo + 1
            kept = []
            for c in cands:
                cx, cy = int(c.x // cell), int(c.y // cell)
                frames = set()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for j, x, y in grid.get((cx + dx, cy + dy), ()):
                            if lo <= j <= hi and (x - c.x) ** 2 + (y - c.y) ** 2 <= r * r:
                                frames.add(j)
                if len(frames) / span < self.cfg.static_min_ratio or span < 3:
                    kept.append(c)
            out.append(kept)
        return out

    # --- 2. morceaux de trajectoire ---------------------------------------
    def build_tracklets(self, candidates: list[list[BallCandidate]]) -> list[_Tracklet]:
        active: list[_Tracklet] = []
        done: list[_Tracklet] = []
        base_gate = self.cfg.link_gate * self.diag
        for i, cands in enumerate(candidates):
            still = []
            for tr in active:
                (still if i - tr.end <= self.cfg.max_missed_frames + 1 else done).append(tr)
            active = still
            if not cands:
                continue
            pts = np.array([(c.x, c.y) for c in cands])
            matched_cands: set[int] = set()
            if active:
                cost = np.full((len(active), len(cands)), 1e9)
                for a, tr in enumerate(active):
                    missed = i - tr.end
                    # La zone de recherche s'élargit avec les images manquées, mais moins que
                    # linéairement : sinon un faux positif isolé s'accroche trop facilement.
                    gate = (base_gate + self.cfg.link_speed_factor * tr.last_step()) * (1 + 0.5 * (missed - 1))
                    d = np.linalg.norm(pts - tr.predict(i), axis=1)
                    cost[a] = np.where(d <= gate, d, 1e9)
                rows, cols = linear_sum_assignment(cost)
                for a, c in zip(rows, cols):
                    if cost[a, c] < 1e9:
                        tr = active[a]
                        tr.samples.append(i)
                        tr.points.append((cands[c].x, cands[c].y))
                        tr.confs.append(cands[c].confidence)
                        matched_cands.add(c)
            for c, cand in enumerate(cands):
                if c not in matched_cands:
                    active.append(_Tracklet([i], [(cand.x, cand.y)], [cand.confidence]))
        return [t for t in done + active
                if len(t.samples) >= self.cfg.min_tracklet_len and self._median_speed(t) >= self.cfg.min_tracklet_speed]

    def _median_speed(self, t: _Tracklet) -> float:
        p = np.asarray(t.points)
        steps = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(t.samples), 1)
        return float(np.median(steps)) / self.diag if steps.size else 0.0

    # --- 3. sélection et interpolation -------------------------------------
    @staticmethod
    def select_tracklets(tracklets: list[_Tracklet], max_overlap: int = 0) -> list[_Tracklet]:
        """Ensemble de morceaux de poids maximal (somme des confiances), qui ne se recouvrent pas
        de plus de `max_overlap` images : quand un faux positif prolonge un morceau d'une image,
        le morceau suivant ne doit pas être écarté pour autant."""
        trs = sorted(tracklets, key=lambda t: t.end)
        ends = [t.end for t in trs]
        best = [0.0] * (len(trs) + 1)
        choice: list[bool] = [False] * len(trs)
        prev_idx = []
        for k, t in enumerate(trs):
            # morceaux finissant avant le début de t (à `max_overlap` images près)
            p = bisect.bisect_left(ends, t.start + max_overlap, 0, k)
            prev_idx.append(p)
            take = sum(t.confs) + best[p]
            if take > best[k]:
                best[k + 1], choice[k] = take, True
            else:
                best[k + 1] = best[k]
        selected = []
        k = len(trs)
        while k > 0:
            if choice[k - 1]:
                selected.append(trs[k - 1])
                k = prev_idx[k - 1]
            else:
                k -= 1
        return sorted(selected, key=lambda t: t.start)

    def track(self, candidates: list[list[BallCandidate]], frames: list[int], times: list[float],
              rate: float) -> pd.DataFrame:
        """Renvoie une ligne par échantillon où la balle est localisée :
        frame, t, x, y, confidence, source ("detection" ou "interpolation")."""
        cands = self.remove_static(candidates, rate)
        selected = self.select_tracklets(self.build_tracklets(cands), self.cfg.max_overlap)
        max_gap = max(int(round(self.cfg.max_interp_gap_s * rate)), 1)
        max_jump = self.cfg.max_interp_jump * self.diag
        rows: list[tuple] = []
        prev: tuple[int, tuple[float, float]] | None = None
        for tr in selected:
            for s, p, c in zip(tr.samples, tr.points, tr.confs):
                if prev is not None and s <= prev[0]:
                    continue  # partie qui chevauche le morceau précédent
                if prev is not None:
                    ps, pp = prev
                    gap = s - ps
                    if 1 < gap <= max_gap + 1 and np.hypot(p[0] - pp[0], p[1] - pp[1]) <= max_jump * gap:
                        for g in range(1, gap):
                            a = g / gap
                            rows.append((frames[ps + g], times[ps + g], pp[0] + a * (p[0] - pp[0]),
                                         pp[1] + a * (p[1] - pp[1]), 0.0, "interpolation"))
                rows.append((frames[s], times[s], p[0], p[1], c, "detection"))
                prev = (s, p)
        return pd.DataFrame(rows, columns=["frame", "t", "x", "y", "confidence", "source"])


def ball_stats(ball: pd.DataFrame, samples_analyzed: int) -> dict:
    n = max(samples_analyzed, 1)
    detected = int((ball["source"] == "detection").sum()) if not ball.empty else 0
    interpolated = int((ball["source"] == "interpolation").sum()) if not ball.empty else 0
    return {
        "localisee_pct": round(100 * (detected + interpolated) / n, 1),
        "detectee_pct": round(100 * detected / n, 1),
        "interpolee_pct": round(100 * interpolated / n, 1),
    }
