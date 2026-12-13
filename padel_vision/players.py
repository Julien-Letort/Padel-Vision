"""Suivi des 4 joueurs dans le repère du terrain.

Plutôt que de se fier aux identifiants d'un tracker générique (qui changent dès
qu'un joueur est caché), on associe à chaque image les détections à 4 « places »
fixes (A1, A2, B1, B2) en minimisant la distance parcourue sur le terrain
(algorithme hongrois). Les spectateurs et les joueurs des courts voisins sont
écartés parce qu'ils se projettent hors du terrain.

Équipe A = joueurs du côté y < 10 au début de la vidéo, numérotés 1 (gauche) et
2 (droite). Limite actuelle : au changement de côté, les places sont conservées
tant que le suivi ne perd pas les joueurs ; une ré-identification par l'apparence
(couleur des tenues) viendra plus tard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .court import NET_Y, CourtCalibration
from .detection import Detection

SLOTS = ("A1", "A2", "B1", "B2")


@dataclass
class TrackedPlayer:
    slot: str
    detection: Detection
    court_xy: tuple[float, float]


@dataclass
class _SlotState:
    position: np.ndarray
    last_seen_t: float


class PlayerAssigner:
    def __init__(
        self,
        calibration: CourtCalibration,
        court_margin_m: float = 1.0,
        max_speed_mps: float = 8.0,
        base_gate_m: float = 1.0,
        max_gate_m: float = 6.0,
        net_cross_penalty_m: float = 3.0,
    ):
        self.calibration = calibration
        self.court_margin_m = court_margin_m
        self.max_speed_mps = max_speed_mps
        self.base_gate_m = base_gate_m
        self.max_gate_m = max_gate_m
        self.net_cross_penalty_m = net_cross_penalty_m
        self.slots: dict[str, _SlotState] = {}

    @property
    def initialized(self) -> bool:
        return len(self.slots) == len(SLOTS)

    def _candidates(self, detections: list[Detection]) -> tuple[list[Detection], np.ndarray]:
        if not detections:
            return [], np.zeros((0, 2))
        feet = np.array([d.foot_point for d in detections])
        court = self.calibration.image_to_court(feet)
        mask = CourtCalibration.is_on_court(court, self.court_margin_m)
        return [d for d, m in zip(detections, mask) if m], court[mask]

    def _try_initialize(self, dets: list[Detection], pos: np.ndarray, t: float) -> list[TrackedPlayer]:
        side_a = [i for i in range(len(dets)) if pos[i, 1] < NET_Y]
        side_b = [i for i in range(len(dets)) if pos[i, 1] >= NET_Y]
        if len(side_a) < 2 or len(side_b) < 2:
            return []
        out = []
        for team, idxs in (("A", side_a), ("B", side_b)):
            best = sorted(idxs, key=lambda i: -dets[i].confidence)[:2]
            best.sort(key=lambda i: pos[i, 0])  # 1 = gauche, 2 = droite
            for num, i in enumerate(best, start=1):
                slot = f"{team}{num}"
                self.slots[slot] = _SlotState(pos[i].copy(), t)
                out.append(TrackedPlayer(slot, dets[i], (float(pos[i, 0]), float(pos[i, 1]))))
        return out

    def update(self, detections: list[Detection], t: float) -> list[TrackedPlayer]:
        """Associe les détections d'une image aux 4 places. `t` : temps en secondes."""
        dets, pos = self._candidates(detections)
        if not self.initialized:
            return self._try_initialize(dets, pos, t)
        if not dets:
            return []

        slot_names = list(SLOTS)
        cost = np.full((len(slot_names), len(dets)), 1e6)
        for r, name in enumerate(slot_names):
            st = self.slots[name]
            dt = max(t - st.last_seen_t, 0.0)
            gate = min(self.base_gate_m + self.max_speed_mps * dt, self.max_gate_m)
            dist = np.linalg.norm(pos - st.position, axis=1)
            crossed = (pos[:, 1] < NET_Y) != (st.position[1] < NET_Y)
            c = dist + crossed * self.net_cross_penalty_m
            cost[r] = np.where(dist <= gate, c, 1e6)

        rows, cols = linear_sum_assignment(cost)
        out = []
        for r, c in zip(rows, cols):
            if cost[r, c] >= 1e6:
                continue
            name = slot_names[r]
            self.slots[name] = _SlotState(pos[c].copy(), t)
            out.append(TrackedPlayer(name, dets[c], (float(pos[c, 0]), float(pos[c, 1]))))
        return out
