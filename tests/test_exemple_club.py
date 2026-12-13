"""Tests de non-régression sur une vraie vidéo de club (18 s, caméra derrière la vitre du fond).

La vidéo n'est pas dans le dépôt (personnes identifiables) : on rejoue les détections de
personnes déjà calculées par YOLO (`tests/data/exemple_club_detections.json.gz`, boîtes seules)
avec la calibration du court (`courts/exemple_club.json`).

Les identités ont été vérifiées à l'œil sur la vidéo annotée :
- A1 = joueur du fond en rouge, A2 = joueur du fond en clair (il monte au filet à la fin) ;
- B1 = serveur proche, B2 = son partenaire (au filet, puis recule jusqu'à la caméra).
Difficulté principale : derrière la vitre du fond, des spectateurs se projettent à quelques
dizaines de cm des joueurs A ; ils ne doivent jamais prendre leur place.
"""

from pathlib import Path

import numpy as np
import pytest

from padel_vision.court import CourtCalibration
from padel_vision.pipeline import _Detections
from padel_vision.players import PlayerAssigner
from padel_vision.stats import match_stats

ROOT = Path(__file__).parent.parent
FPS = 32.64


@pytest.fixture(scope="module")
def tracks():
    import pandas as pd

    dets, _ = _Detections.load(ROOT / "tests" / "data" / "exemple_club_detections.json.gz")
    calib = CourtCalibration.load(ROOT / "courts" / "exemple_club.json")
    assigner = PlayerAssigner(calib)
    rows = []
    for idx, t, persons in zip(dets.frames, dets.times, dets.persons):
        for p in assigner.update(persons, t):
            fx, fy = p.detection.foot_point
            a, b = calib.image_to_court([(fx, fy), (fx, fy + 1)])
            rows.append({"frame": idx, "t": t, "slot": p.slot, "x": p.court_xy[0], "y": p.court_xy[1],
                         "precision_m": float(np.linalg.norm(b - a))})
    return pd.DataFrame(rows), len(dets.frames)


# Positions (m) aux images contrôlées visuellement : (x, y) attendus à 1 m près.
CHECKPOINTS = {
    30: {"A1": (2.6, 3.1), "A2": (7.2, 2.9), "B1": (5.0, 18.2), "B2": (6.3, 14.4)},
    214: {"A1": (2.6, 3.0), "A2": (7.3, 2.5), "B1": (3.3, 16.9), "B2": (6.1, 14.4)},
    398: {"A1": (5.0, 2.7), "A2": (7.1, 3.0), "B1": (3.0, 13.7), "B2": (5.9, 13.9)},
    550: {"A2": (7.1, 7.3)},  # A2 monté au filet
}


def test_identities_at_checked_frames(tracks):
    t, _ = tracks
    for frame, expected in CHECKPOINTS.items():
        rows = t[t.frame == frame].set_index("slot")
        for slot, (x, y) in expected.items():
            assert slot in rows.index, (frame, slot)
            assert np.hypot(rows.at[slot, "x"] - x, rows.at[slot, "y"] - y) < 1.0, (frame, slot)


def test_coverage(tracks):
    t, n = tracks
    counts = t.groupby("slot").size()
    assert counts["B1"] / n > 0.98 and counts["B2"] / n > 0.98  # équipe proche : toujours visible
    assert counts["A1"] / n > 0.85 and counts["A2"] / n > 0.80  # fond : petits, parfois masqués


def test_slots_stay_with_their_player(tracks):
    t, _ = tracks
    # Chaque joueur reste de son côté du filet et de son côté du terrain (pas d'échange de places).
    assert (t[t.slot.str.startswith("A")].y < 10).all() and (t[t.slot.str.startswith("B")].y > 10).all()
    a1, a2 = t[t.slot == "A1"], t[t.slot == "A2"]
    assert a1.x.median() < 4 and a2.x.median() > 6.5


def test_plausible_stats(tracks):
    t, n = tracks
    stats = match_stats(t, FPS, 17.95, n)["joueurs"]
    for slot, s in stats.items():
        assert 3 < s["distance_m"] < 30, slot  # 18 s de jeu
        assert s["vitesse_max_kmh"] < 25, slot  # un joueur de padel dépasse rarement ~20 km/h
    # Précision de position : quelques cm devant, ~25 cm au fond (caméra basse, fond écrasé).
    assert stats["B1"]["precision_position_m"] < 0.05 and stats["A1"]["precision_position_m"] > 0.15
