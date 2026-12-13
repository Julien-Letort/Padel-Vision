"""Chaîne d'analyse complète : vidéo -> joueurs et balle suivis -> statistiques + vidéo annotée.

Deux passes sur la vidéo :
1. **Détection** (l'étape coûteuse) : personnes et candidats balle, image par image.
   Le résultat brut est enregistré dans `detections.json.gz` et peut être réutilisé
   pour relancer l'analyse sans refaire la détection (réglages, nouvelles statistiques).
2. **Rendu** de la vidéo annotée, une fois le suivi calculé sur toute la séquence
   (le suivi de la balle a besoin de « voir » avant et après chaque image).
"""

from __future__ import annotations

import gzip
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from .ball import BallCandidate, BallDetector, BallTracker, ball_stats, exclude_candidates_in_boxes
from .court import CourtCalibration
from .detection import Detection, PersonDetector
from .drawing import MiniCourt, draw_ball, draw_court_overlay, draw_players
from .players import PlayerAssigner, TrackedPlayer
from .stats import heatmap, match_stats
from .video import VideoInfo, VideoWriter, iter_frames, probe

CACHE_NAME = "detections.json.gz"


@dataclass
class AnalysisResult:
    output_dir: Path
    stats: dict
    tracks: pd.DataFrame
    ball: pd.DataFrame


@dataclass
class _Detections:
    frames: list[int]
    times: list[float]
    persons: list[list[Detection]]
    balls: list[list[BallCandidate]] | None

    def save(self, path: Path, params: dict) -> None:
        data = {
            "params": params,
            "frames": self.frames,
            "times": self.times,
            "persons": [[[round(v, 1) for v in d.bbox] + [round(d.confidence, 3), d.track_id] for d in ds]
                        for ds in self.persons],
            "balls": None if self.balls is None else
            [[[round(c.x, 1), round(c.y, 1), round(c.confidence, 3)] for c in cs] for cs in self.balls],
        }
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: Path) -> tuple["_Detections", dict]:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        persons = [[Detection(tuple(p[:4]), p[4], p[5] if len(p) > 5 else None) for p in ps] for ps in d["persons"]]
        balls = None if d["balls"] is None else [[BallCandidate(*c) for c in cs] for cs in d["balls"]]
        return cls(d["frames"], d["times"], persons, balls), d["params"]


def _detect(video_path, detector, ball_detector, start_s, end_s, step, info: VideoInfo, progress) -> _Detections:
    dets = _Detections([], [], [], [] if ball_detector else None)
    end_frame = int(end_s * info.fps) if end_s is not None else info.frame_count
    total = max((end_frame - int(start_s * info.fps)) // step, 1)
    for idx, t, frame in iter_frames(video_path, start_s, end_s, step):
        dets.frames.append(idx)
        dets.times.append(round(t, 4))
        # Arrondi identique à celui du cache : une relance depuis le cache donne exactement le même résultat.
        persons = detector.detect(frame) if detector is not None else []
        dets.persons.append([Detection(tuple(round(v, 1) for v in d.bbox), round(d.confidence, 3), d.track_id)
                             for d in persons])
        if ball_detector:
            dets.balls.append([BallCandidate(round(c.x, 1), round(c.y, 1), round(c.confidence, 3))
                               for c in ball_detector.detect(frame)])
        if progress:
            progress(len(dets.frames), total)
    return dets


def analyze_video(
    video_path: str | Path,
    calibration: CourtCalibration,
    detector: PersonDetector | None,
    output_dir: str | Path,
    ball_detector: BallDetector | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    step: int = 1,
    render_video: bool = True,
    reuse_detections: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> AnalysisResult:
    """Analyse une vidéo et écrit dans `output_dir` :

    - tracks.csv : position de chaque joueur (mètres) pour chaque image analysée
    - ball.csv : position de la balle (pixels) quand elle est localisée
    - stats.json : statistiques par joueur, par équipe et pour la balle
    - heatmap_<joueur>.png : cartes de chaleur
    - annotated.mp4 : vidéo annotée (si `render_video`)
    - detections.json.gz : détections brutes (réutilisables avec `reuse_detections=True`)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = probe(video_path)
    calib = calibration.scaled_to(info.width, info.height)
    params = {"video": str(video_path), "start_s": start_s, "end_s": end_s, "step": step}
    cache = out / CACHE_NAME

    # --- passe 1 : détection (ou relecture) ---------------------------------
    dets = None
    if reuse_detections and cache.exists():
        dets, cached_params = _Detections.load(cache)
        if cached_params != params:
            raise ValueError(f"{cache} correspond à d'autres réglages ({cached_params}) : "
                             "relancer sans réutilisation ou changer de dossier de sortie.")
        if ball_detector is not None and dets.balls is None:
            # Personnes déjà détectées : seule la balle est calculée, puis ajoutée au cache.
            only_balls = _detect(video_path, None, ball_detector, start_s, end_s, step, info, progress)
            if only_balls.frames != dets.frames:
                raise ValueError("Les images lues ne correspondent pas au cache : relancer sans réutilisation.")
            dets.balls = only_balls.balls
            dets.save(cache, params)
    if dets is None:
        if detector is None:
            raise ValueError("Aucun détecteur fourni et pas de détections à réutiliser.")
        dets = _detect(video_path, detector, ball_detector, start_s, end_s, step, info, progress)
        dets.save(cache, params)

    # --- suivi --------------------------------------------------------------
    assigner = PlayerAssigner(calib)
    players_per_sample: list[list[TrackedPlayer]] = []
    rows = []
    for idx, t, persons in zip(dets.frames, dets.times, dets.persons):
        players = assigner.update(persons, t)
        players_per_sample.append(players)
        for p in players:
            # Précision de la position : mètres couverts par un pixel vertical sous les pieds du joueur
            # (quelques cm près de la caméra, plusieurs dizaines de cm au fond).
            fx, fy = p.detection.foot_point
            a, b = calib.image_to_court([(fx, fy), (fx, fy + 1)])
            rows.append({"frame": idx, "t": t, "slot": p.slot, "x": round(p.court_xy[0], 3),
                         "y": round(p.court_xy[1], 3), "precision_m": round(float(np.linalg.norm(b - a)), 4)})
    tracks = pd.DataFrame(rows, columns=["frame", "t", "slot", "x", "y", "precision_m"])

    if dets.balls is not None:
        # Les candidats balle dans la silhouette d'un spectateur (personne détectée mais pas joueur)
        # sont écartés : un spectateur qui bouge crée de fausses balles.
        balls = []
        for persons, players, cands in zip(dets.persons, players_per_sample, dets.balls):
            player_boxes = [p.detection.bbox for p in players]
            others = [d.bbox for d in persons if d.bbox not in player_boxes]
            balls.append(exclude_candidates_in_boxes(cands, others, player_boxes))
        ball = BallTracker((info.width, info.height)).track(balls, dets.frames, dets.times, info.fps / step)
    else:
        ball = pd.DataFrame(columns=["frame", "t", "x", "y", "confidence", "source"])

    # --- sorties ------------------------------------------------------------
    n = len(dets.frames)
    duration = (dets.times[-1] - dets.times[0] + step / info.fps) if n else 0.0
    stats = match_stats(tracks, info.fps, duration, n)
    if dets.balls is not None:
        stats["balle"] = ball_stats(ball, n)
    stats["video"] = str(video_path)
    stats["court"] = calib.name
    tracks.to_csv(out / "tracks.csv", index=False)
    ball.round({"x": 1, "y": 1, "confidence": 3}).to_csv(out / "ball.csv", index=False)
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    mini = MiniCourt(height_px=max(min(info.height // 2, 480), 200))
    for slot, g in tracks.groupby("slot"):
        cv2.imwrite(str(out / f"heatmap_{slot}.png"), mini.heatmap_image(heatmap(g), f"Joueur {slot}"))

    # --- passe 2 : rendu ----------------------------------------------------
    if render_video:
        ball_by_frame = {int(r.frame): (r.x, r.y, r.source) for r in ball.itertuples()}
        players_by_frame = dict(zip(dets.frames, players_per_sample))
        trail: deque = deque(maxlen=max(int(0.3 * info.fps / step), 2))
        with VideoWriter(out / "annotated.mp4", info.fps / step, (info.width, info.height)) as writer:
            for idx, t, frame in iter_frames(video_path, start_s, end_s, step):
                players = players_by_frame.get(idx, [])
                draw_court_overlay(frame, calib)
                draw_players(frame, players)
                b = ball_by_frame.get(idx)
                trail.append(b[:2] if b else None)
                if dets.balls is not None:
                    draw_ball(frame, b, trail)
                mini.paste(frame, players)
                cv2.putText(frame, f"{t:7.2f}s", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                            cv2.LINE_AA)
                writer.write(frame)

    return AnalysisResult(out, stats, tracks, ball)
