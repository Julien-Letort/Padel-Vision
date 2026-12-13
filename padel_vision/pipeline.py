"""Chaîne d'analyse complète : vidéo -> joueurs suivis -> statistiques + vidéo annotée."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import pandas as pd

from .court import CourtCalibration
from .detection import PersonDetector
from .drawing import MiniCourt, draw_court_overlay, draw_players
from .players import PlayerAssigner
from .stats import heatmap, match_stats
from .video import VideoWriter, iter_frames, probe


@dataclass
class AnalysisResult:
    output_dir: Path
    stats: dict
    tracks: pd.DataFrame


def analyze_video(
    video_path: str | Path,
    calibration: CourtCalibration,
    detector: PersonDetector,
    output_dir: str | Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    step: int = 1,
    render_video: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> AnalysisResult:
    """Analyse une vidéo et écrit dans `output_dir` :

    - tracks.csv : position de chaque joueur (mètres) pour chaque image analysée
    - stats.json : statistiques par joueur et par équipe
    - heatmap_<joueur>.png : cartes de chaleur
    - annotated.mp4 : vidéo annotée (si `render_video`)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = probe(video_path)
    calib = calibration.scaled_to(info.width, info.height)
    assigner = PlayerAssigner(calib)
    mini = MiniCourt(height_px=max(min(info.height // 2, 480), 200))

    writer = VideoWriter(out / "annotated.mp4", info.fps / step, (info.width, info.height)) if render_video else None
    rows: list[dict] = []
    first_t = last_t = None
    analyzed = 0
    end_frame = int(end_s * info.fps) if end_s is not None else info.frame_count
    total = max((end_frame - int(start_s * info.fps)) // step, 1)
    try:
        for idx, t, frame in iter_frames(video_path, start_s, end_s, step):
            first_t = t if first_t is None else first_t
            last_t = t
            analyzed += 1
            players = assigner.update(detector.detect(frame), t)
            for p in players:
                rows.append({"frame": idx, "t": round(t, 4), "slot": p.slot,
                             "x": round(p.court_xy[0], 3), "y": round(p.court_xy[1], 3)})
            if writer:
                draw_court_overlay(frame, calib)
                draw_players(frame, players)
                mini.paste(frame, players)
                cv2.putText(frame, f"{t:7.2f}s", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                            cv2.LINE_AA)
                writer.write(frame)
            if progress:
                progress(analyzed, total)
    finally:
        if writer:
            writer.close()

    tracks = pd.DataFrame(rows, columns=["frame", "t", "slot", "x", "y"])
    tracks.to_csv(out / "tracks.csv", index=False)
    duration = (last_t - first_t + step / info.fps) if first_t is not None else 0.0
    stats = match_stats(tracks, info.fps, duration, analyzed)
    stats["video"] = str(video_path)
    stats["court"] = calib.name
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    for slot, g in tracks.groupby("slot"):
        cv2.imwrite(str(out / f"heatmap_{slot}.png"), mini.heatmap_image(heatmap(g), f"Joueur {slot}"))
    return AnalysisResult(out, stats, tracks)
