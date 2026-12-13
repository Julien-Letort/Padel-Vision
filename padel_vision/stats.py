"""Statistiques de déplacement des joueurs à partir de leurs positions sur le terrain."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .court import COURT_LENGTH, COURT_WIDTH, NET_Y, SERVICE_LINE_FROM_NET

# Zones de jeu, définies par la distance au filet.
NET_ZONE_MAX_M = 3.5  # zone de volée
ZONES = ("filet", "transition", "fond")

MAX_GAP_S = 1.0  # au-delà, on ne compte pas la distance (joueur perdu de vue)
MAX_PLAUSIBLE_SPEED_MPS = 10.0  # au-delà, saut de suivi : ignoré
JUMP_TOLERANCE_M = 1.0  # marge pour le bruit de détection avant de conclure à un saut de suivi
SMOOTHING_S = 0.8  # compromis bruit / réactivité, à réajuster sur de vraies vidéos


def zone_of(y: np.ndarray) -> np.ndarray:
    d = np.abs(np.asarray(y) - NET_Y)
    return np.where(d <= NET_ZONE_MAX_M, "filet", np.where(d <= SERVICE_LINE_FROM_NET, "transition", "fond"))


def segment_ids(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Découpe une trajectoire en segments continus.

    Nouveau segment après un trou (joueur non vu pendant plus de MAX_GAP_S) ou un saut
    de position impossible (erreur de suivi). Aucune distance n'est comptée entre segments.
    """
    dts = np.diff(t)
    raw_step = np.hypot(np.diff(x), np.diff(y))
    jump = raw_step > MAX_PLAUSIBLE_SPEED_MPS * dts + JUMP_TOLERANCE_M
    return np.concatenate([[0], np.cumsum((dts > MAX_GAP_S) | jump)])


def smooth_track(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Lisse x, y d'un joueur pour réduire le bruit de détection ; ajoute x_s, y_s et segment."""
    df = df.sort_values("t").copy()
    t = df["t"].to_numpy()
    dts = np.diff(t)
    # Cadence réelle des échantillons (peut être < fps si on n'analyse qu'une image sur N).
    rate = 1.0 / float(np.median(dts)) if dts.size and np.median(dts) > 0 else fps
    window = max(int(round(SMOOTHING_S * rate)) | 1, 3)  # impair
    # Savitzky-Golay : réduit le bruit sans raccourcir les déplacements (contrairement à une
    # moyenne glissante, qui « rogne » les trajectoires en début et fin de segment).
    # Lissage par segment continu, pour ne pas mélanger les positions de part et d'autre d'un trou.
    segment = segment_ids(t, df["x"].to_numpy(float), df["y"].to_numpy(float))
    df["segment"] = segment
    for col in ("x", "y"):
        values = df[col].to_numpy(dtype=float)
        smoothed = values.copy()
        for seg in np.unique(segment):
            idx = np.flatnonzero(segment == seg)
            if idx.size >= window:
                smoothed[idx] = savgol_filter(values[idx], window, polyorder=2, mode="interp")
        df[col + "_s"] = smoothed
    return df


def player_stats(df: pd.DataFrame, fps: float, frames_analyzed: int) -> dict:
    """Statistiques pour un joueur. `df` : colonnes t, x, y (une ligne par image où il est vu).

    `frames_analyzed` : nombre d'images analysées, pour le pourcentage de présence.
    """
    if df.empty:
        return {"vu_pourcentage": 0.0}
    df = smooth_track(df, fps)
    t = df["t"].to_numpy()
    xy = df[["x_s", "y_s"]].to_numpy()
    dt = np.diff(t)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt > 0, step / dt, 0.0)
    same_segment = np.diff(df["segment"].to_numpy()) == 0
    valid = same_segment & (dt > 0) & (speed <= MAX_PLAUSIBLE_SPEED_MPS)
    distance = float(step[valid].sum())
    moving_speeds = speed[valid]

    # Temps passé par zone, pondéré par la durée de chaque échantillon.
    weights = np.append(np.where(valid, dt, 0.0), 0.0)
    zones = zone_of(xy[:, 1])
    tracked_time = weights.sum()
    zone_pct = {
        z: float(100 * weights[zones == z].sum() / tracked_time) if tracked_time > 0 else 0.0 for z in ZONES
    }

    return {
        "distance_m": round(distance, 1),
        "vitesse_moyenne_kmh": round(float(moving_speeds.mean() * 3.6), 1) if moving_speeds.size else 0.0,
        # 98e centile plutôt que le maximum brut, trop sensible aux erreurs de détection.
        "vitesse_max_kmh": round(float(np.percentile(moving_speeds, 98) * 3.6), 1) if moving_speeds.size else 0.0,
        "temps_par_zone_pct": {k: round(v, 1) for k, v in zone_pct.items()},
        "position_moyenne_m": [round(float(xy[:, 0].mean()), 2), round(float(xy[:, 1].mean()), 2)],
        "vu_pourcentage": round(float(100 * min(len(df) / max(frames_analyzed, 1), 1.0)), 1),
    }


def heatmap(df: pd.DataFrame, cell_m: float = 0.5) -> np.ndarray:
    """Histogramme 2D des positions (lignes = y, colonnes = x), normalisé à 1."""
    bins_x = int(round(COURT_WIDTH / cell_m))
    bins_y = int(round(COURT_LENGTH / cell_m))
    if df.empty:
        return np.zeros((bins_y, bins_x))
    h, _, _ = np.histogram2d(
        df["y"].clip(0, COURT_LENGTH - 1e-6),
        df["x"].clip(0, COURT_WIDTH - 1e-6),
        bins=[bins_y, bins_x],
        range=[[0, COURT_LENGTH], [0, COURT_WIDTH]],
    )
    return h / h.max() if h.max() > 0 else h


def match_stats(tracks: pd.DataFrame, fps: float, duration_s: float, frames_analyzed: int) -> dict:
    """`tracks` : colonnes frame, t, slot, x, y."""
    players = {}
    for slot, g in tracks.groupby("slot"):
        players[slot] = player_stats(g, fps, frames_analyzed)
    teams = {}
    for team in ("A", "B"):
        members = [s for s in players if s.startswith(team)]
        teams[team] = {
            "distance_m": round(sum(players[s].get("distance_m", 0.0) for s in members), 1),
        }
    return {"duree_s": round(duration_s, 1), "fps": fps, "joueurs": players, "equipes": teams}
