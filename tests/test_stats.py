import numpy as np
import pandas as pd
import pytest

from padel_vision.stats import heatmap, match_stats, player_stats, zone_of

FPS = 30.0


def test_distance_and_speed_constant_motion():
    t = np.arange(0, 4.0, 1 / FPS)
    df = pd.DataFrame({"t": t, "x": 1.0 + 2.0 * t, "y": 17.0})  # 2 m/s pendant 4 s = 8 m
    s = player_stats(df, FPS, len(t))
    assert s["distance_m"] == pytest.approx(8.0, abs=0.3)
    assert s["vitesse_moyenne_kmh"] == pytest.approx(7.2, abs=0.3)
    assert s["temps_par_zone_pct"]["fond"] == pytest.approx(100.0)
    assert s["vu_pourcentage"] == pytest.approx(100.0)


def test_gaps_and_tracking_jumps_are_not_counted():
    t = np.arange(0, 2.0, 1 / FPS)
    df = pd.DataFrame({"t": t, "x": 5.0, "y": 12.0})
    # Saut de 6 m sur une image (erreur de suivi) : ne doit pas ajouter de distance notable.
    df.loc[30:, "x"] = 11.0
    s = player_stats(df, FPS, len(t))
    assert s["distance_m"] < 1.0


def test_subsampled_track_gives_same_distance():
    t_full = np.arange(0, 4.0, 1 / FPS)
    full = pd.DataFrame({"t": t_full, "x": 1.0 + 2.0 * t_full, "y": 5.0})
    sub = full.iloc[::3]
    assert player_stats(sub, FPS, len(sub))["distance_m"] == pytest.approx(
        player_stats(full, FPS, len(full))["distance_m"], abs=0.3)


def test_zones():
    assert zone_of(np.array([10.0, 5.0, 4.0, 1.0, 19.0])).tolist() == ["filet", "transition", "transition", "fond", "fond"]


def test_heatmap_and_match_stats():
    t = np.arange(0, 2.0, 1 / FPS)
    tracks = pd.concat([
        pd.DataFrame({"frame": range(len(t)), "t": t, "slot": "A1", "x": 2.0, "y": 8.0}),
        pd.DataFrame({"frame": range(len(t)), "t": t, "slot": "B1", "x": 7.0, "y": 1.0 + t}),
    ])
    h = heatmap(tracks[tracks.slot == "A1"])
    assert h.shape == (40, 20) and h.max() == 1.0 and h[16, 4] == 1.0
    m = match_stats(tracks, FPS, 2.0, len(t))
    assert set(m["joueurs"]) == {"A1", "B1"}
    assert m["equipes"]["B"]["distance_m"] > m["equipes"]["A"]["distance_m"]
