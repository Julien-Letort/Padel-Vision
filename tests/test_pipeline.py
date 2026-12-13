import json

import cv2

from padel_vision.pipeline import analyze_video
from padel_vision.video import probe
from synthetic import FakeDetector, true_calibration, write_synthetic_video

FPS = 30.0


def test_end_to_end_on_synthetic_video(tmp_path):
    video = tmp_path / "match.mp4"
    write_synthetic_video(str(video), seconds=4.0, fps=FPS)
    out = tmp_path / "out"
    result = analyze_video(video, true_calibration(), FakeDetector(FPS), out)

    assert set(result.stats["joueurs"]) == {"A1", "A2", "B1", "B2"}
    for s in result.stats["joueurs"].values():
        assert s["vu_pourcentage"] > 95
        assert 0 < s["distance_m"] < 4.0 * 8  # plausible pour 4 s
    assert json.loads((out / "stats.json").read_text())["court"] == "synthetic"
    assert (out / "tracks.csv").exists()
    for slot in ("A1", "A2", "B1", "B2"):
        assert cv2.imread(str(out / f"heatmap_{slot}.png")) is not None
    info = probe(out / "annotated.mp4")
    assert info.frame_count == 120 and (info.width, info.height) == (1280, 720)


def test_step_and_time_window(tmp_path):
    video = tmp_path / "match.mp4"
    write_synthetic_video(str(video), seconds=4.0, fps=FPS)

    class EveryThird(FakeDetector):
        def detect(self, frame):
            dets = super().detect(frame)
            self.frame += 2  # le détecteur ne voit qu'une image sur 3
            return dets

    det = EveryThird(FPS)
    det.frame = 30  # démarre à t = 1 s
    result = analyze_video(video, true_calibration(), det, tmp_path / "o", start_s=1.0, end_s=3.0, step=3,
                           render_video=False)
    assert result.tracks["t"].min() >= 1.0 and result.tracks["t"].max() <= 3.0
    # 21 échantillons (1,0 s à 3,0 s) couvrant chacun 0,1 s.
    assert result.stats["duree_s"] == 2.1
    assert not (tmp_path / "o" / "annotated.mp4").exists()


def test_ball_tracking_and_detection_cache(tmp_path):
    from synthetic import FakeBallDetector

    video = tmp_path / "match.mp4"
    write_synthetic_video(str(video), seconds=4.0, fps=FPS)
    out = tmp_path / "out"
    r1 = analyze_video(video, true_calibration(), FakeDetector(FPS), out, ball_detector=FakeBallDetector(FPS))
    assert r1.stats["balle"]["localisee_pct"] > 90
    assert (out / "ball.csv").exists() and (out / "detections.json.gz").exists()

    # Relance sans détecteur : les détections sont relues depuis le cache, résultat identique.
    r2 = analyze_video(video, true_calibration(), None, out, ball_detector=None, reuse_detections=True,
                       render_video=False)
    assert r2.stats["joueurs"] == r1.stats["joueurs"]
    assert r2.stats["balle"] == r1.stats["balle"]


def test_cache_with_other_settings_is_refused(tmp_path):
    import pytest

    video = tmp_path / "match.mp4"
    write_synthetic_video(str(video), seconds=2.0, fps=FPS)
    analyze_video(video, true_calibration(), FakeDetector(FPS), tmp_path / "o", render_video=False)
    with pytest.raises(ValueError):
        analyze_video(video, true_calibration(), None, tmp_path / "o", step=2, reuse_detections=True)


def test_ball_added_to_existing_cache_without_redetecting_players(tmp_path):
    from synthetic import FakeBallDetector

    video = tmp_path / "match.mp4"
    write_synthetic_video(str(video), seconds=2.0, fps=FPS)
    out = tmp_path / "o"
    r1 = analyze_video(video, true_calibration(), FakeDetector(FPS), out, render_video=False)
    assert "balle" not in r1.stats
    r2 = analyze_video(video, true_calibration(), None, out, ball_detector=FakeBallDetector(FPS),
                       reuse_detections=True, render_video=False)
    assert r2.stats["joueurs"] == r1.stats["joueurs"] and r2.stats["balle"]["localisee_pct"] > 80
