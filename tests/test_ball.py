import numpy as np

from padel_vision.ball import BallCandidate, BallTracker, _Tracklet, ball_stats
from synthetic import IMG_H, IMG_W, STATIC_FALSE_BALL_PX, FakeBallDetector, ball_px

FPS = 30.0


def run(seconds=10.0, step=1, **kw):
    det = FakeBallDetector(FPS, **kw)
    frames, times, cands = [], [], []
    for i in range(int(seconds * FPS)):
        c = det.detect(None)
        if i % step == 0:
            frames.append(i)
            times.append(i / FPS)
            cands.append(c)
    ball = BallTracker((IMG_W, IMG_H)).track(cands, frames, times, FPS / step)
    return ball, len(frames)


def errors_px(ball):
    return np.array([np.hypot(r.x - ball_px(r.t)[0], r.y - ball_px(r.t)[1]) for r in ball.itertuples()])


def test_follows_the_ball_despite_misses_and_false_positives():
    ball, n = run()
    assert len(ball) / n > 0.95  # 80 % de détections + interpolation des trous
    det = ball[ball.source == "detection"]
    assert np.mean(errors_px(det) < 8) > 0.98  # quasiment aucune position sur un faux positif
    assert np.mean(errors_px(ball) < 20) > 0.97  # interpolations comprises
    # Le faux positif fixe (projecteur) n'est jamais retenu.
    assert not ((abs(ball.x - STATIC_FALSE_BALL_PX[0]) < 5) & (abs(ball.y - STATIC_FALSE_BALL_PX[1]) < 5)).any()


def test_short_occlusion_is_interpolated_but_long_one_is_not():
    # Balle cachée 0,2 s en haut de sa courbe : comblée. (Si elle est cachée pendant un rebond ou
    # une frappe, l'interpolation linéaire coupe le « V » : limite connue, traitée à l'étape 3.)
    ball, _ = run(blackout=(3.4, 3.6))
    inside = ball[(ball.t >= 3.4) & (ball.t < 3.6)]
    assert len(inside) == 6 and (inside.source == "interpolation").sum() >= 5
    assert np.median(errors_px(inside)) < 25  # interpolation linéaire d'une trajectoire courbe

    ball, _ = run(blackout=(3.0, 4.0))  # cachée 1 s : on ne devine pas
    assert ball[(ball.t >= 3.3) & (ball.t < 3.7)].empty


def test_works_when_analyzing_one_frame_out_of_two():
    ball, n = run(step=2)
    assert len(ball) / n > 0.9
    assert np.mean(errors_px(ball[ball.source == "detection"]) < 8) > 0.97
    assert np.mean(errors_px(ball) < 20) > 0.95


def test_select_tracklets_prefers_best_non_overlapping_set():
    def tr(start, end, conf):
        s = list(range(start, end + 1))
        return _Tracklet(s, [(0.0, 0.0)] * len(s), [conf] * len(s))

    a, b, c = tr(0, 10, 0.5), tr(5, 20, 0.9), tr(12, 30, 0.5)
    chosen = BallTracker.select_tracklets([a, b, c])
    # a + c (5,5 + 9,5 = 15) bat b seul (14,4) ; a et c ne se recouvrent pas.
    assert chosen == [a, c]


def test_ball_stats():
    ball, n = run(seconds=4.0)
    s = ball_stats(ball, n)
    assert s["localisee_pct"] == round(s["detectee_pct"] + s["interpolee_pct"], 1) or \
        abs(s["localisee_pct"] - s["detectee_pct"] - s["interpolee_pct"]) < 0.2
    assert 70 < s["detectee_pct"] < 90


def test_no_candidates_at_all():
    ball = BallTracker((IMG_W, IMG_H)).track([[] for _ in range(10)], list(range(10)), [i / FPS for i in range(10)],
                                             FPS)
    assert ball.empty
    assert ball_stats(ball, 10)["localisee_pct"] == 0.0


def test_single_static_candidate_is_dropped():
    cands = [[BallCandidate(50.0, 50.0, 0.9)] for _ in range(60)]
    ball = BallTracker((IMG_W, IMG_H)).track(cands, list(range(60)), [i / FPS for i in range(60)], FPS)
    assert ball.empty


def test_motion_detector_finds_the_synthetic_ball(tmp_path):
    from padel_vision.ball import MotionBallDetector
    from padel_vision.video import iter_frames
    from synthetic import write_synthetic_video

    video = tmp_path / "v.mp4"
    write_synthetic_video(str(video), seconds=3.0, fps=FPS)
    det = MotionBallDetector()
    hits = total = 0
    for idx, t, frame in iter_frames(video):
        cands = det.detect(frame)
        if idx < 2:
            assert cands == []  # pas encore deux images précédentes
            continue
        total += 1
        bx, by = ball_px(idx / FPS)
        hits += any(np.hypot(c.x - bx, c.y - by) < 6 for c in cands)
    # La différence sur trois images rate la balle quand elle bouge peu ou passe devant un joueur :
    # ~70 % de détections ici, le suivi comble le reste.
    assert hits / total > 0.65


def test_exclude_candidates_in_spectator_boxes():
    from padel_vision.ball import exclude_candidates_in_boxes

    cands = [BallCandidate(10, 10, 0.5), BallCandidate(105, 105, 0.5), BallCandidate(300, 300, 0.5)]
    spectators = [(0, 0, 50, 50), (100, 100, 150, 150)]
    players = [(90, 90, 120, 120)]  # chevauche un spectateur : la balle près du joueur est gardée
    kept = exclude_candidates_in_boxes(cands, spectators, players)
    assert [(c.x, c.y) for c in kept] == [(105, 105), (300, 300)]


def test_slow_tracklets_are_ignored():
    # Une tache qui avance de 1 px par image (spectateur qui remue) n'est pas une balle.
    cands = [[BallCandidate(100.0 + i, 100.0, 0.9)] for i in range(40)]
    ball = BallTracker((IMG_W, IMG_H)).track(cands, list(range(40)), [i / FPS for i in range(40)], FPS)
    assert ball.empty
