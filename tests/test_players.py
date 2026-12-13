import numpy as np

from padel_vision.players import SLOTS, PlayerAssigner
from synthetic import detections_at, player_positions, true_calibration

FPS = 30.0


def run(seconds: float, drop_fn=None, noise_px: float = 2.0):
    rng = np.random.default_rng(0)
    assigner = PlayerAssigner(true_calibration())
    errors = {s: [] for s in SLOTS}
    for i in range(int(seconds * FPS)):
        t = i / FPS
        drop = drop_fn(t) if drop_fn else None
        tracked = assigner.update(detections_at(t, rng, noise_px, drop=drop), t)
        truth = player_positions(t)
        for p in tracked:
            errors[p.slot].append(np.linalg.norm(np.array(p.court_xy) - np.array(truth[p.slot])))
    return assigner, errors


def test_slots_follow_the_right_players_and_ignore_spectators():
    assigner, errors = run(20.0)
    assert assigner.initialized
    for slot, errs in errors.items():
        assert len(errs) > 0.95 * 20 * FPS, slot
        # Si une place « sautait » vers un autre joueur ou un spectateur, l'erreur dépasserait plusieurs mètres.
        # (Au fond du terrain, 2 px de bruit de détection valent déjà quelques dizaines de cm.)
        assert max(errs) < 1.0, (slot, max(errs))
        assert np.median(errs) < 0.2, (slot, np.median(errs))


def test_recovers_after_player_hidden_for_one_second():
    # A1 est caché (derrière son partenaire) entre 5 et 6 s.
    _, errors = run(10.0, drop_fn=lambda t: {"A1"} if 5.0 <= t < 6.0 else None)
    assert max(errors["A1"]) < 1.0
    assert len(errors["A1"]) < len(errors["A2"])


def test_initial_numbering_left_right():
    assigner, _ = run(0.1)
    assert assigner.slots["A1"].position[0] < assigner.slots["A2"].position[0]
    assert assigner.slots["A1"].position[1] < 10 and assigner.slots["B1"].position[1] > 10
