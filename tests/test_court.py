import numpy as np
import pytest

from padel_vision.court import KEYPOINTS, CourtCalibration
from synthetic import IMG_H, IMG_W, all_keypoints_px, true_calibration


def test_roundtrip_pixels_meters():
    calib = true_calibration()
    pts = np.array([[1.0, 2.0], [5.0, 10.0], [9.5, 19.0]])
    back = calib.image_to_court(calib.court_to_image(pts))
    assert np.allclose(back, pts, atol=1e-6)


def test_calibration_from_many_points_with_click_noise():
    rng = np.random.default_rng(1)
    noisy = {n: (x + rng.normal(0, 1.5), y + rng.normal(0, 1.5)) for n, (x, y) in all_keypoints_px().items()}
    calib = CourtCalibration(noisy)
    assert calib.reprojection_error() < 0.15  # < 15 cm avec ~1,5 px d'imprécision de clic
    net_center = calib.image_to_court(true_calibration().court_to_image([(5.0, 10.0)]))[0]
    assert np.allclose(net_center, (5.0, 10.0), atol=0.1)


def test_requires_four_known_points():
    with pytest.raises(ValueError):
        CourtCalibration({"corner_a_left": (0, 0), "corner_a_right": (1, 0), "net_left": (0, 1)})
    with pytest.raises(ValueError):
        CourtCalibration({"inconnu": (0, 0), "corner_a_left": (0, 0), "corner_a_right": (1, 0), "net_left": (0, 1)})


def test_on_court_mask():
    mask = CourtCalibration.is_on_court(np.array([[5, 10], [-0.5, 3], [11, 3], [5, 21.5]]), margin=1.0)
    assert mask.tolist() == [True, True, True, False]


def test_save_load_and_rescale(tmp_path):
    calib = true_calibration()
    path = tmp_path / "court.json"
    calib.save(path)
    loaded = CourtCalibration.load(path)
    assert loaded.image_points == calib.image_points
    half = loaded.scaled_to(IMG_W // 2, IMG_H // 2)
    p_full = calib.court_to_image([(3.0, 4.0)])[0]
    p_half = half.court_to_image([(3.0, 4.0)])[0]
    assert np.allclose(p_half, p_full / 2, atol=1e-6)


def test_keypoints_inside_court():
    assert all(CourtCalibration.is_on_court(np.array([xy]))[0] for xy in KEYPOINTS.values())
