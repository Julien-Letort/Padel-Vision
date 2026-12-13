import cv2
import numpy as np
import pandas as pd

from padel_vision.ball import BallCandidate
from padel_vision.datasets import (evaluate_ball_detector, import_point_annotations, import_yolo_dataset, summarize,
                                   write_data_yaml)


def make_roboflow_export(root, names=("ball", "player", "racket")):
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text("names: [" + ", ".join(f"'{n}'" for n in names) + "]\nnc: 3\n")
    labels = {
        "img1": "0 0.5 0.5 0.01 0.01\n1 0.2 0.3 0.1 0.3\n",  # balle + joueur
        "img2": "1 0.2 0.3 0.1 0.3\n",  # pas de balle -> exemple négatif
        "img3": "0 0.40 0.40 0.42 0.40 0.42 0.42 0.40 0.42\n",  # balle en polygone
    }
    for split, imgs in (("train", ["img1", "img2"]), ("valid", ["img3"])):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for name in imgs:
            cv2.imwrite(str(root / split / "images" / f"{name}.jpg"), np.zeros((100, 100, 3), np.uint8))
            (root / split / "labels" / f"{name}.txt").write_text(labels[name])


def test_import_yolo_dataset_keeps_only_ball(tmp_path):
    make_roboflow_export(tmp_path / "rf")
    dst = tmp_path / "ds"
    counts = import_yolo_dataset(tmp_path / "rf", dst, prefix="rf1")
    assert counts == {"images": 3, "balles": 2, "sans_balle": 1, "classes_gardees": ["ball"]}
    assert (dst / "train" / "labels" / "rf1_img1.txt").read_text() == "0 0.500000 0.500000 0.010000 0.010000\n"
    assert (dst / "train" / "labels" / "rf1_img2.txt").read_text() == ""
    poly = (dst / "val" / "labels" / "rf1_img3.txt").read_text().split()
    assert poly[0] == "0" and np.allclose([float(v) for v in poly[1:]], [0.41, 0.41, 0.02, 0.02])
    yaml_path = write_data_yaml(dst)
    assert "names:\n  0: ball" in yaml_path.read_text()
    assert summarize(dst).loc["train", "avec_balle"] == 1


def test_import_point_annotations(tmp_path):
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(100):
        w.write(np.zeros((240, 320, 3), np.uint8))
    w.release()
    ann = pd.DataFrame({"Frame": range(100), "X": [100.0] * 100, "Y": [50.0] * 100,
                        "Visibility": [1] * 80 + [0] * 20})
    counts = import_point_annotations(video, ann, tmp_path / "ds", prefix="pt", frame_col="Frame", x_col="X",
                                      y_col="Y", visible_col="Visibility", every=4, negatives_every=5,
                                      val_fraction=0.3, box_px=16)
    assert counts == {"images": 24, "balles": 20, "sans_balle": 4}
    label = (tmp_path / "ds" / "train" / "labels" / "pt_0000000.txt").read_text().split()
    assert np.allclose([float(v) for v in label[1:]], [100 / 320, 50 / 240, 16 / 320, 16 / 240])
    # Validation = fin de la vidéo (images >= 70).
    val_frames = sorted(int(p.stem.split("_")[1]) for p in (tmp_path / "ds" / "val" / "labels").glob("*.txt"))
    assert val_frames and min(val_frames) >= 70


def test_evaluate_ball_detector(tmp_path):
    make_roboflow_export(tmp_path / "rf")
    dst = tmp_path / "ds"
    import_yolo_dataset(tmp_path / "rf", dst, prefix="rf")

    class Perfect:  # trouve la balle de img1 ; voit une fausse balle sur img2 (sans balle)
        def __init__(self):
            self.calls = 0

        def detect(self, img):
            self.calls += 1
            return [BallCandidate(50.0, 50.0, 0.8)] if self.calls == 1 else [BallCandidate(10.0, 10.0, 0.15)]

    res = evaluate_ball_detector(Perfect(), dst, split="train", thresholds=(0.1, 0.5))
    assert res.loc[0.1, "rappel"] == 1.0 and res.loc[0.1, "precision"] == 0.5
    assert res.loc[0.1, "fausses_alertes_sans_balle"] == 1
    assert res.loc[0.5, "precision"] == 1.0 and res.loc[0.5, "fausses_alertes_sans_balle"] == 0


def test_export_pseudo_labels(tmp_path):
    from padel_vision.datasets import export_pseudo_labels

    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(60):
        w.write(np.zeros((240, 320, 3), np.uint8))
    w.release()
    ball = pd.DataFrame({"frame": range(0, 30), "t": 0.0, "x": 160.0, "y": 120.0, "confidence": 0.5,
                         "source": ["detection"] * 29 + ["interpolation"]})
    counts = export_pseudo_labels(video, ball, tmp_path / "pl", prefix="v", every=3, negatives_every=10)
    # 29 détections -> 10 exportées ; 31 images sans balle détectée -> 4 négatives
    assert counts == {"images": 14, "balles": 10, "sans_balle": 4}
    lbl = (tmp_path / "pl" / "labels" / "v_0000000.txt").read_text().split()
    assert np.allclose([float(v) for v in lbl[1:3]], [0.5, 0.5])
