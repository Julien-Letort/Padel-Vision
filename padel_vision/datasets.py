"""Préparation des données pour entraîner le détecteur de balle (format YOLO).

Le jeu de données produit a une seule classe (0 = balle) et la structure :

    dossier/
      data.yaml
      train/images, train/labels
      val/images,   val/labels

Sources prises en charge :
- exports Roboflow au format YOLO (« YOLOv8 » / « YOLOv11 ») : on ne garde que la
  classe balle, les autres (joueurs, raquettes...) sont retirées ;
- annotations par points (x, y de la balle image par image, comme PadelTracker100)
  associées à une vidéo : on extrait les images et on crée une petite boîte autour du point.

Les images sans balle sont conservées (étiquette vide) : elles apprennent au modèle
à ne pas voir de balle partout.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BALL_NAME_PATTERN = re.compile(r"ball|balle|pelota|bola|pallina", re.IGNORECASE)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "val"}


def _read_names(data_yaml: Path) -> list[str]:
    """Lit la liste `names` d'un data.yaml (liste ou dictionnaire), sans dépendre de PyYAML."""
    try:
        import yaml  # présent avec ultralytics

        names = yaml.safe_load(data_yaml.read_text())["names"]
        return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    except ImportError:
        m = re.search(r"^names:\s*\[(.*?)\]", data_yaml.read_text(), re.MULTILINE | re.DOTALL)
        if not m:
            raise ValueError(f"Impossible de lire les classes de {data_yaml} (installer pyyaml).")
        return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]


def ball_class_ids(names: list[str]) -> list[int]:
    return [i for i, n in enumerate(names) if BALL_NAME_PATTERN.search(str(n))]


def _label_line_to_box(parts: list[str]) -> tuple[float, float, float, float]:
    """Ligne YOLO -> (cx, cy, w, h) normalisés. Gère aussi les polygones (segmentation)."""
    vals = [float(v) for v in parts[1:]]
    if len(vals) == 4:
        return tuple(vals)  # type: ignore[return-value]
    xs, ys = vals[0::2], vals[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def import_yolo_dataset(src: str | Path, dst: str | Path, prefix: str, ball_names: list[str] | None = None) -> dict:
    """Copie un export YOLO (ex. Roboflow) dans `dst` en ne gardant que la classe balle."""
    src, dst = Path(src), Path(dst)
    yaml_path = next(iter(sorted(src.rglob("data.yaml"))), None)
    if yaml_path is None:
        raise FileNotFoundError(f"Pas de data.yaml dans {src}")
    names = _read_names(yaml_path)
    keep = [names.index(n) for n in ball_names] if ball_names else ball_class_ids(names)
    if not keep:
        raise ValueError(f"Aucune classe balle trouvée parmi {names} : préciser `ball_names`.")
    counts = {"images": 0, "balles": 0, "sans_balle": 0, "classes_gardees": [names[i] for i in keep]}
    root = yaml_path.parent
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in SPLIT_ALIASES):
        split = SPLIT_ALIASES[split_dir.name]
        img_dir, lbl_dir = split_dir / "images", split_dir / "labels"
        if not img_dir.is_dir():
            continue
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            lines = []
            lbl = lbl_dir / (img.stem + ".txt")
            if lbl.exists():
                for raw in lbl.read_text().splitlines():
                    parts = raw.split()
                    if len(parts) >= 5 and int(float(parts[0])) in keep:
                        cx, cy, w, h = _label_line_to_box(parts)
                        lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            name = f"{prefix}_{img.stem}"
            shutil.copy2(img, dst / split / "images" / (name + img.suffix.lower()))
            (dst / split / "labels" / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            counts["images"] += 1
            counts["balles"] += len(lines)
            counts["sans_balle"] += int(not lines)
    return counts


def import_point_annotations(
    video: str | Path,
    annotations: pd.DataFrame,
    dst: str | Path,
    prefix: str,
    frame_col: str = "frame",
    x_col: str = "x",
    y_col: str = "y",
    visible_col: str | None = None,
    normalized: bool = False,
    box_px: float = 16.0,
    every: int = 3,
    val_fraction: float = 0.15,
    negatives_every: int = 10,
    jpeg_quality: int = 92,
) -> dict:
    """Crée des images + étiquettes YOLO à partir d'une vidéo et de positions de balle par image.

    - `every` : une image annotée sur N (les images voisines sont presque identiques).
    - `negatives_every` : une image sans balle sur N est gardée comme exemple négatif.
    - La validation est la **fin** de la vidéo (et non des images tirées au hasard), pour
      ne pas évaluer le modèle sur des images quasi identiques à celles de l'entraînement.
    - Une balle « non visible » est une ligne où `visible_col` vaut 0, ou où x/y sont vides
      ou négatifs.
    """
    dst = Path(dst)
    df = annotations.copy()
    df[frame_col] = df[frame_col].astype(int)
    visible = df[[x_col, y_col]].notna().all(axis=1) & (df[x_col].fillna(-1) >= 0) & (df[y_col].fillna(-1) >= 0)
    if visible_col:
        visible &= df[visible_col].fillna(0).astype(float) > 0
    df["_visible"] = visible
    df = df.drop_duplicates(frame_col).set_index(frame_col).sort_index()

    frames = df.index.to_numpy()
    split_frame = frames[int(len(frames) * (1 - val_fraction))] if len(frames) else 0
    wanted: dict[int, bool] = {}
    n_neg = 0
    for i, f in enumerate(frames):
        if df.at[f, "_visible"]:
            if i % every == 0:
                wanted[int(f)] = True
        else:
            n_neg += 1
            if n_neg % negatives_every == 0:
                wanted[int(f)] = False

    for split in ("train", "val"):
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
    counts = {"images": 0, "balles": 0, "sans_balle": 0}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir {video}")
    try:
        idx = 0
        targets = sorted(wanted)
        ti = 0
        while ti < len(targets):
            ok, frame = cap.read()
            if not ok:
                break
            if idx == targets[ti]:
                h, w = frame.shape[:2]
                split = "val" if idx >= split_frame else "train"
                name = f"{prefix}_{idx:07d}"
                cv2.imwrite(str(dst / split / "images" / f"{name}.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                label = ""
                if wanted[idx]:
                    x, y = float(df.at[idx, x_col]), float(df.at[idx, y_col])
                    if normalized:
                        x, y = x * w, y * h
                    label = f"0 {x / w:.6f} {y / h:.6f} {box_px / w:.6f} {box_px / h:.6f}\n"
                    counts["balles"] += 1
                else:
                    counts["sans_balle"] += 1
                (dst / split / "labels" / f"{name}.txt").write_text(label)
                counts["images"] += 1
                ti += 1
            idx += 1
    finally:
        cap.release()
    return counts


def write_data_yaml(dst: str | Path) -> Path:
    dst = Path(dst).resolve()
    path = dst / "data.yaml"
    path.write_text(f"path: {dst}\ntrain: train/images\nval: val/images\nnames:\n  0: ball\n")
    return path


def summarize(dst: str | Path) -> pd.DataFrame:
    rows = []
    for split in ("train", "val"):
        labels = list((Path(dst) / split / "labels").glob("*.txt"))
        with_ball = sum(1 for p in labels if p.read_text().strip())
        rows.append({"split": split, "images": len(labels), "avec_balle": with_ball,
                     "sans_balle": len(labels) - with_ball})
    return pd.DataFrame(rows).set_index("split")


def evaluate_ball_detector(detector, dataset_dir: str | Path, split: str = "val", max_dist_px: float = 15.0,
                           thresholds=(0.1, 0.2, 0.3, 0.4, 0.5)) -> pd.DataFrame:
    """Précision / rappel du meilleur candidat de chaque image, selon le seuil de confiance.

    Une détection est juste si son centre est à moins de `max_dist_px` de la vraie balle.
    Plus parlant que le mAP des boîtes pour un objet de quelques pixels.
    """
    img_dir = Path(dataset_dir) / split / "images"
    records = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        lines = (img_dir.parent / "labels" / (img_path.stem + ".txt")).read_text().split("\n")
        truth = [(float(p[1]) * w, float(p[2]) * h) for p in (ln.split() for ln in lines) if len(p) >= 5]
        cands = sorted(detector.detect(img), key=lambda c: -c.confidence)
        best = cands[0] if cands else None
        dist = min((np.hypot(best.x - tx, best.y - ty) for tx, ty in truth), default=np.inf) if best else np.inf
        records.append({"has_ball": bool(truth), "conf": best.confidence if best else 0.0, "dist": dist})
    df = pd.DataFrame(records)
    rows = []
    for th in thresholds:
        pred = df["conf"] >= th
        tp = (pred & df["has_ball"] & (df["dist"] <= max_dist_px)).sum()
        rows.append({
            "seuil": th,
            "precision": round(tp / pred.sum(), 3) if pred.sum() else float("nan"),
            "rappel": round(tp / df["has_ball"].sum(), 3) if df["has_ball"].sum() else float("nan"),
            "fausses_alertes_sans_balle": int((pred & ~df["has_ball"]).sum()),
        })
    return pd.DataFrame(rows).set_index("seuil")


def export_pseudo_labels(video: str | Path, ball: pd.DataFrame, dst: str | Path, prefix: str, every: int = 3,
                         box_px: float = 10.0, negatives_every: int = 30, only_detected: bool = True) -> dict:
    """Pré-annotation : écrit images + étiquettes YOLO à partir d'une trajectoire de balle (ball.csv).

    Ces étiquettes sont **à vérifier** (par ex. en important le dossier dans Roboflow) avant de servir
    à l'entraînement : le détecteur sans apprentissage se trompe parfois. Les images sans balle
    localisée sont exportées comme exemples négatifs (une sur `negatives_every`).
    Structure produite : dst/images/*.jpg, dst/labels/*.txt (format YOLO, classe 0 = balle).
    """
    dst = Path(dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    b = ball[ball["source"] == "detection"] if only_detected else ball
    positions = {int(r.frame): (float(r.x), float(r.y)) for r in b.itertuples()}
    from .video import iter_frames

    counts = {"images": 0, "balles": 0, "sans_balle": 0}
    n_pos = n_neg = 0
    for idx, _, frame in iter_frames(video):
        h, w = frame.shape[:2]
        if idx in positions:
            n_pos += 1
            if (n_pos - 1) % every:
                continue
            x, y = positions[idx]
            label = f"0 {x / w:.6f} {y / h:.6f} {box_px / w:.6f} {box_px / h:.6f}\n"
            counts["balles"] += 1
        else:
            n_neg += 1
            if (n_neg - 1) % negatives_every:
                continue
            label = ""
            counts["sans_balle"] += 1
        name = f"{prefix}_{idx:07d}"
        cv2.imwrite(str(dst / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (dst / "labels" / f"{name}.txt").write_text(label)
        counts["images"] += 1
    return counts
