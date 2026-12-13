"""Ligne de commande : `padel-vision <commande> ...` (ou `python -m padel_vision ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from .court import KEYPOINTS, CourtCalibration
from .drawing import draw_court_overlay
from .video import probe, read_frame


def cmd_frame(args: argparse.Namespace) -> None:
    frame = read_frame(args.video, args.at)
    cv2.imwrite(args.out, frame)
    print(f"Image enregistrée : {args.out} ({frame.shape[1]}x{frame.shape[0]} px)")


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Calibration interactive : cliquer les points du terrain dans l'ordre proposé.

    Clic gauche : placer le point. Touche « s » ou clic droit : passer ce point (non visible).
    Touche « u » : annuler le dernier point. Entrée : terminer (4 points minimum).
    Nécessite un écran (ne fonctionne pas dans Colab : utiliser `frame` + un fichier JSON).
    """
    frame = read_frame(args.video, args.at)
    names = list(KEYPOINTS)
    points: dict[str, tuple[float, float]] = {}
    history: list[str | None] = []  # None = point passé
    state = {"click": None}

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["click"] = "skip"

    win = "Padel Vision - calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        i = len(history)
        view = frame.copy()
        for n, (px, py) in points.items():
            cv2.circle(view, (int(px), int(py)), 6, (0, 255, 255), -1)
            cv2.putText(view, n, (int(px) + 8, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if len(points) >= 4:
            try:
                draw_court_overlay(view, CourtCalibration(dict(points)))
            except ValueError:
                pass
        prompt = f"Cliquer : {names[i]}  (s/clic droit = passer, u = annuler)" if i < len(names) else \
            "Tous les points proposes. Entree = terminer"
        cv2.putText(view, prompt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(view, prompt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        click, state["click"] = state["click"], None
        if key in (13, 10):
            if len(points) >= 4:
                break
            print("Il faut au moins 4 points.")
        elif key == ord("u") and history:
            last = history.pop()
            if last:
                points.pop(last, None)
        elif i < len(names) and (key == ord("s") or click == "skip"):
            history.append(None)
        elif i < len(names) and isinstance(click, tuple):
            points[names[i]] = (float(click[0]), float(click[1]))
            history.append(names[i])
        elif key == 27:
            sys.exit("Calibration annulée.")
    cv2.destroyAllWindows()
    info = probe(args.video)
    calib = CourtCalibration(points, name=args.name or Path(args.out).stem, image_size=(info.width, info.height))
    calib.save(args.out)
    print(f"Calibration enregistrée : {args.out} (erreur moyenne {calib.reprojection_error():.2f} m)")


def cmd_check(args: argparse.Namespace) -> None:
    calib = CourtCalibration.load(args.calibration)
    frame = read_frame(args.video, args.at)
    calib = calib.scaled_to(frame.shape[1], frame.shape[0])
    draw_court_overlay(frame, calib, with_keypoints=True)
    cv2.imwrite(args.out, frame)
    print(f"Contrôle enregistré : {args.out} — les lignes blanches doivent coïncider avec celles du terrain.")
    print(f"Erreur moyenne sur les points cliqués : {calib.reprojection_error():.2f} m")


def cmd_analyze(args: argparse.Namespace) -> None:
    from .detection import YoloPersonDetector
    from .pipeline import analyze_video

    calib = CourtCalibration.load(args.court)
    detector = YoloPersonDetector(args.model, confidence=args.conf, device=args.device, imgsz=args.imgsz)
    ball_detector = None
    if args.ball_model == "motion":
        from .ball import MotionBallDetector

        ball_detector = MotionBallDetector(ignore_regions=[tuple(r) for r in args.ignore_region or []])
    elif args.ball_model:
        from .ball import YoloBallDetector

        ball_detector = YoloBallDetector(args.ball_model, device=args.device, imgsz=args.imgsz)

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"\r  {done}/{total} images ({100 * done / total:.0f} %)", end="", flush=True)

    result = analyze_video(args.video, calib, detector, args.out, ball_detector=ball_detector, start_s=args.start,
                           end_s=args.end, step=args.step, render_video=not args.no_video,
                           reuse_detections=args.reuse_detections, progress=progress)
    print()
    print(json.dumps(result.stats["joueurs"], indent=2, ensure_ascii=False))
    if "balle" in result.stats:
        print("Balle :", json.dumps(result.stats["balle"], ensure_ascii=False))
    print(f"Résultats dans : {result.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="padel-vision", description="Analyse vidéo de matchs de padel.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("frame", help="Extraire une image de la vidéo (pour relever les coordonnées des points).")
    s.add_argument("video")
    s.add_argument("--at", type=float, default=0.0, help="Instant en secondes.")
    s.add_argument("--out", default="frame.png")
    s.set_defaults(func=cmd_frame)

    s = sub.add_parser("calibrate", help="Calibrer un court en cliquant ses points (nécessite un écran).")
    s.add_argument("video")
    s.add_argument("--out", required=True, help="Fichier JSON de calibration, ex. courts/club_court1.json")
    s.add_argument("--name", help="Nom du court.")
    s.add_argument("--at", type=float, default=0.0)
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("check-calibration", help="Dessiner le terrain calibré sur une image pour vérification.")
    s.add_argument("video")
    s.add_argument("calibration")
    s.add_argument("--at", type=float, default=0.0)
    s.add_argument("--out", default="calibration_check.png")
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("analyze", help="Analyser un match.")
    s.add_argument("video")
    s.add_argument("--court", required=True, help="Fichier JSON de calibration du court.")
    s.add_argument("--out", default="output")
    s.add_argument("--model", default="yolo11m.pt", help="Modèle YOLO de détection des personnes.")
    s.add_argument("--conf", type=float, default=0.3)
    s.add_argument("--imgsz", type=int, default=1280)
    s.add_argument("--device", default=None, help="ex. 0 pour le GPU, cpu pour le processeur.")
    s.add_argument("--start", type=float, default=0.0, help="Début de l'analyse (s).")
    s.add_argument("--end", type=float, default=None, help="Fin de l'analyse (s).")
    s.add_argument("--step", type=int, default=1, help="N'analyser qu'une image sur N.")
    s.add_argument("--no-video", action="store_true", help="Ne pas produire la vidéo annotée.")
    s.add_argument("--ball-model", help="Modèle YOLO entraîné sur la balle (.pt), ou « motion » pour le détecteur "
                   "sans apprentissage (mouvement + couleur). Sans cette option, pas de suivi de balle.")
    s.add_argument("--ignore-region", type=int, nargs=4, action="append", metavar=("X1", "Y1", "X2", "Y2"),
                   help="Zone à ignorer pour la balle (score incrusté, logo...). Répétable.")
    s.add_argument("--reuse-detections", action="store_true",
                   help="Réutiliser les détections déjà calculées dans le dossier de sortie.")
    s.set_defaults(func=cmd_analyze)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
