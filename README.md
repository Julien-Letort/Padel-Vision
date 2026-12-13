# Padel Vision

Analyse de matchs de padel par vision par ordinateur, à partir des vidéos des caméras fixes
installées dans les clubs (en hauteur, derrière la vitre du fond).

> Statut : **prototype v0.1**. Le suivi des 4 joueurs et les statistiques de déplacement
> fonctionnent ; la balle, les frappes et l'interface web sont les prochaines étapes.

## Ce que fait la v0.1

| Sortie | Contenu |
|---|---|
| `annotated.mp4` | Vidéo avec les lignes du terrain, les 4 joueurs (A1, A2, B1, B2) et un mini-terrain vu de dessus |
| `stats.json` | Par joueur : distance parcourue, vitesse moyenne et max, % du temps au filet / en transition / au fond, position moyenne, % du temps où il est visible |
| `tracks.csv` | Position de chaque joueur en mètres, image par image |
| `heatmap_*.png` | Carte de chaleur des positions de chaque joueur |

Équipe **A** = les deux joueurs du côté A au début de la vidéo ; **1** = à gauche, **2** = à droite.

## Fonctionnement

```
vidéo ──► détection des personnes (YOLO)
            │
            ▼
   pieds des joueurs (bas de la boîte) ──► projection sur le terrain (homographie du court calibré)
            │
            ▼
   filtrage : on garde ce qui est sur le terrain (spectateurs, courts voisins écartés)
            │
            ▼
   association aux 4 places A1/A2/B1/B2 (algorithme hongrois sur les distances en mètres)
            │
            ▼
   lissage des trajectoires ──► statistiques, cartes de chaleur, vidéo annotée
```

Repère terrain : `x` de 0 à 10 m (largeur), `y` de 0 (fond A) à 20 m (fond B), filet en `y = 10`.

## Calibrer un court (une fois par caméra)

Comme les caméras de club sont fixes, on indique une seule fois où se trouvent au moins
4 points connus du terrain (coins au sol, extrémités des lignes de service, pieds des poteaux
du filet). Liste complète : `padel_vision/court.py` (`KEYPOINTS`).

- **Sur son ordinateur** (avec écran) : `padel-vision calibrate match.mp4 --out courts/club_court1.json`,
  puis cliquer les points proposés (`s` pour passer un point non visible, `u` pour annuler, Entrée pour finir).
- **Dans Colab** : lire les coordonnées sur l'image affichée et les saisir dans le notebook.

Vérification : `padel-vision check-calibration match.mp4 courts/club_court1.json` produit une image
où les lignes blanches projetées doivent coïncider avec celles du terrain.

## Utilisation

### Google Colab (recommandé, GPU gratuit)

Ouvrir `notebooks/analyse_match_colab.ipynb` dans Colab et suivre les cellules.

### En local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[detect,dev]"

padel-vision frame match.mp4 --at 5 --out frame.png          # extraire une image
padel-vision calibrate match.mp4 --out courts/club_court1.json
padel-vision analyze match.mp4 --court courts/club_court1.json --out output --end 120
```

Options utiles de `analyze` : `--step 2` (une image sur deux, deux fois plus rapide), `--device 0` (GPU),
`--start/--end` (portion de la vidéo en secondes), `--no-video` (statistiques seules).

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Les tests n'ont pas besoin de PyTorch : ils utilisent une caméra et des joueurs simulés
(`tests/synthetic.py`), avec des spectateurs hors du terrain et des joueurs momentanément cachés.

## Limites connues

- **Changement de côté** : les places A/B sont conservées tant que le suivi ne perd pas les joueurs.
  Une ré-identification par l'apparence (couleur des tenues) est prévue.
- **Reflets dans les vitres** : un reflet détecté comme une personne pourrait se projeter sur le terrain.
  À évaluer sur de vraies vidéos.
- **Joueurs proches qui se cachent** : la place du joueur caché reste vide pendant l'occultation, puis reprend.
- Le lissage (`SMOOTHING_S` dans `stats.py`) et les seuils sont réglés sur des données simulées ;
  à réajuster sur de vraies vidéos de club.

## Feuille de route

1. ~~Base : vidéo en continu, calibration par court, vue de dessus, suivi des 4 joueurs, statistiques de déplacement~~
2. Détection et suivi de la balle (entraînement sur PadelTracker100 et des données Roboflow, dans Colab)
3. Événements : frappes, rebonds au sol et sur les vitres, attribution des frappes aux joueurs
4. Ré-identification des joueurs, découpage en points / échanges
5. Interface web (Streamlit) : dépôt d'une vidéo, tableau de bord par joueur
