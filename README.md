# Padel Vision

Analyse de matchs de padel par vision par ordinateur, à partir des vidéos des caméras fixes
installées dans les clubs (en hauteur, derrière la vitre du fond).

> Statut : **prototype v0.2**. Suivi des 4 joueurs, statistiques de déplacement et suivi de la
> balle (avec un modèle à entraîner dans Colab). Frappes, rebonds et interface web : étapes suivantes.
> Validé pour l'instant sur des vidéos **simulées** uniquement.

## Ce que fait la v0.1

| Sortie | Contenu |
|---|---|
| `annotated.mp4` | Vidéo avec les lignes du terrain, les 4 joueurs (A1, A2, B1, B2) et un mini-terrain vu de dessus |
| `stats.json` | Par joueur : distance parcourue, vitesse moyenne et max, % du temps au filet / en transition / au fond, position moyenne, % du temps où il est visible |
| `tracks.csv` | Position de chaque joueur en mètres, image par image |
| `heatmap_*.png` | Carte de chaleur des positions de chaque joueur |
| `ball.csv` | Position de la balle (pixels) image par image : détectée ou interpolée |
| `detections.json.gz` | Détections brutes, pour relancer l'analyse sans refaire la détection (`--reuse-detections`) |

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

### La balle

Le détecteur (YOLO entraîné sur la balle de padel) propose plusieurs candidats par image avec un seuil
de confiance bas. Le suivi (`padel_vision/ball.py`) fait le tri sur toute la séquence :

1. suppression des candidats immobiles (balle au sol, projecteur, reflet fixe) ;
2. construction de morceaux de trajectoire cohérents (prédiction à vitesse constante) ;
3. choix de la meilleure combinaison de morceaux (programmation dynamique), puis
   interpolation des trous de moins de 0,3 s.

La balle reste en **pixels** : elle est en l'air, on ne peut pas la projeter sur le terrain avec une
seule caméra. Seuls les rebonds au sol pourront être placés sur la vue de dessus (étape 3).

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

- `notebooks/analyse_match_colab.ipynb` : calibrer un court et analyser un match.
- `notebooks/entrainement_balle_colab.ipynb` : construire le jeu de données (Roboflow, PadelTracker100,
  vos vidéos), entraîner le détecteur de balle, mesurer sa qualité.

### En local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[detect,dev]"

padel-vision frame match.mp4 --at 5 --out frame.png          # extraire une image
padel-vision calibrate match.mp4 --out courts/club_court1.json
padel-vision analyze match.mp4 --court courts/club_court1.json --out output --end 120 \
    --ball-model models/ball.pt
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
- **Balle cachée pendant un rebond ou une frappe** : l'interpolation linéaire « coupe » le changement
  de direction. Sans conséquence pour l'affichage ; à traiter avec la détection des événements.
- **Pas encore de modèle de balle entraîné** : la qualité réelle dépendra des données (idéalement des
  images prises par les caméras des clubs visés).
- Le lissage (`SMOOTHING_S` dans `stats.py`) et les seuils sont réglés sur des données simulées ;
  à réajuster sur de vraies vidéos de club.

## Feuille de route

1. ~~Base : vidéo en continu, calibration par court, vue de dessus, suivi des 4 joueurs, statistiques de déplacement~~
2. ~~Suivi de la balle~~ et outillage d'entraînement (Roboflow, PadelTracker100, Colab) — **reste : entraîner le modèle**
3. Événements : frappes, rebonds au sol et sur les vitres, attribution des frappes aux joueurs
4. Ré-identification des joueurs, découpage en points / échanges
5. Interface web (Streamlit) : dépôt d'une vidéo, tableau de bord par joueur
