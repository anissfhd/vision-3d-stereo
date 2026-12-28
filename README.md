# Comment un ordinateur voit en 3D

**Estimation de la profondeur et vision 3D avec deux photos**

Projet de vision artificielle, sujet 30 : *Introduction to Depth Estimation and 3D Vision*.
Réalisé par **Fahdi Aniss**, encadré par **Dr Ayoub Esswidi**, EMSI, année universitaire 2026-2027.

![La photo et la carte de profondeur calculée](sorties/simple_carte.png)

| 📄 Rapport | 🎓 Présentation expliquée | 📊 Présentation courte |
|:---:|:---:|:---:|
| [Lire le PDF](rapport/rapport.pdf) (83 pages) | [Lire le PDF](presentation/presentation-simple.pdf) (25 diapositives) | [Lire le PDF](presentation/presentation.pdf) (14 diapositives) |

## Le projet en bref

Une photo est plate : elle ne dit pas à quelle distance se trouvent les objets.
Ce projet retrouve cette distance à partir de **deux photos** prises côte à côte, comme nos deux yeux, puis reconstruit la scène en 3D.

## L'idée

Tendez un pouce devant vous, puis fermez un œil après l'autre : le pouce semble sauter de côté. Plus il est proche, plus il saute.

Les deux photos montrent le même effet. Le phare, proche, se décale de 58 pixels. Le carton, plus loin, ne se décale que de 21 pixels.

![Le phare se décale plus que le carton](sorties/simple_decalage.png)

Le programme travaille en trois temps :

1. **Chercher** le même point dans les deux photos.
2. **Mesurer** son décalage, appelé *disparité*.
3. **Calculer** sa distance : on divise un nombre fixe, qui dépend des caméras, par ce décalage.

## Les résultats

Quatre méthodes sont comparées aux vraies distances de la scène. La première est programmée à la main, les autres viennent de la bibliothèque OpenCV.

| Méthode | Points faux ou sans réponse |
|---|---:|
| SAD, codée pour ce projet | 30,6 % |
| StereoBM | 21,1 % |
| SGBM | 12,3 % |
| **SGBM + filtre WLS** | **8,9 %** |

*Un point est faux si son décalage est à plus de 2 pixels de la vraie valeur.*

![Résultat des quatre méthodes](sorties/simple_methodes.png)

Avec ces distances, 370 027 points sont placés dans l'espace. On peut alors tourner autour de la moto :

![La scène reconstruite en 3D](sorties/nuage.png)

## Six scènes à essayer

| Scène | SAD, codée pour ce projet | Census + chemins, codée pour ce projet | SGBM + filtre WLS |
|---|---:|---:|---:|
| Moto | 30,6 % | 10,9 % | 8,9 % |
| Chaise de jardin | 67,3 % | 14,2 % | 12,9 % |
| Piano | 39,0 % | 22,9 % | 25,6 % |
| Table et chaises | 35,2 % | 20,4 % | 16,0 % |
| Poubelle | 38,8 % | 16,1 % | 6,3 % |
| Tuyaux | 41,8 % | 24,7 % | 22,2 % |

*Points faux ou sans réponse, avec les mêmes réglages partout.*

## L'application

![L'application](rapport/captures/carte.png)

Elle contient six onglets :

1. **Le principe** : éloigner un objet et voir le décalage changer.
2. **Carte de profondeur** : comparer les quatre méthodes.
3. **Scène 3D** : tourner autour de la moto à la souris.
4. **Mesurer** : obtenir la distance entre deux points.
5. **Le mot caché** : cacher un mot dans deux images de bruit, puis le retrouver.
6. **Vos images** : essayer avec deux autres photos. L'application redresse les photos un peu inclinées, les remet dans le bon ordre, puis les affiche en 3D.

![Deux photos chargées dans l'onglet 6, affichées en 3D](rapport/captures/photos3d.jpg)

*La vue 3D de vos photos est approximative : l'appareil est inconnu, donc il n'y a pas de distances en mètres.*

### La lancer sous Windows

Il faut [Python 3.12](https://www.python.org/downloads/), et internet au premier lancement.

1. Télécharger le projet : bouton vert **Code**, puis **Download ZIP**, et extraire le dossier.
2. Double-cliquer sur `LANCER_DEMO.bat`.

L'application s'ouvre dans le navigateur, à l'adresse http://127.0.0.1:8530.

### La lancer sous Linux ou macOS

Ces commandes n'ont pas été testées, le projet a été réalisé sous Windows.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

### Une seconde méthode, dans le rapport

Le rapport décrit aussi une méthode plus évoluée, codée pour ce projet (« census + chemins »). Elle descend à **10,9 %** de points faux ou sans réponse, mais elle est plus lente. Il étudie également l'effet du bruit, de la lumière, de l'alignement et de l'écart entre les caméras.

## Les limites

- Les surfaces lisses et les reflets trompent le programme.
- Le résultat change selon la scène : de 6 % à 26 % de points faux avec la meilleure méthode.
- Les deux photos doivent être prises côte à côte. Le redressement automatique corrige les petites rotations : sur 24 essais simulés, les points faux passent de 81 % à 26 % en moyenne. Il n'a pas encore été évalué sur de vraies photos prises à la main.
- Sans calibration, la vue 3D de vos photos montre la forme, pas les mètres. Sur les six scènes, la profondeur s'écarte de la vraie de 5 % en moyenne, après mise à la même échelle. Le réglage a été choisi sur ces mêmes scènes, toutes en intérieur.

## Contenu du dépôt

| Élément | Rôle |
|---|---|
| `app.py` | application interactive |
| `vision3d/` | méthodes stéréo, calcul des distances et de la 3D |
| `rapport/`, `presentation/` | PDF et sources LaTeX |
| `scripts/` | recalcul des figures et des chiffres |
| `sorties/` | images des résultats et scène 3D (`moto.ply`, à ouvrir avec MeshLab ou Blender) |
| `data/` | six scènes : les deux photos et les vraies distances |
| `tests/` | 56 tests automatiques |

<details>
<summary>Refaire les résultats</summary>

Après un premier lancement de l'application :

```powershell
.venv\Scripts\python.exe -X utf8 scripts\experiences.py
.venv\Scripts\python.exe -X utf8 scripts\etudes.py
.venv\Scripts\python.exe -X utf8 scripts\figures_simples.py
.venv\Scripts\python.exe -m pytest -q
```

Puis compiler les fichiers `.tex` avec `latexmk -pdf`, chacun depuis son dossier.
Les temps de calcul changent un peu à chaque exécution.

</details>

## Sources

- Cinq autres scènes (*Adirondack*, *Piano*, *PlaytableP*, *Recycle*, *Pipes*) : [Middlebury Stereo Evaluation v3](https://vision.middlebury.edu/stereo/submit3/), version au quart de la taille.
- Images et vraies distances : [Middlebury Stereo 2014](https://vision.middlebury.edu/stereo/data/scenes2014/), scène *Motorcycle* (Scharstein et al., GCPR 2014), via scikit-image.
- StereoBM, SGBM et filtre WLS : [OpenCV](https://opencv.org/). Réglages de SGBM et export PLY inspirés de l'exemple `stereo_match.py`.
- Le mot caché reprend l'expérience de Béla Julesz (1960).
