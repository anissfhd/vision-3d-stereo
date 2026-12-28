"""Images stéréo : scènes réelles Middlebury et stéréogramme de Julesz."""
import json
from pathlib import Path

import cv2
import numpy as np

DOSSIER = Path(__file__).resolve().parent.parent / "data"

# Calibration publiée avec la scène « Motorcycle » (images réduites 4 fois).
FOCALE = 994.978      # pixels
BASE = 0.193001       # mètres
DECALAGE = 31.086     # écart entre les deux points principaux, pixels
CENTRE = (311.193, 254.877)


# Scènes de l'application : nom affiché, décalage maximal cherché, points A et B à mesurer.
SCENES = {
    "moto": ("Moto", 64, (200, 320), (590, 373)),
    "chaise": ("Chaise de jardin", 80, (235, 150), (365, 262)),
    "piano": ("Piano", 64, (111, 257), (417, 172)),
    "table": ("Table et chaises", 80, (205, 165), (345, 242)),
    "poubelle": ("Poubelle", 64, (150, 130), (385, 148)),
    "tuyaux": ("Tuyaux", 80, (60, 60), (60, 420)),
}


def charger_scene(nom):
    """Retourne (gauche, droite, disparité vraie, calibration) d'une scène de SCENES."""
    if nom == "moto":
        return *charger_moto(), dict(f=FOCALE, base=BASE, decalage=DECALAGE, centre=CENTRE)
    dossier = DOSSIER / "scenes" / nom
    g, d = (cv2.cvtColor(cv2.imread(str(dossier / n)), cv2.COLOR_BGR2RGB) for n in ("gauche.png", "droite.png"))
    return g, d, np.load(dossier / "verite.npz")["disparite"], json.loads((dossier / "calibration.json").read_text(encoding="utf8"))


def charger_moto():
    """Retourne (gauche, droite, disparité vraie) ; NaN = pas de vérité terrain."""
    npz = DOSSIER / "verite.npz"
    if not npz.exists():
        _importer_moto()
    lire = lambda n: cv2.cvtColor(cv2.imread(str(DOSSIER / n)), cv2.COLOR_BGR2RGB)
    return lire("gauche.png"), lire("droite.png"), np.load(npz)["disparite"]


def _importer_moto():
    from skimage import data
    g, d, v = data.stereo_motorcycle()
    DOSSIER.mkdir(exist_ok=True)
    cv2.imwrite(str(DOSSIER / "gauche.png"), cv2.cvtColor(g, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(DOSSIER / "droite.png"), cv2.cvtColor(d, cv2.COLOR_RGB2BGR))
    v = np.where(np.isfinite(v), v, np.nan).astype(np.float32)
    np.savez_compressed(DOSSIER / "verite.npz", disparite=v)


def stereogramme(mot="3D", forme=(240, 480), disp_mot=12, disp_fond=4, graine=0):
    """Deux images de points aléatoires. Le mot n'existe que dans le décalage."""
    h, l = forme
    alea = np.random.default_rng(graine)
    masque = np.zeros(forme, np.uint8)
    police, trait = cv2.FONT_HERSHEY_SIMPLEX, 26
    (tl, th), _ = cv2.getTextSize(mot, police, 1.0, 1)
    echelle = min(0.78 * l / max(tl, 1), 0.55 * h / max(th, 1))
    trait = max(6, int(echelle * 4.5))
    (tl, th), _ = cv2.getTextSize(mot, police, echelle, trait)
    cv2.putText(masque, mot, ((l - tl) // 2, (h + th) // 2), police, echelle, 255, trait)
    verite = np.where(masque > 0, disp_mot, disp_fond).astype(np.float32)
    droite = alea.integers(0, 2, forme, dtype=np.uint8) * 255
    # Chaque pixel gauche (x) recopie le pixel droit (x - d).
    x = np.arange(l)[None, :] - verite.astype(int)
    gauche = np.where(x >= 0, np.take_along_axis(droite, np.clip(x, 0, l - 1), 1),
                      alea.integers(0, 2, forme, dtype=np.uint8) * 255).astype(np.uint8)
    return gauche, droite, verite
