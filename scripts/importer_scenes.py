"""Prépare les scènes Middlebury de l'application, dans data/scenes.

Entrée : un dossier contenant <Scène>/im0.png, im1.png, calib.txt et disp0GT.pfm, tirés des
archives MiddEval3-data-Q.zip et MiddEval3-GT0-Q.zip de vision.middlebury.edu/stereo/submit3."""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

SORTIE = Path(__file__).resolve().parent.parent / "data/scenes"
NOMS = {"Adirondack": "chaise", "Piano": "piano", "PlaytableP": "table", "Recycle": "poubelle", "Pipes": "tuyaux"}


def lire_pfm(chemin):
    """Image de réels ; les lignes sont rangées de bas en haut. NaN = pas de référence."""
    with open(chemin, "rb") as f:
        if f.readline().strip() != b"Pf":
            raise ValueError("PFM à un canal attendu")
        l, h = map(int, f.readline().split())
        ordre = "<" if float(f.readline()) < 0 else ">"
        a = np.frombuffer(f.read(), ordre + "f4").reshape(h, l)[::-1].astype(np.float32)
    return np.where(np.isfinite(a), a, np.nan)


if __name__ == "__main__":
    entree = Path(sys.argv[1])
    for origine, nom in NOMS.items():
        de, vers = entree / origine, SORTIE / nom
        vers.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(de / "im0.png", vers / "gauche.png")
        shutil.copyfile(de / "im1.png", vers / "droite.png")
        np.savez_compressed(vers / "verite.npz", disparite=lire_pfm(de / "disp0GT.pfm"))
        t = (de / "calib.txt").read_text()
        f, cx, cy = map(float, re.search(r"cam0=\[([\d.]+) 0 ([\d.]+); 0 [\d.]+ ([\d.]+)", t).groups())
        lire = lambda cle: float(re.search(cle + r"=([\d.]+)", t)[1])
        (vers / "calibration.json").write_text(json.dumps(
            dict(f=f, base=lire("baseline") / 1000, decalage=lire("doffs"), centre=[cx, cy])), encoding="utf8")
        print(nom, "prête")
