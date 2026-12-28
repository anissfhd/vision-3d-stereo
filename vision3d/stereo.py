"""Calcul de la disparité : méthode écrite à la main, puis méthodes d'OpenCV."""
import cv2
import numpy as np

METHODES = {
    "sad": "SAD (codée à la main)",
    "bm": "StereoBM (OpenCV)",
    "sgbm": "SGBM (OpenCV)",
    "wls": "SGBM + filtre WLS",
}

# Réglages retenus après l'étude de la taille de fenêtre (scripts/experiences.py).
FENETRE = {"sad": 11, "bm": 11, "sgbm": 5, "wls": 5}
FENETRE_MAX = {"sad": 21, "bm": 21, "sgbm": 9, "wls": 9}


def gris(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def moyenne_fenetre(a, w):
    """Moyenne sur une fenêtre w x w, en temps constant (image intégrale)."""
    r = w // 2
    p = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge").astype(np.float64)
    p[0, :] = 0
    p[:, 0] = 0
    s = p.cumsum(0).cumsum(1)
    return ((s[w:, w:] - s[:-w, w:] - s[w:, :-w] + s[:-w, :-w]) / (w * w)).astype(np.float32)


def volume_cout(gauche, droite, nb_disp, w):
    """cout[d, y, x] = différence absolue moyenne entre G(y, x) et D(y, x - d)."""
    g, d = gris(gauche).astype(np.float32), gris(droite).astype(np.float32)
    h, l = g.shape
    cout = np.empty((nb_disp, h, l), np.float32)
    for k in range(nb_disp):
        diff = np.full((h, l), 255.0, np.float32)
        diff[:, k:] = np.abs(g[:, k:] - d[:, : l - k])
        cout[k] = moyenne_fenetre(diff, w)
    return cout


def choisir(cout, sous_pixel=True, coherence=True):
    """Le décalage le moins coûteux gagne, puis affinage et vérification."""
    n, h, l = cout.shape
    meilleur = cout.argmin(0)
    y, x = np.mgrid[:h, :l]
    disp = meilleur.astype(np.float32)
    if sous_pixel:
        # Sommet de la parabole passant par les 3 coûts autour du minimum.
        m = np.clip(meilleur, 1, n - 2)
        a, b, c = cout[m - 1, y, x], cout[m, y, x], cout[m + 1, y, x]
        courbure = a - 2 * b + c
        delta = np.where(courbure > 1e-6, 0.5 * (a - c) / np.maximum(courbure, 1e-6), 0)
        disp = np.where(m == meilleur, m + np.clip(delta, -0.5, 0.5), meilleur).astype(np.float32)
    if coherence:
        # Vérification gauche-droite : on refait la recherche depuis l'image droite.
        cout_d = np.full_like(cout, cout.max() + 1)
        for k in range(n):
            cout_d[k, :, : l - k] = cout[k, :, k:]
        disp_d = cout_d.argmin(0)
        xd = np.clip(x - meilleur, 0, l - 1)
        disp[np.abs(disp_d[y, xd] - meilleur) > 1] = np.nan
    return disp


def disparite_sad(gauche, droite, nb_disp=64, w=9, coherence=True):
    """Comparaison de blocs avec la somme des différences absolues (SAD)."""
    return choisir(volume_cout(gauche, droite, nb_disp, w), coherence=coherence)


def _avec_marge(gauche, droite, nb_disp):
    """OpenCV ignore les nb_disp premières colonnes : on ajoute une marge."""
    f = lambda i: cv2.copyMakeBorder(i, 0, 0, nb_disp, 0, cv2.BORDER_REPLICATE)
    return f(gauche), f(droite)


def _creer_sgbm(nb_disp, w):
    if w > FENETRE_MAX["sgbm"]:
        raise ValueError("SGBM : fenêtre de 9 au maximum, sinon les coûts saturent")
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=nb_disp, blockSize=w,
        P1=8 * 3 * w * w, P2=32 * 3 * w * w, disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2, preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def disparite_opencv(gauche, droite, methode="sgbm", nb_disp=64, w=5):
    g, d = _avec_marge(gauche, droite, nb_disp)
    if methode == "bm":
        m = cv2.StereoBM_create(numDisparities=nb_disp, blockSize=max(w, 5))
        brut = m.compute(gris(g), gris(d))
    else:
        m = _creer_sgbm(nb_disp, w)
        if methode == "wls":
            m.setUniquenessRatio(0)
            m.setDisp12MaxDiff(1000000)
            m.setSpeckleWindowSize(0)
        brut = m.compute(g, d)
        if methode == "wls":
            brut_d = cv2.ximgproc.createRightMatcher(m).compute(d, g)
            filtre = cv2.ximgproc.createDisparityWLSFilter(m)
            filtre.setLambda(8000)
            filtre.setSigmaColor(1.5)
            brut = filtre.filter(brut, g, disparity_map_right=brut_d)
    disp = brut[:, nb_disp:].astype(np.float32) / 16.0
    # Hors de la plage cherchée : pas de réponse (invalide ou aberration du filtre).
    disp[(disp <= 0) | (disp > nb_disp)] = np.nan
    return disp


def calculer(gauche, droite, methode, nb_disp=64, w=None):
    w = w or FENETRE[methode]
    if methode == "sad":
        return disparite_sad(gauche, droite, nb_disp, w)
    return disparite_opencv(gauche, droite, methode, nb_disp, w)


def mesurer(disp, verite):
    """Erreurs en pixels, sur les pixels qui ont une vérité terrain."""
    connu = np.isfinite(verite)
    vu = connu & np.isfinite(disp)
    e = np.abs(disp - verite)
    ev = e[vu]
    return {
        "densite": 100 * vu.sum() / connu.sum(),
        "mae": float(ev.mean()),
        "bad2": float(100 * (ev > 2).mean()),
        # Un pixel sans réponse compte ici comme une erreur.
        "bad2_total": float(100 * (1 - (ev <= 2).sum() / connu.sum())),
    }
