"""Redressement automatique de deux photos prises à la main, sans calibration.

Idée : on retrouve des détails communs aux deux photos, puis on cherche la petite
rotation à appliquer à chaque photo pour que ces détails soient à la même hauteur.
C'est le principe de Fusiello et Irsara (ICPR 2008), avec une erreur plus simple.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .stereo import gris

POINTS_MIN = 30   # en dessous, on ne touche pas aux photos
DEJA_DROIT = 0.5  # écart de hauteur sous lequel on garde les photos telles quelles
ECART_MAX = 1.5   # hauteur restante acceptée, en pixels
DECALAGES_MAX = 160


def points_communs(gauche, droite):
    """Positions (x, y) des mêmes détails dans les deux photos."""
    sift = cv2.SIFT_create(4000)
    (kg, vg), (kd, vd) = (sift.detectAndCompute(gris(i), None) for i in (gauche, droite))
    vide = np.empty((0, 2))
    if vg is None or vd is None or min(len(kg), len(kd)) < 8:
        return vide, vide
    # Un détail est gardé si sa ressemblance est nette et réciproque.
    def nets(a, b):
        return {m[0].queryIdx: m[0].trainIdx for m in cv2.BFMatcher().knnMatch(a, b, k=2)
                if len(m) == 2 and m[0].distance < 0.75 * m[1].distance}
    aller, retour = nets(vg, vd), nets(vd, vg)
    paires = [(i, j) for i, j in aller.items() if retour.get(j) == i]
    if len(paires) < 8:
        return vide, vide
    pg = np.array([kg[i].pt for i, _ in paires])
    pd = np.array([kd[j].pt for _, j in paires])
    # RANSAC écarte les associations incompatibles avec une même scène.
    cv2.setRNGSeed(0)
    _, bon = cv2.findFundamentalMat(pg, pd, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
    if bon is None:
        return vide, vide
    bon = bon.ravel().astype(bool)
    return pg[bon], pd[bon]


def _homographies(p, taille):
    """Rotations de la photo gauche (2 angles) et droite (3 angles), et focale."""
    h, l = taille
    f = l * np.exp(p[5])
    K = np.array([[f, 0, l / 2], [0, f, h / 2], [0, 0, 1]])
    inv = np.linalg.inv(K)
    return (K @ Rotation.from_euler("xyz", [0, p[0], p[1]]).as_matrix() @ inv,
            K @ Rotation.from_euler("xyz", p[2:5]).as_matrix() @ inv)


def _deplacer(H, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:]


def _hauteurs(pg, pd):
    return float(np.median(np.abs(pg[:, 1] - pd[:, 1])))


def redresser(gauche, droite):
    """Rend les deux photos redressées et un bilan, ou les photos d'origine si c'est impossible."""
    pg, pd = points_communs(gauche, droite)
    bilan = dict(ok=False, points=len(pg), avant=None, apres=None, inversees=False,
                 identiques=False, redresse=False, nb=None, trop_ecartees=False)
    if len(pg) < POINTS_MIN:
        return gauche, droite, None, bilan
    photos, taille = (gauche, droite), gauche.shape[:2]

    def erreur(p):
        Hg, Hd = _homographies(p, taille)
        dy = _deplacer(Hg, pg)[:, 1] - _deplacer(Hd, pd)[:, 1]
        # Sans information contraire, on préfère de petites rotations et une focale courante.
        return np.r_[dy, 2 * p[:5], p[5]]

    bilan["avant"] = _hauteurs(pg, pd)
    # Si une seule transformation plane explique tout, rien ne dépasse : pas de relief à calculer.
    _, plan = cv2.findHomography(pg, pd, cv2.RANSAC, 1.5)
    if plan is None or plan.mean() > 0.95:
        bilan["identiques"] = True
        return gauche, droite, None, bilan
    borne = np.r_[np.full(5, 0.5), 1.0]
    bilan["redresse"] = bilan["avant"] > DEJA_DROIT
    p = np.zeros(6)
    if bilan["redresse"]:
        p = least_squares(erreur, np.zeros(6), bounds=(-borne, borne), loss="soft_l1", x_scale=np.r_[np.full(5, .01), .1]).x
    Hg, Hd = _homographies(p, taille)
    qg, qd = _deplacer(Hg, pg), _deplacer(Hd, pd)
    bilan["apres"] = _hauteurs(qg, qd)
    if bilan["apres"] > ECART_MAX:
        return gauche, droite, None, bilan

    dec = qg[:, 0] - qd[:, 0]
    if np.median(dec) < 0:   # un objet doit se décaler vers la gauche dans la photo de droite
        bilan["inversees"] = True
        gauche, droite, Hg, Hd, dec = droite, gauche, Hd, Hg, -dec
    bas, haut = np.percentile(dec, [3, 97])
    # Recadrage : même déplacement vertical pour les deux, décalages tous positifs.
    h, l = taille
    centre = _deplacer(Hg, np.array([[l / 2, h / 2]]))[0]
    recule = max(0.0, 4 - bas) if bas < 1 else 0.0
    Tg = np.array([[1, 0, l / 2 - centre[0]], [0, 1, h / 2 - centre[1]], [0, 0, 1.0]])
    Td = Tg.copy()
    Td[0, 2] -= recule
    Hg, Hd = Tg @ Hg, Td @ Hd
    besoin = 1.1 * (haut + recule) + 8
    bilan.update(ok=True, nb=int(np.clip(16 * np.ceil(besoin / 16), 16, DECALAGES_MAX)),
                 trop_ecartees=bool(besoin > DECALAGES_MAX))
    if bilan["trop_ecartees"]:   # déplacement trop grand, ou pas sur le côté
        bilan["ok"] = False
        return *photos, None, bilan
    f = lambda i, H, mode: cv2.warpPerspective(i, H, (l, h), flags=mode)
    plein = np.full((h, l), 255, np.uint8)
    masque = f(plein, Hg, cv2.INTER_NEAREST) > 0
    bilan["H"] = (Hg, Hd)
    return f(gauche, Hg, cv2.INTER_LINEAR), f(droite, Hd, cv2.INTER_LINEAR), masque, bilan
