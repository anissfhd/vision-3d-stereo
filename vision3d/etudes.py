"""Études du rapport : autres coûts, agrégation par chemins, scène de synthèse."""
import cv2
import numpy as np

from .stereo import choisir, gris, moyenne_fenetre, volume_cout


# ---------------------------------------------------------------- coûts
def _volume(gauche, droite, nb_disp, w, ecart, hors):
    """Volume de coût pour une fonction ecart(gauche, droite) pixel à pixel."""
    h, l = gauche.shape[:2]
    cout = np.empty((nb_disp, h, l), np.float32)
    for k in range(nb_disp):
        diff = np.full((h, l), hors, np.float32)
        diff[:, k:] = ecart(gauche[:, k:], droite[:, : l - k])
        cout[k] = moyenne_fenetre(diff, w)
    return cout


def volume_ssd(gauche, droite, nb_disp, w):
    """Somme des différences au carré."""
    g, d = (gris(i).astype(np.float32) for i in (gauche, droite))
    return _volume(g, d, nb_disp, w, lambda a, b: (a - b) ** 2, 255.0 ** 2)


def volume_ncc(gauche, droite, nb_disp, w):
    """1 - corrélation normalisée : insensible au gain et à la luminosité."""
    g, d = (gris(i).astype(np.float32) for i in (gauche, droite))
    mg, md = moyenne_fenetre(g, w), moyenne_fenetre(d, w)
    vg = moyenne_fenetre(g * g, w) - mg**2
    vd = moyenne_fenetre(d * d, w) - md**2
    h, l = g.shape
    cout = np.full((nb_disp, h, l), 2.0, np.float32)
    for k in range(nb_disp):
        produit = np.zeros((h, l), np.float32)
        produit[:, k:] = g[:, k:] * d[:, : l - k]
        cov = moyenne_fenetre(produit, w)[:, k:] - mg[:, k:] * md[:, : l - k]
        norme = np.sqrt(np.maximum(vg[:, k:] * vd[:, : l - k], 1.0))
        cout[k, :, k:] = 1 - cov / norme
    return cout


def census(img, r=2):
    """Chaque pixel devient un code binaire : voisin plus sombre que le centre ?"""
    a = gris(img)
    p = np.pad(a, r, mode="edge")
    h, l = a.shape
    code = np.zeros((h, l), np.uint32)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            if dy != r or dx != r:
                code = (code << 1) | (p[dy : dy + h, dx : dx + l] < a)
    return code


def volume_census(gauche, droite, nb_disp, w):
    """Nombre de bits différents entre les codes census 5 x 5."""
    return _volume(census(gauche), census(droite), nb_disp, w,
                   lambda a, b: np.bitwise_count(a ^ b).astype(np.float32), 24.0)


COUTS = {"SAD": volume_cout, "SSD": volume_ssd, "NCC": volume_ncc, "Census": volume_census}


# ---------------------------------------------------------------- chemins
def _chemin(cout, p1, p2, dx):
    """Agrège cout[y, x, d] de haut en bas ; dx = pas horizontal du chemin."""
    s = np.empty_like(cout)
    s[0] = cout[0]
    for y in range(1, len(cout)):
        avant = s[y - 1]
        if dx:
            avant = np.roll(avant, dx, 0)
            avant[0 if dx > 0 else -1] = 0      # le chemin commence au bord
        mini = avant.min(1, keepdims=True)
        choix = np.minimum(avant, mini + p2)
        choix[:, 1:] = np.minimum(choix[:, 1:], avant[:, :-1] + p1)
        choix[:, :-1] = np.minimum(choix[:, :-1], avant[:, 1:] + p1)
        s[y] = cout[y] + choix - mini
    return s


def agreger_chemins(cout, p1, p2, directions=8):
    """Somme des coûts sur 4 ou 8 directions (principe de SGM, Hirschmüller 2008)."""
    c = cout.transpose(1, 2, 0)                 # y, x, d
    total = _chemin(c, p1, p2, 0) + _chemin(c[::-1], p1, p2, 0)[::-1]
    t = c.transpose(1, 0, 2)                    # x, y, d : chemins horizontaux
    total += (_chemin(t, p1, p2, 0) + _chemin(t[::-1], p1, p2, 0)[::-1]).transpose(1, 0, 2)
    if directions == 8:
        for dx in (-1, 1):
            total += _chemin(c, p1, p2, dx) + _chemin(c[::-1], p1, p2, dx)[::-1]
    return total.transpose(2, 0, 1)


def boucher_trous(disp):
    """Un trou prend la plus petite des deux disparités voisines : celle du fond."""
    def propager(a):
        i = np.where(np.isfinite(a), np.arange(a.shape[1]), -1)
        i = np.maximum.accumulate(i, 1)
        return np.where(i >= 0, np.take_along_axis(a, np.maximum(i, 0), 1), np.nan)
    voisin_g, voisin_d = propager(disp), propager(disp[:, ::-1])[:, ::-1]
    return np.where(np.isfinite(disp), disp, np.fmin(voisin_g, voisin_d))


def median(disp, k=5):
    """Filtre médian qui conserve les trous."""
    trou = ~np.isfinite(disp)
    r = cv2.medianBlur(np.where(trou, 0, disp).astype(np.float32), k)
    return np.where(trou, np.nan, r)


# ---------------------------------------------------------------- régions
def cachees(verite, seuil=1.0):
    """Pixels gauches sans correspondant : hors champ ou cachés par un objet plus proche."""
    h, l = verite.shape
    d = np.nan_to_num(verite, nan=-1e3)
    x = np.arange(l)[None] - np.round(d).astype(int)
    dedans = np.isfinite(verite) & (x >= 0) & (x < l)
    devant = np.full((h, l), -np.inf)
    y = np.mgrid[:h, :l][0]
    np.maximum.at(devant, (y[dedans], x[dedans]), d[dedans])
    masque = np.isfinite(verite) & ~dedans
    masque[dedans] = devant[y[dedans], x[dedans]] > d[dedans] + seuil
    return masque


# ---------------------------------------------------------------- synthèse
F_SYN, TAILLE_SYN = 700.0, (400, 640)


def _bruit3d(p, graine):
    """Bruit continu, fonction de la position 3D : la texture est collée aux objets."""
    table = np.random.default_rng(graine).random((32, 32, 32), dtype=np.float32)
    somme, poids = 0, 0
    for echelle, force in ((6, .5), (15, .3), (40, .2)):
        q = p * echelle
        i = np.floor(q).astype(int)
        f = q - i
        f = f * f * (3 - 2 * f)
        val = 0
        for c in np.ndindex(2, 2, 2):
            t = table[tuple(((i[..., a] + c[a]) % 32) for a in range(3))]
            for a in range(3):
                t = t * (f[..., a] if c[a] else 1 - f[..., a])
            val = val + t
        somme, poids = somme + force * val, poids + force
    return somme / poids


def _objets():
    """(type, paramètres, couleur). Unités : mètres, Y vers le bas."""
    n = np.array([np.sin(.6), 0, -np.cos(.6)])
    return [
        ("plan", (np.array([0, 0, 6.0]), np.array([0, 0, -1.0]), None), (150, 165, 190)),
        ("plan", (np.array([0, 1.0, 0]), np.array([0, -1.0, 0]), None), (170, 140, 110)),
        ("plan", (np.array([1.1, .1, 4.2]), n, (.75, .9)), (110, 165, 120)),
        ("sphere", (np.array([-.55, .5, 2.8]), .5), (215, 110, 70)),
        ("sphere", (np.array([.35, .72, 2.2]), .28), (90, 130, 205)),
    ]


def scene_synthese(base=0.2, contraste=1.0, sur=2):
    """Deux vues calculées par lancer de rayons, avec la profondeur exacte.

    Retourne gauche, droite, disparité vraie, masque des pixels cachés."""
    h, l = TAILLE_SYN
    def vue(cx, n):
        v, u = np.mgrid[: h * n, : l * n]
        u, v = (u + .5) / n - .5, (v + .5) / n - .5
        rayon = np.stack([(u - (l - 1) / 2) / F_SYN, (v - (h - 1) / 2) / F_SYN, np.ones(u.shape)], -1)
        o = np.array([cx, 0, 0.0])
        z = np.full(u.shape, np.inf)
        img = np.zeros(u.shape + (3,), np.float32)
        lumiere = np.array([-.4, -.7, -.6]) / np.linalg.norm([-.4, -.7, -.6])
        for k, (genre, par, coul) in enumerate(_objets()):
            with np.errstate(divide="ignore", invalid="ignore"):
                if genre == "plan":
                    c, nor, bord = par
                    t = ((c - o) @ nor) / (rayon @ nor)
                    p = o + rayon * t[..., None]
                    normale = np.broadcast_to(nor, p.shape)
                    if bord:
                        axe = np.cross(nor, [0, 1.0, 0])
                        t = np.where((abs((p - c) @ axe) < bord[0]) & (abs(p[..., 1] - c[1]) < bord[1]), t, np.inf)
                else:
                    c, r = par
                    a, b = (rayon**2).sum(-1), rayon @ (o - c)
                    delta = b * b - a * ((o - c) @ (o - c) - r * r)
                    t = np.where(delta > 0, (-b - np.sqrt(np.maximum(delta, 0))) / a, np.inf)
                    p = o + rayon * np.where(np.isfinite(t), t, 0)[..., None]
                    normale = (p - c) / r
            t = np.where((t > .1) & np.isfinite(t), t, np.inf)
            devant = t < z
            z = np.where(devant, t, z)
            q = p[devant]
            motif = 1 + contraste * 1.5 * (_bruit3d(q, k) - .5)
            ombre = .45 + .55 * np.clip(normale[devant] @ lumiere, 0, 1)
            img[devant] = np.array(coul, np.float32) * (motif * ombre)[:, None]
        img = img.reshape(h, n, l, n, 3).mean((1, 3))
        return np.clip(img, 0, 255).astype(np.uint8), z
    g, _ = vue(0.0, sur)
    d, _ = vue(base, sur)
    _, z = vue(0.0, 1)
    disp = (F_SYN * base / z).astype(np.float32)
    return g, d, disp, cachees(disp)


def disparite_chemins(gauche, droite, nb_disp=64, w=3, p1=1.0, p2=8.0, directions=8, remplir=True):
    """Notre seconde méthode : census, 8 chemins, médiane, puis remplissage."""
    cout = agreger_chemins(volume_census(gauche, droite, nb_disp, w), p1, p2, directions)
    disp = median(choisir(cout))
    return boucher_trous(disp) if remplir else disp
